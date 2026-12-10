"""Read or write the original routed frames directly in a local gateway's WAN arena."""

import os
import socket

import torch
import torch.distributed as dist

from .rhs_direct_halo import _transfer


def arena_layout(legs,edges):
    sizes={};offsets={}
    for leg in legs:
        capacity=sum(edges[link][0] for link in leg.outgoing)
        receive=sum(edges[link][0] for link in leg.incoming)
        if capacity!=receive:raise ValueError('Asymmetric local gateway capacity')
        span=((capacity+65535)//65536)*65536
        pos=sizes.get(leg.gateway,0)
        offsets[leg.peer_node]=(leg.gateway,pos,pos+span,capacity)
        sizes[leg.gateway]=pos+2*span
    return sizes,offsets


class IpcBundleArena:
    @classmethod
    def build(cls,bundle,halo,edges):
        import cupy as cp
        rank=bundle.rank;world=dist.get_world_size();host=os.environ.get('PCC_ALLOCATED_HOST',socket.gethostname())
        sizes,offsets=arena_layout(bundle.legs,edges);allocation=sizes.get(rank,0)
        handle=memory=tensor=failure=None
        try:
            if allocation:
                memory=cp.cuda.Memory(allocation)
                with cp.cuda.ExternalStream(torch.cuda.current_stream(bundle.device).cuda_stream):
                    buff=cp.ndarray(allocation,cp.uint8,memptr=cp.cuda.MemoryPointer(memory,0))
                    tensor=torch.from_dlpack(buff)
                handle=cp.cuda.runtime.ipcGetMemHandle(memory.ptr)
        except Exception as exc:
            failure=str(exc)
        records=[None]*world;dist.all_gather_object(records,(host,handle,failure))
        if any(error is not None for _,_,error in records):
            halo.ipc_bundle_fallback=next(error for _,_,error in records if error is not None)
            return None
        opened={};instance=None
        try:
            gateways={leg.gateway for leg in bundle.legs if any(s==rank for s,_ in leg.outgoing)}
            for peer in sorted(gateways-{rank}):
                owner,handle,_=records[peer]
                if host!=owner or handle is None:raise ValueError('Missing local gateway IPC allocation')
                opened[peer]=cp.cuda.runtime.ipcOpenMemHandle(handle)
            pointers=dict(opened)
            if memory is not None:pointers[rank]=memory.ptr
            instance=cls(bundle,memory,tensor,pointers,opened,offsets,allocation)
        except Exception as exc:
            failure=str(exc)
        statuses=[None]*world;dist.all_gather_object(statuses,failure)
        if any(v is not None for v in statuses):
            for ptr in opened.values():cp.cuda.runtime.ipcCloseMemHandle(ptr)
            dist.barrier(device_ids=[bundle.device.index])
            halo.ipc_bundle_fallback=next(v for v in statuses if v is not None)
            return None
        return instance

    def __init__(self,bundle,memory,tensor,pointers,opened,offsets,allocation):
        import cupy as cp
        self.cp=cp;self.rank=bundle.rank;self.device=bundle.device;self.group=bundle.local_group
        self.memory=memory;self.tensor=tensor;self.pointers=pointers;self.opened=opened
        self.offsets=offsets;self.capacity_bytes=allocation
        self.gather_calls=self.scatter_calls=self.written_over_nvlink=self.read_over_nvlink=0
        writers=set();gateways=set()
        for leg in bundle.legs:
            members={s for s,_ in leg.outgoing}
            if members!={d for _,d in leg.incoming}:raise ValueError('Asymmetric bundle participant set')
            if self.rank==leg.gateway:writers.update(members-{self.rank})
            elif self.rank in members:gateways.add(leg.gateway)
        self.endpoints=[]
        for p in sorted(gateways|writers):
            token=torch.zeros(1,dtype=torch.uint8,device=self.device)
            self.endpoints.append((p,token,torch.empty_like(token)))
        self.contributors_ready=[(p,s if p in gateways else None,r if p in writers else None) for p,s,r in self.endpoints]
        self.gateways_ready=[(p,s if p in writers else None,r if p in gateways else None) for p,s,r in self.endpoints]
        self.done=torch.cuda.Event()

    def _copy(self,destination,source,n,stream):
        if n:self.cp.cuda.runtime.memcpyAsync(destination,source,n,self.cp.cuda.runtime.memcpyDeviceToDevice,stream)

    def incoming(self,peer,n):
        gateway,_,position,capacity=self.offsets[peer]
        if self.rank!=gateway or n>capacity:raise ValueError('Invalid gateway receive span')
        return self.tensor[position:position+n]

    def gather(self,bundle,tx,out):
        frames={};stream=torch.cuda.current_stream(self.device).cuda_stream
        for leg in bundle.legs:
            gate,start,_,capacity=self.offsets[leg.peer_node];offset=0
            for i,(src,dst) in enumerate(leg.outgoing):
                n=abs(out[leg.out_start+i]);end=offset+n
                if end>capacity:raise ValueError('Invalid gateway send span')
                if self.rank==src:
                    body=tx[dst];assert body.nbytes==n
                    self._copy(self.pointers[gate]+start+offset,body.data_ptr(),n,stream)
                    if gate!=self.rank:
                        bundle.local_gather_bytes+=n;self.written_over_nvlink+=n
                offset=end
            if self.rank==gate:frames[leg.peer_node]=self.tensor[start:start+offset]
        # Every writer releases after all direct copies. An importing peer
        # never sees a half-written send buffer on its WAN communicator.
        _transfer(self.contributors_ready,self.group)
        self.gather_calls+=1
        return frames

    def scatter(self,bundle,rx,inc):
        _transfer(self.gateways_ready,self.group)
        stream=torch.cuda.current_stream(self.device).cuda_stream
        for leg in bundle.legs:
            gate,_,start,capacity=self.offsets[leg.peer_node];offset=0
            for i,(src,dst) in enumerate(leg.incoming):
                n=abs(inc[leg.in_start+i]);end=offset+n
                if end>capacity:raise ValueError('Invalid gateway receive span')
                if self.rank==dst:
                    body=rx[src];assert body.nbytes==n
                    self._copy(body.data_ptr(),self.pointers[gate]+start+offset,n,stream)
                    if gate!=self.rank:self.read_over_nvlink+=n
                if self.rank==gate and dst!=gate:bundle.local_scatter_bytes+=n
                offset=end
        # The incoming frame can only be overwritten once its readers finish.
        _transfer(self.contributors_ready,self.group)
        self.done.record(torch.cuda.current_stream(self.device))
        self.scatter_calls+=1

    def close(self):
        if self.opened is None:return
        self.done.synchronize()
        for ptr in self.opened.values():self.cp.cuda.runtime.ipcCloseMemHandle(ptr)
        self.opened=None
        if dist.is_initialized():
            _transfer(self.endpoints,self.group)
            torch.cuda.current_stream(self.device).synchronize()
