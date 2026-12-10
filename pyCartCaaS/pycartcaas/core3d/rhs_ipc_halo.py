"""Copy exact face and mixed-edge words between local CUDA IPC volumes."""

import ctypes
from functools import lru_cache
from math import prod
import os
import socket

import numpy as np
import torch
import torch.distributed as dist

from .rhs_direct_halo import _transfer


def exportable_volume(like,shape):
    import cupy as cp
    with cp.cuda.Device(like.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(like.device).cuda_stream):
        try:
            memory=cp.cuda.Memory(prod(shape)*like.element_size())
        except cp.cuda.memory.OutOfMemoryError:
            return like.new_zeros(shape),None
        except cp.cuda.runtime.CUDARuntimeError as exc:
            # cudaErrorMemoryAllocation is code 2 in the CUDA runtime ABI.
            if exc.status!=2:raise
            return like.new_zeros(shape),None
        array=cp.ndarray(shape,dtype=cp.float64,memptr=cp.cuda.MemoryPointer(memory,0))
        volume=torch.from_dlpack(array)
        volume.zero_()
    return volume,memory


def packet_views(packet):
    if hasattr(packet,'pieces'):
        return [p[0] for p in packet.pieces],[p[1] for p in packet.pieces]
    sources=sorted(packet.early.parts+packet.late.parts,key=lambda p:p[1].storage_offset())
    return [a for a,_ in sources], [a for a,_ in packet.targets.parts]


def source_layout(volume,waves,*,targets=False):
    directions=[]
    for wave in waves:
        peers={}
        for packet in wave:
            views=packet_views(packet)[int(targets)]
            peers[packet.peer]=[(list(v.shape),list(v.stride()),v.data_ptr()-volume.data_ptr()) for v in views]
        directions.append(peers)
    return directions


def matching_rectangles(rank,wave,remote):
    rows=[]
    for packet in wave:
        _,targets=packet_views(packet)
        sources=remote[packet.peer].get(rank,[])
        if len(sources)!=len(targets):raise ValueError('Mismatched local IPC piece count')
        for (shape,strides,offset),v in zip(sources,targets):
            if tuple(shape)!=tuple(v.shape) or shape[0]!=5 or strides[-1]!=1 or v.stride(-1)!=1:
                raise ValueError('Mismatched local IPC face shape or stride')
            if offset<0 or offset%8 or any(s<1 for s in strides):raise ValueError('Invalid IPC face offset or stride')
            rows.append((packet.peer,offset,strides,v))
    return rows


def allocation_handle(volume,cp):
    # Torch can suballocate the volume within a larger cudaMalloc segment.
    # CUDA IPC exports the segment base, never a tensor's interior pointer.
    base=ctypes.c_uint64();size=ctypes.c_size_t()
    fn=ctypes.CDLL('libcuda.so.1').cuMemGetAddressRange_v2
    fn.argtypes=[ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_size_t),ctypes.c_uint64]
    fn.restype=ctypes.c_int
    if fn(ctypes.byref(base),ctypes.byref(size),volume.data_ptr()):
        raise RuntimeError('The CUDA allocator cannot export this halo volume')
    offset=volume.data_ptr()-base.value
    if offset<0 or offset+volume.nbytes>size.value:raise ValueError('CUDA halo storage bounds')
    return cp.cuda.runtime.ipcGetMemHandle(base.value),offset


@lru_cache(maxsize=16)
def peer_copy_kernel(index):
    import cupy as cp
    kernel=cp.RawKernel(r'''
    using U = unsigned long long;
    extern "C" __global__ void peer_rectangles(const U* regions) {
        const U* r=regions; int prior=0;
        while (blockIdx.x>=r[0]) { prior=r[0]; r+=12; }
        int i=(blockIdx.x-prior)*blockDim.x+threadIdx.x;
        if (i>=r[1]) return;
        int nx=r[2],ny=r[3],x=i%nx,row=i/nx,y=row%ny,z=row/ny;
        const U* source=reinterpret_cast<const U*>(r[4])+z*r[6]+y*r[7]+x;
        U* target=reinterpret_cast<U*>(r[8])+z*r[10]+y*r[11]+x;
        #pragma unroll
        for(int c=0;c<5;++c)target[c*r[9]]=source[c*r[5]];
    }''','peer_rectangles')
    kernel.compile()
    return kernel


class IpcHaloCopies:
    @classmethod
    def build(cls,halo,waves):
        group=halo.group if halo.group is not None else dist.group.WORLD
        physical=getattr(halo,'physical_hosts',None)
        local_size=max(map(len,physical.members)) if physical is not None else prod(halo.layout.ranks_per_node_xyz)
        if group is not dist.group.WORLD or local_size==1:return None
        import cupy as cp
        rank=dist.get_rank();world=dist.get_world_size();host=os.environ.get('PCC_ALLOCATED_HOST',socket.gethostname())
        peers=sorted({p.peer for wave in waves for p in wave});metadata=None;failure=None
        try:
            memory=getattr(halo,'_ipc_export_memory',None)
            if hasattr(halo,'_ipc_export_memory') and memory is None:
                raise RuntimeError('Dedicated allocation unavailable for this rank')
            if memory is None:
                handle,offset=allocation_handle(halo.out,cp)
            else:
                if memory.ptr!=halo.out.data_ptr():raise ValueError('Mismatched dedicated IPC allocation')
                handle,offset=cp.cuda.runtime.ipcGetMemHandle(memory.ptr),0
            destinations=(source_layout(halo.out,waves,targets=True)
                          if os.getenv('PCC_RHS_IPC_NARROW')=='push' else None)
            metadata=(host,handle,offset,source_layout(halo.out,waves),destinations)
        except Exception as exc:
            failure=str(exc)
        all_metadata=[None]*world;dist.all_gather_object(all_metadata,(metadata,failure),group=group)
        first=next(((i,e) for i,(_,e) in enumerate(all_metadata) if e is not None),None)
        if first is not None:
            halo.ipc_fallback=f'volume export rank {first[0]}: {first[1]}'
            return None
        meta=[m for m,_ in all_metadata];mapped={};state=None
        try:
            for peer in peers:
                if meta[peer][0]!=host:raise ValueError('IPC peer resides on another physical host')
                mapped[peer]=cp.cuda.runtime.ipcOpenMemHandle(meta[peer][1])
            addresses={p:mapped[p]+meta[p][2] for p in peers}
            state=cls(halo,rank,waves,meta,addresses,mapped)
        except Exception as exc:
            failure=str(exc)
        statuses=[None]*world;dist.all_gather_object(statuses,failure,group=group)
        if any(x is not None for x in statuses):
            for ptr in mapped.values():cp.cuda.runtime.ipcCloseMemHandle(ptr)
            dist.barrier(device_ids=[halo.out.device.index])
            i=next(i for i,v in enumerate(statuses) if v is not None)
            halo.ipc_fallback=f'volume import rank {i}: {statuses[i]}'
            return None
        narrow=os.getenv('PCC_RHS_IPC_NARROW')
        if narrow in ('pack','publish'):
            from .rhs_ipc_columns import IpcColumnPacking
            state.columns=IpcColumnPacking.build(state,halo,waves,meta,addresses,
                                                 publish=narrow=='publish')
        if os.getenv('PCC_RHS_LOCAL_IPC')=='signals':
            from .rhs_ipc_signal import IpcSignals
            state.signals=IpcSignals.build(state,halo)
        return state

    def __init__(self,halo,rank,waves,meta,addresses,mapped):
        import cupy as cp
        self.device=halo.out.device;self.cp=cp;self.mapped=mapped;self.group=halo.group
        self.kernel=peer_copy_kernel(self.device.index)
        self.copy_blocks=max(0,int(os.getenv("PCC_RHS_IPC_COPY_BLOCKS","0")))
        self.limited_kernel=None
        self.limited_calls=0
        if self.copy_blocks:
            from .rhs_ipc_limited import limited_copy_kernel
            self.limited_kernel=limited_copy_kernel(self.device.index)
        self.entries=[];self.calls=0;self.read_peer_bytes=0;self.write_peer_bytes=0
        self.push_bytes_by_stage=[];self.signals=None;self.columns=None
        self.forwarding_sources=()
        self.done=torch.cuda.Event()
        self.local_endpoints={}
        with cp.cuda.Device(self.device.index),self.stream():
            for peer in sorted({packet.peer for wave in waves for packet in wave}):
                token=torch.zeros(1,dtype=torch.uint8,device=self.device)
                self.local_endpoints[peer]=token,torch.empty_like(token)
            for stage,wave in enumerate(waves):
                if os.getenv('PCC_RHS_IPC_NARROW')=='push':
                    from .rhs_ipc_push import push_descriptors
                    packed,controls,read,write=push_descriptors(rank,stage,wave,meta,addresses)
                    ready=[];complete=[]
                    for peer,release,acquire in controls:
                        tx,rx=self.local_endpoints[peer]
                        ready.append((peer,tx if release else None,rx if acquire else None))
                        complete.append((peer,tx if acquire else None,rx if release else None))
                    self.entries.append((ready,complete,packed[-1][0] if packed else 0,
                                         cp.asarray(packed,dtype=cp.uint64),read))
                    self.push_bytes_by_stage.append(write)
                    continue
                copies=matching_rectangles(rank,wave,[m[3][stage] for m in meta]);rows=[];blocks=words=0
                if stage==0 and os.getenv('PCC_RHS_IPC_FORWARD_EDGES')=='1':
                    self.forwarding_sources=tuple((peer,addresses[peer]+offset,strides,target)
                                                 for peer,offset,strides,target in copies)
                for peer,offset,strides,target in copies:
                    _,nz,ny,nx=target.shape;n=nz*ny*nx;blocks+=(n+255)//256;words+=5*n
                    rows.append([blocks,n,nx,ny,addresses[peer]+offset,*strides[:3],target.data_ptr(),*target.stride()[:3]])
                ready=[];complete=[]
                for packet in wave:
                    peer=packet.peer;sources,targets=packet_views(packet)
                    send,receive=self.local_endpoints[peer]
                    ready.append((peer,send if sources else None,receive if targets else None))
                    complete.append((peer,send if targets else None,receive if sources else None))
                self.entries.append((ready,complete,blocks,cp.asarray(rows,dtype=cp.uint64),8*words))

    def stream(self):return self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream)

    def exchange(self,index,forwarded=None):
        ready,complete,blocks,regions,n=self.entries[index]
        # Completion is device ordered. Once it passes, the provider can
        # safely overwrite or forward its earlier source view in a later stage.
        if self.columns is not None:self.columns.pack(index)
        if self.signals is None:_transfer(ready,self.group)
        else:self.signals.publish_wait(index,False)
        if forwarded is not None:forwarded.submit()
        if blocks:
            with self.cp.cuda.Device(self.device.index),self.stream():
                if self.limited_kernel is not None and self.copy_blocks<blocks:
                    self.limited_kernel((self.copy_blocks,),(256,),(regions,np.int32(blocks)))
                    self.limited_calls+=1
                else:
                    self.kernel((blocks,),(256,),(regions,))
        if forwarded is not None:forwarded.protect_provider()
        if self.signals is None:_transfer(complete,self.group)
        else:self.signals.publish_wait(index,True)
        self.done.record(torch.cuda.current_stream(self.device))
        self.calls+=1;self.read_peer_bytes+=n
        if self.push_bytes_by_stage:self.write_peer_bytes+=self.push_bytes_by_stage[index]

    def close(self):
        if self.mapped is None:return
        self.done.synchronize()
        if self.columns is not None:self.columns.unmap()
        if self.signals is not None:self.signals.unmap()
        for ptr in self.mapped.values():self.cp.cuda.runtime.ipcCloseMemHandle(ptr)
        self.mapped=None
        # Let each exporter release its original allocation only after all
        # of its local readers closed the imported handles.
        if dist.is_initialized():
            _transfer([(p,s,r) for p,(s,r) in sorted(self.local_endpoints.items())],self.group)
            torch.cuda.current_stream(self.device).synchronize()
        self.signals=None;self.columns=None
