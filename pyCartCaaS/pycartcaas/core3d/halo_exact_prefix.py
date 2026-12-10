"""Piggyback exact adaptive bytes on the length frame without an encoder-to-host fence."""
from functools import lru_cache
import os

import cupy as cp
import numpy as np
import torch
import torch.distributed as dist

from .halo_exact_native import ExactNativeFace


@lru_cache(maxsize=16)
def _assemble(device):
    return cp.RawKernel(r"""
    using U=unsigned long long;
    extern "C" __global__ void frame(const long long* count,const unsigned char* raw,
        const unsigned char* slots,U stride,const U* lengths,const U* offsets,
        int header,int prefix,unsigned char* framed){
        int block=blockIdx.x,t=threadIdx.x;
        long long size=*count;
        if(!block && !t){reinterpret_cast<long long*>(framed)[0]=size;reinterpret_cast<U*>(framed)[1]=0;}
        unsigned char* dst=framed+16;
        U n=size<0?U(-size):U(size);
        U tid=U(block)*blockDim.x+t,step=U(gridDim.x)*blockDim.x;
        if(size<0){
            const U* from=reinterpret_cast<const U*>(raw);U* to=reinterpret_cast<U*>(dst);
            for(U i=tid;i<n/8;i+=step)to[i]=from[i];
        }else if(size>0){
            U first=offsets[block],end=offsets[block+1];
            for(U i=t;i<end-first;i+=blockDim.x)
                dst[header+first+i]=i<lengths[block]?slots[U(block)*stride+i]:0;
        }
        for(U i=n+tid;i<U(prefix);i+=step)dst[i]=0;
    }""","frame")


def capacity(previous, maximum):
    if previous is None or previous==0:
        return 0
    previous=abs(previous)
    # A first raw startup packet predicts little about a mature interface.
    if previous==maximum:
        return 0
    target=previous+(previous+15)//16
    return min(maximum,(target+15)//16*16)


class ExactFrameMixin:
    def _setup_frames(self):
        self.frames=tuple(torch.empty(v.numel()+16,device=self.device,dtype=torch.uint8)
                          for v in (self.send_raw,self.recv_raw))
        self.tx,self.rx=(v[16:] for v in self.frames)
        with cp.cuda.Device(self.device.index),self._stream():
            self.wires=tuple(cp.from_dlpack(v) for v in (self.tx,self.rx))
            self.wires[0][:self.header]=0
            self._frame_kernel=_assemble(self.device.index)
        self.previous_tx=self.previous_rx=None
        self.cadence=None
        self._next_capacity_history=None
        self.one_flight=self.exchanges=self.padding_bytes=self.tail_sent_bytes=0
        self.early_decode=os.getenv("PCC_RHS_PREFIX_UNPACK")=="early"
        self.ready_prefixes=self.incomplete_prefixes=0

    def _capacity_seeds(self):
        return self.previous_tx,self.previous_rx

    def frame_limits(self):
        if self.cadence is not None:
            result=self.cadence.limits(len(self.send_raw),len(self.recv_raw))
            if result is not None:return result
        tx,rx=self._capacity_seeds()
        return capacity(tx,len(self.send_raw)),capacity(rx,len(self.recv_raw))

    def prefix(self):
        self.tx_limit,self.rx_limit=self.frame_limits()
        with cp.cuda.Device(self.device.index),self._stream():
            self._frame_kernel((self.chunks,),(256,),(
                np.uint64(self.count.data_ptr()),np.uint64(self.send_raw.data_ptr()),self.slots,
                np.uint64(self.stride),self.sizes,self.offsets,np.int32(self.header),
                np.int32(self.tx_limit),np.uint64(self.frames[0].data_ptr())))
        return self.frames[0][:16+self.tx_limit],self.frames[1][:16+self.rx_limit]

    def tails(self,sending,receiving):
        target=self.receive(receiving)
        if not (sending==-len(self.send_raw) or 0<=sending<=len(self.send_raw)):
            raise ValueError("Invalid exact frame sender length")
        self._pending_send=sending
        self.observed_counts[1+(sending>0)-(sending<0)]+=1
        self._next_capacity_history=(sending,receiving)
        tx=self.tx[self.tx_limit:abs(sending)]
        rx=target[self.rx_limit:abs(receiving)]
        self.exchanges+=1;self.one_flight+=int(not tx.numel() and not rx.numel())
        self.padding_bytes+=max(0,self.tx_limit-abs(sending))
        self.tail_sent_bytes+=tx.numel()
        return tx,rx,16+max(self.tx_limit,abs(sending))

    def commit_unpack(self,size):
        super().commit_unpack(size)
        if self._next_capacity_history is not None:
            self._publish_sizes(*self._next_capacity_history)
            self._next_capacity_history=None

    def _publish_sizes(self,tx,rx):
        self.previous_tx,self.previous_rx=tx,rx
        if self.cadence is not None:self.cadence.commit(tx,rx)


class ExactPrefixFace(ExactFrameMixin,ExactNativeFace):
    def __init__(self,send,recv,workspace=None):
        super().__init__(send,recv,workspace)
        self._setup_frames()


def exchange_axis(halo,axis,packets,encoded,counts,*,restore=None):
    from .brick_halo import exchange_faces
    first=dict(packets)
    for side,f in encoded:
        tx,rx=f.codec.prefix()
        first[side]=(f.peer,tx,rx)
    fabric=getattr(halo,"_fabric",None)
    if fabric is None:exchange_faces(first,halo.group)
    else:fabric.exchange(first)
    early=encoded[0][1].codec.early_decode
    if early:
        from .halo_prefix_decode import collect_prefixes, finish_prefixes
        sizes,complete=collect_prefixes(halo,axis,encoded,counts)
    else:
        for _,f in encoded:
            c=f.codec
            c.peer_count.copy_(c.frames[1][:8].view(torch.int64))
        sizes=counts.tolist()
    tails={}
    for k,(side,f) in enumerate(encoded):
        tx,rx,n=f.codec.tails(*sizes[2*k:2*k+2])
        tails[side]=(f.peer,tx,rx)
        halo.wire_bytes+=n
    # The zero-length direction is absent from the physical P2P schedule.
    # A periodic repeated peer still sees the original opposite-side order.
    if fabric is not None:
        fabric.exchange(tails,omit_empty=True)
    else:
        ops=[]
        for sign in (-1,1):
            if sign in tails:
                peer,tx,_=tails[sign]
                if tx.numel():ops.append(dist.P2POp(dist.isend,tx,peer,halo.group))
            if -sign in tails:
                peer,_,rx=tails[-sign]
                if rx.numel():ops.append(dist.P2POp(dist.irecv,rx,peer,halo.group))
        if ops:
            for request in dist.batch_isend_irecv(ops):request.wait()
    if early:
        finish_prefixes(encoded,sizes[1::2],complete)
    elif restore is None:
        halo._restore_encoded(axis,sizes[1::2])
    else:
        restore(sizes[1::2])
