"""Exact zero-residual count and sparse history updates for routed RHS packets."""

from functools import lru_cache
import cupy as cp
import numpy as np

from .halo_adaptive import AdaptiveBitpackFace, _SRC


_EXTRA=r'''
extern "C" __global__ void omitted(int chunks,const U* sizes,long long* signed_count){
    bool same=(*signed_count)>0;
    for(int i=threadIdx.x;i<chunks;i+=32)same=same&&sizes[i]==1;
    same=__all_sync(0xffffffffu,same);
    if(!threadIdx.x&&same)*signed_count=0;
}
extern "C" __global__ void advance_sent(int n,const U* sizes,const U* source,U* history){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n&&sizes[i>>13]!=1)history[i]=source[i];
}
extern "C" __global__ void commit_changed(int n,const U* sizes,const U* staged,U* history,U* output,int init){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        if(sizes[i>>13]!=1){
            U value=staged[i];history[i]=value;
#ifndef PCC_PRIVATE_RX_HISTORY
            output[i]=value;
#endif
        }
        else if(!init)output[i]=history[i];
    }
}
extern "C" __global__ void private_raw_commit(int n,const U* words,U* history,U* output){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)history[i]=words[i];
}
'''


@lru_cache(maxsize=16)
def _routed_kernels(device,private_receive=False):
    prefix='#define PCC_PRIVATE_RX_HISTORY\n' if private_receive else ''
    module=cp.RawModule(code=prefix+'#define PCC_IDENTICAL_RHS_CHUNKS\n'+_SRC+_EXTRA,options=('--std=c++11',))
    return tuple(module.get_function(k) for k in ('omitted','advance_sent','restore_groups','commit_changed','private_raw_commit' if private_receive else 'commit'))


class IdenticalAdaptiveFace(AdaptiveBitpackFace):
    """Zero count selects the previous absolute state. Nonzero frames keep R9's wire bytes."""

    def __init__(self,send,recv,workspace=None,*,private_receive=False,compact_metadata=False):
        super().__init__(send,recv,workspace,private_receive=private_receive,compact_metadata=compact_metadata)
        self.private_receive=private_receive
        with cp.cuda.Device(self.device.index),self._stream():
            self._omit,self._advance,self.blocks.decode,self._changed,self._raw_commit=_routed_kernels(self.device.index,private_receive)
        self.grid=((len(self.source)+255)//256,)
        self.rotating_send=False
        self.target_ready=private_receive
        self.ghost_commit=None
        self.direct_ghost_restore=None

    def measure(self,cartesian_source=None):
        self.blocks.measure(cartesian_source=cartesian_source)
        with cp.cuda.Device(self.device.index),self._stream():
            self._omit((1,),(32,),(np.int32(self.chunks),self.sizes,np.uint64(self.count.data_ptr())))

    def _advance_sender(self):
        self._advance(self.grid,(256,),(np.int32(len(self.source)),self.sizes,self.source,self.predictor.tx_history))

    def pack(self,size):
        if not size:
            return self.tx[:0]
        with cp.cuda.Device(self.device.index),self._stream():
            if not self.rotating_send:
                self._advance_sender()
            if size<0:
                return self.send_raw
            self.gather((self.chunks,),(256,),(self.slots,np.uint64(self.stride),self.sizes,
                                                self.offsets,self.wires[0][self.header:]))
            return self.tx[:size]

    def receive(self,size):
        if not size:return self.rx[:0]
        if size == -len(self.recv_raw):
            # Keep the last valid target intact on a failed multi-peer verdict.
            return self.rx
        return super().receive(size)

    def prepare_unpack(self,size):
        if size:
            super().prepare_unpack(size)
        else:
            with cp.cuda.Device(self.device.index),self._stream():self.valid.fill(1)

    def _commit_changed(self,n,history):
        self._changed(self.grid,(256,),(n,self.sizes,self.blocks.residual,history,self.target,
                                       np.int32(self.target_ready)))

    def commit_unpack(self,size):
        with cp.cuda.Device(self.device.index),self._stream():
            n=np.int32(len(self.source));history=self.predictor.rx_history
            if self.direct_ghost_restore is not None and size>0:
                self.direct_ghost_restore(self)
            elif self.ghost_commit is not None:
                self.ghost_commit(self,size)
            elif size<0:
                self._raw_commit(self.grid,(256,),(n,self.wires[1].view(cp.uint64),history,self.target))
            elif size:
                self._commit_changed(n,history)
            elif not self.target_ready:
                self.target[:]=history
            # Every subsequent receive targets a separate wire allocation.
            # No code external to a routed packet mutates its absolute receive buffer.
            self.target_ready=True

    def unpack(self,size):
        self.prepare_unpack(size)
        if not self.valid.item():raise ValueError('Invalid directory or residual group in a received RHS face')
        self.commit_unpack(size)
