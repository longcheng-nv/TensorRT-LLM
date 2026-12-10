"""Validate and restore independent exact prefix packets in one receiver kernel per pass."""
from functools import lru_cache

import cupy as cp
import numpy as np

from .halo_adaptive import _SRC
from .halo_contiguous_prefix import ContiguousPrefixFace
from .halo_exact_prefix import ExactPrefixFace
from .halo_prefix_batch import _indices


_RECEIVER=r"""
#define PCC_RAGGED_PREFIX_RECEIVE
#define PCC_IDENTICAL_RHS_CHUNKS
using Word=unsigned long long;
struct PrefixReceive{
    Word words,chunks,capacity,alignment,header;
    const unsigned char* wire;
    const long long* rx_count;
    const long long* tx_count;
    Word* sizes;
    Word* pointers;
    long long* health;
    Word* staged;
    Word* rx_history;
    Word* target;
    const Word* source;
    Word* tx_history;
};
static_assert(sizeof(PrefixReceive)==16*sizeof(Word),"Unexpected routed receive table");
extern "C" __global__ void batch_receive_directory(const PrefixReceive* packets,int* directory_ok
#ifdef PCC_RAGGED_PREFLIGHT
        ,const int* coverage,int select
#endif
){
#ifdef PCC_RAGGED_PREFLIGHT
    if(coverage[blockIdx.x]!=select){
        if(!threadIdx.x)directory_ok[blockIdx.x]=0;
        return;
    }
#endif
    const PrefixReceive& p=packets[blockIdx.x];
    long long n=*p.rx_count;
    int lane=threadIdx.x;
    if(n<=0){
        if(!lane){directory_ok[blockIdx.x]=0;*p.health=(n==0 || n==-static_cast<long long>(8*p.words));}
        return;
    }
    Word base=p.header;
    bool ok=base<=Word(n);
    const unsigned* lengths=reinterpret_cast<const unsigned*>(p.wire);
    for(int begin=0;begin<int(p.chunks);begin+=32){
        int i=begin+lane;
        Word bytes=i<int(p.chunks)?lengths[i]:0;
        bool valid=i>=int(p.chunks) || (bytes && bytes<=p.capacity);
        ok=ok&&valid;
        Word size=valid?((bytes+p.alignment-1)/p.alignment)*p.alignment:0;
        Word scan=size;
        for(int shift=1;shift<32;shift*=2){
            Word prior=__shfl_up_sync(0xffffffffu,scan,shift);
            if(lane>=shift)scan+=prior;
        }
        if(i<int(p.chunks)){
            p.sizes[i]=bytes;
            p.pointers[i]=reinterpret_cast<Word>(p.wire)+base+scan-size;
        }
        base+=__shfl_sync(0xffffffffu,scan,31);
    }
    ok=__all_sync(0xffffffffu,ok && base==Word(n));
    if(!lane){directory_ok[blockIdx.x]=ok;*p.health=ok;}
}
extern "C" __global__ void batch_receive_commit(const PrefixReceive* packets,const int2* jobs,int initialized
#ifdef PCC_RAGGED_PREFLIGHT
        ,long long* accepted_rx
#endif
){
    const int2 job=jobs[blockIdx.x];const PrefixReceive& p=packets[job.x];
    int i=job.y*blockDim.x+threadIdx.x;
    if(i>=int(p.words))return;
    long long rx=*p.rx_count;
#ifdef PCC_RAGGED_PREFLIGHT
    if(!i)accepted_rx[job.x]=rx;
#endif
    if(*p.tx_count)p.tx_history[i]=p.source[i];
    if(rx<0)p.target[i]=p.rx_history[i]=reinterpret_cast<const Word*>(p.wire)[i];
    else if(rx>0 && p.sizes[i>>13]!=1)p.target[i]=p.rx_history[i]=p.staged[i];
    else if(!initialized)p.target[i]=p.rx_history[i];
}
"""

@lru_cache(maxsize=16)
def _kernels(device):
    module=cp.RawModule(code=_RECEIVER+_SRC,options=("--std=c++11",))
    return tuple(module.get_function(n) for n in ('batch_receive_directory','batch_restore_groups','batch_receive_commit'))

def _record(c):
    return (len(c.source),c.chunks,c.capacity,c.alignment,c.header,c.wires[1].data.ptr,
            c.peer_count.data_ptr(),c.count.data_ptr(),c.sizes.data.ptr,c.pointers.data.ptr,
            c.valid.data.ptr,c.blocks.residual.data.ptr,c.predictor.rx_history.data.ptr,
            c.target.data.ptr,c.source.data.ptr,c.predictor.tx_history.data.ptr)


class BatchedPrefixReceive:
    """Publish no local peer or history until the host sees all per-peer verdicts."""
    def __init__(self,codecs,*,guarded=False):
        self.codecs=tuple(codecs)
        self.guarded=guarded
        allowed=(ContiguousPrefixFace,ExactPrefixFace)
        if guarded:
            from .halo_guarded_contiguous import GuardedContiguousFace
            allowed=(GuardedContiguousFace,)
        if not self.codecs or any(type(c) not in allowed for c in self.codecs):
            raise ValueError("Batched restoration requires independent exact prefix faces")
        first=self.codecs[0];self.device=first.device;self._stream=first._stream
        if any(c.device!=self.device or c.target_ready for c in self.codecs):
            raise ValueError("Batched restoration starts with fresh per-peer receive states on one device")
        with cp.cuda.Device(self.device.index),self._stream():
            self.directory,self.restore,self.publish=_kernels(self.device.index)
            self.table=cp.asarray(np.asarray([_record(c) for c in self.codecs],np.uint64))
            self.indices=cp.asarray(_indices([(len(c.source)+127)//128 for c in self.codecs]))
            self.directory_ok=cp.empty(len(self.codecs),cp.int32)
        self.prepared=self.committed=0
        self.initialized=False

    def prepare(self,sizes):
        with cp.cuda.Device(self.device.index),self._stream():
            self.directory((len(self.codecs),),(32,),(self.table,self.directory_ok))
            self.restore((len(self.indices),),(128,),(self.table,self.indices,self.directory_ok))
        self.prepared+=1

    def commit(self,sizes):
        with cp.cuda.Device(self.device.index),self._stream():
            self.publish((len(self.indices),),(128,),(self.table,self.indices,np.int32(self.initialized)))
        self._finish_commit()

    def _finish_commit(self):
        for c in self.codecs:
            c.target_ready=True
            if self.guarded:c.guard_ready=True
            c._pending_send=0
            c._publish_sizes(*c._next_capacity_history)
            c._next_capacity_history=None
        self.initialized=True
        self.committed+=1

    def close(self):
        with cp.cuda.Device(self.device.index):
            cp.cuda.runtime.deviceSynchronize()
