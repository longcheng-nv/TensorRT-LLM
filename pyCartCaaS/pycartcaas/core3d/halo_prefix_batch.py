"""Run one exact prefix encoder launch per pass over a rank's variable-size peers."""
from functools import lru_cache

import cupy as cp
import numpy as np

from .halo_adaptive import _SRC
from .halo_contiguous_prefix import ContiguousPrefixFace, _DIRECTORY
from .halo_cadence import read_index


_PREAMBLE = r"""
#define PCC_FINAL_RHS_WIRE
#define PCC_IDENTICAL_RHS_GROUPS
#define PCC_EXACT_PREFIX_DIRECT
#define PCC_RAGGED_PREFIX_GROUP
using Word=unsigned long long;
struct PacketView {
    Word words,chunks,stride,alignment,maximum,header;
    const Word *source,*history;
    Word *residual;
    unsigned char *codes,*maxima;
    unsigned short *lengths;
    unsigned char *slots;
    Word *sizes;
    int *status;
    Word *offsets;
    long long *count;
    unsigned char *frame;
};
static_assert(sizeof(PacketView)==18*sizeof(Word),"Unexpected prefix table layout");
__device__ unsigned predicted_capacity(long long old,Word maximum){
    Word n=old<0?Word(-old):Word(old);
    if(n==0 || n==maximum)return 0;
    #ifdef PCC_LAG3_RESERVATION
    return unsigned(min(maximum,(n+((n+63)>>6)+1024+15)&~15ull));
    #else
    return unsigned(min(maximum,(n+((n+15)>>4)+15)&~15ull));
    #endif
}
"""
_ACCEPT = r"""
extern "C" __global__ void batch_accept(const PacketView* packets,long long* prior,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)prior[i]=*packets[i].count;
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    module=cp.RawModule(code=_PREAMBLE+_SRC+_DIRECTORY+_ACCEPT,options=("--std=c++11",))
    return tuple(module.get_function(name) for name in (
        'batch_analyze','batch_plan','batch_directory','batch_write','batch_accept'))


@lru_cache(maxsize=16)
def _cadence_writer(device):
    return cp.RawKernel('#define PCC_LAG3_RESERVATION\n'+_PREAMBLE+_SRC,'batch_write',options=('--std=c++11',))


def _record(c):
    b=c.blocks
    return (b.words,c.chunks,c.stride,c.alignment,c.capacity,c.header,
            c.source.data.ptr,c.predictor.tx_history.data.ptr,b.residual.data.ptr,
            b.codes.data.ptr,b.maxima.data.ptr,b.glen.data.ptr,c.slots.data.ptr,
            c.sizes.data.ptr,c.status.data.ptr,c.offsets.data.ptr,
            c.count.data_ptr(),c.frames[0].data_ptr())


def _indices(counts):
    return np.column_stack((np.repeat(np.arange(len(counts),dtype=np.int32),counts),
                            np.concatenate([np.arange(n,dtype=np.int32) for n in counts])))


class _PrefixSchedule:
    """All members in a schedule may inspect their packed cells at the same time."""
    def __init__(self,codecs):
        self.table=cp.asarray(np.asarray([_record(c) for c in codecs],dtype=np.uint64))
        self.word_indices=cp.asarray(_indices([(c.blocks.words+127)//128 for c in codecs]))
        self.chunk_indices=cp.asarray(_indices([c.chunks for c in codecs]))


class BatchedPrefixFaces:
    codec_type=ContiguousPrefixFace
    def __init__(self,codecs,late=()):
        self.codecs=tuple(codecs)
        if not self.codecs or any(type(c) is not self.codec_type for c in self.codecs):
            raise ValueError("Batched prefix encoding requires fixed, contiguous prefix codecs")
        late=frozenset(late)
        if not late.issubset(self.codecs):
            raise ValueError("Deferred peers must belong to the batch")
        first=self.codecs[0]
        self.device=first.device
        if any(c.device!=self.device for c in self.codecs):
            raise ValueError("All prefix encoders must share one CUDA device")
        self._stream=first._stream
        with cp.cuda.Device(self.device.index),self._stream():
            self.analyze,self.plan,self.directory,self.write,self.accept_kernel=_kernels(self.device.index)
            self.all=_PrefixSchedule(self.codecs)
            self.prepared=[]
            for subset in (tuple(c for c in self.codecs if c not in late),
                           tuple(c for c in self.codecs if c in late)):
                self.prepared.append(self.all if subset==self.codecs else _PrefixSchedule(subset) if subset else None)
            cadence=[c.cadence is not None for c in self.codecs]
            if any(cadence)!=all(cadence):raise ValueError('All batched peers must share a reservation policy')
            self.lagged_write=_cadence_writer(self.device.index) if any(cadence) else None
            self.prior=cp.zeros((3,len(self.codecs)) if self.lagged_write is not None else len(self.codecs),dtype=cp.int64)
        self.published=self.sent=0

    def measure(self,deferred=False):
        group=self.prepared[int(deferred)]
        if group is None:return
        with cp.cuda.Device(self.device.index),self._stream():
            self.analyze((len(group.word_indices),),(128,),(group.table,group.word_indices))
            self.plan((len(group.chunk_indices),),(256,),(group.table,group.chunk_indices))
            self.directory((len(group.table),),(32,),(group.table,))

    def prefix(self):
        group=self.all
        with cp.cuda.Device(self.device.index),self._stream():
            prior=self.prior if self.lagged_write is None else self.prior[read_index(self.published)]
            write=self.lagged_write if self.lagged_write is not None and self.published>=3 else self.write
            write((len(group.word_indices),),(128,),(group.table,group.word_indices,prior))
        frames=[]
        for c in self.codecs:
            c.tx_limit,c.rx_limit=c.frame_limits()
            frames.append((c.frames[0][:16+c.tx_limit],c.frames[1][:16+c.rx_limit]))
            c.direct_prefixes+=1
        self.sent+=1
        return frames

    def accept(self):
        # No failed packet may advance any peer's reservation. The host peers
        # have already committed these same signed lengths before this call.
        n=len(self.codecs)
        with cp.cuda.Device(self.device.index),self._stream():
            slot=self.prior if self.lagged_write is None else self.prior[self.published%3]
            self.accept_kernel(((n+127)//128,),(128,),(self.all.table,slot,np.int32(n)))
        self.published+=1

    def close(self):
        # Close may run on a different stream after the last RHS worker exits.
        # Complete outstanding reads before releasing the persistent schedules.
        with cp.cuda.Device(self.device.index):
            cp.cuda.runtime.deviceSynchronize()
