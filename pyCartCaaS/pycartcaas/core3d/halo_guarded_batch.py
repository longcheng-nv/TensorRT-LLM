"""Apply each routed peer's physical guard while encoding a group of ready messages."""
from functools import lru_cache
import cupy as cp
import numpy as np

from .halo_adaptive import _SRC
from .halo_guarded_contiguous import GuardedContiguousFace
from .halo_prefix_batch import BatchedPrefixFaces,_PREAMBLE


_GUARD=r"""
#define PCC_RAGGED_GUARDED
struct GuardView {
    const unsigned char* keep;
    double tolerance;
    Word bound;
    Word *held_count;
};
static_assert(sizeof(GuardView)==4*sizeof(Word),"Unexpected guard table layout");
"""


@lru_cache(maxsize=16)
def guarded_kernel(device):
    return cp.RawKernel(_PREAMBLE+_GUARD+_SRC,'batch_analyze',options=('--std=c++11',))


class BatchedGuardedFaces(BatchedPrefixFaces):
    codec_type=GuardedContiguousFace

    def __init__(self,codecs,late=()):
        late=tuple(late)
        super().__init__(codecs,late)
        if any(not c.fused or c.guard_ready for c in self.codecs):
            raise ValueError('Grouped guards start from uncommitted fused guard codecs')
        self.guards=[]
        self.ready_codecs=[]
        with cp.cuda.Device(self.device.index),self._stream():
            self.guarded_analyze=guarded_kernel(self.device.index)
            for is_late in (False,True):
                members=[c for c in self.codecs if (c in late)==is_late]
                rows=[(0 if c.guard_bits is None else c.guard_bits.data.ptr,np.float64(c.tolerance).view(np.uint64),
                       c.bound,0 if c.guard_counter is None else c.guard_counter.data.ptr) for c in members]
                self.guards.append(cp.asarray(np.asarray(rows,np.uint64)) if rows else None)
                self.ready_codecs.append([c for c in members if c.guard_bits is not None and c.tolerance])
        self.held_batches=0

    def measure(self,deferred=False):
        i=int(deferred);group=self.prepared[i]
        if group is None:return
        with cp.cuda.Device(self.device.index),self._stream():
            self.guarded_analyze((len(group.word_indices),),(128,),
                (group.table,group.word_indices,self.guards[i],np.int32(self.published!=0)))
            self.plan((len(group.chunk_indices),),(256,),(group.table,group.chunk_indices))
            self.directory((len(group.table),),(32,),(group.table,))
        if self.published:
            self.held_batches+=1
            for codec in self.ready_codecs[i]:
                codec.guard_calls+=1
                codec.fused_guard_calls+=1
