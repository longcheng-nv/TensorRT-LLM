"""Preserve the guarded sender's bits while holding and analyzing in one CUDA pass."""
from functools import lru_cache
import math

import cupy as cp
import numpy as np

from .halo_adaptive import _SRC
from .halo_contiguous_prefix import ContiguousPrefixFace
from .halo_guarded_source import _GuardedSource


def largest_hold_magnitude(tolerance):
    """Largest binary64 magnitude that can have a distinct neighbor within tolerance."""
    if not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("The guarded RHS deadband must be finite and nonnegative")
    if not tolerance:return 0.
    # Below a power-of-two magnitude 2^e, the adjacent word is 2^(e-53)
    # away (one minimum subnormal spacing at the low end). At larger values
    # the spacing doubles. A close same-sign subtraction is exact by Sterbenz.
    e=math.frexp(tolerance)[1]-1+53
    return float(np.finfo(np.float64).max) if e>1023 else math.ldexp(1.,e)


@lru_cache(maxsize=16)
def _kernel(device):
    return cp.RawKernel('#define PCC_GUARDED_SOURCE\n'+_SRC,'guarded_analyze',options=('--std=c++11',))


class GuardedContiguousFace(_GuardedSource,ContiguousPrefixFace):
    def __init__(self,send,receive,workspace,mask,*,fused):
        super().__init__(send,receive,workspace,mask)
        self.fused=fused
        self.fused_guard_calls=0
        self.bound=np.float64(largest_hold_magnitude(self.tolerance)).view(np.uint64)
        if fused:
            with cp.cuda.Device(self.device.index),self._stream():
                self.guard_analysis=_kernel(self.device.index)

    def analyze(self,grid,args,first):
        if first:raise ValueError("Fused guarded analysis expects the complete staged face")
        counter=np.uint64(0 if self.guard_counter is None else self.guard_counter.data.ptr)
        self.guard_analysis(grid,(128,),(*args,self.guard_bits,np.float64(self.tolerance),self.bound,counter))

    def measure(self):
        if self.fused and self.guard_ready and self.guard_bits is not None and self.tolerance:
            self.guard_calls+=1;self.fused_guard_calls+=1
            ContiguousPrefixFace.measure(self,cartesian_source=self)
        else:
            super().measure()
