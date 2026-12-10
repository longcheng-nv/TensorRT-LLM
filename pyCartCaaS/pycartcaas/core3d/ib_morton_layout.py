"""Permute the current normal influence system into its preconditioner's material order."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np


@lru_cache(maxsize=16)
def _reorder(device):
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void reorder(int n, const long long* order, const int* inverse,
        const int* original_ptr, const int* original_col, const int* ptr, int* col, int* slot) {
        int tid=blockIdx.x*blockDim.x+threadIdx.x, row=tid>>5;
        if(row>=n)return;
        int source=order[row], first=original_ptr[source], end=original_ptr[source+1];
        int start=ptr[row];
        for(int j=first+(tid&31);j<end;j+=32){
            col[start+j-first]=inverse[original_col[j]];
            slot[start+j-first]=j;
        }
    }""", "reorder", options=("--std=c++17",))


class MortonSystemLayout:
    """Cache the two stage-pose graphs while reloading the current coefficients at each solve."""
    def __init__(self):
        self.plans = {}
        self.builds = self.reuses = 0

    def prepare(self, cp, matrix, order):
        n = matrix.indptr.size - 1
        key = (order.data.ptr, matrix.indptr.data.ptr, matrix.indices.data.ptr, n)
        plan = self.plans.pop(key, None)
        if plan is None:
            perm = order.ravel()[:n]
            inverse = cp.empty(n, dtype=cp.int32)
            inverse[perm] = cp.arange(n, dtype=cp.int32)
            identity = cp.arange(order.size, dtype=order.dtype).reshape(order.shape)
            ptr = cp.empty(n + 1, dtype=cp.int32)
            ptr[0] = 0
            cp.cumsum(matrix.indptr[perm + 1] - matrix.indptr[perm], dtype=cp.int32, out=ptr[1:])
            col = cp.empty_like(matrix.indices)
            slots = cp.empty_like(col)
            _reorder(cp.cuda.Device().id)(((n+7)//8,), (256,), (np.int32(n), perm, inverse,
                                       matrix.indptr, matrix.indices, ptr, col, slots))
            # Retaining the source objects prevents an allocator from recycling
            # their addresses and spuriously matching another pose's graph.
            plan = SimpleNamespace(perm=perm, inverse=inverse, identity=identity, ptr=ptr, col=col,
                                   slots=slots, source=(order, matrix.indptr, matrix.indices))
            self.builds += 1
            if len(self.plans) == 2:
                del self.plans[next(iter(self.plans))]
        else:
            self.reuses += 1
        self.plans[key] = plan
        current = SimpleNamespace(indptr=plan.ptr, indices=plan.col, data=matrix.data[plan.slots])
        return plan, current
