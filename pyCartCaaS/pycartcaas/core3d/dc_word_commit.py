"""Commit active DC cells using one occupancy word per warp of the proposal kernel."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def _commit_kernel(device, unit_density):
    import cupy as cp
    from .brick_dc import _SOURCE

    source = (
        _SOURCE
        + r"""
    extern "C" __global__ void commit_words(double* q,double* p,const double* updates,
            const unsigned* selected,const int* words,const int* counter,int capacity,
            Index n,double gm,int update_pressure) {
        const int lane=threadIdx.x&31;
        const int warps=int((n+31)/32);
        const int accepted=capacity ? *counter : 0;
        const bool sparse=capacity && accepted<=capacity;
        const int total=sparse ? accepted : warps;
        for(int task=blockIdx.x*8+(threadIdx.x>>5);task<total;task+=gridDim.x*8) {
            int word=sparse ? words[task] : task;
            unsigned mask=selected[word];
            if(!(mask & (1u<<lane)))continue;
            Index i=Index(word)*32+lane;
            double a[5];
            #pragma unroll
            for(int v=0;v<5;v++){a[v]=updates[v*n+i];q[v*n+i]=a[v];}
            if(update_pressure)p[i]=pressure(a[0],a[1],a[2],a[3],a[4],gm);
        }
    }"""
    )
    return cp.RawKernel(
        source,
        "commit_words",
        options=("--std=c++17", "--fmad=false", f"-DUNIT_DENSITY={int(unit_density)}"),
    )


class WordCommit:
    def __init__(self, cp, n, device, mode, unit_density):
        words = (n + 31) // 32
        self.selected = cp.empty(words, dtype=cp.uint32)
        self.capacity = min(words, max(1, (words + 15) // 16)) if mode == "queue" else 0
        self.indices = cp.empty(max(1, self.capacity), dtype=cp.int32)
        self.counter = cp.zeros(1, dtype=cp.int32)
        self.kernel = _commit_kernel(device, unit_density)
        self.grid = min(
            (words + 7) // 8,
            16 * cp.cuda.Device(device).attributes["MultiProcessorCount"],
        )
        self.passes = 0

    def prepare(self):
        if self.capacity:
            self.counter.fill(0)
        return self.selected, self.indices, self.counter, np.int32(self.capacity)

    def apply(self, q, p, updates, n, gamma, update_pressure):
        self.kernel(
            (self.grid,),
            (256,),
            (
                q,
                p,
                updates,
                self.selected,
                self.indices,
                self.counter,
                np.int32(self.capacity),
                np.int64(n),
                np.float64(gamma - 1),
                np.int32(update_pressure),
            ),
        )
        self.passes += 1
