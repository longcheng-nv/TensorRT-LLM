"""Cull the rigid material neighbour superset against the exact current delta support."""

from functools import lru_cache

import numpy as np

_SOURCE = r"""
extern "C" __global__ void bounds(int n, const long long* ix, const long long* iy, const long long* iz,
    const double* wx,const double* wy,const double* wz,int* box) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    for(int j=0;j<3;++j) {
        const long long *index=j==0?ix:(j==1?iy:iz);
        const double *w=j==0?wx:(j==1?wy:wz);
        int lo=2147483647, hi=-1;
        for(int k=4*i;k<4*i+4;++k) if(w[k]!=0.) {
            lo=min(lo,(int)index[k]); hi=max(hi,(int)index[k]);
        }
        box[6*i+2*j]=lo; box[6*i+2*j+1]=hi;
    }
}
extern "C" __global__ void select_edges(int n,const int* ptr,const int* cols,const int* box,
    int* counts,const int* outptr,int* output) {
    const int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid>>5,lane=tid&31;
    if(i>=n)return;
    int length=0;
    for(int b=ptr[i];b<ptr[i+1];b+=32) {
        const int e=b+lane;
        bool live=e<ptr[i+1];
        int k=live ? cols[e] : i;
        #pragma unroll
        for(int j=0;j<3;++j)
            live=live && box[6*i+2*j]<=box[6*k+2*j+1] && box[6*k+2*j]<=box[6*i+2*j+1];
        unsigned int active=__ballot_sync(0xffffffffu,live);
        if(live && output) output[outptr[i]+length+__popc(active&((1u<<lane)-1))]=k;
        length+=__popc(active);
    }
    if(!output && !lane) counts[i+1]=length;
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp

    mod = cp.RawModule(code=_SOURCE, options=("--std=c++11",))
    return mod.get_function("bounds"), mod.get_function("select_edges")


def support_bounds(cp, part):
    n = part["count"]
    bounds, _ = _kernels(cp.cuda.Device().id)
    box = cp.empty((n, 6), dtype=cp.int32)
    bounds(
        ((n + 127) // 128,),
        (128,),
        (np.int32(n), *part["indices"], *part["weights"], box),
    )
    return box


def current_pattern(cp, material, part, box=None):
    n = part["count"]
    _, select = _kernels(cp.cuda.Device().id)
    if box is None:
        box = support_bounds(cp, part)
    counts = cp.zeros(n + 1, cp.int32)
    args = (np.int32(n), *material, box, counts, counts)
    grid = ((n + 3) // 4,)
    select(grid, (128,), (*args, np.uint64(0)))
    cp.cumsum(counts, dtype=cp.int32, out=counts)
    cols = cp.empty(int(counts[-1]), cp.int32)
    select(grid, (128,), (*args, cols))
    return counts, cols
