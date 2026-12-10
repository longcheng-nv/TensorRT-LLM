"""Scalar PCG for 32-marker Morton blocks, batched on a CUDA graph."""
from functools import lru_cache

import numpy as np


_SOURCE = r"""
// Scalar slots: previous r.z, alpha, beta, active, squared residual threshold, iterations, bad curvature.
__device__ double warp_sum(double v) {
    for(int d=16;d;d/=2) v += __shfl_down_sync(0xffffffffu,v,d);
    return v;
}
__device__ double block_sum(double v) {
    __shared__ double sums[8];
    const int t=threadIdx.x;
    v=warp_sum(v);
    if ((t&31)==0) sums[t>>5]=v;
    __syncthreads();
    return t<32 ? warp_sum(t<8 ? sums[t] : 0.) : 0.;
}
extern "C" __global__ void precondition(int n,const long long* order,const double* inverse,
    const double* r,double* z,double* partial,const double* state) {
    if (!state[3]) return;
    const int t=threadIdx.x, lane=t&31, warp=t>>5, start=32*blockIdx.x;
    __shared__ double factor[32][33], residual[32], lower[32], result[32];
    for (int j=t;j<1024;j+=256) factor[j>>5][j&31]=inverse[(long long)blockIdx.x*1024+j];
    if(t<32) residual[t]=start+t<n ? r[order[start+t]] : 0.;
    __syncthreads();
    for(int i=warp;i<32;i+=8) {
        double v=warp_sum(factor[i][lane]*residual[lane]);
        if (!lane) lower[i]=v;
    }
    __syncthreads();
    for(int i=warp;i<32;i+=8) {
        double v=warp_sum(factor[lane][i]*lower[lane]);
        if (!lane) result[i]=v;
    }
    __syncthreads();
    if (warp==0) {
        if(start+lane<n) z[order[start+lane]]=result[lane];
        double v=warp_sum(result[lane]*residual[lane]);
        if(!lane) partial[blockIdx.x]=v;
    }
}
extern "C" __global__ void matvec(int n,const int* ptr,const int* col,const double* val,
    const double* p,double* ap,double* partial,const double* state) {
    if (!state[3]) return;
    const int t=threadIdx.x, lane=t&31;
    double local=0.;
    for(int row=32*blockIdx.x+(t>>5);row<min(n,32*(int)(blockIdx.x+1));row+=8) {
        double v=0.;
        for(int i=ptr[row]+lane;i<ptr[row+1];i+=32) v+=val[i]*p[col[i]];
        v=warp_sum(v);
        if (!lane) { ap[row]=v; local+=p[row]*v; }
    }
    double v=block_sum(local);
    if (!t) partial[blockIdx.x]=v;
}
extern "C" __global__ void advance(int n,double* x,double* r,const double* p,const double* ap,
    double* partial,const double* state) {
    if (!state[3]) return;
    int i=256*blockIdx.x+threadIdx.x;
    double v=0.;
    if(i<n) {
        x[i]+=state[1]*p[i]; r[i]-=state[1]*ap[i]; v=r[i]*r[i];
    }
    v=block_sum(v);
    if (!threadIdx.x) partial[blockIdx.x]=v;
}
extern "C" __global__ void direction(int n,double* p,const double* z,const double* state) {
    int i=256*blockIdx.x+threadIdx.x;
    if (i<n && state[3]) p[i]=z[i]+state[2]*p[i];
}
extern "C" __global__ void reduce(int count,int op,const double* part,double* state) {
    if (!state[3]) return;
    double s=0.;
    for(int i=threadIdx.x;i<count;i+=256) s+=part[i];
    s=block_sum(s);
    if(threadIdx.x) return;
    if(op==0) state[0]=s;
    if(op==1) {
        state[5]+=1.;
        if (!(s>0.) || !isfinite(s)) { state[6]=1.; state[3]=0.; }
        else state[1]=state[0]/s;
    }
    if(op==2) {
        if (!isfinite(s)) { state[6]=1.; state[3]=0.; }
        else if(s<=state[4]) state[3]=0.;
    }
    if(op==3) { state[2]=s/state[0]; state[0]=s; }
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module = cp.RawModule(code=_SOURCE, options=('--std=c++11', '--fmad=false'))
    return tuple(module.get_function(name) for name in ('precondition','matvec','advance','direction','reduce'))


def solve32(cp, matrix, inverse_lower, order, b, norm, inner_rtol, limit):
    """Return scalar solution and true iteration count. The caller verifies the original operator."""
    n = b.shape[0]
    blocks, vectors = (n+31)//32, (n+255)//256
    pre, mv, advance, direction, reduce = _kernels(cp.cuda.Device().id)
    x = cp.zeros_like(b)
    reference_norm = float(norm.item())
    if reference_norm == 0.:
        return x, cp.zeros(1, cp.int64)
    r, z, p, ap = b.copy(), cp.empty_like(b), cp.empty_like(b), cp.empty_like(b)
    partial = cp.empty(blocks, cp.float64)
    state = cp.asarray([0., 0., 0., 1., (reference_norm*inner_rtol)**2, 0., 0.], dtype=cp.float64)
    lower = cp.ascontiguousarray(inverse_lower)
    size = np.int32(n)
    pre_args = (size, order, lower, r, z, partial, state)
    mv_args = (size, matrix.indptr, matrix.indices, matrix.data, p, ap, partial, state)
    advance_args = (size, x, r, p, ap, partial, state)
    reduce_args = [(np.int32(vectors if op==2 else blocks), np.int32(op), partial, state) for op in range(4)]

    def iteration():
        mv((blocks,), (256,), mv_args)
        reduce((1,), (256,), reduce_args[1])
        advance((vectors,), (256,), advance_args)
        reduce((1,), (256,), reduce_args[2])
        pre((blocks,), (256,), pre_args)
        reduce((1,), (256,), reduce_args[3])
        direction((vectors,), (256,), (size, p, z, state))

    caller = cp.cuda.get_current_stream()
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(caller.record())
    with stream:
        try:
            pre((blocks,), (256,), pre_args)
            reduce((1,), (256,), reduce_args[0])
            cp.copyto(p, z)
            batch = min(8, limit)
            stream.begin_capture()
            try:
                for _ in range(batch):
                    iteration()
            finally:
                graph = stream.end_capture()
            for first in range(0, limit, batch):
                if first + batch <= limit:
                    graph.launch(stream)
                else:
                    for _ in range(limit - first):
                        iteration()
                status = state.get()
                if status[6]:
                    raise RuntimeError("Root exact PCG lost a positive finite search curvature")
                if not status[3]:
                    return x, cp.asarray([int(status[5])], dtype=cp.int64)
            raise RuntimeError(f"Root exact PCG exceeded{limit}iterations; no fallback")
        finally:
            caller.wait_event(stream.record())
