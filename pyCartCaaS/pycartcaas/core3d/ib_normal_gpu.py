"""Fixed support graph and stage-density numeric assembly for the scalar normal IB solve."""
from functools import lru_cache

import numpy as np


# Includes row pointers, neighbour IDs and one stage's FP64 coefficients.
NORMAL_MATRIX_BUDGET = 128 << 20

_SOURCE = r"""
// The count of unique neighbours comes from the checked, tiled Gram construction.
// One owner per row, no atomics and no marker-by-marker dense allocation.
extern "C" __global__ void neighbours(const int n, const int* ip, const int* ij,
    const int* tp, const int* tj, const int* gp, int* gj) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int first = gp[i];
    int last = first;
    for (int a = ip[i]; a < ip[i+1]; ++a) {
        const int j = ij[a];
        for (int b = tp[j]; b < tp[j+1]; ++b) {
            const int k = tj[b];
            int q = first;
            while (q < last && gj[q] != k) ++q;
            if (q == last) gj[last++] = k;
        }
    }
}
__device__ __forceinline__ double merge_sum(int i,int k,const int* ip,const int* ij,const double* iw,
                                              const double* invrho) {
        int a=ip[i], b=ip[k];
        const int ai=ip[i+1], bk=ip[k+1];
        double sum=0.;
        while (a<ai && b<bk) {
            int j=ij[a], l=ij[b];
            if (j==l) {
                sum += (iw[a]*invrho[j])*iw[b];
                ++a; ++b;
            } else if (j<l) ++a;
            else ++b;
        }
        return sum;
}
// Each positive 3D delta support is enumerated in z,y,x order. On a full
// rectangular support, intersect the actual coordinate boxes directly.
// Both addresses and the order of every multiply/add match the CSR merge.
__device__ __forceinline__ double box_sum(int i,int k,const int* ip,const int* ij,const double* iw,
                                            const double* invrho,const int* boxes) {
    const int* a=boxes+6*i; const int* b=boxes+6*k;
    int ax=a[1]-a[0]+1, ay=a[3]-a[2]+1, bx=b[1]-b[0]+1, by=b[3]-b[2]+1;
    if (ax*ay*(a[5]-a[4]+1)!=ip[i+1]-ip[i] || bx*by*(b[5]-b[4]+1)!=ip[k+1]-ip[k])
        return merge_sum(i,k,ip,ij,iw,invrho);
    int x0=max(a[0],b[0]),x1=min(a[1],b[1]);
    double sum=0.;
    for(int z=max(a[4],b[4]);z<=min(a[5],b[5]);++z)
        for(int y=max(a[2],b[2]);y<=min(a[3],b[3]);++y) {
            int l=ip[i]+((z-a[4])*ay+y-a[2])*ax+x0-a[0];
            int r=ip[k]+((z-b[4])*by+y-b[2])*bx+x0-b[0];
            for(int x=x0;x<=x1;++x,++l,++r)
                sum+=(iw[l]*invrho[ij[l]])*iw[r];
        }
    return sum;
}
template<bool box>
__device__ void assemble(const int n, const int* ip, const int* ij, const double* iw,
    const int* gp,const int* gj,const double* normal,const double* invrho,double* g,const int* boxes) {
    const int tid = blockIdx.x*blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    if (i >= n) return;
    for (int e=gp[i]+(tid&31); e<gp[i+1]; e+=32) {
        const int k=gj[e];
        double sum=box ? box_sum(i,k,ip,ij,iw,invrho,boxes) : merge_sum(i,k,ip,ij,iw,invrho);
        const double* ni=normal+3LL*i;
        const double* nk=normal+3LL*k;
        g[e]=((ni[0]*sum)*nk[0] + (ni[1]*sum)*nk[1]) + (ni[2]*sum)*nk[2];
    }
}
#define PARAMS const int n,const int* ip,const int* ij,const double* iw,const int* gp,const int* gj,\
const double* normal,const double* invrho,double* g
#define ARGS n,ip,ij,iw,gp,gj,normal,invrho,g
extern "C" __global__ void coefficients(PARAMS) { assemble<false>(ARGS,nullptr); }
extern "C" __global__ void coefficients_box(PARAMS,const int* boxes) { assemble<true>(ARGS,boxes); }
"""


@lru_cache(maxsize=16)
def _module(device_id):
    import cupy as cp
    return cp.RawModule(code=_SOURCE, options=('--std=c++11','--fmad=false'))


def build_pattern(cp, interpolation, transpose, counts, *, budget=NORMAL_MATRIX_BUDGET):
    """Allocate only if both the topology and all numeric weights fit the fixed budget."""
    rows = interpolation.shape[0]
    nnz = int(cp.sum(counts, dtype=cp.int64).get())
    if 4*(rows+1) + 12*nnz > budget or nnz >= 2**31:
        return None
    cp.cumsum(counts, dtype=cp.int32, out=counts)
    columns = cp.empty(nnz, cp.int32)
    kernel = _module(cp.cuda.Device().id).get_function('neighbours')
    kernel(((rows+127)//128,), (128,), (np.int32(rows), interpolation.indptr, interpolation.indices,
           transpose.indptr, transpose.indices, counts, columns))
    return counts, columns


def stage_matrix(cp, interpolation, pattern, normals, invrho, *, boxes=None):
    """Assemble the exact-density scalar operator for a single accepted predictor state."""
    import cupyx.scipy.sparse as cs
    ptr, columns = pattern
    rows = interpolation.shape[0]
    data = cp.empty(len(columns), dtype=cp.float64)
    kernel = _module(cp.cuda.Device().id).get_function('coefficients' if boxes is None else 'coefficients_box')
    kernel(((rows+7)//8,), (256,), (np.int32(rows), interpolation.indptr, interpolation.indices,
           interpolation.data, ptr, columns, normals, cp.ascontiguousarray(invrho), data,
           *((boxes,) if boxes is not None else ())))
    return cs.csr_matrix((data, columns, ptr), shape=(rows, rows))
