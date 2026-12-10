"""Fuse the transposed shear interpolation and conservative stress-cell update on native FP64 wall data."""
from functools import lru_cache
import math
import numpy as np

_SOURCE=r"""
__device__ __forceinline__ double force_component(const double* values,int row,int component,int markers) {
    #ifdef COLUMN_MAJOR_FORCE
    return values[row+(long long)component*markers];
    #else
    return values[3LL*row+component];
    #endif
}
extern "C" __global__ void check(int nc,int nm,int nz,long long nq,const long long* map,
                                 const int* row,const int* col,const double* w,
                                 const double* q,const double* f,int* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool ok=true;
    if (i<nc) {
        long long j=map[i];
        ok=j>=0 && j<nq && (!i || j>map[i-1]) && row[i]>=0 && row[i]<=row[i+1] && row[i+1]<=nz;
        if (ok) {
            const double* p=q+5*j;
            ok=p[0]>=0x1p-30 && p[0]<=0x1p30 && isfinite(p[4]) && fabs(p[4])<=0x1p60;
            for(int k=1;k<4;++k) ok=ok && fabs(p[k])<=0x1p50;
        }
    }
    if (i<nm) {
        for(int k=0;k<3;++k) ok=ok && fabs(force_component(f,i,k,nm))<=0x1p40;
    }
    if (i<nz) ok=ok && col[i]>=0 && col[i]<nm && w[i]>=0. && w[i]<=1.;
    if (!i) ok=ok && row[0]==0 && row[nc]==nz;
    if (!ok) atomicExch(bad,1);
}
extern "C" __global__ void apply(int nc,int nm,const long long* map,const int* row,const int* col,const double* w,
                                  const double* force,double* q,double volume,double* grid,double* de,const int* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nc || *bad) return;
    double a=0.,b=0.,c=0.;
    for(int j=row[i];j<row[i+1];++j) {
        int marker=col[j]; double coeff=w[j];
        a+=coeff*force_component(force,marker,0,nm); b+=coeff*force_component(force,marker,1,nm); c+=coeff*force_component(force,marker,2,nm);
    }
    double* dst=q+5LL*map[i]; double d[3]={a,b,c};double e=0.;
    #pragma unroll
    for(int k=0;k<3;++k) {
        grid[3LL*i+k]=d[k];
        double delta=d[k]/volume, mom=dst[1+k];
        e+=(mom+.5*delta)*delta;
        dst[1+k]=mom+delta;
    }
    double work=e/dst[0];de[i]=work;dst[4]+=work;
}
"""

@lru_cache(maxsize=16)
def _kernels(device,column_major=False):
    import cupy as cp
    options=("--std=c++17","--fmad=false")+(("-DCOLUMN_MAJOR_FORCE=1",) if column_major else ())
    module=cp.RawModule(code=_SOURCE,options=options)
    return module.get_function("check"),module.get_function("apply")


def spread(cp,q,pose,shear,volume):
    from cupyx.scipy.sparse import isspmatrix_csr
    mat=pose.stress_IT
    if not isspmatrix_csr(mat) or not math.isfinite(volume) or not (2.**-60<=volume<=2.**60):
        return None
    n,markers=map(int,mat.shape);nnz=int(mat.nnz);indices=pose.stress;dev=q.device.id
    if (n<1 or n>=2**31-1 or markers<1 or markers>=2**31 or nnz>=2**31
            or q.ndim!=2 or q.shape[1]!=5 or shear.shape!=(markers,3)
            or indices.shape!=(n,) or mat.indptr.shape!=(n+1,) or mat.indices.shape!=(nnz,)
            or any(v.dtype!=cp.float64 or v.device.id!=dev or not v.flags.c_contiguous for v in (q,mat.data))
            or shear.dtype!=cp.float64 or shear.device.id!=dev or not (shear.flags.c_contiguous or shear.flags.f_contiguous)
            or any(v.dtype!=cp.int32 or v.device.id!=dev or not v.flags.c_contiguous for v in (mat.indptr,mat.indices))
            or indices.dtype!=cp.int64 or indices.device.id!=dev or not indices.flags.c_contiguous):
        return None
    # The project path supplies disjoint private outputs to the subsequent PCG.
    # Check manually substituted pose buffers before mutating the predictor.
    start=q.data.ptr;end=start+q.nbytes
    if any(v.data.ptr<end and v.data.ptr+v.nbytes>start for v in (indices,mat.data,mat.indices,mat.indptr,shear)):
        return None
    validate,apply=_kernels(dev,not shear.flags.c_contiguous)
    bad=cp.zeros((),dtype=cp.int32)
    grid=cp.empty((n,3),dtype=cp.float64);energy=cp.empty(n,dtype=cp.float64)
    n32=np.int32(n)
    validate(((max(n,markers,nnz)+255)//256,),(256,),(n32,np.int32(markers),np.int32(nnz),np.int64(q.shape[0]),indices,
        mat.indptr,mat.indices,mat.data,q,shear,bad))
    apply(((n+127)//128,),(128,),(n32,np.int32(markers),indices,mat.indptr,mat.indices,mat.data,shear,q,np.float64(volume),grid,energy,bad))
    return None if bool(bad.item()) else (grid,energy)
