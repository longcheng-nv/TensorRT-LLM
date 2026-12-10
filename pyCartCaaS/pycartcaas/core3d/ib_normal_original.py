"""Two-pass implementation of the original FP64 spreading, density weighting and interpolation."""
from functools import lru_cache
import numpy as np

CODE=r"""
extern "C" __global__ void spread(int rows,const int* ptr,const int* col,const double* w,
        const double* v,const double* n,double* out){
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=rows)return;
    double sx=0.,sy=0.,sz=0.;
    for(int t=ptr[row];t<ptr[row+1];++t){
        int m=col[t];double a=v[m],w0=w[t];
        sx=fma(w0,n[3*m]*a,sx);sy=fma(w0,n[3*m+1]*a,sy);sz=fma(w0,n[3*m+2]*a,sz);
    }
    out[3*row]=sx;out[3*row+1]=sy;out[3*row+2]=sz;
}
extern "C" __global__ void trace(int rows,const int* ptr,const int* col,const double* w,
        const double* v,const double* inv,const double* normal,double* out){
    const int t=threadIdx.x, lane=t&31;
    int row=(blockIdx.x*blockDim.x+t)>>5;
    if(row>=rows)return;
    double sx=0.,sy=0.,sz=0.;
    for(int k=ptr[row]+lane;k<ptr[row+1];k+=32){
        int m=col[k];double iv=inv[m],w0=w[k];
        sx=fma(w0,v[3*m]*iv,sx);sy=fma(w0,v[3*m+1]*iv,sy);sz=fma(w0,v[3*m+2]*iv,sz);
    }
    for(int off=16;off;off>>=1){
        sx+=__shfl_down_sync(0xffffffffu,sx,off);
        sy+=__shfl_down_sync(0xffffffffu,sy,off);
        sz+=__shfl_down_sync(0xffffffffu,sz,off);
    }
    if(!lane)out[row]=(sx*normal[3*row]+sy*normal[3*row+1])+sz*normal[3*row+2];
}
"""

@lru_cache(maxsize=8)
def module(device):
    import cupy as cp
    obj=cp.RawModule(code=CODE,options=('--std=c++17','--fmad=false'))
    return obj.get_function('spread'),obj.get_function('trace')

def supported(helper, values, invrho):
    import cupy as cp

    n, cells = helper.count, helper.active_count
    I, IT = helper.I, helper.IT
    arrays = (I.data, IT.data, helper.gpu_normals, values, invrho)
    indexes = (I.indptr, IT.indptr, I.indices, IT.indices)
    return (not helper.ns_flag and 0 < n <= (2**31-1)//3 and 0 < cells <= (2**31-1)//3
            and values.shape == (n,1) and invrho.shape == (cells,) and helper.gpu_normals.shape == (n,3)
            and I.shape == (n,cells) and IT.shape == (cells,n)
            and all(a.dtype == cp.float64 and a.flags.c_contiguous for a in arrays)
            and all(a.dtype == cp.int32 and a.flags.c_contiguous for a in indexes))


def apply(helper, values, invrho, spread=None):
    cp = helper.cp
    n, cells = helper.count, helper.active_count
    I, IT = helper.I, helper.IT
    image = cp.empty_like(values)
    source = cp.empty((cells,3), cp.float64)
    do_spread, do_trace = module(cp.cuda.Device().id)
    do_spread(((cells+255)//256,), (256,),
              (np.int32(cells), IT.indptr, IT.indices, IT.data, values, helper.gpu_normals, source))
    do_trace(((n+7)//8,), (256,),
             (np.int32(n), I.indptr, I.indices, I.data, source, invrho, helper.gpu_normals, image))
    if spread is not None:
        spread.append(source)
    return image
