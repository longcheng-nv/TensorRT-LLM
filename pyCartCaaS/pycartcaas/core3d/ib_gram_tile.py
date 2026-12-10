"""Warp-local density weighting and optional symmetric assembly of the current normal Gram."""
from functools import lru_cache
import numpy as np


_EXTRA=r"""
extern "C" __global__ void opposite_slots(int n,const int* ptr,const int* col,int* mirror){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;if(i>=n)return;
    for(int e=ptr[i]+(threadIdx.x&31);e<ptr[i+1];e+=32){
        int k=col[e], other=-1;
        for(int j=ptr[k];j<ptr[k+1];++j)if(col[j]==i){other=j;break;}
        mirror[e]=other;
    }
}
extern "C" __global__ void weighted_rows(PARAMS,const int* boxes,const int* mirror){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid>>5,lane=threadIdx.x&31;
    if(i>=n)return;
    int start=ip[i],count=ip[i+1]-start;
    __shared__ double cached[8][64];
    double* weighted=cached[threadIdx.x>>5];
    if(count<=64)for(int j=lane;j<count;j+=32)weighted[j]=iw[start+j]*invrho[ij[start+j]];
    __syncwarp();
    const int* a=boxes+6*i;
    int ax=a[1]-a[0]+1,ay=a[3]-a[2]+1;
    bool rectangular=count<=64&&ax*ay*(a[5]-a[4]+1)==count;
    for(int e=gp[i]+lane;e<gp[i+1];e+=32){
        int k=gj[e],other=mirror?mirror[e]:-1;
        if(other>=0&&k<i)continue;
        const int* b=boxes+6*k;
        int bx=b[1]-b[0]+1,by=b[3]-b[2]+1;
        double gram=0.;
        if(!rectangular||bx*by*(b[5]-b[4]+1)!=ip[k+1]-ip[k]){
            gram=merge_sum(i,k,ip,ij,iw,invrho);
        }else{
            int x0=max(a[0],b[0]),x1=min(a[1],b[1]);
            for(int z=max(a[4],b[4]);z<=min(a[5],b[5]);++z)
                for(int y=max(a[2],b[2]);y<=min(a[3],b[3]);++y){
                    int l=((z-a[4])*ay+y-a[2])*ax+x0-a[0];
                    int r=ip[k]+((z-b[4])*by+y-b[2])*bx+x0-b[0];
                    for(int x=x0;x<=x1;++x,++l,++r)gram+=weighted[l]*iw[r];
                }
        }
        const double* ni=normal+3LL*i;const double* nk=normal+3LL*k;
        double val=((ni[0]*gram)*nk[0]+(ni[1]*gram)*nk[1])+(ni[2]*gram)*nk[2];
        g[e]=val;
        if(other>=0&&k!=i)g[other]=val;
    }
}
"""

@lru_cache(maxsize=16)
def _module(device):
    import cupy as cp
    from .ib_normal_gpu import _SOURCE
    return cp.RawModule(code=_SOURCE+_EXTRA,options=('--std=c++17','--fmad=false'))


def opposite_slots(cp,pattern):
    ptr,columns=pattern
    other=cp.empty_like(columns);n=len(ptr)-1
    _module(cp.cuda.Device().id).get_function('opposite_slots')(((n+7)//8,),(256,),(np.int32(n),ptr,columns,other))
    return other


def weighted_matrix(cp,interpolation,pattern,normals,invrho,boxes,mirror=None):
    import cupyx.scipy.sparse as cs
    n=interpolation.shape[0];ptr,cols=pattern;data=cp.empty(len(cols),cp.float64)
    _module(cp.cuda.Device().id).get_function('weighted_rows')(((n+7)//8,),(256,),(
        np.int32(n),interpolation.indptr,interpolation.indices,interpolation.data,ptr,cols,normals,
        cp.ascontiguousarray(invrho),data,boxes,mirror if mirror is not None else np.uint64(0)))
    return cs.csr_matrix((data,cols,ptr),shape=(n,n))
