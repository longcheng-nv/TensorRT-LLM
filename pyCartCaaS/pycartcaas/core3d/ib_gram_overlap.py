"""Exact overlap indices of two moving-marker stencils, reused only at the same pose."""
from functools import lru_cache
import numpy as np

_EXTRA=r"""
const unsigned EMPTY=0xffffffffu, GENERIC=0xfffffffeu;
__device__ __forceinline__ unsigned overlap(const int* a,const int* b,int alen,int blen) {
    int ax=a[1]-a[0]+1, ay=a[3]-a[2]+1, az=a[5]-a[4]+1;
    int bx=b[1]-b[0]+1, by=b[3]-b[2]+1, bz=b[5]-b[4]+1;
    if(min(min(ax,ay),az)<1 || min(min(bx,by),bz)<1 || max(max(ax,ay),az)>4 ||
       max(max(bx,by),bz)>4 || ax*ay*az!=alen || bx*by*bz!=blen)return GENERIC;
    int x=max(a[0],b[0]),y=max(a[2],b[2]),z=max(a[4],b[4]);
    int dx=min(a[1],b[1])-x,dy=min(a[3],b[3])-y,dz=min(a[5],b[5])-z;
    if(min(min(dx,dy),dz)<0)return EMPTY;
    unsigned left=((z-a[4])*ay+y-a[2])*ax+x-a[0];
    unsigned right=((z-b[4])*by+y-b[2])*bx+x-b[0];
    return left|(right<<6)|(dx<<12)|(dy<<14)|(dz<<16)|((ax-1)<<18)|((ay-1)<<20)|
           ((bx-1)<<22)|((by-1)<<24);
}
template<bool build> __device__ void overlap_rows(PARAMS,const int* boxes,unsigned* descriptors) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid>>5,lane=tid&31;
    if(i>=n)return;
    int start=ip[i],length=ip[i+1]-start;
    __shared__ double row_weights[8][64];
    double* weights=row_weights[threadIdx.x>>5];
    if(length<=64)for(int j=lane;j<length;j+=32)weights[j]=iw[start+j]*invrho[ij[start+j]];
    __syncwarp();
    for(int e=gp[i]+lane;e<gp[i+1];e+=32) {
        int k=gj[e],other=ip[k];
        unsigned d;
        if(build){d=overlap(boxes+6*i,boxes+6*k,length,ip[k+1]-other);descriptors[e]=d;}
        else d=descriptors[e];
        double gram=0.;
        if(d==GENERIC)gram=merge_sum(i,k,ip,ij,iw,invrho);
        else if(d!=EMPTY){
            int l=d&63,r=other+((d>>6)&63),dx=(d>>12)&3,dy=(d>>14)&3,dz=(d>>16)&3;
            int ax=((d>>18)&3)+1,axy=ax*(((d>>20)&3)+1);
            int bx=((d>>22)&3)+1,bxy=bx*(((d>>24)&3)+1);
            for(int z=0;z<=dz;++z,l+=axy,r+=bxy)
                for(int y=0;y<=dy;++y)
                    for(int x=0;x<=dx;++x)gram+=weights[l+y*ax+x]*iw[r+y*bx+x];
        }
        const double* ni=normal+3LL*i;const double* nk=normal+3LL*k;
        g[e]=((ni[0]*gram)*nk[0]+(ni[1]*gram)*nk[1])+(ni[2]*gram)*nk[2];
    }
}
extern "C" __global__ void first_overlap(PARAMS,const int* boxes,unsigned* descriptors){
    overlap_rows<true>(ARGS,boxes,descriptors);
}
extern "C" __global__ void next_overlap(PARAMS,const int* boxes,unsigned* descriptors){
    overlap_rows<false>(ARGS,boxes,descriptors);
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    from .ib_normal_gpu import _SOURCE
    module=cp.RawModule(code=_SOURCE+_EXTRA,options=("--std=c++17","--fmad=false"))
    return module.get_function("first_overlap"),module.get_function("next_overlap")


def overlap_matrix(cp,helper,pattern,invrho,boxes):
    import cupyx.scipy.sparse as cs
    matrix=helper.I
    ptr,columns=pattern
    first,repeat=_kernels(cp.cuda.Device().id)
    descriptors=getattr(helper,"normal_overlap_descriptors",None)
    if descriptors is None:
        descriptors=cp.empty(len(columns),cp.uint32)
        helper.normal_overlap_descriptors=descriptors
        kernel=first
    else:
        kernel=repeat
    n=matrix.shape[0]
    data=cp.empty(len(columns),cp.float64)
    kernel(((n+7)//8,),(256,),(np.int32(n),matrix.indptr,matrix.indices,matrix.data,ptr,columns,
           helper.gpu_normals,cp.ascontiguousarray(invrho),data,boxes,descriptors))
    return cs.csr_matrix((data,columns,ptr),shape=(n,n))
