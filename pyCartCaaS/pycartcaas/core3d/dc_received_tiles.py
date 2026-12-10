"""Classify the actual three pressure planes consumed by the next directional DC stencil."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=8)
def _kernel(device):
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void received_tiles(const double* lower,const double* upper,
        unsigned char* flags,int nx,int ny,int nz,int axis,double lo,double hi) {
        int bx=(nx+31)/32,by=(ny+7)/8,bz=(nz+3)/4;
        int wide=axis==0?by:bx,nt=wide*(axis==2?by:bz);
        int side=blockIdx.x/nt,tile=blockIdx.x%nt,a=tile%wide,b=tile/wide;
        const double* p=side?upper:lower;
        if(!p) {if(!threadIdx.x) flags[blockIdx.x]=1;return;}
        int u=axis==0?8:32,v=axis==2?8:4;
        bool hot=false;
        for(int i=threadIdx.x;i<u*v*3;i+=blockDim.x) {
            int d=i/(u*v),x=a*u+i%u,y=b*v+(i/u)%v;
            long long at=0;
            if(axis==0) {if(x>=ny||y>=nz)continue;at=((long long)y*ny+x)*3+d;}
            else if(axis==1) {if(x>=nx||y>=nz)continue;at=((long long)y*3+d)*nx+x;}
            else {if(x>=nx||y>=ny)continue;at=((long long)d*ny+y)*nx+x;}
            double value=p[at];hot|=!(value>=lo && value<=hi);
        }
        int any=__syncthreads_or(hot);
        if(!threadIdx.x) flags[blockIdx.x]=any;
    }
    ""","received_tiles",options=("--std=c++11",))


class ReceivedPressureTiles:
    def __init__(self,cp,device,bx,by,bz):
        self.counts=(by*bz,bx*bz,bx*by)
        self.flags=cp.empty(2*max(self.counts),cp.uint8)
        self.kernel=_kernel(device)

    def classify(self,axis,pressure,dimensions,band):
        self.kernel((2*self.counts[axis],),(256,),
                    (*pressure,self.flags,*dimensions,np.int32(axis),*band))
        return self.flags
