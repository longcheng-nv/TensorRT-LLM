"""Build three independent material CSR matrices in two role-indexed CUDA grids."""
from functools import lru_cache

import numpy as np

from .ib_stencil_gpu import _SOURCE


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    code = r"""
    template<bool fill> __device__ void role(int n,int words,const long long* axis,const double* weight,
        int z0,int z1,int y0,int x0,int by,int bx,unsigned* masks,const int* prefix,int* ptr,
        int* cols,double* data,long long second,long long third){
        int role=blockIdx.y,tid=256*blockIdx.x+threadIdx.x,row=tid>>5,lane=tid&31;
        if(row>=n)return;
        long long plane=4LL*n,base=role*plane;
        const long long *ix=axis+base,*iy=ix+3*plane,*iz=iy+3*plane;
        const double *wx=weight+base,*wy=wx+3*plane,*wz=wy+3*plane;
        unsigned* mask=masks+(long long)role*words;
        ptr+=(long long)role*(n+1);
        if(fill){
            prefix+=(long long)role*(words+1);
            long long offset=role==0?0:(role==1?second:third);
            cols+=offset;data+=offset;
        }
        int j=4*row+min(lane,3);
        double xw=wx[j],yw=wy[j],zw=wz[j];
        int xi=ix[j],yi=iy[j],zi=iz[j];
        const unsigned full=0xffffffffu;
        int ox=__shfl_sync(full,xw,0)==0.,oy=__shfl_sync(full,yw,0)==0.,oz=__shfl_sync(full,zw,0)==0.;
        // A zero endpoint can always be omitted. For an axis with two
        // nonzero endpoints keep the original 64-entry enumeration.
        if((!ox && __shfl_sync(full,xw,3)!=0.) || (!oy && __shfl_sync(full,yw,3)!=0.)
              || (!oz && __shfl_sync(full,zw,3)!=0.)){
            stencil<fill>(n,4,ix,iy,iz,wx,wy,wz,z0,z1,y0,x0,by,bx,mask,prefix,ptr,cols,data);
            return;
        }
        int a=ox+(lane%3),b=oy+((lane/3)%3),c=oz+(min(lane,26)/9);
        double x=__shfl_sync(full,xw,a),y=__shfl_sync(full,yw,b),z=__shfl_sync(full,zw,c);
        int xx=__shfl_sync(full,xi,a),yy=__shfl_sync(full,yi,b),zz=__shfl_sync(full,zi,c);
        double value=(z*y)*x;
        bool active=lane<27 && value>0. && zz>=z0 && zz<=z1;
        unsigned bits=__ballot_sync(full,active);
        if(active){
            int cell=((zz-z0)*by+yy-y0)*bx+xx-x0;
            unsigned bit=1u<<(cell&31);
            if(fill){
                int at=ptr[row]+__popc(bits&((1u<<lane)-1));
                cols[at]=prefix[cell>>5]+__popc(mask[cell>>5]&(bit-1));
                data[at]=value;
            }else atomicOr(mask+(cell>>5),bit);
        }
        if(!fill && !lane)ptr[row+1]=__popc(bits);
    }
    #define WALL_ARGS int n,int words,const long long* axis,const double* weights,int z0,int z1,int y0,int x0,int by,int bx
    #define WALL_PASS n,words,axis,weights,z0,z1,y0,x0,by,bx
    extern "C" __global__ void mark_roles(WALL_ARGS,unsigned* masks,int* ptr){
        role<false>(WALL_PASS,masks,nullptr,ptr,nullptr,nullptr,0,0);
    }
    extern "C" __global__ void fill_roles(WALL_ARGS,unsigned* masks,const int* prefix,int* ptr,
                    int* cols,double* data,long long second,long long third){
        role<true>(WALL_PASS,masks,prefix,ptr,cols,data,second,third);
    }
    """
    mod=cp.RawModule(code=_SOURCE+code,options=("--std=c++11","--fmad=false"))
    return mod.get_function("mark_roles"),mod.get_function("fill_roles")


class PackedRoleStencils:
    def __init__(self,cp,n,words,part,bounds):
        self.grid=((n+7)//8,3)
        self.args=(np.int32(n),np.int32(words),part["indices"],part["weights"],*bounds)
        self.mark,self.fill=_kernels(cp.cuda.Device().id)

    def count(self,masks,ptr):
        self.mark(self.grid,(256,),(*self.args,masks,ptr))

    def entries(self,cp,lengths,masks,prefix,ptr):
        ends=np.cumsum([0,*lengths[:3]],dtype=np.int64)
        col=cp.empty(int(ends[-1]),cp.int32)
        values=cp.empty(int(ends[-1]),cp.float64)
        self.fill(self.grid,(256,),(*self.args,masks,prefix,ptr,col,values,ends[1],ends[2]))
        return [(col[a:b],values[a:b]) for a,b in zip(ends[:-1],ends[1:])]
