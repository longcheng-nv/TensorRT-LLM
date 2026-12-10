"""Predict two transverse momenta from a two-dimensional shared stencil tile."""
from functools import lru_cache

import cupy as cp
import numpy as np
from .halo_viscous_predictor import _KERNEL

# Only the lossless encoding estimate changes. Both endpoints use the same raw
# conserved mom_x/mom_y planes. Every missing physical term is left in the
# integer residual, and the solver receives all original five FP64 fields.
_SOURCE = r"""
template<int BX,int BY>
__device__ void local_prediction(int nx,int ny,int nz,int axis,int phase,double dt,
     double w0,double w1,double w2,double mu,const double* h,const unsigned char* rim,
     const unsigned char* interior,const U* low,const U* high,const U* lowbase,const U* highbase,
     U* outlo,U* outhi,double* a,double* b,double* div){
    constexpr int SX=BX+12,SY=BY+12,DX=BX+6,DY=BY+6;
    Grid n={nx,ny,nz},e=expanded(n,axis);
    int tx=threadIdx.x,ty=threadIdx.y,t=tx+BX*ty,ix=blockIdx.x*BX,iy=blockIdx.y*BY,z=blockIdx.z;
    for(int i=t;i<SX*SY;i+=BX*BY){
        Grid p={clamp_index(ix+i%SX-6,e.x),clamp_index(iy+i/SX-6,e.y),z};
        a[i]=word(low,high,p,n,axis,1);b[i]=word(low,high,p,n,axis,2);
    }
    __syncthreads();
    for(int i=t;i<DX*DY;i+=BX*BY){
        int x=clamp_index(ix+i%DX-3,e.x),y=clamp_index(iy+i/DX-3,e.y);
        int m=(y-iy+6)*SX+(x-ix+6);double gx=0.,gy=0.;
        #pragma unroll
        for(int k=1;k<=3;++k){
            gx=plus(gx,times(d6(k),minus(a[m+k],a[m-k])));
            gy=plus(gy,times(d6(k),minus(b[m+k*SX],b[m-k*SX])));
        }
        div[i]=plus(rim[x]?over(gx,h[x]):0.,rim[e.x+y]?over(gy,h[e.x+y]):0.);
    }
    __syncthreads();
    Grid p={ix+tx,iy+ty,z};
    if(p.x>=e.x||p.y>=e.y)return;
    int lane=(ty+6)*SX+tx+6,di=(ty+3)*DX+tx+3;
    const double wind[3]={w0,w1,w2};
    int side=get(p,axis)>=6;Grid pos=p;
    if(side){
        if(axis==0)pos.x-=6;else if(axis==1)pos.y-=6;else pos.z-=6;
    }
    int id=flat(pos,n),nc=nx*ny*nz;
    const U* src=side?high:low;
    const U* base=side?highbase:lowbase;
    U* dst=side?outhi:outlo;
    for(int c=0;c<5;++c){
        if(c!=1&&c!=2){dst[id+c*nc]=src[id+c*nc];continue;}
        double* v=c==1?a:b;double center=v[lane],lap=0.,cross=0.,adv=0.;
        #pragma unroll
        for(int j=0;j<3;++j){
            double lsum=0.,csum=0.,asum=0.;int hpos=offset(p,e,j);
            #pragma unroll
            for(int k=1;k<=3;++k){
                double r,l;
                if(j==0){r=v[lane+k];l=v[lane-k];}
                else if(j==1){r=v[lane+k*SX];l=v[lane-k*SX];}
                else{r=word(low,high,shift(p,j,k,e),n,axis,c);
                     l=word(low,high,shift(p,j,-k,e),n,axis,c);}
                if(wind[j]!=0.)asum=plus(asum,times(drp(k),minus(times(wind[j],r),times(wind[j],l))));
                double w=k==1?1.5:(k==2?-.15:1./90.);
                lsum=plus(lsum,times(w,plus(minus(r,center),minus(l,center))));
                if(j==c-1){
                    int stride=j?DX:1;
                    csum=plus(csum,times(d6(k),minus(div[di+k*stride],div[di-k*stride])));
                }
            }
            if(rim[hpos])adv=minus(adv,over(asum,h[hpos]));
            lap=plus(lap,over(lsum,times(h[hpos],h[hpos])));
            if(j==c-1&&rim[hpos])cross=over(over(csum,h[hpos]),3.);
        }
        bool fluid=interior[p.x]&&interior[e.x+p.y]&&interior[e.x+e.y+p.z];
        double y=plus(center,times(dt,plus(adv,fluid?times(mu,plus(lap,cross)):0.)));
        if(phase==2)y=plus(times(.75,__longlong_as_double(base[id+c*nc])),times(.25,y));
        dst[id+c*nc]=isfinite(y)?__double_as_longlong(y):src[id+c*nc];
    }
}
#define LAUNCH(NAME,BX,BY) \
extern "C" __global__ void NAME(int nx,int ny,int nz,int axis,int phase,double fixed_dt,const double* dtp, \
    double w0,double w1,double w2,double mu,const double* h,const unsigned char* rim,const unsigned char* inter, \
    const U* lo,const U* hi,const U* lb,const U* hb,U* o1,U* o2){ \
    __shared__ double a[(BX+12)*(BY+12)],b[(BX+12)*(BY+12)],d[(BX+6)*(BY+6)]; \
    local_prediction<BX,BY>(nx,ny,nz,axis,phase,dtp?*dtp:fixed_dt,w0,w1,w2,mu,h,rim,inter,lo,hi,lb,hb,o1,o2,a,b,d); \
}
LAUNCH(momentum_tile32,32,8)
LAUNCH(momentum_tile12,12,8)
"""

@lru_cache(maxsize=16)
def tiled_kernels(device):
    module=cp.RawModule(code=_KERNEL+_SOURCE,options=('--std=c++11','--fmad=false'))
    return {k:module.get_function(f'momentum_tile{k}') for k in (12,32)}


def predict(plan,lo,hi,base_l,base_h,out_l,out_h,phase,scalar,pointer):
    nx,ny,nz,axis=map(int,plan.dims)
    ext=[nx,ny,nz];ext[axis]*=2
    bx=12 if ext[0]<=12 else 32
    grid=((ext[0]+bx-1)//bx,(ext[1]+7)//8,ext[2])
    plan.tiled[bx](grid,(bx,8,1),(*plan.dims,np.int32(phase),np.float64(scalar),np.uint64(pointer),
        *plan.velocity,plan.mu,plan.h,plan.rim,plan.interior,lo,hi,base_l,base_h,out_l,out_h))
    first=5*plan.cells
    if first<plan.words:
        out_l[first:]=lo[first:]
        out_h[first:]=hi[first:]
