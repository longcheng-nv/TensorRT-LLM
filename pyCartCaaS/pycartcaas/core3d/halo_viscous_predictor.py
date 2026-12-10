"""Lossless FP64 face transport predicted from the previous two-sided velocity stencil."""
from functools import lru_cache
import os
import cupy as cp
import numpy as np
import torch
from .halo_exact_native import ExactNativeFace


_KERNEL = r"""
using U = unsigned long long;
struct Grid {int x,y,z;};
__device__ int clamp_index(int i,int n){return max(0,min(n-1,i));}
__device__ int flat(Grid p,Grid n){return (p.z*n.y+p.y)*n.x+p.x;}
__device__ Grid point(int i,Grid n){return {i%n.x,(i/n.x)%n.y,i/(n.x*n.y)};}
__device__ int get(Grid p,int j){return j==0?p.x:(j==1?p.y:p.z);}
__device__ Grid shift(Grid p,int j,int delta,Grid extent){
    if(j==0)p.x=clamp_index(p.x+delta,extent.x);
    else if(j==1)p.y=clamp_index(p.y+delta,extent.y);
    else p.z=clamp_index(p.z+delta,extent.z);
    return p;
}
__device__ Grid expanded(Grid g,int axis){
    if(axis==0)g.x*=2;else if(axis==1)g.y*=2;else g.z*=2;
    return g;
}
__device__ double word(const U* low,const U* high,Grid p,Grid n,int axis,int comp){
    int half=get(p,axis)>=6;
    if(half){if(axis==0)p.x-=6;else if(axis==1)p.y-=6;else p.z-=6;}
    return __longlong_as_double((half?high:low)[comp*n.x*n.y*n.z+flat(p,n)]);
}
__device__ double vel(const U* lo,const U* hi,Grid p,Grid n,int a,int j){
    double v=word(lo,hi,p,n,a,j+1),rho=word(lo,hi,p,n,a,0);
    return rho==1. ? v : __ddiv_rn(v,rho);
}
__device__ int offset(Grid p,Grid e,int j){
    return j==0?p.x:(j==1?e.x+p.y:e.x+e.y+p.z);
}
__device__ double minus(double x,double y){return __dsub_rn(x,y);}
__device__ double plus(double x,double y){return __dadd_rn(x,y);}
__device__ double times(double x,double y){return __dmul_rn(x,y);}
__device__ double over(double x,double y){return __ddiv_rn(x,y);}
__device__ double drp(int k){
    return k==1?.770882380518225552:(k==2?-.166705904414580469:.02084314277031176);
}
__device__ double d6(int k){return k==1?.75:(k==2?-.15:1./60.);}
extern "C" __global__ void divergence(int nx,int ny,int nz,int axis,const double* h,const unsigned char* rim,
                                       const U* low,const U* high,double* result){
    Grid dims={nx,ny,nz},extent=expanded(dims,axis);
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=extent.x*extent.y*extent.z)return;
    Grid p=point(i,extent);double div=0.;
    #pragma unroll
    for(int j=0;j<3;++j){
        int o=offset(p,extent,j);double g=0.;
        if(rim[o]){
            #pragma unroll
            for(int k=1;k<=3;++k){
                double r=vel(low,high,shift(p,j,k,extent),dims,axis,j);
                double l=vel(low,high,shift(p,j,-k,extent),dims,axis,j);
                g=plus(g,times(d6(k),minus(r,l)));
            }
        }
        div=plus(div,over(g,h[o]));
    }
    result[i]=div;
}
extern "C" __global__ void estimate(int words,int nx,int ny,int nz,int axis,int phase,double fixed_dt,const double* dtp,
        double w0,double w1,double w2,double mu,const double* h,const unsigned char* rim,const unsigned char* interior,
        const double* div,const U* low,const U* high,const U* low_initial,const U* high_initial,U* low_out,U* high_out){
    int global=blockIdx.x*blockDim.x+threadIdx.x;
    if(global>=2*words)return;
    int side=global>=words,i=side?global-words:global,n=nx*ny*nz;
    const U* previous=side?high:low;U* out=side?high_out:low_out;
    if(i<n||i>=3*n){out[i]=previous[i];return;}
    int jcomp=i/n-1;Grid dims={nx,ny,nz},extent=expanded(dims,axis),p=point(i%n,dims);
    if(side){if(axis==0)p.x+=6;else if(axis==1)p.y+=6;else p.z+=6;}
    const double W[3]={w0,w1,w2};double adv=0.,lap=0.,cross=0.;
    double center=vel(low,high,p,dims,axis,jcomp);
    #pragma unroll
    for(int j=0;j<3;++j){
        int o=offset(p,extent,j);double a=0.,b=0.,d=0.;
        #pragma unroll
        for(int k=1;k<=3;++k){
            Grid pl=shift(p,j,-k,extent),pr=shift(p,j,k,extent);
            if(W[j]!=0.){
                double mr=word(low,high,pr,dims,axis,jcomp+1),ml=word(low,high,pl,dims,axis,jcomp+1);
                a=plus(a,times(drp(k),minus(times(W[j],mr),times(W[j],ml))));
            }
            double vr=vel(low,high,pr,dims,axis,jcomp),vl=vel(low,high,pl,dims,axis,jcomp);
            double weight=k==1?1.5:(k==2?-.15:1./90.);
            b=plus(b,times(weight,plus(minus(vr,center),minus(vl,center))));
            if(j==jcomp)d=plus(d,times(d6(k),minus(div[flat(pr,extent)],div[flat(pl,extent)])));
        }
        if(rim[o])adv=minus(adv,over(a,h[o]));
        lap=plus(lap,over(b,times(h[o],h[o])));
        if(j==jcomp && rim[o])cross=over(over(d,h[o]),3.);
    }
    bool fluid=interior[p.x]&&interior[extent.x+p.y]&&interior[extent.x+extent.y+p.z];
    double rhs=plus(adv,fluid?times(mu,plus(lap,cross)):0.);
    double old=__longlong_as_double(previous[i]),dt=dtp?*dtp:fixed_dt;
    double y=plus(old,times(dt,rhs));
    if(phase==2)y=plus(times(.75,__longlong_as_double((side?high_initial:low_initial)[i])),times(.25,y));
    out[i]=isfinite(y)?__double_as_longlong(y):previous[i];
}
"""


@lru_cache(maxsize=16)
def kernels(device):
    module=cp.RawModule(code=_KERNEL,options=('--std=c++11','--fmad=false'))
    return module.get_function('divergence'),module.get_function('estimate')


def physical_mesh(config):
    """Spacing and physical indices are symmetric at the two owners of a face."""
    from .mesh import mesh_axes
    dims=(config.nx,config.ny,config.nz)
    axes=mesh_axes(config)
    spacing=tuple(np.full(n,h) if axes is None else np.asarray(g.metric*h)
                  for n,h,g in zip(dims,config.spacing,axes or (None,)*3))
    return (spacing,tuple(config.velocity),float(config.viscosity if config.ns_flag else 0.),
            config.pml_cells if config.boundary_condition=='nonlinear_pml' else 0,tuple(config.periodic_axes))


def face_indices(layout,axis,side):
    dims=[np.arange(lo,hi,dtype=np.int32) for lo,hi in layout.bounds]
    c=layout.coords[axis];other=(c+side)%layout.partitions[axis];cuts=layout.cuts(axis)
    low,high=(c,other) if side==1 else (other,c)
    dims[axis]=np.r_[np.arange(cuts[low+1]-6,cuts[low+1]),np.arange(cuts[high],cuts[high]+6)]
    return dims


class TwoSidedViscousEstimate:
    def __init__(self,device,layout,axis,side,words,mesh):
        ix=face_indices(layout,axis,side)
        h,velocity,mu,npml,periodic=mesh
        dims=[len(a) for a in ix];dims[axis]//=2
        if dims[axis]!=6 or min(dims)<1 or int(np.prod(dims))*5>words:
            raise ValueError("The primary halo must hold six complete Cartesian layers")
        self.device=device
        self.words=int(words)
        self.dims=tuple(np.int32(v) for v in (*dims,axis))
        self.velocity=tuple(np.float64(v) for v in velocity)
        self.mu=np.float64(mu);self.cells=int(np.prod(dims))
        self.reverse=side<0
        steps=np.concatenate([g[a] for g,a in zip(h,ix)])
        if not np.all(np.isfinite(steps)&(steps>0)):
            raise ValueError("Viscous predictor requires positive finite Cartesian spacing")
        rim=[];interior=[]
        for j,(a,g) in enumerate(zip(ix,h)):
            n=len(g);wrapped='xyz'[j] in periodic
            rim.append(np.ones(len(a),bool) if wrapped else (a>=3)&(a<n-3))
            interior.append(np.ones(len(a),bool) if wrapped else (a>=npml)&(a<n-npml))
        with cp.cuda.Device(device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream):
            self.h=cp.asarray(steps)
            self.rim=cp.asarray(np.concatenate(rim).astype(np.uint8))
            self.interior=cp.asarray(np.concatenate(interior).astype(np.uint8))
            mode=os.getenv("PCC_RHS_VISC_KERNEL","velocity")
            self.tiled=None
            if mode=="tiled-momentum":
                from .halo_viscous_tiles import tiled_kernels
                self.tiled=tiled_kernels(device.index)
            elif mode=="velocity":
                self.div=cp.empty(2*self.cells,cp.float64)
                self.divergence,self.estimate=kernels(device.index)
            else:raise ValueError("Unknown FP64 viscous halo predictor")

    def predict(self,tx,rx,tx_base,rx_base,tx_work,rx_work,phase,dt):
        if phase not in (1,2):raise ValueError("A previous physical stage is required")
        if isinstance(dt,torch.Tensor):
            if dt.device!=self.device or dt.numel()!=1 or dt.dtype!=torch.float64:
                raise ValueError("RK timestep must be one local CUDA FP64 scalar")
            scalar=0.;pointer=dt.data_ptr()
        else:scalar=float(dt);pointer=0
        lo,hi=(rx,tx) if self.reverse else (tx,rx)
        a,b=(rx_base,tx_base) if self.reverse else (tx_base,rx_base)
        to,other=(rx_work,tx_work) if self.reverse else (tx_work,rx_work)
        if self.tiled is not None:
            from .halo_viscous_tiles import predict
            predict(self,lo,hi,a,b,to,other,phase,scalar,pointer)
            return
        self.divergence(((2*self.cells+255)//256,),(256,),(*self.dims,self.h,self.rim,lo,hi,self.div))
        self.estimate(((2*self.words+255)//256,),(256,),(
            np.int32(self.words),*self.dims,np.int32(phase),np.float64(scalar),np.uint64(pointer),
            *self.velocity,self.mu,self.h,self.rim,self.interior,self.div,lo,hi,a,b,to,other))


class ViscousExactFace(ExactNativeFace):
    """Keep chronological and RK0 states intact until the received frame is valid."""
    def __init__(self,send,recv,workspace,layout,axis,side,mesh):
        super().__init__(send,recv,workspace)
        self.public=self.target
        with cp.cuda.Device(self.device.index),self._stream():
            self.tx_banks=(self.predictor.tx_history,cp.empty_like(self.source),cp.empty_like(self.source))
            self.rx_banks=(self.predictor.rx_history,cp.empty_like(self.target),cp.empty_like(self.target))
        self.plan=TwoSidedViscousEstimate(self.device,layout,axis,side,len(self.source),mesh)
        self.previous=0;self.base=None;self.last_stage=None;self.accepted=0;self.predicted=0;self.context=None
        self.direct_commit=os.getenv("PCC_RHS_VISC_BANKS")=="commit"
        self.chronological_inplace=0

    def begin(self,stage,dt):
        if stage not in (None,0,1,2):raise ValueError("Invalid RK stage for the viscous face predictor")
        old=self.previous
        use=bool(dt is not None and ((stage==1 and self.last_stage in (0,None) and self.accepted)
                                      or (stage==2 and self.last_stage==1 and self.base is not None)))
        work=next(i for i in range(3) if i!=old and i!=self.base)
        base=old if stage==1 or self.base is None else self.base
        direct=getattr(self,"direct_commit",False)
        if direct and stage in (None,0):
            # A chronological startup or restart discards the previous RK base
            # only when this frame passes validation. Test against the intact
            # authoritative history; its allocation becomes the new RK0 base.
            work=old
        self.context=(stage,dt,old,base,work,use)
        self.predictor.tx_history=self.tx_banks[work]
        self.predictor.rx_history=self.rx_banks[work]
        self.target=self.public if direct else self.rx_banks[work]
        self.target_ready=not direct

    def measure(self):
        stage,dt,old,base,work,use=self.context
        with cp.cuda.Device(self.device.index),self._stream():
            tx,rx=self.tx_banks,self.rx_banks
            if use:self.plan.predict(tx[old],rx[old],tx[base],rx[base],tx[work],rx[work],stage,dt)
            elif work!=old:tx[work][:]=tx[old];rx[work][:]=rx[old]
        super().measure()

    def commit_unpack(self,size):
        stage,_,old,_,work,use=self.context
        super().commit_unpack(size)
        if self.direct_commit:
            self.chronological_inplace+=int(not use and work==old)
        else:
            with cp.cuda.Device(self.device.index),self._stream():self.public[:]=self.target
        self.previous=work
        self.base=work if stage in (None,0) else old if stage==1 else None
        self.last_stage=stage;self.accepted+=1;self.predicted+=int(use);self.context=None
