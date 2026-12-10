"""Batched FP64 force, torque, work and wall-model reductions for an owned rotor."""
from functools import lru_cache
import os
import numpy as np

_SOURCE=r"""
__device__ double combine(double a,double b,int mode) {
    if(!mode) return a+b;
    if(isnan(a)||isnan(b)) return a+b;
    return mode==1 ? fmax(a,b) : fmin(a,b);
}
__device__ double reduce_block(double a,int mode) {
    __shared__ double temp[8];
    int t=threadIdx.x,l=t&31;
    for(int k=16;k;k>>=1) a=combine(a,__shfl_down_sync(0xffffffff,a,k),mode);
    if(!l) temp[t>>5]=a;
    __syncthreads();
    if(t<32) {
        a=l<8 ? temp[l] : (mode==1 ? -1./0. : mode==2 ? 1./0. : 0.);
        for(int k=16;k;k>>=1) a=combine(a,__shfl_down_sync(0xffffffff,a,k),mode);
    }
    return a;
}
__device__ double3 v3(const double* a,int i) {return make_double3(a[3*i],a[3*i+1],a[3*i+2]);}
__device__ double3 difference(double3 a,double3 b) {return make_double3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ double part(double3 a,int c) {return c==0?a.x:c==1?a.y:a.z;}
__device__ double cross_component(double3 a,double3 b,int c) {
    return c==0 ? a.y*b.z-a.z*b.y : c==1 ? a.z*b.x-a.x*b.z : a.x*b.y-a.y*b.x;
}
extern "C" __global__ void partial(int nm,int nn,int ns,int nb,double volume,double dt,
    const int* bodies,const double* centers,const double* pts,const double* vel,const double* point,
    const double* shear,const double* gshear,const double* stress_xyz,const double* normal_xyz,
    const double* dm,const double* rho,const double* de,const double* des,
    const double* ut,const double* tau,const double* yp,const double* speed,
    double* forces,double* partials) {
    #ifdef GROUP_GRID
    if(blockIdx.y<2){
        if(!blockIdx.y)grid_diagnostics<true>(nn,volume,centers,normal_xyz,dm,rho,de,partials);
        else grid_diagnostics<false>(ns,volume,centers,stress_xyz,gshear,rho,des,partials);
        return;
    }
    int k=blockIdx.y==2?13:blockIdx.y+13;
    #else
    int k=blockIdx.y;
    #endif
    int nbase=23+6*nb,mode=k>=nbase ? (k==nbase+2?2:1) : 0;
    int n=(k<6 || k==12 || k==14) ? nn : ((k>=6 && k<=11)||k==15 ? ns : nm);
    double sum=mode==1?-1./0.:mode==2?1./0.:0.;
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=256*gridDim.x) {
        double x=0.;
        if(k<6) {
            double3 f=v3(dm,i);f=make_double3(f.x*volume,f.y*volume,f.z*volume);
            x=k<3?part(f,k):cross_component(difference(v3(normal_xyz,i),v3(centers,0)),f,k-3);
        } else if(k<12) {
            double3 f=v3(gshear,i);
            x=k<9?part(f,k-6):cross_component(difference(v3(stress_xyz,i),v3(centers,0)),f,k-9);
        } else if(k==12) x=de[i];
        else if(k==13) {
            double3 f=v3(point,i),u=v3(vel,i),s=v3(shear,i);
            f=make_double3(f.x*volume,f.y*volume,f.z*volume);
            x=(f.x*u.x+f.y*u.y)+f.z*u.z;
            forces[3*i]=(f.x+s.x)/dt;
            forces[3*i+1]=(f.y+s.y)/dt;
            forces[3*i+2]=(f.z+s.z)/dt;
        } else if(k==14) {
            double3 f=v3(dm,i);
            x=(f.x*f.x/rho[i]+f.y*f.y/rho[i])+f.z*f.z/rho[i];
        } else if(k==15) x=des[i];
        else if(k==16 || k==nbase) x=ut[i];
        else if(k==17 || k==nbase+1) x=tau[i];
        else if(k==18 || k==nbase+2) x=yp[i];
        else if(k==19) x=speed[i];
        else if(k<23) x=shear[3*i+k-20];
        else {
            int body=(k-23)/6,c=(k-23)%6;
            if(bodies[i]==body) {
                double3 f=v3(point,i),s=v3(shear,i);
                f=make_double3(f.x*volume+s.x,f.y*volume+s.y,f.z*volume+s.z);
                x=c<3?part(f,c):cross_component(difference(v3(pts,i),v3(centers,body)),f,c-3);
            }
        }
        sum=combine(sum,x,mode);
    }
    sum=reduce_block(sum,mode);
    if(!threadIdx.x) partials[k*gridDim.x+blockIdx.x]=sum;
}
extern "C" __global__ void finish(int blocks,int nbase,const double* in,double* out) {
    int k=blockIdx.x,mode=k>=nbase ?(k==nbase+2?2:1):0;
    double v=threadIdx.x<blocks ? in[k*blocks+threadIdx.x] : (mode==1?-1./0.:mode==2?1./0.:0.);
    v=reduce_block(v,mode);
    if(!threadIdx.x) out[k]=v;
}
extern "C" __global__ void format(int nbase,const double* raw,double vol,double dt,
        double slip,double residual,int it,double* sums,double* maxima,double* minimum) {
    for(int k=threadIdx.x;k<nbase;k+=blockDim.x) {
        double v=raw[k];
        if(k<6) v=-raw[k+6]/dt-v/dt;
        else if(k<12 || k>=23) v=-v/dt;
        else if(k==12 || k==15) v=v*vol/dt;
        else if(k==13) v=v/dt;
        else if(k==14) v=.5*v*vol/dt;
        else if(k>=20) v=raw[k-14]-v;
        sums[k]=v;
    }
    if(threadIdx.x==0) {
        maxima[0]=slip;maxima[1]=residual;maxima[2]=it;
        maxima[3]=raw[nbase];maxima[4]=raw[nbase+1];minimum[0]=raw[nbase+2];
    }
}
"""

@lru_cache(maxsize=16)
def _kernels(device,group_grid=False):
    import cupy as cp
    source=_SOURCE
    if group_grid:
        from .wall_grid_reductions import SOURCE
        source='#define GROUP_GRID 1\n'+SOURCE+source
    mod=cp.RawModule(code=source,options=('--std=c++11','--fmad=false'))
    return tuple(mod.get_function(n) for n in ('partial','finish','format'))


def reductions(w,p,time,dt,point,shear,grid_shear,dm,rho,de,de_s,ut,tau,yplus,speed,
               slip,residual,iterations,sums,maxima,minimum):
    cp=w.cp
    if not hasattr(p,'reduction_geometry'):
        bodies=np.empty(len(point),dtype=np.int32)
        centers=[]
        for i,(indices,_,center,translation) in enumerate(w.groups):
            bodies[indices]=i
            centers.append(center+time*translation)
        p.reduction_geometry=cp.asarray(bodies),cp.asarray(np.array(centers))
    bodies,centers=p.reduction_geometry
    nbase=len(sums)
    blocks=min(128,(max(len(point),len(dm),len(grid_shear))+255)//256)
    tmp=cp.empty((nbase+3,blocks),cp.float64)
    raw=cp.empty(nbase+3,cp.float64)
    forces=cp.empty((len(point),3),cp.float64)
    args=(bodies,centers,p.points,p.velocity,point,shear,grid_shear,p.stress_xyz,p.normal_xyz,dm,rho,de,de_s)
    parts=[cp.ascontiguousarray(x) for x in args]
    # These are one-dimensional FP64 tensors on the current Torch/CuPy stream.
    # Taking the Torch address avoids transferring ownership through DLPack.
    tensors=[a.contiguous() for a in (ut,tau,yplus,speed)]
    pointers=[np.uint64(x.data_ptr()) for x in tensors]
    group_grid=os.getenv("PCC_WALL_GRID_REDUCTIONS")=="joint"
    partial,finish,fmt=_kernels(cp.cuda.Device().id,group_grid)
    channels=nbase+3-13 if group_grid else nbase+3
    partial((blocks,channels),(256,),(*map(np.int32,(len(point),len(dm),len(grid_shear),len(centers))),
        np.float64(w.volume),np.float64(dt),*parts,*pointers,forces,tmp))
    if group_grid:
        w._wall_grid_reduction_calls=getattr(w,"_wall_grid_reduction_calls",0)+1
    finish((nbase+3,),(256,),(np.int32(blocks),np.int32(nbase),tmp,raw))
    fmt((1,),(128,),(np.int32(nbase),raw,np.float64(w.volume),np.float64(dt),
        np.float64(slip),np.float64(residual),np.int32(iterations),sums,maxima,minimum))
    return forces
