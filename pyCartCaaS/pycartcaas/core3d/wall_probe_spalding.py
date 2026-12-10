"""Fused native CSR probe interpolation, Spalding inversion and marker shear on CUDA."""
from functools import lru_cache
import math
import os
import numpy as np
import torch

# The scalar code is also compiled by the offline qualification program.
_SCALAR = r"""
PCC_INLINE bool marker_shear(const double* s, const double* n, const double* v, double area,
                         double factor, double height, double k, double b, double decay,
                         double viscosity, double temp_ref, double suth, bool variable,
                         double* shear, double* metrics) {
    double rho=s[0], T=s[4], rel[3], tangent[3];
    if (!(rho>=0x1p-30 && rho<=0x1p30 && T>=0x1p-30 && T<=0x1p30) || !isfinite(area))
        return false;
    double dot=0., scale=1.;
    for (int c=0;c<3;++c) {
        if (!isfinite(n[c]) || !isfinite(v[c]) || !isfinite(s[1+c])) return false;
        rel[c]=s[1+c]-v[c];
        dot+=rel[c]*n[c];
        scale=fmax(scale,fmax(fabs(s[1+c]),fabs(v[c])));
    }
    double norm2=0.;
    for (int c=0;c<3;++c) {
        tangent[c]=rel[c]-dot*n[c];
        norm2+=tangent[c]*tangent[c];
    }
    double speed=sqrt(norm2);
    if (!(speed>0x1p-30*scale) || !isfinite(speed)) return false;
    double mu=viscosity;
    if (variable) mu=viscosity*pow(T,1.5)*(temp_ref+suth)/(temp_ref*T+suth);
    double nu=mu/rho, re=speed*height/nu;
    if (!(re>=0x1p-30 && re<=1.e10) || !isfinite(nu)) return false;
    double u=20.;
    for (int j=0;j<3;++j) u=fmax(log(fmax(re,1.e-300)/u)/k+b,1.);
    u=fmin(sqrt(re),u);
    for (int j=0;j<8;++j) {
        double ku=k*u, ex=exp(ku), a=ex-1.-ku-.5*(ku*ku);
        double y=u+decay*(a-(ku*ku*ku)/6.);
        double dy=1.+(decay*k)*a, g=u*y-re, dg=y+u*dy;
        u=fmax(u-g/(dg>0.?dg:1.),.5*u);
    }
    double ut=speed/(u>0.?u:1.), tau=(rho*ut)*ut;
    double impulse=-((tau*area)*factor);
    for (int c=0;c<3;++c) shear[c]=impulse*(tangent[c]/speed);
    metrics[0]=ut;metrics[1]=tau;metrics[2]=height*ut/nu;metrics[3]=speed;
    return isfinite(tau) && isfinite(metrics[2]) && isfinite(impulse);
}
"""

_KERNEL = r"""
extern "C" __global__ void spalding(int n, const int* row, const int* col, const double* w,
    const double* fields, const double* normals, const double* velocity, const double* areas,
    double factor, double height, double k, double b, double decay, double mu,
    double tref, double suth, int variable, double* shear, double* metrics, int* bad) {
#if defined(REGISTER_ROW) && GROUP == 1
    const int i=blockIdx.x*NT+threadIdx.x;
    if (i<n) {
        double s[5]={0.,0.,0.,0.,0.},diag[4];
        for (int a=row[i];a<row[i+1];++a) {
            const double coeff=w[a]; const double* point=fields+5LL*col[a];
            #pragma unroll
            for(int c=0;c<5;++c) s[c]+=coeff*point[c];
        }
#else
    __shared__ double gathered[5][NT];
    const int t=threadIdx.x, lane=t%GROUP, start=blockIdx.x*NT;
    for (int off=0;off<NT;off+=NT/GROUP) {
        int local=off+t/GROUP, i=start+local;
        double sample[5]={0.,0.,0.,0.,0.};
        if (i<n) {
            for (int a=row[i]+lane;a<row[i+1];a+=GROUP) {
                double coeff=w[a]; const double* point=fields+5LL*col[a];
                #pragma unroll
                for(int c=0;c<5;++c) sample[c]+=coeff*point[c];
            }
        }
        #pragma unroll
        for(int d=GROUP/2;d>0;d/=2) {
            #pragma unroll
            for(int c=0;c<5;++c) sample[c]+=__shfl_down_sync(0xffffffff,sample[c],d,GROUP);
        }
        if (!lane) {
            #pragma unroll
            for(int c=0;c<5;++c) gathered[c][local]=sample[c];
        }
    }
    __syncthreads();
    int i=start+t;
    if (i<n) {
        double s[5],diag[4];
        #pragma unroll
        for(int c=0;c<5;++c) s[c]=gathered[c][t];
#endif
        if (!marker_shear(s,normals+3LL*i,velocity+3LL*i,areas[i],factor,height,k,b,decay,mu,tref,suth,
                          variable!=0,shear+3LL*i,diag)) {
            atomicExch(bad,1);
            return;
        }
        #pragma unroll
        for(int c=0;c<4;++c) metrics[c*(long long)n+i]=diag[c];
    }
}
"""

@lru_cache(maxsize=64)
def _kernel(device,group,register_row=False):
    import cupy as cp
    source="#define PCC_INLINE __device__ __forceinline__\n"+_SCALAR+_KERNEL
    options=("--std=c++17","--fmad=false","-DNT=128",f"-DGROUP={group}")
    if register_row:
        options+=("-DREGISTER_ROW=1",)
    return cp.RawKernel(source,"spalding",options=options)


def compute(wall, pose, fields, dt, weight, group, *, status=None):
    """Return impulse and four marker diagnostic arrays, or request the original operation."""
    from cupyx.scipy.sparse import isspmatrix_csr
    from .wall_model import EquilibriumWallModel
    model=wall.wall_model
    if (type(model) is not EquilibriumWallModel or wall._shear is not getattr(wall,"_standard_shear",None)
            or any(getattr(getattr(model,name,None),"__func__",None) is not getattr(EquilibriumWallModel,name)
                   for name in ("wall_stress_torch","uplus_torch","_initial_uplus"))
            or not isspmatrix_csr(pose.probe_I) or group not in (1,4,8,16,32)):
        return None
    cp=wall.cp; mat=pose.probe_I; n,m=map(int,mat.shape); dev=fields.device.id
    normals,vel=pose.helper.gpu_normals,pose.velocity
    if (n<1 or n>=2**31 or m>=2**31 or fields.shape!=(m,5) or normals.shape!=(n,3) or vel.shape!=(n,3)
            or wall.areas.shape!=(n,) or not wall.areas.is_cuda or wall.areas.device.index!=dev
            or not wall.areas.is_contiguous() or wall.areas.dtype!=torch.float64 or wall.areas.requires_grad
            or cp.cuda.get_current_stream().ptr!=torch.cuda.current_stream(wall.areas.device).cuda_stream
            or torch.cuda.is_current_stream_capturing()
            or any(a.dtype!=cp.float64 or not a.flags.c_contiguous or a.device.id!=dev
                   for a in (mat.data,fields,normals,vel))
            or any(a.dtype!=cp.int32 or not a.flags.c_contiguous or a.device.id!=dev for a in (mat.indices,mat.indptr))):
        return None
    cfg=model.config
    if cfg.viscosity_law not in ("constant","sutherland"):
        return None
    factor=float(dt)*float(weight); values=(factor,model.height,model.kappa,model.b,cfg.viscosity,
                                           cfg.temperature_ref,cfg.sutherland_temperature)
    if (not all(math.isfinite(v) for v in values) or not 0.<model.kappa<=1. or abs(model.b)>50.
            or cfg.viscosity<=0. or model.height<=0.):
        return None
    shear=cp.empty((n,3),dtype=cp.float64); stats=cp.empty((4,n),dtype=cp.float64)
    if status is not None and (status.dtype!=cp.uint32 or status.shape!=(1,) or status.device.id!=dev):
        return None
    bad=cp.zeros((),dtype=cp.int32) if status is None else status
    register_row=group==1 and os.getenv("PCC_WALL_PROBE_SPALDING_LAYOUT")=="register"
    _kernel(dev,group,register_row)(((n+127)//128,),(128,),(
        np.int32(n),mat.indptr,mat.indices,mat.data,fields,normals,vel,cp.from_dlpack(wall.areas),
        *map(np.float64,(factor,model.height,model.kappa,model.b,math.exp(-model.kappa*model.b),
                         cfg.viscosity,cfg.temperature_ref,cfg.sutherland_temperature)),
        np.int32(cfg.viscosity_law=="sutherland"),shear,stats,bad))
    wall._spalding_fused_attempts=getattr(wall,"_spalding_fused_attempts",0)+1
    if register_row:
        wall._spalding_register_rows=getattr(wall,"_spalding_register_rows",0)+n
    if bool(bad.item()):
        wall._spalding_native_fallbacks=getattr(wall,"_spalding_native_fallbacks",0)+1
        return None
    ut,tau,yp,speed=torch.from_dlpack(stats).unbind()
    return shear,ut,tau,yp,speed
