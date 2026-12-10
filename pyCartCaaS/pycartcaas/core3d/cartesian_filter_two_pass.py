"""Apply the mapped Cartesian filter in a fused XY pass and a register-window Z pass."""
from functools import lru_cache

import numpy as np
import torch

from .cartesian_background_filter import _SOURCE


_SOURCE_XYZ = r"""
extern "C" __global__ void xy(const double* q, double* tmp, long long cs, long long zs,
        long long ys, long long xs, int px, int py, int pz, int nx, int ny, int fx, int fy,
        int period, double sigma, const double* mx, const double* my) {
    __shared__ double rows[TY+6][32];
    int lane=threadIdx.x&31, warp=threadIdx.x/32, ox=int(blockIdx.x)*32+lane;
    int yo=int(blockIdx.y)*TY, oy=yo+warp, z=blockIdx.z%pz, field=blockIdx.z/pz;
    int x=mapped(fx+ox,px,period&1);
    int ex=mapped(fx+ox+(lane<3 ? 32 : -32),px,period&1);
    const double* plane=q+field*cs+z*zs;
    for(int j=warp;j<TY+6;j+=TY) {
        int y=mapped(fy+yo+j-3,py,period&2);
        const double* row=plane+y*ys;
        double v=row[x*xs], extra=0.;
        if(lane<3 || lane>=29)extra=row[ex*xs];
        double l1=__shfl_sync(0xffffffffu,lane>=31?extra:v,(lane-1)&31);
        double r1=__shfl_sync(0xffffffffu,lane<1?extra:v,(lane+1)&31);
        double l2=__shfl_sync(0xffffffffu,lane>=30?extra:v,(lane-2)&31);
        double r2=__shfl_sync(0xffffffffu,lane<2?extra:v,(lane+2)&31);
        double l3=__shfl_sync(0xffffffffu,lane>=29?extra:v,(lane-3)&31);
        double r3=__shfl_sync(0xffffffffu,lane<3?extra:v,(lane+3)&31);
        rows[j][lane]=pass<MX>(v,l1,r1,l2,r2,l3,r3,(period&1)||(x>=3&&x<px-3),sigma,mx,x);
    }
    __syncthreads();
    if(ox<nx&&oy<ny){
        int y=fy+oy;
        const double* v=&rows[warp+3][lane];
        tmp[(((long long)field*pz+z)*ny+oy)*nx+ox]=pass<MY>(v[0],v[-32],v[32],
            v[-64],v[64],v[-96],v[96],(period&2)||(y>=3&&y<py-3),sigma,my,y);
    }
}
extern "C" __global__ void zpass(const double* tmp,double* out,int pz,int nx,int ny,
        int nz,int fz,int period,double sigma,const double* mz) {
    long long plane=(long long)nx*ny, col=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=plane)return;
    int field=blockIdx.z, start=blockIdx.y*TZ, stop=min(start+TZ,nz);
    const double* base=tmp+(long long)field*pz*plane+col;
    double ring[7];
    #pragma unroll
    for(int i=0;i<6;++i)ring[i]=base[(long long)mapped(fz+start-3+i,pz,period&4)*plane];
    for(int oz=start;oz<stop;++oz){
        int z=fz+oz;
        ring[6]=base[(long long)mapped(z+3,pz,period&4)*plane];
        out[((long long)field*nz+oz)*plane+col]=pass<MZ>(ring[3],ring[2],ring[4],
            ring[1],ring[5],ring[0],ring[6],(period&4)||(z>=3&&z<pz-3),sigma,mz,z);
        #pragma unroll
        for(int i=0;i<6;++i)ring[i]=ring[i+1];
    }
}
"""


@lru_cache(maxsize=64)
def _kernels(device, rounding, ty, tz):
    import cupy as cp
    # The pointwise expression, including calibrated FMA order and mapped
    # metric rounding, is exactly the one used by the one-kernel operator.
    header = _SOURCE.split('__device__ inline bool omit',1)[0]
    options=('--std=c++11','--fmad=false',f'-DTY={ty}',f'-DTZ={tz}',
             *(f'-DM{a}={m}' for a,m in zip('XYZ',rounding)))
    module=cp.RawModule(code=header+_SOURCE_XYZ,options=options)
    return module.get_function('xy'),module.get_function('zpass')


def xy_then_z(op, q):
    ty,tz=8,16
    import cupy as cp
    nx,ny,nz=op.count
    px,py,pz=op.padded
    fx,fy,fz=op.first
    fields=q.shape[0]
    assert q.is_cuda and q.dtype==torch.float64 and q.shape[1:]==(pz,py,px)
    tmp=q.new_empty((fields,pz,ny,nx))
    out=q.new_empty((fields,nz,ny,nx))
    metrics=tuple(np.uint64(t.data_ptr()) for t in op.metrics) or (np.uint64(0),)*3
    def dims(*values):
        return tuple(map(np.int32,values))
    with cp.cuda.Device(q.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
        xy,z=_kernels(q.device.index,op.rounding,ty,tz)
        xy(((nx+31)//32,(ny+ty-1)//ty,fields*pz),(32*ty,),(
            np.uint64(q.data_ptr()),np.uint64(tmp.data_ptr()),*map(np.int64,q.stride()),
            *dims(px,py,pz,nx,ny,fx,fy,op.periodic),np.float64(op.sigma),*metrics[:2]))
        z(((nx*ny+255)//256,(nz+tz-1)//tz,fields),(256,),(
            np.uint64(tmp.data_ptr()),np.uint64(out.data_ptr()),*dims(pz,nx,ny,nz,fz,op.periodic),np.float64(op.sigma),metrics[2]))
    return out
