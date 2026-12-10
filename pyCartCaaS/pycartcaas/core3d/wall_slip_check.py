"""FP64 CSR slip maximum and complete corrected-state finite check on the native wall path."""
from functools import lru_cache
import math
import numpy as np
from .ib_gpu_kernels import DeviceCSR

_SOURCE=r"""
extern "C" __global__ void slip_check(int n, int m, int nnz, long long words, const int* starts,
    const int* columns, const double* weight, const double* velocity,
    const double* wall, const double* normals, const double* q,
    double tolerance, unsigned long long* status) {
    int tid=threadIdx.x;
    long long first=(long long)blockIdx.x*blockDim.x+tid, stride=(long long)gridDim.x*blockDim.x;
    double peak=0.;
    bool bad=false;
    for(long long r=first;r<n;r+=stride){
        double x=0.,y=0.,z=0.;
        int begin=starts[r],end=starts[r+1];
        if(begin<0 || end<begin || end>nnz){bad=true;continue;}
        for(int i=begin;i<end;++i){
            int col=columns[i];
            if(col<0 || col>=m){bad=true;continue;}
            const double* v=velocity+3LL*col;
            double w=weight[i];
            x+=w*v[0];y+=w*v[1];z+=w*v[2];
        }
        const double* target=wall+3*r;
        const double* norm=normals+3*r;
        double a=(x-target[0])*norm[0], b=(y-target[1])*norm[1], c=(z-target[2])*norm[2];
        double slip=fabs((a+b)+c);
        // The native final three-term reduction can group these FP64 terms differently.
        // Bound any possible change in its acceptance decision before using this result.
        double error=0x1p-49*((fabs(a)+fabs(b))+fabs(c))+0x1p-1022;
        if(!isfinite(slip) || !(error<=.25*tolerance) || !(slip<.5*tolerance)) bad=true;
        peak=fmax(peak,slip);
    }
    for(long long i=first;i<words;i+=stride) if(!isfinite(q[i])) bad=true;
    #pragma unroll
    for(int d=16;d>0;d/=2)peak=fmax(peak,__shfl_down_sync(0xffffffff,peak,d));
    int warp=tid/32,lane=tid%32;
    __shared__ double warp_max[4];
    if(__any_sync(0xffffffff,bad) && !lane)atomicExch(status+1,1ULL);
    if(!lane)warp_max[warp]=peak;
    __syncthreads();
    if(!warp){
        peak=lane<4?warp_max[lane]:0.;
        #pragma unroll
        for(int d=16;d>0;d/=2)peak=fmax(peak,__shfl_down_sync(0xffffffff,peak,d));
        if(!lane)atomicMax(status,__double_as_longlong(peak));
    }
}
"""

@lru_cache(maxsize=16)
def _kernel(device):
    import cupy as cp
    return cp.RawKernel(_SOURCE,"slip_check",options=("--std=c++17","--fmad=false"))

def check(wall,pose,q,velocity,tolerance):
    """Return a certified, safely subthreshold slip, or request the complete native check."""
    import torch
    cp=wall.cp;mat=pose.I
    if (type(mat) is not DeviceCSR or getattr(mat.apply,"__func__",None) is not DeviceCSR.apply
            or hasattr(pose,"envelope_active_rows") or not math.isfinite(tolerance) or tolerance<=0
            or not isinstance(q,cp.ndarray) or q.ndim!=2 or q.shape[1]!=5 or not q.size):
        return None
    n,m=mat.shape;data=(mat.data,velocity,pose.velocity,pose.helper.gpu_normals,q)
    if (not 0<n<2**31 or not 0<m<2**31 or velocity.shape!=(m,3) or mat.cp is not cp
            or mat.indptr.shape!=(n+1,) or mat.data.shape!=mat.indices.shape or mat.data.ndim!=1 or mat.data.size>=2**31
            or pose.velocity.shape!=(n,3) or pose.helper.gpu_normals.shape!=(n,3)
            or any(a.dtype!=cp.float64 or not a.flags.c_contiguous or a.device.id!=q.device.id for a in data)
            or any(a.dtype!=cp.int32 or not a.flags.c_contiguous or a.device.id!=q.device.id for a in (mat.indptr,mat.indices))
            or torch.cuda.is_current_stream_capturing()):
        return None
    status=cp.zeros(2,cp.uint64)
    blocks=min(1024,max((n+127)//128,(q.size+1023)//1024))
    _kernel(q.device.id)((blocks,),(128,),(np.int32(n),np.int32(m),np.int32(mat.data.size),np.int64(q.size),mat.indptr,mat.indices,mat.data,
        velocity,pose.velocity,pose.helper.gpu_normals,q,np.float64(tolerance),status))
    info=status.get()
    wall._wall_slip_fused_attempts=getattr(wall,"_wall_slip_fused_attempts",0)+1
    if info[1]:
        wall._wall_slip_full_checks=getattr(wall,"_wall_slip_full_checks",0)+1
        return None
    return float(info[:1].view(np.float64)[0]),True
