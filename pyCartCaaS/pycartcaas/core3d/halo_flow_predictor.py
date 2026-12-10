"""An exact-word codec can predict transverse momenta from the last shared interface.

The materialized estimate never modifies the previous absolute state and may
be replaced by any inaccurate finite prediction without changing the word
reconstructed from the encoded integer residual. A communicating pair must
use the same mesh, inputs, timestep and explicit round-to-nearest operations.
"""
from functools import lru_cache
import numpy as np
import cupy as cp
import torch

_SRC=r"""
using U=unsigned long long;
__device__ double sample(const U* own,const U* other,int direction,int z,int nz,
                         int cells,int plane,int xy,int component,int other_start){
    if(direction==1 && z>=nz)
        return __longlong_as_double(other[other_start+component*cells+(z-nz)*plane+xy]);
    if(direction==-1 && z<0)
        return __longlong_as_double(other[other_start+component*cells+(nz+z)*plane+xy]);
    return __longlong_as_double(own[component*cells+min(nz-1,max(0,z))*plane+xy]);
}
extern "C" __global__ void estimate(int n,int first,int other_first,int nx,int ny,int nz,
            int direction,int phase,double dt,const double* dt_ptr,double velocity,const double* hz,
            const U* previous,const U* opposite,const U* initial,U* next){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int plane=nx*ny,cells=plane*nz,j=i-first;
    if(j<cells||j>=3*cells){next[i]=previous[i];return;}
    int component=j/cells,idx=j-component*cells,z=idx/plane,xy=idx-z*plane;
    const U* own=previous+first;
    const double c[3]={0.770882380518225552,-0.166705904414580469,0.02084314277031176};
    double sum=0;
    #pragma unroll
    for(int k=1;k<=3;++k){
        double right=sample(own,opposite,direction,z+k,nz,cells,plane,xy,component,other_first);
        double left=sample(own,opposite,direction,z-k,nz,cells,plane,xy,component,other_first);
        sum=__dadd_rn(sum,__dmul_rn(c[k-1],__dsub_rn(right,left)));
    }
    double rate=-__dmul_rn(velocity,__ddiv_rn(sum,hz[z]));
    double euler=__dadd_rn(__longlong_as_double(own[j]),__dmul_rn(dt_ptr?*dt_ptr:dt,rate));
    double y=phase==1?euler:__dadd_rn(__dmul_rn(.75,__longlong_as_double(initial[i])),__dmul_rn(.25,euler));
    next[i]=__double_as_longlong(y);
}
"""


@lru_cache(maxsize=16)
def _kernel(device):
    return cp.RawModule(code=_SRC,options=('--std=c++11',)).get_function('estimate')


class SharedFaceAdvection:
    """One primary block within an already ordered, possibly padded directed packet."""
    def __init__(self, like, first, opposite_first, shape_xyz, direction_z, spacing_z, velocity):
        nx,ny,nz=map(int,shape_xyz)
        if min(nx,ny,nz)<1 or direction_z not in (-1,0,1) or (direction_z and nz!=6):
            raise ValueError("The axial primary must contain six shared z planes")
        if like.dtype!=torch.float64 or like.ndim!=1 or like.device.type!='cuda' or first<0 or opposite_first<0:
            raise ValueError("Expected one floating point CUDA packet and nonnegative component offsets")
        if first+5*nx*ny*nz>like.numel():
            raise ValueError("The primary lies outside the historical packet")
        hz=np.asarray(spacing_z,np.float64)
        if hz.shape!=(nz,) or not np.all((hz>0.)&np.isfinite(hz)) or not np.isfinite(velocity):
            raise ValueError("Each primary z plane needs its finite positive metric spacing")
        self.device=like.device
        self.base=tuple(np.int32(v) for v in (like.numel(),first,opposite_first,nx,ny,nz,direction_z))
        self.words=like.numel()
        self.opposite_required=opposite_first+5*nx*ny*nz if direction_z else 0
        self.grid=((self.words+255)//256,)
        with cp.cuda.Device(self.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.hz=cp.asarray(hz)
            self.velocity=np.float64(velocity)
            self.kernel=_kernel(self.device.index)

    def predict(self,previous,opposite,initial,output,phase,dt):
        if phase not in (1,2):raise ValueError("A previous physical RK frame is required")
        if any(x.dtype!=cp.uint64 or x.ndim!=1 or not x.flags.c_contiguous or
               x.device.id!=self.device.index for x in (previous,opposite,initial,output)):
            raise ValueError("Historical faces must be contiguous unsigned 64-bit words on one device")
        if min(previous.size,initial.size,output.size)<self.words or opposite.size<self.opposite_required:
            raise ValueError("Historical interface words are incomplete")
        target=output.data.ptr
        if any(a.data.ptr <= target+self.words*8-1 and target<a.data.ptr+a.nbytes
               for a in (previous,opposite,initial)):
            raise ValueError("Predicted output must not overwrite either absolute history")
        if isinstance(dt,torch.Tensor):
            if dt.device!=self.device or dt.numel()!=1 or dt.dtype!=torch.float64:
                raise ValueError("RK timestep must be one CUDA FP64 scalar")
            constant,pointer=0.,dt.data_ptr()
        else:
            constant,pointer=float(dt),0
        with cp.cuda.Device(self.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.kernel(self.grid,(256,),(*self.base,np.int32(phase),np.float64(constant),np.uint64(pointer),self.velocity,self.hz,
                                         previous,opposite,initial,output))
