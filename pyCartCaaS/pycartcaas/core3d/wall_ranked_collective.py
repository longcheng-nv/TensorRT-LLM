"""One NCCL SUM for wall loads and losslessly represented rank-local extrema."""
from functools import lru_cache

import numpy as np
import torch
import torch.distributed as dist


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    m=cp.RawModule(code=r"""
    extern "C" __global__ void pack(const double* sums,int n,const double* maxima,int f,
                                     int rank,int world,double* wire) {
        int j=blockIdx.x*blockDim.x+threadIdx.x;
        if(j<n){wire[j]=sums[j];return;}
        if(j==n){
            bool bad=false;
            for(int i=0;i<n;++i)bad|=!(fabs(sums[i])<1.e300/world);
            wire[j]=bad?1.:0.;
            return;
        }
        int w=f+(f+3)/4,k=j-n-1;
        if(k>=w*world)return;
        if(k/w!=rank){wire[j]=0.;return;}
        int i=k%w;
        if(i<f) {
            unsigned long long bits=__double_as_longlong(maxima[i]);
            wire[j]=double(bits&0xfffffffffffffULL);
        } else {
            int start=4*(i-f);
            unsigned long long upper=0;
            for(int t=0;t<4 && start+t<f;++t)
                upper|=((unsigned long long)__double_as_longlong(maxima[start+t])>>52)<<(12*t);
            wire[j]=double(upper);
        }
    }
    extern "C" __global__ void unpack(const double* wire,int n,int f,int world,double* out) {
        int j=blockIdx.x*blockDim.x+threadIdx.x;
        if(j>=n+f)return;
        const double missing=__longlong_as_double(0x7ff8000000000000ULL);
        if(wire[n]!=0.){out[j]=missing;return;}
        if(j<n){out[j]=wire[j];return;}
        int i=j-n,w=f+(f+3)/4;
        double top=-__longlong_as_double(0x7ff0000000000000ULL);
        bool nan=false,plus_zero=false,minus_zero=false;
        for(int r=0;r<world;++r){
            const double* lanes=wire+n+1+(long long)r*w;
            unsigned long long low=(unsigned long long)lanes[i];
            unsigned long long high=((unsigned long long)lanes[f+i/4]>>(12*(i&3)))&0xfffULL;
            double v=__longlong_as_double((high<<52)|low);
            nan|=isnan(v);
            plus_zero|=(v==0. && !(high&0x800));
            minus_zero|=(v==0. && (high&0x800));
            top=fmax(top,v);
        }
        out[j]=nan || (top==0. && plus_zero && minus_zero) ? missing : top;
    }
    """,options=("--std=c++17","--fmad=false"))
    return m.get_function("pack"),m.get_function("unpack")


class RankedWallCollective:
    def __init__(self,group,world):
        self.group,self.world,self.rank=group,world,dist.get_rank(group)
        self.storage={}
        self.calls=0

    def result(self,sums,maxima):
        import cupy as cp
        n,f=sums.numel(),maxima.numel()
        key=(n,f,sums.device)
        if key not in self.storage:
            self.storage[key]=(sums.new_empty(n+1+self.world*(f+(f+3)//4)),sums.new_empty(n+f))
        wire,out=self.storage[key]
        pack,unpack=_kernels(sums.device.index)
        stream=cp.cuda.ExternalStream(torch.cuda.current_stream(sums.device).cuda_stream)
        with stream:
            pack(((wire.numel()+127)//128,),(128,),(np.uint64(sums.data_ptr()),np.int32(n),np.uint64(maxima.data_ptr()),
                 np.int32(f),np.int32(self.rank),np.int32(self.world),np.uint64(wire.data_ptr())))
        dist.all_reduce(wire,group=self.group)
        with stream:
            unpack(((n+f+63)//64,),(64,),(np.uint64(wire.data_ptr()),np.int32(n),np.int32(f),np.int32(self.world),
                   np.uint64(out.data_ptr())))
        self.calls+=1
        values=out.cpu().numpy()
        if np.isnan(values).any():
            from .wall_mixed_collective import native_wall_reductions
            return native_wall_reductions(self.group,sums,maxima)
        return values
