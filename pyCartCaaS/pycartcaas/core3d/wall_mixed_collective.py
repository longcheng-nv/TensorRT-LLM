"""Collect the additive wall loads and maximum diagnostics in one small rank packet."""
from functools import lru_cache

import numpy as np
import torch
import torch.distributed as dist


@lru_cache(maxsize=16)
def _fold(device):
    import cupy as cp
    return cp.RawKernel(r"""
        extern "C" __global__ void fold(const double* records,int ranks,int loads,int columns,double* out) {
            int j=blockIdx.x*blockDim.x+threadIdx.x;
            if(j>=columns)return;
            double total=records[j];
            bool ordinary=j<loads ? fabs(total)<1.e300/ranks : !isnan(total);
            for(int i=1;i<ranks;++i){
                double x=records[(long long)i*columns+j];
                ordinary=ordinary && (j<loads ? fabs(x)<1.e300/ranks : !isnan(x));
                total=j<loads ? total+x : fmax(total,x);
            }
            out[j]=ordinary ? total : __longlong_as_double(0x7ff8000000000000ULL);
        }
    ""","fold",options=("--std=c++17","--fmad=false"))


class WallMixedCollective:
    def __init__(self, group, world):
        self.group,self.world=group,world
        self.storage={}
        self.calls=0

    def result(self, sums, maxima):
        import cupy as cp
        cols=sums.numel()+maxima.numel()
        key=(cols,sums.device)
        if key not in self.storage:
            packet=sums.new_empty(cols)
            gathered=sums.new_empty(cols*self.world)
            result=sums.new_empty(cols)
            self.storage[key]=(packet,gathered,result)
        packet,gathered,result=self.storage[key]
        torch.cat((sums,maxima),out=packet)
        dist.all_gather_into_tensor(gathered,packet,group=self.group)
        with cp.cuda.ExternalStream(torch.cuda.current_stream(sums.device).cuda_stream):
            _fold(sums.device.index)(((cols+63)//64,),(64,),(
                np.uint64(gathered.data_ptr()),np.int32(self.world),np.int32(sums.numel()),
                np.int32(cols),np.uint64(result.data_ptr())))
        self.calls+=1
        values=result.cpu().numpy()
        if np.isnan(values).any():
            # Preserve the backend's original exceptional-value semantics and
            # its reduction order for sums that could overflow on a partial tree.
            return native_wall_reductions(self.group,sums,maxima)
        return values


def native_wall_reductions(group,sums,maxima):
    a,b=sums.clone(),maxima.clone()
    ra=dist.all_reduce(a,group=group,async_op=True)
    rb=dist.all_reduce(b,op=dist.ReduceOp.MAX,group=group,async_op=True)
    ra.wait()
    rb.wait()
    return torch.cat((a,b)).cpu().numpy()
