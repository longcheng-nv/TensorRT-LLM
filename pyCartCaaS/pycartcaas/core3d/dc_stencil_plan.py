"""Build next-face Manhattan forecasts and stable packet offsets before their next consumer."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch


_SOURCE=r"""
using Byte=unsigned char;
using Index=long long;
extern "C" __global__ void seed_mask(const Index* ids,const Byte* tx0,const Byte* tx1,
    const Byte* rx0,const Byte* rx1,int n,Byte* image){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)image[ids[i]]=1u|(unsigned(tx0[i])<<1)|(unsigned(tx1[i])<<2)|
                             (unsigned(rx0[i])<<3)|(unsigned(rx1[i])<<4);
}
extern "C" __global__ void expand_count(const Byte* image,int h,int w,int radius,int groups,
    Byte* masks,int* totals){
    int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31,g=i>>5;
    int n=h*w,v=0;
    if(i<n){
        int y=i/w,x=i%w;
        for(int dy=-radius;dy<=radius;dy++){
            int py=y+dy;if(py<0||py>=h)continue;
            int dx=radius-abs(dy),lo=max(0,x-dx),hi=min(w-1,x+dx);
            for(int px=lo;px<=hi;px++)v|=image[py*w+px];
        }
    }
    #pragma unroll
    for(int k=0;k<5;k++){
        bool keep=(v&(1u<<k))!=0;
        if(i<n)masks[Index(k)*n+i]=Byte(keep);
        unsigned ballot=__ballot_sync(0xffffffffu,keep);
        if(!lane&&g<groups)totals[Index(k)*groups+g]=__popc(ballot);
    }
}
extern "C" __global__ void scatter_slots(const Byte* masks,const int* inclusive,int n,int groups,Index* slots){
    int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31,g=i>>5,selected=0;
    unsigned lower=(1u<<lane)-1u;
    #pragma unroll
    for(int k=0;k<5;k++){
        bool keep=i<n&&masks[Index(k)*n+i];
        unsigned ballot=__ballot_sync(0xffffffffu,keep);
        if(keep){
            int base=(g?inclusive[Index(k)*groups+g-1]:0);
            int pos=base+__popc(ballot&lower);
            if(!k)selected=pos;
            slots[Index(k)*n+pos]=k?selected:i;
        }
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    m=cp.RawModule(code=_SOURCE,options=('--std=c++11',))
    return tuple(m.get_function(f) for f in ('seed_mask','expand_count','scatter_slots'))


@dataclass
class PreparedStencilSurface:
    selected: torch.Tensor
    tx: tuple
    rx: tuple
    slots: torch.Tensor
    counts: torch.Tensor
    done: torch.cuda.Event

    def read(self):
        ready=self.done.query()
        if not ready:self.done.synchronize()
        n=self.counts.tolist()
        entries=tuple(row[:count] for row,count in zip(self.slots,n))
        return entries[0],entries[1:3],entries[3:5],ready


def prepare(ids,tx,rx,shape,radius):
    import cupy as cp
    height,width=shape;n=height*width;count=ids.numel();groups=(n+31)//32
    src=ids.new_zeros(n,dtype=torch.uint8)
    masks=ids.new_empty((5,n),dtype=torch.bool)
    counts=ids.new_empty((5,groups),dtype=torch.int32)
    slots=ids.new_empty((5,n))
    host=torch.empty(5,dtype=torch.int32,pin_memory=True)
    ptr=lambda x:np.uint64(x.data_ptr())
    device=ids.device
    with cp.cuda.Device(device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream):
        seed,expand,scatter=_kernels(device.index)
        if count:
            seed(((count+127)//128,),(128,),(ptr(ids),*map(ptr,(*tx,*rx)),np.int32(count),ptr(src)))
        expand(((n+127)//128,),(128,),(ptr(src),np.int32(height),np.int32(width),np.int32(radius),np.int32(groups),ptr(masks),ptr(counts)))
        inclusive=torch.cumsum(counts,dim=1,dtype=torch.int32)
        scatter(((n+127)//128,),(128,),(ptr(masks),ptr(inclusive),np.int32(n),np.int32(groups),ptr(slots)))
        host.copy_(inclusive[:,-1].contiguous(),non_blocking=True)
        done=torch.cuda.Event();done.record()
    return PreparedStencilSurface(masks[0],(masks[1],masks[2]),(masks[3],masks[4]),slots,host,done)
