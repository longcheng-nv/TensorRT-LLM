"""Copy contiguous request runs from the first SSPRK pose without sorting either pose."""
from functools import lru_cache

import numpy as np
import torch


_SOURCE=r"""
using L=long long;
__device__ int owner(const L* ends,int world,L j) {
    int lo=0,hi=world;
    while(lo<hi){int m=lo+(hi-lo)/2;if(ends[m+1]<=j)lo=m+1;else hi=m;}
    return lo;
}
__device__ unsigned key(L s) {
    return (unsigned)(s<0?~s:s)*2u+unsigned(s>=0);
}
extern "C" __global__ void locate(L n,const L* old,const L* now,
                                  int world,const L* ends,const L* rows,int* matches) {
    L j=(L)blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    int h=owner(rows,world,j);
    L first=ends[h],hi=ends[h+1],last=hi,lo=first;
    unsigned target=key(now[j]);
    while(lo<hi){L m=lo+(hi-lo)/2;if(key(old[m])<target)lo=m+1;else hi=m;}
    // Nonmonotone data may have a missed match. An explicit equality check
    // makes every accepted copy valid, and a miss always emits a literal.
    matches[j]=lo<last && old[lo]==now[j] ? int(lo-first) : -1;
}
extern "C" __global__ void marks(L n,const int* matches,const L* rows,int world,int* flags) {
    L j=(L)blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    int m=matches[j],h=owner(rows,world,j);
    flags[j+1]=m<0 || j==rows[h] || matches[j-1]<0 || ((L)matches[j-1])+1!=m;
}
extern "C" __global__ void emit(L n,const L* ids,const int* matches,const int* flags,
                            const L* prefix,const L* rows,const L* sizes,const L* offsets,
                            int world,int* output) {
    L j=(L)blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    int h=owner(rows,world,j);L row=j-rows[h],start=offsets[h];
    if(sizes[h]<0){output[start+row]=(int)ids[j];return;}
    if(!flags[j+1])return;
    L pos=start+2*(prefix[j]-prefix[rows[h]]);
    int m=matches[j];output[pos]=m<0 ? ~int(row) : int(row);
    output[pos+1]=m<0 ? int(ids[j]) : m;
}
extern "C" __global__ void expand(L n,const L* first,const L* ends,const int* wire,
                                  const L* offset,const L* rows,const L* sizes,int world,L* out) {
    L j=(L)blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    int h=owner(rows,world,j);L row=j-rows[h],start=offset[h];
    if(sizes[h]<0){out[j]=(L)wire[start+row];return;}
    L lo=0,hi=sizes[h]/2;
    while(lo+1<hi){L m=lo+(hi-lo)/2;int v=wire[start+2*m];if((v<0?~v:v)<=row)lo=m;else hi=m;}
    int tag=wire[start+2*lo],value=wire[start+2*lo+1];
    out[j]=tag<0 ? (L)value : first[ends[h]+(L)value+row-tag];
}
"""


@lru_cache(maxsize=16)
def kernels(device):
    import cupy as cp
    mod=cp.RawModule(code=_SOURCE,options=('--std=c++17',))
    return tuple(mod.get_function(k) for k in ('locate','marks','emit','expand'))


def ends(count):
    return torch.cat((count.new_zeros(1),count.cumsum(0)))


def launch(kernel,n,*args):
    if n:
        values=tuple(np.uint64(a.data_ptr()) if torch.is_tensor(a) else a for a in args)
        kernel(((n+255)//256,),(256,),(np.int64(n),*values))


def encode(first,second):
    import cupy as cp
    a,old=first[1:3];b,now=second[1:3]
    if old.numel()>2**31 or now.numel()>2**31:
        return ~b,now.to(torch.int32)
    world=np.int32(len(b));n=now.numel()
    left,right=ends(a),ends(b)
    matches=now.new_empty(n,dtype=torch.int32)
    flags=now.new_empty(n+1,dtype=torch.int32);flags[:1].zero_()
    wire=now.new_empty(n,dtype=torch.int32)
    with cp.cuda.Device(now.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(now.device).cuda_stream):
        locate,marks,emit,_=kernels(now.device.index)
        launch(locate,n,old,now,world,left,right,matches)
        launch(marks,n,matches,right,world,flags)
        prefix=flags.cumsum(0,dtype=torch.int64)
        lengths=2*(prefix[right[1:]]-prefix[right[:-1]])
        sizes=torch.where(lengths>=b,~b,lengths)
        offsets=ends(torch.where(sizes<0,~sizes,sizes))
        launch(emit,n,now,matches,flags,prefix,right,sizes,offsets,world,wire)
    # The count exchange obtains the used prefix for every peer.
    return sizes,wire


def decode(first,incoming_first,wire,signed_lengths,incoming_second):
    import cupy as cp
    device=first.device
    a,b,sizes=(torch.as_tensor(v,dtype=torch.int64,device=device)
               for v in (incoming_first,incoming_second,signed_lengths))
    out=first.new_empty(sum(incoming_second))
    with cp.cuda.Device(device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream):
        _,_,_,expand=kernels(device.index)
        launch(expand,out.numel(),first,ends(a),wire,ends(torch.where(sizes<0,~sizes,sizes)),
               ends(b),sizes,np.int32(len(a)),out)
    return out
