"""Decode the original DC face summary and count active eight-column groups on the GPU."""
from functools import lru_cache
from sys import float_info

import numpy as np
import torch


@lru_cache(maxsize=16)
def _kernel(device, band_only):
    import cupy as cp

    return cp.RawKernel(r"""
    extern "C" __global__ void decode(const unsigned char* a,const unsigned char* b,
        unsigned long long* result,unsigned long long* active_groups,
        long long groups,double ratio,int allow_range) {
        long long g=(long long)blockIdx.x*blockDim.x+threadIdx.x;
        unsigned bits=0;
        if(g<groups) {
            long long offset=BAND_ONLY?0:8*groups;
            bits=(~(a[offset+g]&b[offset+g]))&255u;
            if(!BAND_ONLY && allow_range && bits) {
                const float* sa=reinterpret_cast<const float*>(a);
                const float* sb=reinterpret_cast<const float*>(b);
                double al=sa[g],bl=sb[g],ah=sa[groups+g],bh=sb[groups+g];
                // torch.minimum/maximum propagate any NaN into the range test.
                double lo=fmin(al,bl), hi=fmax(ah,bh);
                if(!isnan(al) && !isnan(bl) && !isnan(ah) && !isnan(bh)
                    && lo>=1e-145 && hi<=1e145 && hi-lo<lo*ratio) bits=0;
            }
            unsigned long long flags=0;
            #pragma unroll
            for(int i=0;i<8;++i) flags|=((unsigned long long)((bits>>i)&1u))<<(8*i);
            result[g]=flags;
        }
        unsigned live=__ballot_sync(0xffffffffu,bits!=0);
        if((threadIdx.x&31)==0 && live) atomicAdd(active_groups,(unsigned long long)__popc(live));
    }""", "decode", options=("--std=c++11", "--fmad=false", f"-DBAND_ONLY={int(band_only)}"))


class DCColumnSelection:
    def __init__(self, device, band_only):
        self.decode = _kernel(device, band_only)
        self.band_only = band_only

    def __call__(self, own, other, width, safe_ratio, counter):
        import cupy as cp

        groups = (width + 7)//8
        flags = own.new_empty((groups,8),dtype=torch.bool)
        if groups:
            a, b = own.contiguous(), other.contiguous()
            # Normal packets start on an allocator-aligned address. Preserve
            # the byte order when a caller passes an unaligned subview.
            if not self.band_only:
                if a.data_ptr() & 3:
                    a=a.clone()
                if b.data_ptr() & 3:
                    b=b.clone()
            with cp.cuda.Device(own.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(own.device).cuda_stream):
                self.decode(((groups+127)//128,), (128,), (
                    np.uint64(a.data_ptr()), np.uint64(b.data_ptr()), np.uint64(flags.data_ptr()),
                    np.uint64(counter.data_ptr()), np.int64(groups), np.float64(safe_ratio),
                    np.int32(safe_ratio>=64*float_info.epsilon)))
        return flags
