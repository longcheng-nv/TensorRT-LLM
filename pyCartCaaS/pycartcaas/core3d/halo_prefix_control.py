"""Gather all remote first-frame lengths using a single GPU launch and one host wait."""
from functools import lru_cache

import cupy as cp
import numpy as np
import torch

_KERNEL=r"""
extern "C" __global__ void gather_headers(const long long* const* frames,long long* duplex,
                                          long long* host,int peers){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=peers)return;
    long long rx=frames[i][0];
    duplex[2*i+1]=rx;
    if(host){
        host[2*i]=duplex[2*i];
        host[2*i+1]=rx;
    }
}
"""
@lru_cache(maxsize=16)
def _kernel(device):
    return cp.RawKernel(_KERNEL,'gather_headers')


class PrefixHeaderBatch:
    """Preserve the device signed-length vector used by subsequent decode passes."""
    def __init__(self,codecs,counts,mode):
        if mode not in ('gather','mapped') or counts.numel()!=2*len(codecs):
            raise ValueError("Expected two persistent signed counts per encoded peer")
        self.codecs=tuple(codecs);self.counts=counts;first=self.codecs[0]
        self.device=first.device;self._stream=first._stream
        self.mode=mode;self.calls=0
        if any(c.count.data_ptr()!=counts[2*i:2*i+1].data_ptr() or
               c.peer_count.data_ptr()!=counts[2*i+1:2*i+2].data_ptr() for i,c in enumerate(codecs)):
            raise ValueError("Prefix header order differs from the routed count buffer")
        with cp.cuda.Device(self.device.index),self._stream():
            self.kernel=_kernel(self.device.index)
            self.frames=cp.asarray([c.frames[1].data_ptr() for c in self.codecs],dtype=cp.uint64)
            self.done=torch.cuda.Event()
            self.host=torch.empty(counts.shape,dtype=torch.int64,pin_memory=True)
            self.host_array=self.host.numpy()
            self.mapped_ptr=0
            if mode=='mapped':
                from cuda.bindings import driver
                status,ptr=driver.cuMemHostGetDevicePointer(self.host.data_ptr(),0)
                if status!=driver.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"Cannot map the pinned lengths on this CUDA device ({status})")
                self.mapped_ptr=int(ptr)

    def collect(self):
        n=len(self.codecs)
        with cp.cuda.Device(self.device.index),self._stream():
            self.kernel(((n+127)//128,),(128,),(self.frames,np.uint64(self.counts.data_ptr()),
                        np.uint64(self.mapped_ptr),np.int32(n)))
            if not self.mapped_ptr:self.host.copy_(self.counts,non_blocking=True)
            self.done.record(torch.cuda.current_stream(self.device))
        self.done.synchronize()
        self.calls+=1
        return self.host_array.tolist()
