"""Overlap a sufficient physical-state certificate with the sparse wall exchange."""
from functools import lru_cache

import numpy as np
import torch


CLEAN_STATE = r"""
__device__ bool sufficient_state(double rho,double x,double y,double z,double e) {
    return rho>=0x1p-30 && rho<=0x1p30 && e>=0x1p-30 && e<=0x1p30 &&
                  (2.*rho*e)>(1.+0x1p-36)*(x*x+y*y+z*z);
}
"""


@lru_cache(maxsize=16)
def _kernel(device):
    import cupy as cp
    return cp.RawKernel(CLEAN_STATE+r"""
    extern "C" __global__ void certify(const double* q,long long n,int ny,int nx,long long cs,
         long long zs,long long ys,long long xs,const long long* iz,const long long* iy,
         const long long* ix,int* uncertain) {
        bool clean=true;
        for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long long)blockDim.x*gridDim.x) {
            long long offset;
            if(ix) offset=iz[i]*zs+iy[i]*ys+ix[i]*xs;
            else if(xs==1 && ys==nx && zs==(long long)nx*ny) offset=i;
            else offset=i%nx*xs+(i/nx%ny)*ys+(i/((long long)nx*ny))*zs;
            const double* cell=q+offset;
            double rho=cell[0],x=cell[cs],y=cell[2*cs],z=cell[3*cs],e=cell[4*cs];
            // Power-of-two bounds exclude overflow, underflow and nonfinite
            // density/energy. A 2^-36 margin dominates FP64 reassociation
            // in m·(m/rho). Any uncertain input uses the original predicate.
            clean=clean && sufficient_state(rho,x,y,z,e);
        }
        if(!__all_sync(0xffffffffu,clean) && !(threadIdx.x&31)) atomicExch(uncertain,1);
    }""",'certify',options=('--std=c++17',))


class WallValidityProof:
    def __init__(self,device):
        self.stream=torch.cuda.Stream(device=device)
        self.complete=torch.cuda.Event()
        self.q=self.indices=self.uncertain=None
        self.scans=self.sparse_rows=self.fallbacks=self.reused_dc_scans=0
        self.dc_source=self.rim_reference=None

    def _scan(self,q,indices=None):
        import cupy as cp
        n=q[0].numel() if indices is None else indices[0].numel()
        if not n:
            return
        ptrs=(0,0,0) if indices is None else tuple(x.data_ptr() for x in indices)
        with cp.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
            _kernel(q.device.index)((min(4096,(n+255)//256),),(256,),(
                np.uint64(q.data_ptr()),np.int64(n),np.int32(q.shape[-2]),np.int32(q.shape[-1]),
                *map(np.int64,q.stride()),*map(np.uint64,ptrs),np.uint64(self.uncertain.data_ptr())))

    def begin(self,q):
        self.clear()
        self.q=q
        current=torch.cuda.current_stream(q.device)
        if self.dc_source is not None:
            flag=self.dc_source.take(q)
            if flag is not None:
                self.uncertain=flag
                self.complete.record(current)
                self.reused_dc_scans+=1
                return
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.uncertain=torch.zeros(1,device=q.device,dtype=torch.int32)
            self._scan(q)
            self.complete.record(self.stream)
        self.scans+=1

    def before_write(self,indices):
        if self.q is not None:
            torch.cuda.current_stream(self.q.device).wait_event(self.complete)
            self.indices=indices

    def result(self,q):
        if self.q is not q or self.indices is None:
            self.clear()
            return None
        self._scan(q,self.indices)
        if self.rim_reference is not None:
            self._scan(self.rim_reference)
        self.sparse_rows+=self.indices[0].numel()
        valid=(self.uncertain==0).reshape(())
        self.uncertain.record_stream(torch.cuda.current_stream(q.device))
        self.q=self.indices=self.uncertain=None
        return valid

    def clear(self):
        if self.q is not None:
            torch.cuda.current_stream(self.q.device).wait_stream(self.stream)
            self.q.record_stream(self.stream)
        self.q=self.indices=self.uncertain=None
