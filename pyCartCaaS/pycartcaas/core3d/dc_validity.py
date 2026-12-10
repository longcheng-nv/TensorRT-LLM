"""Carry a sufficient physical-state certificate through the three native DC updates."""
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    from .brick_dc import _SOURCE
    from .wall_validity_proof import CLEAN_STATE

    module = cp.RawModule(code=_SOURCE+CLEAN_STATE+r"""
    extern "C" __global__ void initial_checked(const double* q,double* p,Index n,double gm,int* bad) {
        Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
        bool clean=true;
        if(i<n){
            double r=q[i],x=q[n+i],y=q[2*n+i],z=q[3*n+i],e=q[4*n+i];
            p[i]=pressure(r,x,y,z,e,gm);
            clean=sufficient_state(r,x,y,z,e);
        }
        if(!__all_sync(0xffffffffu,clean) && !(threadIdx.x&31)) atomicExch(bad,1);
    }
    extern "C" __global__ void commit_checked(double* q,double* p,const double* next,
        const unsigned char* active,Index n,double gm,int update_p,int* bad) {
        Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
        bool clean=true;
        if(i<n && active[i]){
            double a[5];
            #pragma unroll
            for(int v=0;v<5;++v){a[v]=next[v*n+i];q[v*n+i]=a[v];}
            if(update_p)p[i]=pressure(a[0],a[1],a[2],a[3],a[4],gm);
            clean=sufficient_state(a[0],a[1],a[2],a[3],a[4]);
        }
        if(!__all_sync(0xffffffffu,clean) && !(threadIdx.x&31)) atomicExch(bad,1);
    }
    """, options=("--std=c++17","--fmad=false"))
    return module.get_function("initial_checked"),module.get_function("commit_checked")


class DCValidity:
    def __init__(self,device):
        self.initial,self.commit = _kernels(device.index)
        self.output=None
        self.uncertain=None
        self.completed=0

    def start(self,cp,q,p,n,gamma):
        self.output=None
        self.uncertain=torch.zeros(1,dtype=torch.int32,device=q.device)
        self.initial(((n+255)//256,),(256,),(
            cp.from_dlpack(q),cp.from_dlpack(p),np.int64(n),np.float64(gamma-1),
            np.uint64(self.uncertain.data_ptr())))

    def finish(self,q):
        self.output=q
        self.completed+=1

    def take(self,q):
        flag=self.uncertain if self.output is q else None
        self.clear()
        return flag

    def clear(self):
        self.uncertain=self.output=None
