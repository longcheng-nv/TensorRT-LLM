"""Recover the wall's conservative energy increment at the volume owner."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def _scatter_kernel(device, increments=False):
    import cupy as cp

    return cp.RawKernel(r"""
    extern "C" __global__ void scatter_momentum(
        long long n, double* q, const double* momentum, const long long* z,
        const long long* y, const long long* x, long long component_stride,
        long long zs, long long ys, long long xs
        #if INCREMENTS
        ,int* invalid_energy
        #endif
        ) {
        long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=n) return;
        double* cell=q+z[i]*zs+y[i]*ys+x[i]*xs;
        double work=0.;
        #pragma unroll
        for(int k=0;k<3;++k) {
            double* address=cell+(k+1)*component_stride;
            double previous=*address, next=momentum[i*3+k];
            #if INCREMENTS
            next+=previous;
            #endif
            work+=(next-previous)*(.5*next+.5*previous);
            *address=next;
        }
        cell[4*component_stride]+=work/cell[0];
        #if INCREMENTS
        if(!isfinite(cell[4*component_stride])) atomicExch(invalid_energy,1);
        #endif
    }""", "scatter_momentum",options=(("-DINCREMENTS=1","--fmad=false") if increments else ("-DINCREMENTS=0",)))


def scatter_momentum(q, indices, momentum, *, invalid_energy=None):
    """Both wall impulses preserve internal energy at fixed density.

    The shear work and normal work telescope to (|m_new|²-|m_old|²)/(2ρ).
    Evaluate the factored difference to retain small impulses. Surface owners
    still compute their original intermediate energies, forces and work.
    The trace path supplies momentum increments and a device energy-status word.
    """
    if not momentum.numel():
        return
    import cupy as cp
    import torch

    if momentum.shape != (indices[0].numel(),3) or not momentum.is_contiguous():
        raise ValueError("Expected three contiguous momenta per writable wall cell")
    with cp.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
        _scatter_kernel(q.device.index,invalid_energy is not None)(((len(momentum)+255)//256,), (256,),
            (np.int64(len(momentum)),np.uint64(q.data_ptr()),np.uint64(momentum.data_ptr()),
             *(np.uint64(i.data_ptr()) for i in indices),*map(np.int64,q.stride()),
             *((invalid_energy,) if invalid_energy is not None else ())))
