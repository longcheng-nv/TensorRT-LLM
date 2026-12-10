"""Gather the ten transmitted conservative rows and the outer pressure into one FP64 packet."""
from functools import lru_cache

import numpy as np
import torch

from .brick_dc import _SOURCE


@lru_cache(maxsize=16)
def _kernel(device, unit_density):
    import cupy as cp

    source = _SOURCE + r"""
    extern "C" __global__ void gather_columns(const double* face, const Index* ids,
        double* packet, Index count, Index sf, Index sp, Index sc, Index si,
        int first, int outer, double gm) {
        const Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x;
        if (i >= count) return;
        const double* column = face + ids[i*si]*sc;
        double far[5];
        #pragma unroll
        for (int f=0; f<5; ++f) {
            const double* base = column + f*sf;
            packet[(2*f)*count+i] = base[first*sp];
            packet[(2*f+1)*count+i] = base[(first+1)*sp];
            far[f] = base[outer*sp];
        }
        packet[10*count+i] = pressure(far[0],far[1],far[2],far[3],far[4],gm);
    }
    """
    return cp.RawKernel(source, "gather_columns", options=(
        "--std=c++11", "--fmad=false", f"-DUNIT_DENSITY={int(unit_density)}"))


class DCColumnPayload:
    def __init__(self, device, unit_density):
        self.pack = _kernel(device, unit_density)

    def __call__(self, face, indices, side, gamma):
        import cupy as cp

        count = indices.numel()
        packet = face.new_empty((11, count))
        if count:
            with cp.cuda.Device(face.device.index), cp.cuda.ExternalStream(torch.cuda.current_stream(face.device).cuda_stream):
                self.pack(((count+255)//256,), (256,), (
                    np.uint64(face.data_ptr()), np.uint64(indices.data_ptr()), np.uint64(packet.data_ptr()),
                    np.int64(count), *map(np.int64, face.stride()), np.int64(indices.stride(0)),
                    np.int32(side>0), np.int32(2 if side<0 else 0), np.float64(gamma-1)))
        return packet
