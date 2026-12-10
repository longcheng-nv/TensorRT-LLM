"""Lossless FP64 halo packets. Each warp stores the byte planes that vary in 128 words."""

from functools import lru_cache

import numpy as np
import torch

_SOURCE = r"""
typedef unsigned long long U;
constexpr int tile = 128;
__device__ int mask_for(U diff) {
    int mask = 0;
    #pragma unroll
    for (int i=0; i<8; ++i) mask |= int((diff >> (8*i)) & 255ull ? 1 : 0) << i;
    return mask;
}
extern "C" __global__ void sizes(int n, const U* words, int* sizes, unsigned char* masks) {
    int lane=threadIdx.x%32, id=(blockIdx.x*blockDim.x+threadIdx.x)/32, start=id*tile;
    if (start>=n) return;
    U ref=words[start], diff=0;
    for (int i=lane; i<min(tile,n-start); i+=32) diff |= words[start+i]^ref;
    for (int d=16; d; d/=2) diff |= __shfl_xor_sync(0xffffffffu,diff,d);
    if (lane==0) {
        int mask=mask_for(diff), length=min(tile,n-start);
        masks[id]=mask;
        sizes[id+1]=1+(mask==255 ? 0:8)+length*__popc(mask);
    }
}
extern "C" __global__ void pack(int n, const U* words, const int* offsets,
                                 const unsigned char* masks, unsigned char* payload) {
    int lane=threadIdx.x%32, id=(blockIdx.x*blockDim.x+threadIdx.x)/32, start=id*tile;
    if (start>=n) return;
    int length=min(tile,n-start), mask=masks[id];
    unsigned char* ptr=payload+offsets[id];
    if (!lane) ptr[0]=mask;
    U ref=words[start];
    if (mask!=255 && lane<8) ptr[1+lane]=ref>>(8*lane);
    ptr+=1+(mask==255 ? 0:8);
    for (int i=lane; i<length; i+=32) {
        U word=words[start+i];
        int k=0;
        #pragma unroll
        for(int b=0;b<8;++b) if(mask & (1<<b)) ptr[(k++)*length+i]=word>>(8*b);
    }
}
extern "C" __global__ void unpack(int n, const int* offsets, const unsigned char* payload, U* words) {
    int lane=threadIdx.x%32, id=(blockIdx.x*blockDim.x+threadIdx.x)/32, start=id*tile;
    if (start>=n) return;
    int length=min(tile,n-start);
    const unsigned char* ptr=payload+offsets[id];
    int mask=ptr[0]; U ref=0;
    if (mask!=255) for(int b=0;b<8;++b) ref |= U(ptr[1+b])<<(8*b);
    ptr+=1+(mask==255 ? 0:8);
    for(int i=lane;i<length;i+=32) {
        U word=ref;
        int k=0;
        #pragma unroll
        for(int b=0;b<8;++b) if(mask & (1<<b)) {
            word=(word & ~(255ull<<(8*b))) | (U(ptr[(k++)*length+i])<<(8*b));
        }
        words[start+i]=word;
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp

    module = cp.RawModule(code=_SOURCE, options=("--std=c++11",))
    return tuple(module.get_function(name) for name in ("sizes", "pack", "unpack"))


class LosslessFace:
    """Persistent send/receive storage. Negative byte count denotes the original FP64 bytes."""

    def __init__(self, send, receive):
        if (
            send.dtype != torch.float64
            or send.device.type != "cuda"
            or not send.is_contiguous()
        ):
            raise ValueError(
                "Lossless halo exchange requires a contiguous FP64 CUDA face"
            )
        import cupy as cp

        self.cp, self.device, self.n = cp, send.device, send.numel()
        if 8 * self.n >= 2**31:
            raise ValueError("Lossless halo packets require less than 2 GiB per face")
        self.tiles = (self.n + 127) // 128
        self.grid = ((self.tiles + 3) // 4,)
        self.send_raw = send.view(torch.uint8).reshape(-1)
        self.recv_raw = receive.view(torch.uint8).reshape(-1)
        self.tx = torch.empty_like(self.send_raw)
        self.rx = torch.empty_like(self.recv_raw)
        self.header = (self.tiles + 1) * 4
        self.mask = cp.empty(self.tiles, cp.uint8)
        self.offsets = cp.empty(self.tiles + 1, cp.int32)
        self.offsets[0] = 0
        self.count = torch.empty(1, dtype=torch.int64, device=self.device)
        self.peer_count = torch.empty_like(self.count)
        self.kernels = _kernels(self.device.index)

    def measure(self):
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.kernels[0](
                self.grid,
                (128,),
                (
                    np.int32(self.n),
                    cp.from_dlpack(self.send_raw),
                    self.offsets,
                    self.mask,
                ),
            )
            cp.cumsum(self.offsets, dtype=cp.int32, out=self.offsets)
            size = self.header + self.offsets[-1:].astype(cp.int64)
            # For poorly compressible faces send their original bytes directly.
            self.count.copy_(
                torch.from_dlpack(
                    cp.where(
                        size < 0.93 * len(self.send_raw), size, -len(self.send_raw)
                    )
                )
            )

    def pack(self, size):
        if size < 0:
            return self.send_raw
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            data = cp.from_dlpack(self.tx)
            data[: self.header].view(cp.int32)[:] = self.offsets
            self.kernels[1](
                self.grid,
                (128,),
                (
                    np.int32(self.n),
                    cp.from_dlpack(self.send_raw),
                    self.offsets,
                    self.mask,
                    data[self.header :],
                ),
            )
        return self.tx[:size]

    def receive(self, size):
        return self.recv_raw if size < 0 else self.rx[:size]

    def unpack(self, size):
        if size < 0:
            return
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            data = cp.from_dlpack(self.rx)
            self.kernels[2](
                self.grid,
                (128,),
                (
                    np.int32(self.n),
                    data[: self.header].view(cp.int32),
                    data[self.header :],
                    cp.from_dlpack(self.recv_raw),
                ),
            )
