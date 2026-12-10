"""Warp-local reversible integer prediction and bit transposition for FP64 faces."""

from functools import lru_cache

import numpy as np


_SOURCE = r"""
using Word = unsigned long long;
using Mask = unsigned int;
constexpr Word sign = 1ull << 63;
constexpr int warps_per_tile = 32;
constexpr unsigned warp_mask = 0xffffffffu;

__device__ Word ordered(Word w) { return w & sign ? ~w : w ^ sign; }
__device__ Word original(Word k) { return k & sign ? k ^ sign : ~k; }

extern "C" __global__ void temporal(int n, const Word* input, const Word* history, Word* residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Word diff = ordered(input[i]) - ordered(history[i]);
        residual[i] = (diff << 1) ^ (0ull - (diff >> 63));
    }
}

extern "C" __global__ void restore_temporal(int n, const Word* residual, Word* history, Word* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Word z = residual[i];
        Word value = original(ordered(history[i]) + ((z >> 1) ^ (0ull - (z & 1ull))));
        output[i] = history[i] = value;
    }
}

// Transpose 1024 words at a time so the entropy encoder sees like-significance
// bits together. All 32 lanes participate, including in a partially full tail.
extern "C" __global__ void predict(int n, const Word* input, const Word* history,
                                    Mask* planes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = i & 31, warp = (i >> 5) & 31;
    const int tile = i >> 10;
    Word delta = i < n ? ordered(input[i]) - ordered(history[i]) : 0;
    Word diff = delta;
#if SPATIAL_DIFFERENCE
    Word prev = __shfl_up_sync(warp_mask, delta, 1);
    if (lane) diff -= prev;
#endif
    Word z = (diff << 1) ^ (0ull - (diff >> 63));
    Mask lo = 0, hi = 0;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        Mask a = __ballot_sync(warp_mask, (z >> b) & 1ull);
        Mask c = __ballot_sync(warp_mask, (z >> (b+32)) & 1ull);
        if (lane == b) { lo = a; hi = c; }
    }
    Mask* dst = planes + tile * 64 * warps_per_tile + warp;
    dst[lane * warps_per_tile] = lo;
    dst[(lane + 32) * warps_per_tile] = hi;
}

extern "C" __global__ void restore(int n, const Mask* planes, Word* history, Word* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = i & 31, warp = (i >> 5) & 31;
    const Mask* src = planes + (i >> 10) * 64 * warps_per_tile + warp;
    const Mask lo = src[lane * warps_per_tile], hi = src[(lane + 32) * warps_per_tile];
    Word z = 0;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        z |= Word((__shfl_sync(warp_mask, lo, b) >> lane) & 1u) << b;
        z |= Word((__shfl_sync(warp_mask, hi, b) >> lane) & 1u) << (b + 32);
    }
    Word delta = (z >> 1) ^ (0ull - (z & 1ull));
#if SPATIAL_DIFFERENCE
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        Word v = __shfl_up_sync(warp_mask, delta, s);
        if (lane >= s) delta += v;
    }
#endif
    if (i < n) {
        Word value = original(ordered(history[i]) + delta);
        output[i] = history[i] = value;
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device, bitshuffle, spatial_difference):
    import cupy as cp

    module = cp.RawModule(
        code=_SOURCE,
        options=("--std=c++11", f"-DSPATIAL_DIFFERENCE={int(spatial_difference)}"),
    )
    names = ("predict", "restore") if bitshuffle else ("temporal", "restore_temporal")
    return tuple(module.get_function(name) for name in names)


class WordPredictor:
    """Separate exact histories for the send and receive direction of one rank face."""

    def __init__(self, cp, words, *, bitshuffle=True, spatial_difference=True, receive_history=None):
        self.words = np.int32(words)
        self.tiles = (words + 1023) // 1024
        self.grid = (self.tiles * 8 if bitshuffle else (words + 127) // 128,)
        self.planes = cp.empty(
            self.tiles * 8192 if bitshuffle else words * 8, dtype=cp.uint8
        )
        self.tx_history = cp.zeros(words, dtype=cp.uint64)
        self.rx_history = receive_history
        if receive_history is None:
            self.rx_history = cp.zeros_like(self.tx_history)
        else:
            # The routed codec has exclusive ownership of this fresh absolute
            # buffer. A separate wire allocation stages every incoming frame.
            self.rx_history.fill(0)
        self.encode_kernel, self.decode_kernel = _kernels(
            self.planes.device.id, bitshuffle, spatial_difference
        )

    def predict(self, source):
        self.encode_kernel(
            self.grid, (128,), (self.words, source, self.tx_history, self.planes)
        )

    def restore(self, target):
        self.decode_kernel(
            self.grid, (128,), (self.words, self.planes, self.rx_history, target)
        )
