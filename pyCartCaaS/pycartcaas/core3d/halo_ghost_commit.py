"""Publish validated absolute receive words and their Cartesian ghost slices together."""

from functools import lru_cache
import torch


def ghost_commit_rows(receive, parts):
    """Describe disjoint packed records in receive order plus any codec-only tail."""
    if receive.dtype != torch.float64 or receive.ndim != 1 or not receive.is_contiguous():
        raise ValueError("Ghost commit requires a flat FP64 receive allocation")
    rows = []
    blocks = offset = 0
    for view, packed in parts:
        if (view.shape != packed.shape or view.ndim != 4 or view.shape[0] != 5
                or packed.dtype != receive.dtype or view.dtype != receive.dtype
                or view.device != receive.device or packed.device != receive.device
                or not packed.is_contiguous() or not packed.numel()
                or packed.data_ptr() != receive.data_ptr() + 8 * offset
                or offset + packed.numel() > receive.numel()
                or torch._C._overlaps(view, receive)):
            raise ValueError("Invalid packed Cartesian receive region")
        _, nz, ny, nx = view.shape
        cells = int(nz * ny * nx)
        blocks += (cells + 255) // 256
        rows.append((blocks, cells, nx, ny, offset, view.data_ptr(), *view.stride()))
        offset += packed.numel()
    padding = receive.numel() - offset
    if padding:
        blocks += (padding + 255) // 256
        rows.append((blocks, padding, 1, 1, offset, 0, 0, 0, 0, 0))
    return rows


_SOURCE = r"""
typedef unsigned long long U;
typedef unsigned char B;
__device__ __forceinline__ bool group_changed(int i, const U* directory) {
    const B* slot = reinterpret_cast<const B*>(directory[i >> 13]);
    int mode = slot[0];
    if (mode != 2) return mode == 1;
    int group = (i >> 5) & 255;
    const unsigned short* ends = reinterpret_cast<const unsigned short*>(slot + 8);
    return ends[group] != (group ? ends[group-1] : 0);
}
extern "C" __global__ void ghost_commit(const long long* rows, const U* sizes,
        const U* directory, const U* staged, const U* raw, U* history, U* recv,
        int mode, int initialized, int sparse_groups) {
    const long long* row = rows;
    int start = 0;
    while ((int)blockIdx.x >= row[0]) { start = row[0]; row += 10; }
    int cell = ((int)blockIdx.x - start) * blockDim.x + threadIdx.x;
    int cells = row[1];
    if (cell >= cells) return;
    U* ghost = reinterpret_cast<U*>(row[5]);
    if (ghost) {
        int nx = row[2], ny = row[3], line = cell / nx;
        ghost += (line / ny) * row[7] + (line % ny) * row[8] + (cell % nx) * row[9];
    }
    int components = ghost ? 5 : 1;
    for (int c=0; c<components; ++c) {
        int i = row[4] + c * cells + cell;
        bool changed = mode < 0 || (mode > 0 && (sparse_groups ?
                                  group_changed(i, directory) : sizes[i >> 13] != 1));
        U word;
        if (changed) {
            word = mode < 0 ? raw[i] : staged[i];
            history[i] = word;
#ifndef PCC_PRIVATE_RX_HISTORY
            recv[i] = word;
#endif
        } else {
            if (!ghost && initialized) continue;
            word = history[i];
            if (!initialized) recv[i] = word;
        }
        if (ghost) ghost[c * row[6]] = word;
    }
}
"""


@lru_cache(maxsize=16)
def _kernel(device, private_receive):
    import cupy as cp
    prefix = "#define PCC_PRIVATE_RX_HISTORY\n" if private_receive else ""
    return cp.RawKernel(prefix + _SOURCE, "ghost_commit")


class GhostCommit:
    def __init__(self, codec, receive, parts):
        import cupy as cp
        import numpy as np
        from .halo_sparse_groups import GroupSparseFace
        rows = ghost_commit_rows(receive, parts)
        if not rows or receive.numel() > 2**31-1:
            raise ValueError("Unsupported Cartesian packet size")
        self.blocks = (rows[-1][0],)
        # Retain the view owners for the lifetime of the bound device addresses.
        self.parts = tuple(parts)
        with cp.cuda.Device(codec.device.index), codec._stream():
            self.rows = cp.asarray(rows, dtype=cp.int64)
            self.kernel = _kernel(codec.device.index, codec.private_receive)
        self.groups = np.int32(isinstance(codec, GroupSparseFace))

    def __call__(self, c, size):
        import numpy as np
        self.kernel(self.blocks, (256,), (self.rows, c.sizes, c.pointers, c.blocks.residual,
                    c.wires[1], c.predictor.rx_history, c.target,
                    np.int32((size > 0) - (size < 0)), np.int32(c.target_ready), self.groups))
