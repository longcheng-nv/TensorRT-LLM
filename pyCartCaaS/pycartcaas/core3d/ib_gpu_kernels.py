"""Deterministic CuPy CSR row products for the GPU-resident distributed IB projection.

One thread per sparse row accumulates its entries in stored order, starting
from zero, with FMA contraction disabled (``--fmad=false``). This is the exact
operation order of SciPy's ``csr_matvec``/``csr_matvecs`` (``y += a*x`` per
entry, separately rounded multiply and add), so a product equals the host
SciPy product bit for bit. No atomics: results are run-to-run identical.
"""
from __future__ import annotations

import numpy as np

_SOURCE = r'''
extern "C" __global__ void ib_csr_rows(const int rows, const int k,
    const int* __restrict__ starts, const int* __restrict__ columns,
    const double* __restrict__ values, const double* __restrict__ input,
    double* __restrict__ output) {
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= rows) return;
    double a0 = 0., a1 = 0., a2 = 0., a3 = 0.;
    for (int item = starts[row]; item < starts[row + 1]; ++item) {
        const long long base = (long long)columns[item] * k;
        const double w = values[item];
        a0 += w * input[base];
        if (k > 1) a1 += w * input[base + 1];
        if (k > 2) a2 += w * input[base + 2];
        if (k > 3) a3 += w * input[base + 3];
    }
    const long long out = (long long)row * k;
    output[out] = a0;
    if (k > 1) output[out + 1] = a1;
    if (k > 2) output[out + 2] = a2;
    if (k > 3) output[out + 3] = a3;
}
'''

_KERNELS = {}


def _kernel(cp):
    device = cp.cuda.Device().id
    key = (id(cp), device)
    if key not in _KERNELS:
        # --fmad=false: SciPy's separately rounded multiply/add, hence bitwise-equal sums.
        _KERNELS[key] = cp.RawKernel(_SOURCE, 'ib_csr_rows', options=('--std=c++11', '--fmad=false'))
    return _KERNELS[key]


class DeviceCSR:
    """int32 CSR arrays on the current CuPy device (shape rows x cols)."""

    def __init__(self, cp, indptr, indices, data, shape):
        self.cp = cp
        self.indptr, self.indices, self.data = indptr, indices, data
        self.shape = (int(shape[0]), int(shape[1]))
        if indptr.dtype != cp.int32 or indices.dtype != cp.int32 or data.dtype != cp.float64:
            raise ValueError('DeviceCSR requires int32 indptr/indices and float64 data')
        if indptr.shape != (self.shape[0] + 1,):
            raise ValueError('DeviceCSR indptr length must be rows + 1')

    @classmethod
    def from_scipy(cls, cp, matrix):
        """Upload a canonical SciPy CSR (stored entry order preserved)."""
        matrix = matrix.tocsr()
        if matrix.nnz >= 2**31 or matrix.shape[0] >= 2**31 or matrix.shape[1] >= 2**31:
            raise ValueError('DeviceCSR supports 32-bit row/column/entry indices only')
        return cls(cp, cp.asarray(np.ascontiguousarray(matrix.indptr, dtype=np.int32)),
                   cp.asarray(np.ascontiguousarray(matrix.indices, dtype=np.int32)),
                   cp.asarray(np.ascontiguousarray(matrix.data, dtype=np.float64)), matrix.shape)

    @classmethod
    def from_cupy(cls, cp, matrix):
        """Borrow the arrays of an existing int32 cupyx CSR matrix (no copy)."""
        return cls(cp, matrix.indptr, matrix.indices, matrix.data, matrix.shape)

    def apply(self, value, out=None):
        """``self @ value`` for a C-contiguous float64 (cols,) or (cols, k<=4) CuPy array."""
        cp = self.cp
        vector = value.ndim == 1
        k = 1 if vector else int(value.shape[1])
        if value.shape[0] != self.shape[1] or not 1 <= k <= 4:
            raise ValueError('CSR product input shape mismatch')
        if value.dtype != cp.float64 or not value.flags.c_contiguous:
            value = cp.ascontiguousarray(value, dtype=cp.float64)
        shape = (self.shape[0],) if vector else (self.shape[0], k)
        if out is None:
            out = cp.empty(shape, dtype=cp.float64)
        elif out.shape != shape or out.dtype != cp.float64 or not out.flags.c_contiguous:
            raise ValueError('CSR product output must be C-contiguous float64 of the result shape')
        rows = self.shape[0]
        if rows:
            _kernel(cp)(((rows + 255) // 256,), (256,),
                        (np.int32(rows), np.int32(k), self.indptr, self.indices, self.data, value, out))
        return out


__all__ = ['DeviceCSR']


# ---------------------------------------------------------------------------
# Device root preparation: the root's geometry preparation on the GPU (Gram, Morton order, blocks)
# ---------------------------------------------------------------------------
# SciPy's csr_matmat (C = A @ B with A = I, B = I.T) sums, for every output entry (i,k),
#     sums[k] += A[i,j] * B[j,k]
# over the stored entries j of row i in order, starting from zero, then drops exact zeros.
# One thread per row reproduces exactly that order (separately rounded multiply and add);
# only the order of a row's stored columns may differ, which no consumer depends on.
_GRAM_SOURCE = r'''
extern "C" __global__ void ib_gram_rows(const int rows, const int maxk,
    const int* __restrict__ ip, const int* __restrict__ ij, const double* __restrict__ ix,
    const int* __restrict__ tp, const int* __restrict__ tj, const double* __restrict__ tx,
    int* __restrict__ count, int* __restrict__ cols, double* __restrict__ vals,
    int* __restrict__ overflow) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows) return;
    int* c = cols + (long long)i * maxk;
    double* v = vals + (long long)i * maxk;
    int n = 0;
    for (int a = ip[i]; a < ip[i + 1]; ++a) {
        const int j = ij[a];
        const double w = ix[a];
        for (int b = tp[j]; b < tp[j + 1]; ++b) {
            const int k = tj[b];
            const double p = w * tx[b];
            int s = 0;
            while (s < n && c[s] != k) ++s;
            if (s == n) {
                if (n == maxk) { atomicExch(overflow, 1); count[i] = -1; return; }
                c[n] = k; v[n] = 0.; ++n;
            }
            v[s] = v[s] + p;
        }
    }
    count[i] = n;
}
extern "C" __global__ void ib_gram_blocks(const int rows, const int maxk, const int bs,
    const int* __restrict__ count, const int* __restrict__ cols, const double* __restrict__ vals,
    const long long* __restrict__ position, double* __restrict__ blocks,
    unsigned long long* __restrict__ nonzero, int* __restrict__ bad_diagonal) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows) return;
    const long long pi = position[i];
    const long long block = pi / bs;
    const int* c = cols + (long long)i * maxk;
    const double* v = vals + (long long)i * maxk;
    unsigned long long kept = 0;
    int diagonal = 0;
    for (int s = 0; s < count[i]; ++s) {
        if (v[s] == 0.) continue;            // SciPy drops exact zeros
        ++kept;
        if (c[s] == i) diagonal = v[s] > 0.;
        const long long pk = position[c[s]];
        if (pk / bs == block)
            blocks[(pi * bs) + (pk % bs)] = v[s];   // == ((block*bs + pi%bs)*bs + pk%bs)
    }
    atomicAdd(nonzero, kept);
    if (!diagonal) atomicExch(bad_diagonal, 1);
}
'''

_GRAM_KERNELS = {}


def _gram_kernels(cp):
    key = (id(cp), cp.cuda.Device().id)
    if key not in _GRAM_KERNELS:
        module = cp.RawModule(code=_GRAM_SOURCE, options=('--std=c++11', '--fmad=false'))
        _GRAM_KERNELS[key] = (module.get_function('ib_gram_rows'), module.get_function('ib_gram_blocks'))
    return _GRAM_KERNELS[key]


_MORTON_SOURCE = r'''
extern "C" __global__ void ib_morton_code(const int n, const unsigned long long* __restrict__ integer,
    unsigned long long* __restrict__ code) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long c = 0ULL;
    for (int bit = 0; bit < 15; ++bit)
        for (int direction = 0; direction < 3; ++direction)
            c |= ((integer[3 * (long long)i + direction] >> bit) & 1ULL) << (3 * bit + direction);
    code[i] = c;
}
'''

_MORTON_KERNELS = {}


def morton_order_device(cp, points):
    """ib_root_gpu._morton_order on the device: the same IEEE operations and a stable sort."""
    extent = cp.maximum(points.max(axis=0) - points.min(axis=0), np.finfo(float).eps)
    integer = cp.floor((points - points.min(axis=0)) / extent * (2**15 - 1)).astype(cp.uint64)
    import os
    options = [token.strip() for token in os.environ.get("PCC_IB_ROOT_FAST", "").split(",")]
    if "morton" in options and integer.flags.c_contiguous and len(points) < 2**31:
        # Opt-in (PCC_IB_ROOT_FAST=...,morton): the 45 bit-interleaving steps (180 elementwise launches) in
        # one integer kernel; the same shifts, masks and ors, hence the same codes.
        key = (id(cp), cp.cuda.Device().id)
        if key not in _MORTON_KERNELS:
            _MORTON_KERNELS[key] = cp.RawKernel(_MORTON_SOURCE, 'ib_morton_code', options=('--std=c++11',))
        code = cp.empty(len(points), dtype=cp.uint64)
        n = len(points)
        if n:
            _MORTON_KERNELS[key](((n + 255) // 256,), (256,), (np.int32(n), integer, code))
        return cp.argsort(code)
    code = cp.zeros(len(points), dtype=cp.uint64)
    for bit in range(15):
        for direction in range(3):
            code |= ((integer[:, direction] >> bit) & 1) << (3 * bit + direction)
    return cp.argsort(code)     # CUB radix sort: stable, as kind="stable"


class DevicePrincipalBlocks:
    """ib_root_gpu_blocks.PrincipalBlocks with CuPy arrays (device_resident marker)."""
    device_resident = True

    def __init__(self, blocks, order, index, valid, inverse_order, block_size, block_count, storage_bytes):
        self.blocks, self.order, self.index, self.valid = blocks, order, index, valid
        self.inverse_order = inverse_order
        self.block_size, self.block_count, self.storage_bytes = block_size, block_count, storage_bytes
        self.maximum_compact_columns = 0


def device_root_preparation(cp, interpolation, active_coordinates, *, block_size, max_block_bytes,
                            maxk=256):
    """Device twin of ib_geometry_prefetch._root_preparation (Navier-Stokes, large strategy).

    Returns (I, blocks, gram_nnz): the interpolation as an int32 cupyx CSR, the principal
    geometry blocks of I I.T in Morton order and the Gram's stored-entry count, all equal to the
    host construction (blocks/order bit for bit). Raises ValueError on a nonpositive Gram
    diagonal, exactly like the host check. ``None`` for blocks means a row had more than
    ``maxk`` Gram neighbours: the caller must use the host preparation instead.
    """
    import cupyx.scipy.sparse as cs
    from .ib_root_gpu_blocks import block_layout
    rows = interpolation.shape[0]
    bs, number, storage = block_layout(rows, block_size, max_block_bytes)
    host = interpolation.tocsr()
    I = cs.csr_matrix((cp.asarray(host.data.astype(np.float64, copy=False)),
                       cp.asarray(host.indices.astype(np.int32, copy=False)),
                       cp.asarray(host.indptr.astype(np.int32, copy=False))), shape=host.shape)
    IT = I.T.tocsr()   # values permuted only; rows hold ascending marker indices like SciPy's
    gram_rows, gram_blocks = _gram_kernels(cp)
    count = cp.empty(rows, dtype=cp.int32)
    cols = cp.empty((rows, maxk), dtype=cp.int32)
    vals = cp.empty((rows, maxk), dtype=cp.float64)
    overflow = cp.zeros(1, dtype=cp.int32)
    grid = ((rows + 127) // 128,)
    gram_rows(grid, (128,), (np.int32(rows), np.int32(maxk), I.indptr, I.indices, I.data,
                             IT.indptr, IT.indices, IT.data, count, cols, vals, overflow))
    if int(overflow.get()[0]):
        return I, None, None
    # Morton order of the marker interpolation first moments (host: I @ coordinates).
    coordinates = (active_coordinates if isinstance(active_coordinates, cp.ndarray)      # device pose
                   else cp.asarray(np.ascontiguousarray(active_coordinates, dtype=np.float64)))
    points = DeviceCSR.from_cupy(cp, I).apply(coordinates)
    order = morton_order_device(cp, points).astype(cp.int64)
    position = cp.empty(rows, dtype=cp.int64)
    position[order] = cp.arange(rows, dtype=cp.int64)
    blocks = cp.zeros((number, bs, bs), dtype=cp.float64)
    nonzero = cp.zeros(1, dtype=cp.uint64)
    bad = cp.zeros(1, dtype=cp.int32)
    gram_blocks(grid, (128,), (np.int32(rows), np.int32(maxk), np.int32(bs), count, cols, vals,
                               position, blocks, nonzero, bad))
    size = rows - (number - 1) * bs
    if size < bs:
        padding = cp.arange(size, bs)
        blocks[number - 1, padding, padding] = 1.
    if int(bad.get()[0]):
        raise ValueError("The influence matrix has a nonpositive diagonal")
    padded = cp.concatenate((order, cp.zeros(number * bs - rows, dtype=cp.int64)))
    valid = (cp.arange(number * bs) < rows).reshape(number, bs, 1)
    prepared = DevicePrincipalBlocks(blocks, order, padded.reshape(number, bs), valid, position, bs, number, storage)
    return I, prepared, int(nonzero.get()[0])


__all__ += ['DevicePrincipalBlocks', 'device_root_preparation', 'morton_order_device']
