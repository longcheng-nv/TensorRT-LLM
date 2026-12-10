"""Compact nonperiodic delta interpolation on a CUDA device, optionally restricted to one z slab."""
from functools import lru_cache

import numpy as np


# One warp per marker enumerates its z/y/x window in the same order as the CPU.
# A cell's column is the number of occupied bits before it in the bounding box.
# The only concurrent writes to a cell are integer bitwise ORs.
_SOURCE = r"""
template<bool fill>
__device__ void stencil(int n, int w, const long long* ix, const long long* iy, const long long* iz,
    const double* wx, const double* wy, const double* wz, int z0, int z1, int y0, int x0, int by, int bx,
    unsigned* mask, const int* prefix, int* ptr, int* cols, double* data) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid >> 5, lane = tid & 31;
    if (row >= n) return;
    int base = fill ? ptr[row] : 0;
    for (int j = lane; j - lane < w*w*w; j += 32) {
        double value = 0.;
        int cell = 0;
        if (j < w*w*w) {
            const int a = row*w + j/(w*w), b = row*w + (j/w)%w, c = row*w + j%w;
            const int z = (int)iz[a];
            if (z >= z0 && z <= z1) {
                value = (wz[a] * wy[b]) * wx[c];
                if (value > 0.) cell = ((z-z0)*by + ((int)iy[b]-y0))*bx + ((int)ix[c]-x0);
            }
        }
        const unsigned ballot = __ballot_sync(0xffffffffu, value > 0.);
        if (value > 0.) {
            const unsigned bit = 1u << (cell & 31);
            if (fill) {
                const int pos = base + __popc(ballot & ((1u << lane)-1u));
                cols[pos] = prefix[cell >> 5] + __popc(mask[cell >> 5] & (bit-1u));
                data[pos] = value;
            } else atomicOr(mask + (cell >> 5), bit);
        }
        base += __popc(ballot);
    }
    if (!fill && lane == 0) ptr[row+1] = base;
}
#define DECL int n, int w, const long long* ix, const long long* iy, const long long* iz, \
 const double* wx, const double* wy, const double* wz, int z0, int z1, int y0, int x0, int by, int bx
#define ARGS n,w,ix,iy,iz,wx,wy,wz,z0,z1,y0,x0,by,bx
extern "C" __global__ void mark(DECL, unsigned* mask, int* counts) {
    stencil<false>(ARGS,mask,nullptr,counts,nullptr,nullptr);
}
extern "C" __global__ void write_entries(DECL, unsigned* mask, const int* prefix, int* ptr, int* cols, double* data) {
    stencil<true>(ARGS,mask,prefix,ptr,cols,data);
}
extern "C" __global__ void count_words(int n, const unsigned* mask, int* counts) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) counts[i+1] = __popc(mask[i]);
}
extern "C" __global__ void active_ids(int n, const unsigned* mask, const int* prefix,
    int z0,int y0,int x0,int by,int bx,int ny,int nx,long long* ids) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned bits = mask[i];
    int out = prefix[i];
    while (bits) {
        int cell = 32*i + __ffs(bits)-1;
        int x = cell%bx + x0, yz = cell/bx;
        ids[out++] = ((long long)(yz/by + z0)*ny + yz%by + y0)*nx + x;
        bits &= bits-1;
    }
}
"""


@lru_cache(maxsize=16)
def _module(device_id):
    import cupy as cp
    return cp.RawModule(code=_SOURCE, options=('--std=c++11', '--fmad=false'))


BITMAP_BUDGET = 64 << 20


def compact_stencil(cp, part, owned_z=None, *, max_box_bytes=BITMAP_BUDGET):
    """Return device CSR and sorted global cell IDs, or None for the host fallback.

    The packed occupancy and its prefix use eight bytes per 32 bounding-box cells.
    A slab restricts columns only. Uncut marker row order is preserved.
    """
    import cupyx.scipy.sparse as cs
    n, w = part['count'], part['width']
    (z0, z1), (y0, y1), (x0, x1) = part['bounds']
    if owned_z is not None:
        z0, z1 = max(z0, owned_z[0]), min(z1, owned_z[1] - 1)
    nz, ny, nx = part['shape']
    by, bx = y1 - y0 + 1, x1 - x0 + 1
    cells = max(z1 - z0 + 1, 0) * by * bx
    words = (cells + 31) // 32
    if (part['periodic'] or max(nx, ny, nz, cells, n*w**3, n*32) >= 2**31 or
            (8*words + 4) > max_box_bytes):
        return None
    if not cells:
        return cs.csr_matrix((n, 0), dtype=cp.float64), cp.empty(0, dtype=cp.int64)
    module = _module(cp.cuda.Device().id)
    axes = tuple(cp.asarray(a, order='C') for a in (*part['indices'], *part['weights']))
    bounds = tuple(map(np.int32, (z0, z1, y0, x0, by, bx)))
    args = (np.int32(n), np.int32(w), *axes, *bounds)
    mask = cp.zeros(words, cp.uint32)
    ptr = cp.zeros(n + 1, cp.int32)
    prefix = cp.zeros(words + 1, cp.int32)
    marker_grid, word_grid = ((n+7)//8,), ((words+255)//256,)
    module.get_function('mark')(marker_grid, (256,), (*args, mask, ptr))
    module.get_function('count_words')(word_grid, (256,), (np.int32(words), mask, prefix))
    cp.cumsum(ptr, dtype=cp.int32, out=ptr)
    cp.cumsum(prefix, dtype=cp.int32, out=prefix)
    nnz, n_active = map(int, cp.stack((ptr[-1], prefix[-1])).get())
    cols = cp.empty(nnz, cp.int32)
    data = cp.empty(nnz, cp.float64)
    active = cp.empty(n_active, cp.int64)
    module.get_function('write_entries')(marker_grid, (256,), (*args, mask, prefix, ptr, cols, data))
    module.get_function('active_ids')(word_grid, (256,), (np.int32(words), mask, prefix, np.int32(z0),
        *bounds[2:], np.int32(ny), np.int32(nx), active))
    return cs.csr_matrix((data, cols, ptr), shape=(n, n_active)), active


def coordinates(cp, ids, part):
    _, ny, nx = part['shape']
    zy, x = cp.divmod(ids, nx)
    z, y = cp.divmod(zy, ny)
    axes = part['xyz']
    if part.get('device_xyz') is not None and all(np.asarray(axis).dtype == np.float64 for axis in axes):
        axes = part['device_xyz']
    return cp.stack((cp.asarray(axes[0])[x], cp.asarray(axes[1])[y], cp.asarray(axes[2])[z]), axis=1)
