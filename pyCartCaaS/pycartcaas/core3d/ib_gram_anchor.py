"""Block-parallel construction of a spatial preconditioner's original Gram rows."""
from functools import lru_cache

import numpy as np


_SOURCE = r"""
// Each CSR row is sorted and duplicate-free. Its transpose is generated from
// that same matrix. The earliest transpose offset for a neighbour is precisely
// the point at which the original sequential I*I.T row first appended it.
template<bool numeric>
__device__ void assemble(const int first_row, const int rows, const int maxk,
        const int* ip, const int* ij, const double* iw, const int* tp, const int* tj,
        int* count, int* fixed_cols, double* fixed_values, int* overflow,
        const int* packed_ptr, int* packed_cols) {
    constexpr int slots = 512;
    __shared__ int keys[slots], earliest[slots], used[256], total, failed;
    const int local = blockIdx.x;
    if (local >= rows) return;
    const int i = first_row + local, tid = threadIdx.x;
    for (int s = tid; s < slots; s += blockDim.x) {
        keys[s] = -1;
        earliest[s] = 0x7fffffff;
    }
    if (tid == 0) { total = 0; failed = 0; }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int a = ip[i]+warp; a < ip[i+1]; a += blockDim.x/32) {
        const int cell = ij[a];
        for (int b = tp[cell]+lane; b < tp[cell+1]; b += 32) {
            const int other = tj[b];
            unsigned s = (unsigned(other)*2654435761u) >> 23;
            for (int probe = 0; probe < slots; ++probe, s=(s+1)&(slots-1)) {
                const int old = atomicCAS(&keys[s], -1, other);
                if (old == -1 || old == other) {
                    if (old == -1) {
                        const int pos = atomicAdd(&total, 1);
                        if (pos < maxk) used[pos] = s;
                        else atomicExch(&failed, 1);
                    }
                    atomicMin(&earliest[s], b);
                    break;
                }
                if (probe == slots-1) atomicExch(&failed, 1);
            }
        }
    }
    __syncthreads();
    if (failed) {
        if (tid == 0) {
            if (numeric) count[local] = -1;
            atomicExch(overflow, 1);
        }
        return;
    }
    if (numeric && tid == 0) count[local] = total;
    for (int t = tid; t < total; t += blockDim.x) {
        const int s = used[t], other = keys[s], first = earliest[s];
        int ordinal = 0;
        // The stored row order depends solely on first encounter, never on
        // which warp claimed a hash slot first.
        for (int v = 0; v < total; ++v) ordinal += earliest[used[v]] < first;
        if (!numeric) {
            packed_cols[packed_ptr[i]+ordinal] = other;
            continue;
        }
        // The common-cell products are accumulated in ascending order, just
        // as the original nested I and I.T loops encounter this neighbour.
        double sum = 0.;
        int a = ip[i], b = ip[other];
        while (a < ip[i+1] && b < ip[other+1]) {
            const int x = ij[a], y = ij[b];
            if (x < y) ++a;
            else if (y < x) ++b;
            else { sum = __dadd_rn(sum,__dmul_rn(iw[a],iw[b])); ++a; ++b; }
        }
        const long long out = (long long)local*maxk + ordinal;
        fixed_cols[out] = other;
        fixed_values[out] = sum;
    }
}
extern "C" __global__ void rows(const int first, const int n, const int maxk,
    const int* ip, const int* ij, const double* ix, const int* tp, const int* tj, const double* tx,
    int* counts, int* cols, double* values, int* overflow) {
    assemble<true>(first,n,maxk,ip,ij,ix,tp,tj,counts,cols,values,overflow,nullptr,nullptr);
}
extern "C" __global__ void compact_columns(const int n, const int maxk,
    const int* ip, const int* ij, const int* tp, const int* tj, const int* ptr, int* cols, int* overflow) {
    assemble<false>(0,n,maxk,ip,ij,nullptr,tp,tj,nullptr,nullptr,nullptr,overflow,ptr,cols);
}
"""


@lru_cache(maxsize=16)
def kernels(device):
    import cupy as cp

    module = cp.RawModule(code=_SOURCE, options=('--std=c++17', '--fmad=false'))
    return module.get_function('rows'), module.get_function('compact_columns')


def compact_pattern(cp, interpolation, transpose, counts, maxk, budget):
    n = interpolation.shape[0]
    nnz = int(cp.sum(counts, dtype=cp.int64).get())
    if 4*(n+1)+12*nnz > budget or nnz >= 2**31:
        return None
    cp.cumsum(counts, dtype=cp.int32, out=counts)
    columns = cp.empty(nnz, cp.int32)
    overflow = cp.zeros(1, dtype=cp.int32)
    # The numeric pass has already validated these exact immutable CSR inputs.
    kernels(cp.cuda.Device().id)[1]((n,), (128,), (np.int32(n), np.int32(maxk),
        interpolation.indptr, interpolation.indices, transpose.indptr, transpose.indices,
        counts, columns, overflow))
    return counts, columns
