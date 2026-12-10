"""Opt-in persistent "megakernel" for the root's influence PCG (PCC_IB_ROOT_FAST=...,mega).

One cooperative kernel per solve runs the initialisation and every PCG iteration of the three
columns, with grid-wide barriers between the five phases of an iteration:

    A  grid = (I^T p) * (1/rho)                    one thread per active cell
    B  Ap = I grid, partial sums of p.Ap           SUB threads per marker
    C  alpha (per column), x += alpha p, r -= alpha Ap, partial sums of r.r
    D  active update, z = M r with the block inverse M = Linv^T Linv (one 256x256 product per
       principal block instead of two), z scattered to marker order, partial sums of r.z
    E  beta, p = z + beta p                        (skipped once no column is active)

The recurrence, its per-column freezing, iteration counts, curvature checks and maximum-iteration
behaviour are those of GraphPCGExecution.step; the original CuPy operator still verifies every
accepted solution, and the first solve of a pose checks the in-kernel block product against CuPy's
M @ b (relative 1e-10: M is an explicit block inverse, whose rounding differs from the two triangular
products by about eps * cond(block), so the executor's 1e-12 Linv parity does not apply). What changes
is rounding: the block inverse M replaces the two triangular
products, the CSR rows are summed by SUB interleaved lanes, and the dot products are deterministic
two-level sums (per block, then over blocks in block order, recomputed identically by every block)
instead of CUB. Results are therefore reproducible run to run on a given GPU model and grid size,
but not bitwise those of the graph executor.

Co-residency: all blocks of a cooperative grid must be resident. NCCL kernels of the overlapped halo
exchange can still be spinning on the root while the PCG runs (16-28 blocks of 640 threads with
96 registers each, i.e. a full SM's register file), so the grid leaves `reserve` SMs free
(default 32, token `mega=<reserve>`).
"""
from __future__ import annotations

import numpy as np

_MEGA_SOURCE = r"""
#define BS __BS__
#define T __THREADS__
#define MINB __MINB__
#define QROWS __QROWS__
#define QGROUPS (T/QROWS)
#define ITEMS ((BS + QROWS - 1)/QROWS)
#define JPER ((BS + QGROUPS - 1)/QGROUPS)
#define SUB __SUB__
#define TIMELINE_MAX __TLMAX__
typedef __IDX_T__ idx_t;
typedef __MAT_T__ mat_t;          // block inverse storage: double, or float (FP64 products and sums)

// Optional device timeline (block 0, thread 0): %globaltimer at the start, after the initialisation and
// after every barrier of the first TIMELINE_MAX iterations (5 marks per iteration).
#define MARK(k) if (timeline != nullptr && blockIdx.x == 0 && threadIdx.x == 0 && (k) < 2 + 5*TIMELINE_MAX) { \
    unsigned long long now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); timeline[(k)] = (long long)now; }

__device__ __forceinline__ void grid_sync(unsigned int* bar) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned int* generation = bar + 1;
    const unsigned int seen = *generation;
    __threadfence();
    if (atomicAdd(bar, 1u) == gridDim.x - 1) {
      bar[0] = 0u;
      __threadfence();
      atomicAdd(bar + 1, 1u);
    } else {
      while (*generation == seen) __nanosleep(32);
    }
    __threadfence();
  }
  __syncthreads();
}

// Per-block sum of three per-thread partials (fixed tree), written by threads 0..2 to out[0..2].
__device__ __forceinline__ void block_sum3(double v0, double v1, double v2, double* red, double* out) {
  __syncthreads();                       // red may still be read by the preceding block product
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v0 += __shfl_down_sync(0xffffffffu, v0, off);
    v1 += __shfl_down_sync(0xffffffffu, v1, off);
    v2 += __shfl_down_sync(0xffffffffu, v2, off);
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) { red[warp*3] = v0; red[warp*3+1] = v1; red[warp*3+2] = v2; }
  __syncthreads();
  if (threadIdx.x < 3) {
    double s = 0.;
    for (int w = 0; w < T/32; ++w) s += red[w*3 + threadIdx.x];
    out[threadIdx.x] = s;
  }
  __syncthreads();
}

// Sum of the per-block partials in block order; every block computes the same values.
__device__ __forceinline__ void grid_total3(const double* partials, double* red, double* sums) {
  // Whole block: each thread loads at most a few triples (one L2 round trip for grids <= T blocks), then
  // a fixed shuffle / warp tree; every block computes the same values.
  __syncthreads();
  double a0 = 0., a1 = 0., a2 = 0.;
  for (int g = threadIdx.x; g < (int)gridDim.x; g += T) {
    a0 += __ldcg(partials + g*3); a1 += __ldcg(partials + g*3 + 1); a2 += __ldcg(partials + g*3 + 2);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a0 += __shfl_down_sync(0xffffffffu, a0, off);
    a1 += __shfl_down_sync(0xffffffffu, a1, off);
    a2 += __shfl_down_sync(0xffffffffu, a2, off);
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) { red[warp*3] = a0; red[warp*3+1] = a1; red[warp*3+2] = a2; }
  __syncthreads();
  if (threadIdx.x < 3) {
    double s = 0.;
    for (int w = 0; w < T/32; ++w) s += red[w*3 + threadIdx.x];
    sums[threadIdx.x] = s;
  }
  __syncthreads();
}

// z = M r over (principal block, quarter of its rows) items; partial sums of r.z per column.
__device__ __forceinline__ void block_inverse_product(const int n, const int nb, const idx_t* __restrict__ index,
    const mat_t* __restrict__ M, const double* r, double* z, double* xs, double* red,
    double& p0, double& p1, double& p2) {
  const int t = threadIdx.x, row = t % QROWS, group = t / QROWS;
  for (int item = blockIdx.x; item < nb*ITEMS; item += gridDim.x) {
    const int b = item / ITEMS, q = item % ITEMS;
    __syncthreads();
    for (int k = t; k < BS*3; k += T) {
      const long long pos = (long long)b*BS + k/3; const int c = k % 3;
      xs[k] = pos < n ? __ldcg(r + (size_t)index[pos] + (size_t)c*n) : 0.;
    }
    __syncthreads();
    const int l = q*QROWS + row;
    const bool row_ok = l < BS;
    const mat_t* m = M + (size_t)b*BS*BS + (size_t)(group*JPER)*BS + l;
    mat_t w[JPER];
    #pragma unroll
    for (int jj = 0; jj < JPER; ++jj) w[jj] = (row_ok && group*JPER + jj < BS) ? __ldg(m + (size_t)jj*BS) : (mat_t)0;
    double a0 = 0., a1 = 0., a2 = 0.;
    #pragma unroll
    for (int jj = 0; jj < JPER; ++jj) {
      if (group*JPER + jj < BS) {
        const double* x = xs + (group*JPER + jj)*3;
        const double wj = (double)w[jj];
        a0 += wj*x[0]; a1 += wj*x[1]; a2 += wj*x[2];
      }
    }
    red[(group*QROWS + row)*3] = a0; red[(group*QROWS + row)*3+1] = a1; red[(group*QROWS + row)*3+2] = a2;
    __syncthreads();
    if (group == 0) {
      double s0 = 0., s1 = 0., s2 = 0.;
      #pragma unroll
      for (int g = 0; g < QGROUPS; ++g) {
        s0 += red[(g*QROWS + row)*3]; s1 += red[(g*QROWS + row)*3+1]; s2 += red[(g*QROWS + row)*3+2];
      }
      const long long pos = (long long)b*BS + l;
      if (row_ok && pos < n) {
        const size_t i = (size_t)index[pos];
        z[i] = s0; z[i + n] = s1; z[i + 2*(size_t)n] = s2;
        p0 += xs[l*3]*s0; p1 += xs[l*3+1]*s1; p2 += xs[l*3+2]*s2;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(T, MINB) ib_pcg_mega(
    const int n, const int m, const int nb,
    const int* __restrict__ it_start, const int* __restrict__ it_col, const double* __restrict__ it_val,
    const int* __restrict__ i_start, const int* __restrict__ i_col, const double* __restrict__ i_val,
    const double* __restrict__ invrho, const double* __restrict__ rhs, const mat_t* __restrict__ M,
    const idx_t* __restrict__ index,
    double* x, double* r, double* p, double* Ap, double* z, double* grid, double* z_init,
    double* partials, unsigned int* bar,
    int* active_out, long long* counts_out, int* invalid_out,
    double* safe_out, double* rz_out, double* norm2_out,
    const double tol, const double tiny, const int max_iterations, long long* timeline) {
  __shared__ double xs[BS*3];
  __shared__ double red[QGROUPS*QROWS*3];
  __shared__ double sums[3];
  __shared__ int active[3], invalid[3];
  __shared__ long long counts[3];
  __shared__ double safe[3], rz[3], alpha[3], beta[3], norm2[3];
  const int tid = threadIdx.x;
  const long long gtid = (long long)blockIdx.x*T + tid, nt = (long long)gridDim.x*T;
  const long long n3 = 3LL*n;
  double* part_init = partials;
  double* part_b = partials + 3*gridDim.x;
  double* part_c = partials + 6*gridDim.x;
  double* part_d = partials + 9*gridDim.x;

  MARK(0);
  // Initialisation: x = 0, r = b, |b|^2 -> safe and active; z = M r; rz = r.z; p = z.
  double p0 = 0., p1 = 0., p2 = 0.;
  for (long long i = gtid; i < n3; i += nt) {
    const double v = rhs[i];
    x[i] = 0.; r[i] = v;
    const int c = (int)(i / n);
    if (c == 0) p0 += v*v; else if (c == 1) p1 += v*v; else p2 += v*v;
  }
  block_sum3(p0, p1, p2, red, part_init + blockIdx.x*3);
  grid_sync(bar);
  grid_total3(part_init, red, sums);
  if (tid < 3) {
    const double s = sqrt(sums[tid]);
    norm2[tid] = sums[tid]; active[tid] = s > 0.; safe[tid] = fmax(s, tiny);
    counts[tid] = 0; invalid[tid] = 0;
  }
  __syncthreads();
  p0 = p1 = p2 = 0.;
  block_inverse_product(n, nb, index, M, r, z, xs, red, p0, p1, p2);
  block_sum3(p0, p1, p2, red, part_d + blockIdx.x*3);
  grid_sync(bar);
  grid_total3(part_d, red, sums);
  if (tid < 3) rz[tid] = sums[tid];
  for (long long i = gtid; i < n3; i += nt) { const double v = __ldcg(z + i); p[i] = v; z_init[i] = v; }
  grid_sync(bar);
  MARK(1);

  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    const int mark = 2 + 5*iteration;
    // A: grid = (I^T p) / rho, two rows per thread interleaved (independent load chains)
    for (long long row0 = gtid; row0 < m; row0 += 2*nt) {
      const long long row1 = row0 + nt;
      const int s0 = it_start[row0], e0 = it_start[row0+1];
      const int s1 = row1 < m ? it_start[row1] : 0, e1 = row1 < m ? it_start[row1+1] : 0;
      const int len = max(e0 - s0, e1 - s1);
      double a0 = 0., a1 = 0., a2 = 0., b0 = 0., b1 = 0., b2 = 0.;
      for (int k = 0; k < len; ++k) {
        if (s0 + k < e0) {
          const int col = it_col[s0 + k]; const double w = it_val[s0 + k];
          a0 += w*__ldcg(p + col); a1 += w*__ldcg(p + col + n); a2 += w*__ldcg(p + (size_t)col + 2*(size_t)n);
        }
        if (s1 + k < e1) {
          const int col = it_col[s1 + k]; const double w = it_val[s1 + k];
          b0 += w*__ldcg(p + col); b1 += w*__ldcg(p + col + n); b2 += w*__ldcg(p + (size_t)col + 2*(size_t)n);
        }
      }
      const double s = invrho[row0];
      grid[row0] = a0*s; grid[row0 + m] = a1*s; grid[row0 + 2*(size_t)m] = a2*s;
      if (row1 < m) {
        const double t1 = invrho[row1];
        grid[row1] = b0*t1; grid[row1 + m] = b1*t1; grid[row1 + 2*(size_t)m] = b2*t1;
      }
    }
    grid_sync(bar);
    MARK(mark);
    // B: Ap = I grid, partial p.Ap (SUB interleaved lanes per marker row, combined by shuffles)
    p0 = p1 = p2 = 0.;
    for (long long base = 0; base < (long long)n*SUB; base += nt) {
      const long long u = base + gtid;
      const bool ok = u < (long long)n*SUB;
      const int row = ok ? (int)(u / SUB) : 0, lane = (int)(u % SUB);
      double a0 = 0., a1 = 0., a2 = 0.;
      if (ok) {
        for (int item = i_start[row] + lane; item < i_start[row+1]; item += SUB) {
          const int col = i_col[item]; const double w = i_val[item];
          a0 += w*__ldcg(grid + col); a1 += w*__ldcg(grid + col + m); a2 += w*__ldcg(grid + (size_t)col + 2*(size_t)m);
        }
      }
      #pragma unroll
      for (int off = SUB/2; off > 0; off >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, off);
        a1 += __shfl_xor_sync(0xffffffffu, a1, off);
        a2 += __shfl_xor_sync(0xffffffffu, a2, off);
      }
      if (ok && lane == 0) {
        Ap[row] = a0; Ap[row + n] = a1; Ap[row + 2*(size_t)n] = a2;
        p0 += __ldcg(p + row)*a0; p1 += __ldcg(p + row + n)*a1; p2 += __ldcg(p + row + 2*(size_t)n)*a2;
      }
    }
    block_sum3(p0, p1, p2, red, part_b + blockIdx.x*3);
    grid_sync(bar);
    MARK(mark + 1);
    // C: alpha, counts, curvature check; x, r; partial r.r
    grid_total3(part_b, red, sums);
    if (tid < 3) {
      const double d = sums[tid]; const int a = active[tid];
      double value = 0.;
      counts[tid] += a ? 1 : 0;
      if (a) { if (!(d > 0.) || !isfinite(d)) invalid[tid] = 1; else value = rz[tid]/d; }
      alpha[tid] = value;
    }
    __syncthreads();
    p0 = p1 = p2 = 0.;
    for (long long i = gtid; i < n3; i += nt) {
      const int c = (int)(i / n);
      const double al = alpha[c];
      const double x1 = x[i] + __ldcg(p + i)*al;
      const double r1 = r[i] - __ldcg(Ap + i)*al;
      x[i] = x1; r[i] = r1;
      if (c == 0) p0 += r1*r1; else if (c == 1) p1 += r1*r1; else p2 += r1*r1;
    }
    block_sum3(p0, p1, p2, red, part_c + blockIdx.x*3);
    grid_sync(bar);
    MARK(mark + 2);
    // D: active update, z = M r, partial r.z
    grid_total3(part_c, red, sums);
    if (tid < 3) { norm2[tid] = sums[tid]; active[tid] = active[tid] && (sqrt(sums[tid])/safe[tid] > tol); }
    __syncthreads();
    p0 = p1 = p2 = 0.;
    block_inverse_product(n, nb, index, M, r, z, xs, red, p0, p1, p2);
    block_sum3(p0, p1, p2, red, part_d + blockIdx.x*3);
    grid_sync(bar);
    MARK(mark + 3);
    // Stop as soon as every column is frozen (z = M r is current for the parity check).
    bool any_invalid = invalid[0] || invalid[1] || invalid[2];
    if (!(active[0] || active[1] || active[2]) || any_invalid) break;
    // E: beta, rz, p = z + beta p
    grid_total3(part_d, red, sums);
    if (tid < 3) {
      const int a = active[tid];
      beta[tid] = a ? sums[tid]/rz[tid] : 0.;
      rz[tid] = a ? sums[tid] : rz[tid];
    }
    __syncthreads();
    for (long long i = gtid; i < n3; i += nt) {
      const int c = (int)(i / n);
      p[i] = active[c] ? (__ldcg(z + i) + beta[c]*p[i]) : 0.;
    }
    grid_sync(bar);
    MARK(mark + 4);
  }
  if (blockIdx.x == 0 && tid < 3) {
    active_out[tid] = active[tid]; counts_out[tid] = counts[tid]; invalid_out[tid] = invalid[tid];
    safe_out[tid] = safe[tid]; rz_out[tid] = rz[tid]; norm2_out[tid] = norm2[tid];
  }
}
"""

_MEGA_KERNELS = {}
THREADS = 512
TIMELINE_MAX = 256


def variant(environ=None):
    """Launch shape of the megakernel: threads per block, blocks per SM (register budget), rows per block
    product item and lanes per marker row (PCC_MEGA_THREADS / _MINB / _QROWS / _SUB; tuning knobs)."""
    import os
    environ = os.environ if environ is None else environ
    threads = int(environ.get("PCC_MEGA_THREADS", THREADS))
    minb = int(environ.get("PCC_MEGA_MINB", 1))
    qrows = int(environ.get("PCC_MEGA_QROWS", 64))
    sub = int(environ.get("PCC_MEGA_SUB", 2))
    m32 = int(environ.get("PCC_MEGA_M32", 0))
    if threads not in (256, 512, 1024) or minb not in (1, 2, 4) or qrows not in (16, 32, 64, 128, 256) \
            or threads % qrows or sub not in (1, 2, 4, 8) or threads * minb > 2048 or m32 not in (0, 1):
        raise ValueError(f"Unsupported megakernel variant threads={threads} minb={minb} qrows={qrows} sub={sub} m32={m32}")
    return threads, minb, qrows, sub, bool(m32)


def kernel_source(index_type, block_size, threads=THREADS, minb=1, qrows=64, sub=2, m32=False):
    """CUDA source of one megakernel variant (index_type: 'long long' or 'int')."""
    return (_MEGA_SOURCE.replace("__THREADS__", str(int(threads))).replace("__IDX_T__", index_type)
            .replace("__BS__", str(int(block_size))).replace("__MINB__", str(int(minb)))
            .replace("__QROWS__", str(int(qrows))).replace("__SUB__", str(int(sub)))
            .replace("__TLMAX__", str(TIMELINE_MAX)).replace("__MAT_T__", "float" if m32 else "double"))


def mega_kernel(cp, index_dtype, block_size, threads=THREADS, minb=1, qrows=64, sub=2, m32=False):
    """The cooperative PCG kernel for one device, index dtype, principal block size and variant (compiled once)."""
    index_type = {np.dtype(np.int64): "long long", np.dtype(np.int32): "int"}.get(np.dtype(index_dtype))
    if index_type is None:
        raise ValueError(f"Unsupported block index dtype {index_dtype}")
    if not 1 <= int(block_size) <= 256:
        raise ValueError(f"The PCG megakernel supports principal blocks of 1..256 markers, not {block_size}")
    key = (cp.cuda.Device().id, index_type, int(block_size), int(threads), int(minb), int(qrows), int(sub), bool(m32))
    if key not in _MEGA_KERNELS:
        source = kernel_source(index_type, block_size, threads, minb, qrows, sub, m32)
        # enable_cooperative_groups: CuPy launches it with cuLaunchCooperativeKernel (co-resident blocks).
        _MEGA_KERNELS[key] = cp.RawKernel(source, "ib_pcg_mega", options=("--std=c++14",),
                                          enable_cooperative_groups=True)
    return _MEGA_KERNELS[key]


def grid_size(cp, kernel, threads, reserve, minb=1):
    """Blocks of the cooperative grid: `minb` per SM on all but `reserve` SMs (left to concurrent kernels:
    NCCL), and never more than the co-resident limit."""
    from cupy_backends.cuda.api import driver
    device = cp.cuda.Device()
    sms = int(device.attributes["MultiProcessorCount"])
    resident = int(driver.occupancyMaxActiveBlocksPerMultiprocessor(kernel.kernel.ptr, int(threads), 0))
    if resident < 1:
        raise RuntimeError("The PCG megakernel does not fit on one SM; no fallback selected")
    return max(1, min((sms - int(reserve)) * min(int(minb), resident), sms * resident))


class MegaPCG:
    """Device state of the megakernel for one GraphPCGExecution (one pose)."""

    def __init__(self, execution, reserve=32, threads=None):
        import os
        cp = execution.cp
        self.execution = execution
        threads_env, self.minb, self.qrows, self.sub, self.m32 = variant()
        self.threads = int(threads or threads_env)
        self.timeline = (cp.zeros(2 + 5 * TIMELINE_MAX, dtype=cp.int64)
                         if os.environ.get("PCC_MEGA_TIMELINE", "") not in ("", "0") else None)
        # Block inverse of every principal block, exactly symmetric (the PCG preconditioner).
        inverse = cp.matmul(execution.inverse_lower.swapaxes(1, 2), execution.inverse_lower)
        inverse = (inverse + inverse.swapaxes(1, 2)) * .5
        # PCC_MEGA_M32=1: FP32 storage (FP64 products and sums); the PCG still accepts only solutions the
        # original FP64 operator verifies, the preconditioner precision only affects the convergence rate.
        self.block_inverse = cp.ascontiguousarray(inverse.astype(cp.float32) if self.m32 else inverse)
        del inverse
        self.kernel = mega_kernel(cp, execution.index.dtype, execution.index.shape[1], self.threads,
                                  self.minb, self.qrows, self.sub, self.m32)
        self.blocks = grid_size(cp, self.kernel, self.threads, reserve, self.minb)
        self.partials = cp.zeros(12 * self.blocks, dtype=cp.float64)
        self.z_init = cp.zeros((execution.count, 3), dtype=cp.float64, order="F")
        self.barrier = cp.zeros(2, dtype=cp.uint32)
        self.index = cp.ascontiguousarray(execution.index.ravel())

    def solve(self, rhs, rho):
        """Enqueue one whole PCG solve on the current stream (the execution's solver stream)."""
        exe = self.execution
        cp = exe.cp
        b, s = exe.buffer, exe.scalars
        cp.copyto(b["b"], rhs)
        cp.divide(1., rho, out=exe.invrho)
        self.barrier.fill(0)
        args = (np.int32(exe.count), np.int32(exe.active_count), np.int32(exe.index.shape[0]),
                exe.IT.indptr, exe.IT.indices, exe.IT.data, exe.I.indptr, exe.I.indices, exe.I.data,
                exe.invrho, b["b"], self.block_inverse, self.index,
                b["x"], b["r"], b["p"], b["Ap"], b["z"], exe.grid, self.z_init, self.partials, self.barrier,
                exe.active, exe.counts, exe.invalid, s["safe"], s["rz"], s["norm2"],
                np.float64(exe.inner_rtol), np.float64(np.finfo(float).tiny), np.int32(exe.max_iterations),
                self.timeline)
        if self.timeline is not None:
            self.timeline.fill(0)
        self.kernel((self.blocks,), (self.threads,), args)

    def parity_device(self):
        """Relative difference of the kernel's initial z = M b and CuPy's M @ (b[index] * valid) in marker order
        (an implementation check of the in-kernel block product; M itself is Linv^T Linv by construction)."""
        exe = self.execution
        cp = exe.cp
        selected = exe.buffer["b"][exe.index] * exe.valid
        reference = cp.matmul(self.block_inverse.astype(cp.float64), selected).reshape(-1, 3)[:exe.count][exe.inverse_order]
        difference = cp.linalg.norm(reference - self.z_init)
        denominator = cp.linalg.norm(reference)
        return difference / cp.where(denominator > 0, denominator, 1.)


__all__ = ["MegaPCG", "mega_kernel", "kernel_source", "grid_size", "variant"]
