"""Numerics shared by the model: QAT fake-quant, RoPE/YaRN, mHC Sinkhorn, sparse attention.

Each function mirrors a TileLang kernel of the official inference/kernel.py; the docstrings say
which, and tests/test_parity.py checks them against a CPU emulation of those kernels.
"""

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np

FP8_MAX = 448.0
FP4_MAX = 6.0


def _pow2_ceil_log2(x: mx.array) -> mx.array:
    """2**ceil(log2(x)) for positive normal float32 x, by the same bit manipulation as the
    kernels' fast_round_scale."""
    bits = x.astype(mx.float32).view(mx.uint32)
    exp = (bits >> 23) & 0xFF
    exp = exp + ((bits & 0x7FFFFF) != 0).astype(mx.uint32)
    return (exp << 23).view(mx.float32)


def round_e4m3(x: mx.array) -> mx.array:
    """Round float32 to the nearest e4m3 value (inputs are pre-clamped to +-448)."""
    return mx.from_fp8(mx.to_fp8(x), dtype=mx.float32)


def round_e2m1(x: mx.array) -> mx.array:
    """Round to the nearest e2m1 value, ties to even mantissa (inputs pre-clamped to +-6)."""
    a = mx.abs(x)
    q = mx.where(
        a <= 0.25, 0.0,
        mx.where(a < 0.75, 0.5,
        mx.where(a <= 1.25, 1.0,
        mx.where(a < 1.75, 1.5,
        mx.where(a <= 2.5, 2.0,
        mx.where(a < 3.5, 3.0,
        mx.where(a <= 5.0, 4.0, 6.0)))))))
    return mx.where(x < 0, -q, q)


def act_quant(x: mx.array, block: int = 32) -> mx.array:
    return _act_quant_c[block](x)


def _act_quant(x: mx.array, block: int = 32) -> mx.array:
    """kernel.act_quant(..., scale_fmt='ue8m0', inplace=True): fp8 fake-quant per `block` along
    the last dim with power-of-two scales; returns x's dtype."""
    shape, dtype = x.shape, x.dtype
    xf = x.astype(mx.float32).reshape(-1, shape[-1] // block, block)
    amax = mx.maximum(mx.abs(xf).max(axis=-1, keepdims=True), 1e-4)
    s = _pow2_ceil_log2(amax / FP8_MAX)
    y = round_e4m3(mx.clip(xf / s, -FP8_MAX, FP8_MAX)) * s
    return y.reshape(shape).astype(dtype)


def fp4_act_quant(x: mx.array, block: int = 32, e4m3_scale: bool = False) -> mx.array:
    return _fp4_c[(block, e4m3_scale)](x)


def _fp4_act_quant(x: mx.array, block: int = 32, e4m3_scale: bool = False) -> mx.array:
    """kernel.fp4_act_quant(..., inplace=True): fp4 fake-quant. Power-of-two scales (indexer) or,
    with e4m3_scale, scales rounded to e4m3 (compressed KV, block 16)."""
    shape, dtype = x.shape, x.dtype
    xf = x.astype(mx.float32).reshape(-1, shape[-1] // block, block)
    amax = mx.abs(xf).max(axis=-1, keepdims=True)
    if e4m3_scale:
        s = round_e4m3(mx.maximum(amax, FP4_MAX * 2.0**-9) / FP4_MAX)
    else:
        s = _pow2_ceil_log2(mx.maximum(amax, FP4_MAX * 2.0**-126) / FP4_MAX)
    y = round_e2m1(mx.clip(xf / s, -FP4_MAX, FP4_MAX)) * s
    return y.reshape(shape).astype(dtype)


def rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    """RMSNorm in fp32, weight applied before casting back (matches the reference exactly; the
    model's eps is 1e-20, below what mx.fast.rms_norm guarantees to honour)."""
    return _rms_c(x, w, mx.array(eps, dtype=mx.float32))


@mx.compile
def _rms_c(x, w, eps):
    xf = x.astype(mx.float32)
    y = xf * mx.rsqrt(mx.square(xf).mean(-1, keepdims=True) + eps)
    return (w.astype(mx.float32) * y).astype(x.dtype)


# ------------------------------------------------------------------------------ rope


@lru_cache(8)
def rope_table(dim: int, original_seq_len: int, base: float, factor: float, beta_fast: int, beta_slow: int):
    """Per-pair inverse frequencies with YaRN ramp (precompute_freqs_cis), as numpy float32."""
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / max(high - low, 1e-3), 0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs.astype(np.float32)


class Rope:
    def __init__(self, dim, original_seq_len, base, factor, beta_fast, beta_slow):
        self.inv = mx.array(rope_table(dim, original_seq_len, base, factor, beta_fast, beta_slow))

    def cos_sin(self, positions: mx.array):
        # angles in float32 like torch.outer(arange, freqs) followed by torch.polar
        ang = positions.astype(mx.float32)[:, None] * self.inv[None, :]
        return mx.cos(ang), mx.sin(ang)

    @staticmethod
    def apply(x: mx.array, cs, inverse: bool = False) -> mx.array:
        """Rotate adjacent pairs of the last dim. x: [L, ..., rd]; cos/sin: [L, rd/2]."""
        cos, sin = cs
        if inverse:
            sin = -sin
        shape = x.shape
        xf = x.astype(mx.float32).reshape(*shape[:-1], -1, 2)
        while cos.ndim < xf.ndim - 1:
            cos, sin = cos[:, None], sin[:, None]
        a, b = xf[..., 0], xf[..., 1]
        y = mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1)
        return y.reshape(shape).astype(x.dtype)


def rope_tail(x: mx.array, cs, rd: int, inverse: bool = False) -> mx.array:
    """Apply RoPE to the last `rd` dims only (the model's `x[..., -rd:]` in-place rotations)."""
    return mx.concatenate([x[..., :-rd], Rope.apply(x[..., -rd:], cs, inverse)], axis=-1)


# ------------------------------------------------------------------------------ mHC


def hc_split_sinkhorn(mixes: mx.array, scale: mx.array, base: mx.array, hc: int, iters: int, eps: float):
    key = (hc, iters, eps)
    if key not in _sinkhorn_c:
        _sinkhorn_c[key] = mx.compile(lambda m, s, b: _hc_split_sinkhorn(m, s, b, hc, iters, eps))
    return _sinkhorn_c[key](mixes, scale, base)


_sinkhorn_c: dict = {}


def _hc_split_sinkhorn(mixes: mx.array, scale: mx.array, base: mx.array, hc: int, iters: int, eps: float):
    """kernel.hc_split_sinkhorn. mixes: [..., (2+hc)*hc] fp32 -> pre [..., hc], post [..., hc],
    comb [..., hc, hc] (doubly stochastic)."""
    pre = mx.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * mx.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]
    comb = comb.reshape(*comb.shape[:-1], hc, hc)
    comb = mx.softmax(comb, axis=-1, precise=True) + eps
    comb = comb / (comb.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + eps)
        comb = comb / (comb.sum(-2, keepdims=True) + eps)
    return pre, post, comb


# ------------------------------------------------------------------------------ attention


def index_head_sum(s: mx.array, w: mx.array) -> mx.array:
    """The indexer's head reduction, bf16(sum_h bf16(relu(s_h) * w_h))  -- s [R, H, T] bf16 (the
    rounded q.k), w [R, H] bf16 -> [R, T] bf16. One pass instead of three over the [R, H, T]
    tensor (16x faster at 32K keys); the same per-element roundings as the elementwise form."""
    R, H, T = s.shape
    return _index_head_sum_kernel()(  # 4 keys per thread: 1.47 -> 1.28 ms for [4, 32, 1M] (same sums, same order)
        inputs=[s, w], grid=((T + 3) // 4, R, 1), threadgroup=(256, 1, 1), output_shapes=[(R, T)], output_dtypes=[mx.bfloat16]
    )[0]


@lru_cache(maxsize=None)
def _index_head_sum_kernel():
    src = """
        uint r = thread_position_in_grid.y, t0 = thread_position_in_grid.x * 4u;
        int H = s_shape[1], T = s_shape[2];
        if (t0 >= (uint)T) return;
        uint nt = min(4u, (uint)T - t0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int h = 0; h < H; h++) {
            float wh = static_cast<float>(w[r * H + h]);
            size_t b = ((size_t)r * H + h) * T + t0;
            float x0 = static_cast<float>(s[b]);
            float x1 = nt > 1u ? static_cast<float>(s[b + 1]) : 0.0f;
            float x2 = nt > 2u ? static_cast<float>(s[b + 2]) : 0.0f;
            float x3 = nt > 3u ? static_cast<float>(s[b + 3]) : 0.0f;
            a0 += static_cast<float>(static_cast<bfloat16_t>(max(x0, 0.0f) * wh));
            a1 += static_cast<float>(static_cast<bfloat16_t>(max(x1, 0.0f) * wh));
            a2 += static_cast<float>(static_cast<bfloat16_t>(max(x2, 0.0f) * wh));
            a3 += static_cast<float>(static_cast<bfloat16_t>(max(x3, 0.0f) * wh));
        }
        size_t o = (size_t)r * T + t0;
        out[o] = static_cast<bfloat16_t>(a0);
        if (nt > 1u) out[o + 1] = static_cast<bfloat16_t>(a1);
        if (nt > 2u) out[o + 2] = static_cast<bfloat16_t>(a2);
        if (nt > 3u) out[o + 3] = static_cast<bfloat16_t>(a3);
    """
    return mx.fast.metal_kernel(name="index_head_sum", input_names=["s", "w"], output_names=["out"], source=src)


# ------------------------------------------------------------------------------ indexer top-k (radix select)

TOPK_SEG = 8192  # keys per threadgroup in the top-k kernels

_TOPK_HEADER = """
inline uint idx_key(uint b, int p, int vis) {
    // model.topk_positions' monotone 16-bit key of a bf16 score: -0 == +0, NaN == -inf; past `vis` the score is -inf
    if (p >= vis) return 0x007Fu;
    uint m = b & 0x7FFFu;
    if (m > 0x7F80u) return 0x007Fu;
    if (m == 0u) return 0x8000u;
    return (b & 0x8000u) ? (0xFFFFu - b) : (b | 0x8000u);
}
"""


def topk_sorted(score: mx.array, k: int, visible: mx.array | None = None) -> mx.array:
    """The indexer's top-k as attention consumes it: for each row of score [R, T] (bf16 values; a float32 input must
    hold bf16 values), the k best positions in model.topk_positions' total order (higher score first, the earlier
    position on ties, -0 == +0, NaN never better than -inf), listed in ascending position order, with -1 for a pick
    whose score is -inf or NaN or whose position is >= visible[r] (those scores count as -inf). k >= T lists every
    position. Equals topk_positions -> sort -> the -inf / visible checks of Attention._index_block, element for element.

    A radix select on the 16-bit key instead of a 64-bit (key, position) argpartition: an 8-bit histogram of the high
    byte per segment, the threshold bucket, a histogram of the low byte inside it, then each segment writes its picks
    in position order at an offset fixed by the counts (the threshold value's ties go to the earliest positions)."""
    R, T = score.shape
    s16 = (score if score.dtype == mx.bfloat16 else score.astype(mx.bfloat16)).view(mx.uint16)
    vis = mx.full((R,), T, dtype=mx.int32) if visible is None else visible.astype(mx.int32).reshape(R)
    if k >= T:
        pos = mx.arange(T, dtype=mx.int32)[None, :]
        m = s16 & 0x7FFF
        ok = (m <= 0x7F80) & (s16 != 0xFF80) & (pos < vis[:, None])
        out = mx.where(ok, pos, -1).astype(mx.int32)
        return mx.concatenate([out, mx.full((R, k - T), -1, dtype=mx.int32)], axis=1) if k > T else out
    S = -(-T // TOPK_SEG)
    grid, tg = (256 * S, R, 1), (256, 1, 1)
    hist, thresh, plan, write = _topk_kernels()
    hist_hi = hist(inputs=[s16, vis, mx.zeros((R, 2), dtype=mx.int32)], template=[("SEG", TOPK_SEG), ("LO", False)],
                   grid=grid, threadgroup=tg, output_shapes=[(R, S, 256)], output_dtypes=[mx.uint32])[0]
    th = thresh(inputs=[hist_hi], template=[("KSEL", k)], grid=(256, R, 1), threadgroup=tg,
                output_shapes=[(R, 2)], output_dtypes=[mx.int32])[0]
    hist_lo = hist(inputs=[s16, vis, th], template=[("SEG", TOPK_SEG), ("LO", True)],
                   grid=grid, threadgroup=tg, output_shapes=[(R, S, 256)], output_dtypes=[mx.uint32])[0]
    pl, kth = plan(inputs=[hist_hi, hist_lo, th], template=[("KSEL", k)], grid=(256, R, 1), threadgroup=tg,
                   output_shapes=[(R, S, 4), (R,)], output_dtypes=[mx.uint32, mx.uint32])
    return write(inputs=[s16, vis, pl, kth], template=[("SEG", TOPK_SEG), ("KSEL", k)], grid=grid, threadgroup=tg,
                 output_shapes=[(R, k)], output_dtypes=[mx.int32], init_value=-1)[0]


def candidate_blocks(score: mx.array, visible: mx.array, topk_blocks: int, block: int) -> mx.array:
    """model.select_candidate_blocks as block indices: [L, topk_blocks] int32, the kept blocks in ascending order and
    -1 after them, instead of an [L, T] bool mask. score: [L, T] bf16 values; positions >= visible count as -inf."""
    L, T = score.shape
    s = score.astype(mx.bfloat16)
    s = mx.where(mx.arange(T)[None, :] < visible[:, None], s, mx.array(-mx.inf, dtype=mx.bfloat16))
    pad = -T % block
    if pad:
        s = mx.concatenate([s, mx.full((L, pad), -mx.inf, dtype=mx.bfloat16)], axis=-1)
    bmax = s.reshape(L, -1, block).max(axis=-1)
    nb = bmax.shape[-1]
    last = (visible - 1) // block  # the query's own block always survives level one
    bmax = mx.where(mx.arange(nb)[None, :] == last[:, None], mx.array(mx.inf, dtype=mx.bfloat16), bmax)
    return topk_sorted(bmax, topk_blocks)


@lru_cache(maxsize=None)
def _topk_kernels():
    hist = """
        uint seg = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x, tpg = threads_per_threadgroup.x;
        uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        int T = s_shape[1];
        int S = (T + SEG - 1) / SEG;
        threadgroup atomic_uint h[8 * 256];
        for (uint i = tid; i < 8u * 256u; i += tpg) atomic_store_explicit(&h[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int vis = vis_[r];
        int hi = LO ? th[2 * r] : -1;
        uint sub = (sg & 7u) * 256u;
        int p0 = (int)seg * SEG, p1 = min(p0 + SEG, T);
        for (int t0 = p0; t0 < p1; t0 += (int)tpg) {
            int p = t0 + (int)tid;
            uint key = p < p1 ? idx_key((uint)s[(size_t)r * T + p], p, vis) : 0u;
            bool pend = p < p1 && (!LO || (int)(key >> 8) == hi);
            uint bin = LO ? (key & 0xFFu) : (key >> 8);
            // one atomic per distinct bin in the simdgroup: the scores crowd into a few buckets
            while (simd_any(pend)) {
                ulong m = (ulong)simd_ballot(pend);
                ushort first = (ushort)ctz(m);
                uint lead = simd_shuffle(bin, first);
                bool mine = pend && bin == lead;
                uint cnt = simd_sum(mine ? 1u : 0u);
                if (lane == first) atomic_fetch_add_explicit(&h[sub + lead], cnt, memory_order_relaxed);
                pend = pend && !mine;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < 256u; b += tpg) {
            uint c = 0u;
            for (uint j = 0u; j < 8u; j++) c += atomic_load_explicit(&h[j * 256u + b], memory_order_relaxed);
            out[((size_t)r * S + seg) * 256u + b] = c;
        }
    """
    thresh = """
        uint r = threadgroup_position_in_grid.y, b = thread_position_in_threadgroup.x;
        int S = hist_shape[1];
        threadgroup uint tot[256];
        uint c = 0u;
        for (int s = 0; s < S; s++) c += hist[((size_t)r * S + s) * 256u + b];
        tot[b] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b == 0u) {
            uint acc = 0u; int H = 0;
            for (int j = 255; j >= 0; j--) { if (acc + tot[j] >= (uint)KSEL) { H = j; break; } acc += tot[j]; }
            th[2 * r] = H;
            th[2 * r + 1] = (int)acc;  // keys in higher buckets
        }
    """
    plan = """
        uint r = threadgroup_position_in_grid.y, tid = thread_position_in_threadgroup.x;
        int S = hist_hi_shape[1];
        int H = th[2 * r];
        threadgroup uint tot[256];
        threadgroup int l_sh[1];
        threadgroup uint g_sh[1];
        uint c = 0u;
        for (int s = 0; s < S; s++) c += hist_lo[((size_t)r * S + s) * 256u + tid];
        tot[tid] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = (uint)th[2 * r + 1]; int L = 0;
            for (int j = 255; j >= 0; j--) { if (acc + tot[j] >= (uint)KSEL) { L = j; break; } acc += tot[j]; }
            l_sh[0] = L;
            g_sh[0] = acc;  // keys above the k-th one's
            kth[r] = (uint)((H << 8) | L);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int L = l_sh[0];
        for (int s = (int)tid; s < S; s += 256) {
            size_t hb = ((size_t)r * S + s) * 256u;
            uint g = 0u;
            for (int j = H + 1; j < 256; j++) g += hist_hi[hb + j];
            for (int j = L + 1; j < 256; j++) g += hist_lo[hb + j];
            plan[((size_t)r * S + s) * 4u] = g;
            plan[((size_t)r * S + s) * 4u + 1u] = hist_lo[hb + L];
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            uint need = (uint)KSEL - g_sh[0], before = 0u, off = 0u;
            for (int s = 0; s < S; s++) {
                size_t q = ((size_t)r * S + s) * 4u;
                uint g = plan[q], e = plan[q + 1u];
                uint take = need > before ? min(need - before, e) : 0u;  // ties at the k-th key: earliest first
                before += e;
                plan[q] = take; plan[q + 1u] = off; plan[q + 2u] = g + take; plan[q + 3u] = 0u;
                off += g + take;
            }
        }
    """
    write = """
        uint seg = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x, tpg = threads_per_threadgroup.x;
        uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        uint nsg = (tpg + 31u) / 32u;
        int T = s_shape[1];
        int S = (T + SEG - 1) / SEG;
        size_t pb = ((size_t)r * S + seg) * 4u;
        uint want_eq = plan[pb], off = plan[pb + 1u], want = plan[pb + 2u];
        if (want == 0u) return;
        uint K = kth[r];
        int vis = vis_[r];
        threadgroup uint e_sg[32];
        threadgroup uint s_sg[32];
        threadgroup uint run[2];
        if (tid == 0u) { run[0] = 0u; run[1] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int p0 = (int)seg * SEG, p1 = min(p0 + SEG, T);
        for (int t0 = p0; t0 < p1; t0 += (int)tpg) {
            int p = t0 + (int)tid;
            bool v = p < p1;
            uint key = v ? idx_key((uint)s[(size_t)r * T + p], p, vis) : 0u;
            bool gt = v && key > K, eq = v && key == K;
            uint e_ex = simd_prefix_exclusive_sum(eq ? 1u : 0u);
            uint e_tot = simd_sum(eq ? 1u : 0u);
            if (lane == 0u) e_sg[sg] = e_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint e_off = 0u;
            for (uint j = 0u; j < sg; j++) e_off += e_sg[j];
            uint base_eq = run[0], base_out = run[1];
            bool sel = gt || (eq && base_eq + e_off + e_ex < want_eq);
            uint s_ex = simd_prefix_exclusive_sum(sel ? 1u : 0u);
            uint s_tot = simd_sum(sel ? 1u : 0u);
            if (lane == 0u) s_sg[sg] = s_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint s_off = 0u;
            for (uint j = 0u; j < sg; j++) s_off += s_sg[j];
            if (sel) out[(size_t)r * KSEL + off + base_out + s_off + s_ex] = key == 0x007Fu ? -1 : p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint a = 0u, b = 0u;
                for (uint j = 0u; j < nsg; j++) { a += e_sg[j]; b += s_sg[j]; }
                run[0] = base_eq + a;
                run[1] = base_out + b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (run[1] >= want) break;
        }
    """
    k = mx.fast.metal_kernel
    return (k(name="topk_hist", input_names=["s", "vis_", "th"], output_names=["out"], source=hist, header=_TOPK_HEADER),
            k(name="topk_thresh", input_names=["hist"], output_names=["th"], source=thresh),
            k(name="topk_plan", input_names=["hist_hi", "hist_lo", "th"], output_names=["plan", "kth"], source=plan),
            k(name="topk_write", input_names=["s", "vis_", "plan", "kth"], output_names=["out"], source=write, header=_TOPK_HEADER))


# ------------------------------------------------------------------------------ prefill sparse attention (gathered keys)

def gathered_attn(q: mx.array, wsrc: mx.array, widx: mx.array, comp: mx.array | None, cidx: mx.array | None,
                  sink: mx.array, scale: float) -> mx.array:
    """Attention._core's attention math without materializing the gathered keys: q [L, H, D] bf16 (H % 8 == 0,
    D % 64 == 0); keys == values, row k of query l = wsrc[widx[l, k]] for k < W, comp[cidx[l, k - W]] after
    (index -1: masked, row 0 read as the reference does); sink [H] f32. Returns [L, H, D] bf16, like
    ((p.bf16 @ g) / denom) with fp32 scores and fp32 sums: the q.k and p.v products are exact in fp32 and only the
    summation order differs from the batched GEMMs (8x8 simdgroup MMA over fp32 fragments, as MLX's own bf16 GEMM)."""
    L, H, D = q.shape
    W = widx.shape[1]
    C = 0 if cidx is None else cidx.shape[1]
    K = W + C
    assert gathered_attn_ok(H, D, K), (H, D, K)
    comp_ = wsrc if comp is None else comp  # same address space as wsrc in the kernels' key-row selection
    cidx_ = widx if cidx is None else cidx  # unused when C == 0
    scores, pv = _gathered_kernels()
    s = scores(inputs=[q, wsrc, widx, comp_, cidx_], template=[("NC", C)], grid=(256 * (K // 64), L, 1),
               threadgroup=(256, 1, 1), output_shapes=[(L, H, K)], output_dtypes=[mx.float32])[0]
    s = s * scale
    valid = widx >= 0 if cidx is None else mx.concatenate([widx >= 0, cidx >= 0], axis=1)
    s = mx.where(valid[:, None, :], s, -mx.inf)
    m = mx.maximum(s.max(-1, keepdims=True), -1e30)
    p = mx.exp(s - m)
    denom = p.sum(-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
    o = pv(inputs=[p.astype(mx.bfloat16), wsrc, widx, comp_, cidx_], template=[("NC", C)], grid=(256 * (D // 64), L, 1),
           threadgroup=(256, 1, 1), output_shapes=[(L, H, D)], output_dtypes=[mx.float32])[0]
    return (o / denom).astype(q.dtype)


def gathered_attn_ok(H: int, D: int, K: int) -> bool:
    """The shapes gathered_attn's kernels take: 64 heads, D and the key count in whole 64-wide tiles."""
    return H == 64 and D % 64 == 0 and K % 64 == 0


@lru_cache(maxsize=None)
def _gathered_kernels():
    # key row of query r at slot k: window slots read wsrc, compressed slots comp; index -1 reads row 0 (then masked)
    header = """
    #define KEY_ROW(r, k) ((k) < W ? wsrc + (size_t)max((int)widx[(r) * W + (k)], 0) * D \\
                                   : comp + (size_t)max((int)cidx[(r) * C + ((k) - W)], 0) * D)
    """
    scores = """
        // threadgroup: query row r, 64 keys [64 kr, 64 kr + 64), all 64 heads; simdgroup sg: heads [8 sg, 8 sg + 8)
        uint kr = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
        const int H = 64, D = q_shape[2], W = widx_shape[1], C = NC, K = W + C;
        threadgroup float qs[64 * 32];
        threadgroup float ks[64 * 32];
        simdgroup_float8x8 acc[8];
        for (int n = 0; n < 8; n++) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint row = tid / 4, part = (tid % 4) * 8;  // staging: 64 rows x 32 columns, 8 per thread
        const device bfloat16_t* kp = KEY_ROW(r, (int)(kr * 64 + row));
        const device bfloat16_t* qp = q + ((size_t)r * H + row) * D;
        for (int d0 = 0; d0 < D; d0 += 32) {
            for (int j = 0; j < 8; j++) {
                qs[row * 32 + part + j] = static_cast<float>(qp[d0 + part + j]);
                ks[row * 32 + part + j] = static_cast<float>(kp[d0 + part + j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < 4; j++) {
                simdgroup_float8x8 a;
                simdgroup_load(a, qs + (8 * sg) * 32 + 8 * j, 32);
                for (int n = 0; n < 8; n++) {
                    simdgroup_float8x8 b;
                    simdgroup_load(b, ks + (8 * n) * 32 + 8 * j, 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[n], a, b, acc[n]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float* op = out + ((size_t)r * H + 8 * sg) * K + kr * 64;
        for (int n = 0; n < 8; n++) simdgroup_store(acc[n], op + 8 * n, K);
    """
    pv = """
        // threadgroup: query row r, output dims [64 dr, 64 dr + 64), all 64 heads; simdgroup sg: heads [8 sg, 8 sg + 8)
        uint dr = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
        const int H = 64, D = wsrc_shape[1], W = widx_shape[1], C = NC, K = W + C;
        threadgroup float ps[64 * 32];
        threadgroup float vs[32 * 64];
        simdgroup_float8x8 acc[8];
        for (int n = 0; n < 8; n++) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint ph = tid / 4, pk = (tid % 4) * 8;        // p staging: 64 heads x 32 keys
        uint vk = tid / 8, vd = (tid % 8) * 8;        // v staging: 32 keys x 64 dims
        for (int k0 = 0; k0 < K; k0 += 32) {
            const device bfloat16_t* pp = p + ((size_t)r * H + ph) * K + k0 + pk;
            const device bfloat16_t* kp = KEY_ROW(r, k0 + (int)vk) + dr * 64 + vd;
            for (int j = 0; j < 8; j++) {
                ps[ph * 32 + pk + j] = static_cast<float>(pp[j]);
                vs[vk * 64 + vd + j] = static_cast<float>(kp[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < 4; j++) {
                simdgroup_float8x8 a;
                simdgroup_load(a, ps + (8 * sg) * 32 + 8 * j, 32);
                for (int n = 0; n < 8; n++) {
                    simdgroup_float8x8 b;
                    simdgroup_load(b, vs + (8 * j) * 64 + 8 * n, 64);
                    simdgroup_multiply_accumulate(acc[n], a, b, acc[n]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float* op = out + ((size_t)r * H + 8 * sg) * D + dr * 64;
        for (int n = 0; n < 8; n++) simdgroup_store(acc[n], op + 8 * n, D);
    """
    k = mx.fast.metal_kernel
    return (k(name="gathered_scores", input_names=["q", "wsrc", "widx", "comp", "cidx"], output_names=["out"], source=scores, header=header),
            k(name="gathered_pv", input_names=["p", "wsrc", "widx", "comp", "cidx"], output_names=["out"], source=pv, header=header))


def sparse_attn(q: mx.array, kv: mx.array, sink: mx.array, idxs: mx.array, scale: float, q_block: int = 128) -> mx.array:
    """kernel.sparse_attn for one sequence. q: [L, H, D]; kv: [N, D] (keys == values, MQA with a
    single latent head); idxs: [L, K] int32 into kv, -1 = empty slot; sink: [H] fp32 extra logit
    that only joins the softmax denominator. A query with no valid slot outputs zeros."""
    L = q.shape[0]
    outs = []
    for a in range(0, L, q_block):
        qi, ii = q[a : a + q_block], idxs[a : a + q_block]
        valid = ii >= 0
        g = kv[mx.maximum(ii, 0)]  # [l, K, D]
        s = (qi.astype(mx.float32) @ g.astype(mx.float32).swapaxes(-1, -2)) * scale  # [l, H, K]
        s = mx.where(valid[:, None, :], s, -mx.inf)
        m = mx.maximum(s.max(-1, keepdims=True), -1e30)
        p = mx.exp(s - m)
        denom = p.sum(-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
        # probabilities go through bf16 before the PV product, as in the kernel
        o = (p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom
        outs.append(o.astype(q.dtype))
    return mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]


_act_quant_c = {b: mx.compile(lambda x, b=b: _act_quant(x, b)) for b in (16, 32)}
_fp4_c = {(b, e): mx.compile(lambda x, b=b, e=e: _fp4_act_quant(x, b, e)) for b in (16, 32) for e in (False, True)}
