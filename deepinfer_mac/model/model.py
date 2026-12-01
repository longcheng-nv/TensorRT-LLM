"""DeepSeek-V4.1-Flash in MLX, for one sequence at a time.

A port of the official inference/model.py. The reference only knows two shapes of call --
a prefill from position 0 and single-token decode -- whereas this one runs any chunk of tokens
at any start position (chunked prefill, prefix reuse across chat turns, DeepInfer's SWA bounded
replay, speculative verification). All per-sequence state lives in `SeqState`, so the weights
are shared and stateless.

Routed experts never live in this module: `Weights.experts.get(layer_key, ids)` hands them over
(from the SSD stream in production, from memory in tests).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from . import ops
from .ops import Rope, act_quant, fp4_act_quant, index_head_sum, rms_norm, rope_tail


@dataclass
class Args:
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_mtp_layers: int = 3
    n_heads: int = 64
    n_routed_experts: int = 384
    n_activated_experts: int = 6
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    q_lora_rank: int = 1280
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    kv_source_layers: tuple = (2, 8, 14, 20)
    index_source_layers: tuple = (2, 8, 14, 20, 24, 28, 32, 36)
    original_seq_len: int = 65536
    rope_theta: float = 10000.0
    rope_factor: float = 16
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple = (1, 14)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    compress_rope_theta: float = 160000.0
    compress_ratios: tuple = ()
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3
    image_token_id: int = 129264
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936
    vision_max_wh_ratio: int | None = None
    vision_rope_theta: float = 10000.0

    @classmethod
    def from_dict(cls, d: dict) -> "Args":
        names = cls.__dataclass_fields__
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in names}
        return cls(**kw)

    def moe(self, layer_id: int) -> tuple[int, int]:
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return self.dspark_n_routed_experts, self.dspark_n_activated_experts


# ------------------------------------------------------------------------------ linear layers


class Linear:
    """bf16/fp32 weight, MLX mxfp8 (bit-exact from the fp8 checkpoint) or affine-quantized.
    fp8-quantized weights get their activations fp8-fake-quantized first, as the reference's
    fp8_gemm path does."""

    def __init__(self, d: dict, name: str, dtype=None):
        self.w = d[name + ".weight"]
        self.scales = d.get(name + ".scales")
        self.biases = d.get(name + ".biases")
        self.mode = "affine" if self.biases is not None else "mxfp8"
        if self.scales is None and dtype is not None:
            self.w = self.w.astype(dtype)
        if self.scales is not None:
            self.bits = 32 * self.w.shape[1] // (self.scales.shape[1] * (32 if self.mode == "mxfp8" else 64)) if self.mode == "affine" else 8
            self.group = 32 if self.mode == "mxfp8" else 64

    def __call__(self, x: mx.array) -> mx.array:
        if self.scales is None:
            return x.astype(self.w.dtype) @ self.w.T
        if self.mode == "mxfp8":
            x = act_quant(x)
        return mx.quantized_matmul(
            x, self.w, self.scales, self.biases, transpose=True, group_size=self.group, bits=self.bits, mode=self.mode
        )

    def rows(self, a: int, b: int) -> "Linear":
        """The output rows [a, b) as their own Linear (for the grouped wo_a)."""
        out = object.__new__(Linear)
        out.__dict__.update(self.__dict__)
        out.w = self.w[a:b]
        out.scales = None if self.scales is None else self.scales[a:b]
        out.biases = None if self.biases is None else self.biases[a:b]
        return out


class MergedLinear:
    """opt-iter5: two quantized Linears over the same input as ONE quantized_matmul (weights and
    scales concatenated along the output dim), split afterwards. Same arithmetic per output row;
    saves a matmul launch and an activation fake-quant per call (wq_a+wkv, shared w1+w3)."""

    def __init__(self, a: "Linear", b: "Linear"):
        self.merged = a.scales is not None and b.scales is not None and (a.mode, a.bits, a.group) == (b.mode, b.bits, b.group)
        self.n_a = a.w.shape[0]
        if not self.merged:
            self.a, self.b = a, b
            return
        self.mode, self.bits, self.group = a.mode, a.bits, a.group
        self.w = mx.concatenate([a.w, b.w])
        self.scales = mx.concatenate([a.scales, b.scales])
        self.biases = None if a.biases is None else mx.concatenate([a.biases, b.biases])

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        if not self.merged:
            return self.a(x), self.b(x)
        if self.mode == "mxfp8":
            x = act_quant(x)
        y = mx.quantized_matmul(x, self.w, self.scales, self.biases, transpose=True, group_size=self.group, bits=self.bits, mode=self.mode)
        return y[..., : self.n_a], y[..., self.n_a :]


class GroupedLinear:
    """wo_a: block-diagonal over groups (each group projects only its own heads). One batched
    gather_qmm over the groups instead of a matmul per group."""

    def __init__(self, lin: Linear, groups: int):
        self.lin, self.g = lin, groups
        rows = lin.w.shape[0] // groups
        if lin.scales is not None:
            self.w = lin.w.reshape(groups, rows, -1)
            self.scales = lin.scales.reshape(groups, rows, -1)
            self.biases = None if lin.biases is None else lin.biases.reshape(groups, rows, -1)
            self.idx = mx.arange(groups, dtype=mx.uint32)
        else:
            self.w = lin.w.reshape(groups, rows, -1)

    def __call__(self, o: mx.array) -> mx.array:
        """o: [L, groups, in] -> [L, groups * rows]"""
        L = o.shape[0]
        x = o.swapaxes(0, 1)[:, None]  # [g, 1, L, in]
        if self.lin.scales is None:
            y = x.astype(self.w.dtype) @ self.w.swapaxes(-1, -2)[:, None]
        else:
            y = mx.gather_qmm(x, self.w, self.scales, self.biases, lhs_indices=self.idx, rhs_indices=self.idx,
                              transpose=True, group_size=self.lin.group, bits=self.lin.bits, mode=self.lin.mode)
        return y.reshape(self.g, L, -1).swapaxes(0, 1).reshape(L, -1)


@dataclass
class ExpertWeights:
    """One routed expert: per projection (packed, scales, biases-or-None, bits, mode)."""

    w1: tuple
    w3: tuple
    w2: tuple


def _qmm(x, p):
    q, s, b, bits, mode = p
    if s.dtype == mx.uint16 and mode == "affine":  # bf16 bits as stored on SSD
        s, b = s.view(mx.bfloat16), b.view(mx.bfloat16)
    group = 32 if mode.startswith("mx") else 64
    return mx.quantized_matmul(x, q, s, b, transpose=True, group_size=group, bits=bits, mode=mode)


def swiglu(gate: mx.array, up: mx.array, limit: float) -> mx.array:
    return _swiglu_c(gate, up, mx.array(limit, dtype=mx.float32))


@mx.compile
def _swiglu_c(gate, up, limit):
    gate, up = gate.astype(mx.float32), up.astype(mx.float32)
    up = mx.where(limit > 0, mx.clip(up, -limit, limit), up)
    gate = mx.where(limit > 0, mx.minimum(gate, limit), gate)
    return gate * mx.sigmoid(gate) * up


def run_expert(xq: mx.array, e: ExpertWeights, weights: mx.array | None, limit: float) -> mx.array:
    """xq: the fp8-fake-quantized input rows (quantized once per MoE call)."""
    key = tuple(p[3:] for p in (e.w1, e.w3, e.w2)) + (e.w1[2] is None,)
    f = _expert_fns.get(key)
    if f is None:
        f = _expert_fns[key] = mx.compile(lambda xq, w, lim, a1, b1, c1, a3, b3, c3, a2, b2, c2: _expert(
            xq, w, lim, (a1, b1, c1, *key[0]), (a3, b3, c3, *key[1]), (a2, b2, c2, *key[2])))
    w = weights if weights is not None else mx.ones((xq.shape[0], 1), dtype=mx.float32)
    return f(xq, w, mx.array(limit, dtype=mx.float32), *e.w1[:3], *e.w3[:3], *e.w2[:3])


_expert_fns: dict = {}
_ffn_fns: dict = {}


def _per_expert_ffn(x, wk, slots, p1, p3, p2, limit, dtype):
    """Prefill: pairs sorted by slot; one quantized_matmul per expert over its contiguous rows."""
    slots = np.asarray(slots)
    cuts = np.flatnonzero(np.diff(slots)) + 1
    starts, ends = np.concatenate([[0], cuts]), np.concatenate([cuts, [len(slots)]])
    lim = mx.array(limit, dtype=mx.float32)
    outs = []
    for a0, a1 in zip(starts.tolist(), ends.tolist()):
        sl = int(slots[a0])
        xe = x[a0:a1]
        mm = lambda v, p: mx.quantized_matmul(v, p[0][sl], p[1][sl], p[2][sl], transpose=True, group_size=64, bits=p[3])
        h = act_quant((wk[a0:a1] * _swiglu_c(mm(xe, p1), mm(xe, p3), lim)).astype(dtype))
        outs.append(mm(h, p2).astype(mx.float32))
    return outs[0] if len(outs) == 1 else mx.concatenate(outs)


def _slab_ffn(xr, rhs, wk, limit, p1, p3, p2):
    """Routed SwiGLU over slab slots: three gather_qmm + activation, compiled as one graph."""
    g = mx.gather_qmm(xr, *p1[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p1[3], sorted_indices=True)
    u = mx.gather_qmm(xr, *p3[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p3[3], sorted_indices=True)
    h = act_quant((wk * _swiglu_c(g, u, limit)).astype(xr.dtype))
    o = mx.gather_qmm(h, *p2[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p2[3], sorted_indices=True)
    return o.reshape(-1, o.shape[-1]).astype(mx.float32)


def _expert(xq, w, limit, p1, p3, p2):
    h = _swiglu_c(_qmm(xq, p1), _qmm(xq, p3), limit)
    return _qmm(act_quant(((w * h).astype(xq.dtype))), p2)


# ------------------------------------------------------------------------------ caches


class Ring:
    """A layer's sliding-window KV: `window` slots plus the position each one holds (-1 empty)."""

    def __init__(self, window: int, dim: int):
        self.kv = mx.zeros((window, dim), dtype=mx.bfloat16)
        self.pos = np.full(window, -1, dtype=np.int64)

    def copy(self) -> "Ring":
        r = object.__new__(Ring)
        r.kv, r.pos = self.kv, self.pos.copy()
        return r


class Growable:
    """Append-only [n, dim] buffer, grown in steps (like mlx-lm's KVCache)."""

    STEP = 1024

    def __init__(self, dim: int, dtype=mx.bfloat16):
        self.buf = mx.zeros((0, dim), dtype=dtype)
        self.n = 0

    def append(self, x: mx.array):
        need = self.n + x.shape[0]
        if need > self.buf.shape[0]:
            grow = max(self.STEP, need - self.buf.shape[0])
            self.buf = mx.concatenate([self.buf, mx.zeros((grow, self.buf.shape[1]), dtype=self.buf.dtype)])
        self.buf[self.n : need] = x.astype(self.buf.dtype)
        self.n = need

    def view(self, n: int | None = None) -> mx.array:
        return self.buf[: self.n if n is None else n]

    def truncate(self, n: int):
        self.n = min(self.n, n)


@dataclass
class CompressorState:
    ratio: int
    kv: Growable  # RoPE'd, fp4-fake-quantized compressed latents
    index_k: Growable | None  # indexer keys derived from the same latents
    tail_kv: mx.array | None = None  # incomplete group carried over (fp32, pre-pool)
    tail_score: mx.array | None = None


@dataclass
class SeqState:
    """Everything one sequence carries between forward calls."""

    rings: list[Ring]
    comp: dict[int, CompressorState]
    tokens: list[int] = field(default_factory=list)
    compressed_ids: list[int] = field(default_factory=list)  # engram token history
    pos: int = 0  # tokens fed so far
    mtp_rings: list[Ring] = field(default_factory=list)

    def snapshot(self) -> dict:
        """Cheap rollback point for speculative decoding: arrays are immutable values."""
        return {
            "rings": [r.copy() for r in self.rings],
            "mtp_rings": [r.copy() for r in self.mtp_rings],
            "comp": {k: (c.kv.n, None if c.index_k is None else c.index_k.n, c.tail_kv, c.tail_score) for k, c in self.comp.items()},
            "tokens": len(self.tokens),
            "compressed": len(self.compressed_ids),
            "pos": self.pos,
        }

    def restore(self, snap: dict):
        self.rings = snap["rings"]
        self.mtp_rings = snap["mtp_rings"]
        for k, (n, nk, tk, ts) in snap["comp"].items():
            c = self.comp[k]
            c.kv.truncate(n)
            if c.index_k is not None:
                c.index_k.truncate(nk)
            c.tail_kv, c.tail_score = tk, ts
        del self.tokens[snap["tokens"] :]
        del self.compressed_ids[snap["compressed"] :]
        self.pos = snap["pos"]


class Shared:
    """What attention layers hand down the stack within one forward (SharedAttentionRuntime)."""

    def __init__(self):
        self.mk: dict = {}  # per-token values shared by the fused decode layers (rope tables, window indices)
        self.comp: CompressorState | None = None
        self.index_k: Growable | None = None
        self.topk: mx.array | None = None
        # level one of the two-level top-k, from the candidate source for the rows the layers after it see: with the
        # fast indexer [rows, candidate_topk_blocks] int32 block indices (ascending, -1 after) for rows >= cand_from
        # (a bounded-replay chunk's decoder rows; none when its decoder replays nothing), else an [rows, T] bool mask
        self.candidates: mx.array | None = None
        self.cand_from = 0


# ------------------------------------------------------------------------------ attention


def _compact_candidates(a) -> bool:
    """Whether the layers after the candidate source can score only the candidate blocks and still pick exactly what
    scoring every key would: at least index_topk finite keys survive level one whenever some visible block is cut,
    so no -inf key outside the candidates is ever picked (true for the model: 2047 * 8 + 1 >= 512)."""
    return (a.candidate_topk_blocks - 1) * a.candidate_block_size + 1 >= a.index_topk


class Attention:
    INDEX_SCORE_BUDGET = 1 << 27  # elements of the [rows, heads, T] indexer score per query block
    # radix-select top-k (ops.topk_sorted), level-one candidates only for the rows that use them, as block indices, and
    # candidate-only scoring after the candidate source; the same picks as the original path (DEEPINFER_FAST_INDEXER=0)
    FAST_INDEXER = os.environ.get("DEEPINFER_FAST_INDEXER", "1") != "0"
    CAND_ROW_BLOCK = 32  # rows per gather of candidate keys ([rows, topk_blocks * block, D] bf16)
    INDEX_ROW_BLOCK = 64  # fast path: query rows per top-k (scores built in key slices; 1M keys: [64, T] bf16 = 128 MB)

    def __init__(self, a: Args, layer_id: int, d: dict, is_backbone: bool = True):
        self.a, self.layer_id = a, layer_id
        self.ratio = a.compress_ratios[layer_id]
        self.is_kv_source = is_backbone and layer_id in a.kv_source_layers
        self.is_index_source = is_backbone and layer_id in a.index_source_layers
        self.owns_index_k = self.is_index_source and layer_id in a.kv_source_layers
        self.is_candidate_source = layer_id == a.candidate_source_layer
        self.uses_candidates = 0 <= a.candidate_source_layer < layer_id
        self.sink = d["attn.attn_sink"].astype(mx.float32)
        self.wq_a_kv = MergedLinear(Linear(d, "attn.wq_a"), Linear(d, "attn.wkv"))  # opt-iter5: one matmul for both
        self.q_norm = d["attn.q_norm.weight"]
        self.wq_b = Linear(d, "attn.wq_b")
        self.kv_norm = d["attn.kv_norm.weight"]
        self.wo_a = GroupedLinear(Linear(d, "attn.wo_a"), a.o_groups)
        self.wo_b = Linear(d, "attn.wo_b")
        self.scale = a.head_dim**-0.5
        if self.ratio:
            self.rope = Rope(a.rope_head_dim, a.original_seq_len, a.compress_rope_theta, a.rope_factor, a.beta_fast, a.beta_slow)
        else:
            self.rope = Rope(a.rope_head_dim, 0, a.rope_theta, a.rope_factor, a.beta_fast, a.beta_slow)
        if self.is_kv_source:
            self.c_wkv = Linear(d, "attn.compressor.wkv", dtype=mx.float32 if self.ratio > 1 else None)
            self.c_wgate = Linear(d, "attn.compressor.wgate", dtype=mx.float32) if self.ratio > 1 else None
            self.c_norm = d["attn.compressor.norm.weight"]
        if self.is_index_source:
            self.i_wq_b = Linear(d, "attn.indexer.wq_b")
            self.i_weights_proj = Linear(d, "attn.indexer.weights_proj")
            if self.owns_index_k:
                self.i_wk = Linear(d, "attn.indexer.wk")
                self.i_k_norm = d["attn.indexer.k_norm.weight"]

    # -- compressor

    def _compress(self, x: mx.array, c: CompressorState) -> mx.array | None:
        """New complete groups' pooled latents (pre-RoPE, normed, bf16), or None."""
        eps = self.a.norm_eps
        if self.ratio == 1:
            return rms_norm(self.c_wkv(x), self.c_norm, eps)
        xf = x.astype(mx.float32)
        kv, score = self.c_wkv(xf), self.c_wgate(xf)
        if c.tail_kv is not None:
            kv, score = mx.concatenate([c.tail_kv, kv]), mx.concatenate([c.tail_score, score])
        n = kv.shape[0]
        full = n // self.ratio * self.ratio
        c.tail_kv = kv[full:] if full < n else None
        c.tail_score = score[full:] if full < n else None
        if full == 0:
            return None
        kv = kv[:full].reshape(-1, self.ratio, kv.shape[-1])
        score = score[:full].reshape(-1, self.ratio, score.shape[-1])
        pooled = (kv * mx.softmax(score, axis=1, precise=True)).sum(axis=1)
        return rms_norm(pooled.astype(x.dtype), self.c_norm, eps)

    # -- indexer

    def _indexer(self, x, qr, latent, first_group, positions, sh: Shared, c: CompressorState, end: int):
        a, r, rd = self.a, self.ratio, self.a.rope_head_dim
        if self.owns_index_k:
            if latent is not None:
                gpos = mx.arange(first_group, first_group + latent.shape[0]) * r
                k = rms_norm(self.i_wk(latent), self.i_k_norm, a.norm_eps)
                k = fp4_act_quant(rope_tail(k, self.rope.cos_sin(gpos), rd))
                c.index_k.append(k)
            sh.index_k = c.index_k
        L = x.shape[0]
        q = self.i_wq_b(qr).reshape(L, a.index_n_heads, a.index_head_dim)
        q = fp4_act_quant(rope_tail(q, self.rope.cos_sin(positions), rd))
        visible = (positions + 1) // r  # compressed positions each query may see
        T = end // r
        index_k = sh.index_k.view(T).astype(mx.bfloat16)
        w = (self.i_weights_proj(x).astype(mx.float32) * (a.index_head_dim**-0.5 * a.index_n_heads**-0.5)).astype(mx.bfloat16)
        fast = self.FAST_INDEXER
        if fast and self.uses_candidates and _compact_candidates(a):
            return self._index_candidates(q, w, visible, index_k, T, sh)
        block = self._index_block_fast if fast else self._index_block
        # query blocks keep the [rows, heads, T] score tensor near 512 MB at long context; the fast path takes
        # INDEX_ROW_BLOCK rows at a time and scores them in key slices of that size instead (one top-k per row block)
        QB = self.INDEX_ROW_BLOCK if fast else max(1, self.INDEX_SCORE_BUDGET // (a.index_n_heads * max(T, 1)))
        outs, cands = [], []
        for b0 in range(0, L, QB):
            b1 = min(L, b0 + QB)
            idx, cand = block(q[b0:b1], w[b0:b1], visible[b0:b1], index_k, T, sh, b0, b1)
            outs.append(idx)
            if cand is not None:
                cands.append(cand)
        if cands:
            sh.candidates = cands[0] if len(cands) == 1 else mx.concatenate(cands)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs)

    def _index_block(self, q, w, visible, index_k, T, sh: Shared, b0: int, b1: int):
        a = self.a
        # bf16 roundings at the same points as the reference's torch ops, so near-ties in the
        # top-k resolve the same way. q and k are fp4 values with power-of-two scales: bf16 holds
        # them exactly and their products sum exactly in the fp32 accumulator, so a bf16 matmul
        # (one rounding at the end) equals the reference's fp32 einsum + cast, at 2.4x the speed
        bf = mx.bfloat16
        score = mx.einsum("lhd,td->lht", q.astype(bf), index_k)
        score = index_head_sum(score, w).astype(mx.float32)  # [rows, T]
        reach = mx.arange(T)[None, :] < visible[:, None]
        score = mx.where(reach, score, -mx.inf)
        cand = None
        if self.is_candidate_source:
            cand = select_candidate_blocks(score, visible, a.candidate_topk_blocks, a.candidate_block_size)
        elif self.uses_candidates:
            score = mx.where(sh.candidates[b0:b1], score, -mx.inf)
        n = q.shape[0]
        k = min(a.index_topk, T)
        idx = topk_positions(score, k) if k < T else mx.broadcast_to(mx.arange(T), (n, T))
        idx = mx.sort(idx.astype(mx.int32), axis=-1)
        ok = mx.take_along_axis(score, idx, axis=-1) > -mx.inf
        idx = mx.where(ok & (idx < visible[:, None]), idx, -1).astype(mx.int32)
        if k < a.index_topk:  # fixed width keeps the attention kernel's shapes constant
            idx = mx.concatenate([idx, mx.full((n, a.index_topk - k), -1, dtype=mx.int32)], axis=-1)
        if n > 1:  # prefill: bound the live [rows, heads, T] score tensors per query block
            mx.eval(idx, *(() if cand is None else (cand,)))
        # decode (n == 1): stay lazy -- the sync here only serialized the GPU pipeline per index layer
        return idx, cand

    def _index_block_fast(self, q, w, visible, index_k, T, sh: Shared, b0: int, b1: int):
        """_index_block with ops.topk_sorted (radix select, already in the attention's order) and level-one candidates
        only for rows >= sh.cand_from, as block indices when the layers after this one score only those."""
        a = self.a
        n = q.shape[0]
        qb = q.astype(mx.bfloat16)
        tc = max(1, self.INDEX_SCORE_BUDGET // (n * a.index_n_heads))  # keys per slice: [rows, heads, tc] stays in budget
        parts = [index_head_sum(mx.einsum("lhd,td->lht", qb, index_k[t0 : t0 + tc]), w) for t0 in range(0, T, tc)]
        s = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)  # [rows, T] bf16
        cand = None
        lo = max(b0, sh.cand_from)
        if self.is_candidate_source and lo < b1:
            sv, vv = s[lo - b0 :], visible[lo - b0 :]
            if _compact_candidates(a):
                cand = ops.candidate_blocks(sv, vv, a.candidate_topk_blocks, a.candidate_block_size)
            else:  # small configs: the mask, for these rows only
                sf = mx.where(mx.arange(T)[None, :] < vv[:, None], sv.astype(mx.float32), -mx.inf)
                cand = select_candidate_blocks(sf, vv, a.candidate_topk_blocks, a.candidate_block_size)
        elif self.uses_candidates:  # small configs: score every key, mask with the candidates of these rows
            s = mx.where(sh.candidates[b0:b1], s, mx.array(-mx.inf, dtype=mx.bfloat16))
        k = min(a.index_topk, T)
        idx = ops.topk_sorted(s, k, visible)
        if k < a.index_topk:
            idx = mx.concatenate([idx, mx.full((n, a.index_topk - k), -1, dtype=mx.int32)], axis=-1)
        if n > 1:
            mx.eval(idx, *(() if cand is None else (cand,)))
        return idx, cand

    def _index_candidates(self, q, w, visible, index_k, T, sh: Shared):
        """A layer after the candidate source scores only the keys of its rows' candidate blocks, as the official
        engine does, instead of all T then masking: every other key is -inf there, and the compact columns keep
        position order (blocks ascending, then the -1 slots), so the picks and their layout are the same."""
        a = self.a
        cb = sh.candidates  # [rows, topk_blocks] int32
        n, nb = cb.shape
        bs = a.candidate_block_size
        k = min(a.index_topk, T)
        offs = mx.arange(bs, dtype=mx.int32)
        outs = []
        for b0 in range(0, n, self.CAND_ROW_BLOCK):
            b1 = min(n, b0 + self.CAND_ROW_BLOCK)
            c = cb[b0:b1]
            pos = (c[:, :, None] * bs + offs).reshape(b1 - b0, nb * bs)  # key positions, column by column
            ok = mx.repeat(c >= 0, bs, axis=1) & (pos < visible[b0:b1, None])
            keys = index_k[mx.clip(pos, 0, T - 1)]  # [rows, nb * bs, D]
            s = index_head_sum(mx.einsum("lhd,lkd->lhk", q[b0:b1].astype(mx.bfloat16), keys), w[b0:b1])
            s = mx.where(ok, s, mx.array(-mx.inf, dtype=mx.bfloat16))
            cols = ops.topk_sorted(s, k)
            idx = mx.where(cols >= 0, mx.take_along_axis(pos, mx.maximum(cols, 0), axis=-1), -1).astype(mx.int32)
            if k < a.index_topk:
                idx = mx.concatenate([idx, mx.full((b1 - b0, a.index_topk - k), -1, dtype=mx.int32)], axis=-1)
            if n > 1:
                mx.eval(idx)
            outs.append(idx)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs)

    # -- forward

    def _proj(self, x, cos, sin):
        a, rd = self.a, self.a.rope_head_dim
        qa, kvr = self.wq_a_kv(x)
        qr = rms_norm(qa, self.q_norm, a.norm_eps)
        q = rope_tail(self.wq_b(qr).reshape(x.shape[0], a.n_heads, a.head_dim), (cos, sin), rd)
        kv = act_quant(rope_tail(rms_norm(kvr, self.kv_norm, a.norm_eps), (cos, sin), rd))
        return qr, q, kv

    def _core(self, q, g, valid, cos, sin):
        """Attention over gathered keys (== values) g [L, K, D] with sink, then inverse RoPE and the
        output projections. Mirrors kernel.sparse_attn + the tail of Attention.forward."""
        a = self.a
        s = (q.astype(mx.float32) @ g.astype(mx.float32).swapaxes(-1, -2)) * self.scale  # [L, H, K]
        s = mx.where(valid[:, None, :], s, -mx.inf)
        m = mx.maximum(s.max(-1, keepdims=True), -1e30)
        p = mx.exp(s - m)
        denom = p.sum(-1, keepdims=True) + mx.exp(self.sink[None, :, None] - m)
        o = ((p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom).astype(q.dtype)
        o = rope_tail(o, (cos, sin), a.rope_head_dim, inverse=True)
        o = act_quant(o.reshape(o.shape[0], a.o_groups, -1))
        return self.wo_b(self.wo_a(o))

    def _out(self, o, cos, sin):
        """_core's tail: inverse RoPE, act-quant and the output projections of the attention output o [L, H, D]."""
        a = self.a
        o = rope_tail(o, (cos, sin), a.rope_head_dim, inverse=True)
        o = act_quant(o.reshape(o.shape[0], a.o_groups, -1))
        return self.wo_b(self.wo_a(o))

    def _compiled(self):
        if not hasattr(self, "_proj_c"):
            self._proj_c = mx.compile(self._proj)
            self._core_c = mx.compile(self._core)
            self._out_c = mx.compile(self._out)
        return self._proj_c, self._core_c

    # prefill: the attention math reads the window and compressed keys by index (ops.gathered_attn) instead of
    # gathering [rows, keys, D] and converting it to fp32; same values bit for bit (DEEPINFER_FUSED_PREFILL_ATTN=0: off)
    FUSED_ATTN = os.environ.get("DEEPINFER_FUSED_PREFILL_ATTN", "1") != "0"

    def _attend(self, q, wsrc, wi, comp, ci, cos, sin):
        """One query block's attention over its window keys (wsrc[wi]) and compressed keys (comp[ci]), through the
        output projections."""
        K = wi.shape[1] + (0 if ci is None else ci.shape[1])
        if self.FUSED_ATTN and q.dtype == mx.bfloat16 and ops.gathered_attn_ok(q.shape[1], q.shape[2], K):
            o = ops.gathered_attn(q, wsrc, wi, comp, ci, self.sink, self.scale)
            return self._out_c(o, cos, sin)
        g, valid = wsrc[mx.maximum(wi, 0)], wi >= 0
        if ci is not None:
            g = mx.concatenate([g, comp[mx.maximum(ci, 0)]], axis=1)
            valid = mx.concatenate([valid, ci >= 0], axis=1)
        return self._core_c(q, g, valid, cos, sin)

    Q_BLOCK = 128
    MK = True  # fused decode attention (mk.py): projections, sparse attention, output projections

    def _decode_mk(self, x, positions, st: SeqState, ring: Ring, sh: Shared, start: int, floor: int = 0):
        """One-token attention with the fused kernels; same state updates as __call__."""
        from . import mk

        a = self.a
        if not hasattr(self, "_mk_c"):
            self._mk_c = (mx.array(a.norm_eps, dtype=mx.float32), mx.array(self.scale, dtype=mx.float32))
        eps, scale = self._mk_c
        ckey = ("cs", self.ratio > 0)
        cs = sh.mk.get(ckey)
        if cs is None:
            cos, sin = self.rope.cos_sin(positions)
            cs = sh.mk[ckey] = mx.concatenate([cos[0], sin[0]])
        m = self.wq_a_kv
        qakv = mk.gemv_mxfp8(x, m.w, m.scales, pro=1, rs=8, sgs=1, split=4)
        qr, kv = mk.attn_aux(qakv, self.q_norm, self.kv_norm, eps, cs, qa_dim=m.n_a, kv_dim=a.head_dim, rope_dim=a.rope_head_dim)
        q = mk.gemv_mxfp8(qr, self.wq_b.w, self.wq_b.scales, pro=1, rs=16, sgs=1, rope_cs=cs, head_dim=a.head_dim,
                          rope_dim=a.rope_head_dim)
        win = a.window_size
        wkey = ("widx", start, floor)
        cached = sh.mk.get(wkey)
        if cached is not None and np.array_equal(cached[0], ring.pos):
            widx = cached[1]
        else:
            wpos = start - win + 1 + np.arange(win)
            slot = wpos % win
            in_ring = (wpos >= floor) & (wpos < start) & (ring.pos[slot] == wpos)
            widx = mx.array(np.where(wpos >= start, win + wpos - start, np.where(in_ring, slot, -1)).astype(np.int32))
            sh.mk[wkey] = (ring.pos.copy(), widx)
        comp = cidx = None
        if self.ratio:
            c = st.comp[self.layer_id] if self.is_kv_source else sh.comp
            first_group = c.kv.n
            latent = self._compress(x, c) if self.is_kv_source else None
            if self.is_kv_source:
                sh.comp = c
            if self.is_index_source:
                T = (start + 1) // self.ratio
                if T == 0:
                    sh.topk = mx.full((1, a.index_topk), -1, dtype=mx.int32)
                elif T <= a.index_topk:
                    # exact shortcut: with at most index_topk compressed keys (all visible at decode) the
                    # top-k is every key, in order -- skip the scores. Keep the index keys up to date.
                    if self.owns_index_k:
                        if latent is not None:
                            gpos = mx.arange(first_group, first_group + latent.shape[0]) * self.ratio
                            k = rms_norm(self.i_wk(latent), self.i_k_norm, a.norm_eps)
                            k = fp4_act_quant(rope_tail(k, self.rope.cos_sin(gpos), a.rope_head_dim))
                            c.index_k.append(k)
                        sh.index_k = c.index_k
                    sh.topk = _all_keys(T, a.index_topk)
                    if self.is_candidate_source:  # every block survives level one as well (the users take this branch too)
                        sh.candidates = None if self.FAST_INDEXER else _all_true(T)
                else:
                    sh.topk = self._indexer(x, qr[None], latent, first_group, positions, sh, c, start + 1)
            if latent is not None:
                gpos = mx.arange(first_group, first_group + latent.shape[0]) * self.ratio
                latent = fp4_act_quant(rope_tail(latent, self.rope.cos_sin(gpos), a.rope_head_dim), block=16, e4m3_scale=True)
                c.kv.append(latent)
            comp, cidx = sh.comp.kv.buf, sh.topk[0]
        s0 = start % win
        rkey = ("rslot", s0)
        rslot = sh.mk.get(rkey)
        if rslot is None:
            rslot = sh.mk[rkey] = mx.array([s0], dtype=mx.int32)
        o, ring_new = mk.sparse_attn(q, ring.kv, kv, widx, comp, cidx, self.sink, scale, cs, rslot, rope_dim=a.rope_head_dim)
        wa = self.wo_a.lin
        o = mk.gemv_mxfp8(o, wa.w, wa.scales, pro=0, rs=8, sgs=1, split=4, group_rows=wa.w.shape[0] // a.o_groups)
        y = mk.gemv_mxfp8(o, self.wo_b.w, self.wo_b.scales, pro=1, rs=8, sgs=1, split=2)
        ring.kv = ring_new
        ring.pos = ring.pos.copy()
        ring.pos[s0] = start
        return y[None]

    def __call__(self, x: mx.array, positions: mx.array, st: SeqState, ring: Ring, sh: Shared, start: int, floor: int = 0) -> mx.array:
        """floor: window keys below this position are invisible -- a bounded-replay chunk's decoder
        queries see the window only from the replayed suffix's start, as in DeepInfer."""
        a, rd = self.a, self.a.rope_head_dim
        L = x.shape[0]
        if L == 1 and self.MK and self.wq_a_kv.merged and self.wq_a_kv.mode == "mxfp8" and _mk_supported(self.a):
            return self._decode_mk(x, positions, st, ring, sh, start, floor)
        proj, _ = self._compiled()
        cos, sin = self.rope.cos_sin(positions)
        qr, q, kv = proj(x, cos, sin)

        # sliding window: indices into [ring (older positions) | this chunk]
        win = a.window_size
        pos_np = np.arange(start, start + L)
        wpos = pos_np[:, None] - win + 1 + np.arange(win)[None, :]
        slot = wpos % win
        in_ring = (wpos >= floor) & (wpos < start) & (ring.pos[slot] == wpos)
        widx = mx.array(np.where(wpos >= start, win + wpos - start, np.where(in_ring, slot, -1)).astype(np.int32))
        wsrc = mx.concatenate([ring.kv, kv])

        cidx = None
        if self.ratio:
            c = st.comp[self.layer_id] if self.is_kv_source else sh.comp
            first_group = c.kv.n
            latent = self._compress(x, c) if self.is_kv_source else None
            if self.is_kv_source:
                sh.comp = c
            if self.is_index_source:
                if (start + L) // self.ratio == 0:
                    sh.topk = mx.full((L, a.index_topk), -1, dtype=mx.int32)
                else:
                    sh.topk = self._indexer(x, qr, latent, first_group, positions, sh, c, start + L)
            if latent is not None:
                gpos = mx.arange(first_group, first_group + latent.shape[0]) * self.ratio
                latent = fp4_act_quant(rope_tail(latent, self.rope.cos_sin(gpos), rd), block=16, e4m3_scale=True)
                c.kv.append(latent)
            cidx = sh.topk

        outs = []
        comp = sh.comp.kv.buf if cidx is not None else None
        for b0 in range(0, L, self.Q_BLOCK):
            b1 = min(L, b0 + self.Q_BLOCK)
            ci = cidx[b0:b1] if cidx is not None else None
            outs.append(self._attend(q[b0:b1], wsrc, widx[b0:b1], comp, ci, cos[b0:b1], sin[b0:b1]))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs)

        # update the ring with this chunk's newest `win` tokens. Built functionally (no in-place
        # writes) so ring snapshots taken for speculative rollback stay valid.
        keep = min(L, win)
        src = np.full(win, -1, dtype=np.int32)
        src[pos_np[-keep:] % win] = np.arange(L - keep, L)
        has = mx.array(src >= 0)
        ring.kv = mx.where(has[:, None], kv[mx.array(np.maximum(src, 0))], ring.kv)
        ring.pos = ring.pos.copy()
        ring.pos[pos_np[-keep:] % win] = pos_np[-keep:]
        return out


_MK_OK: dict = {}


def _mk_supported(a) -> bool:
    k = id(a)
    v = _MK_OK.get(k)
    if v is None:
        from . import mk

        v = _MK_OK[k] = mk.supported(a)
    return v


_ALL_KEYS: dict = {}


def _all_keys(T: int, width: int) -> mx.array:
    """[[0, 1, ..., T-1, -1, ...]] (width wide): the decode top-k when every key is selected."""
    a = _ALL_KEYS.get((T, width))
    if a is None:
        if len(_ALL_KEYS) > 4096:
            _ALL_KEYS.clear()
        a = _ALL_KEYS[(T, width)] = mx.array(np.where(np.arange(width) < T, np.arange(width), -1).astype(np.int32)[None])
    return a


def _all_true(T: int) -> mx.array:
    a = _ALL_KEYS.get(("cand", T))
    if a is None:
        a = _ALL_KEYS[("cand", T)] = mx.ones((1, T), dtype=mx.bool_)
    return a


def topk_positions(score: mx.array, k: int) -> mx.array:
    """Indices of the k best entries of each row of a bf16-valued float32 [rows, T] score: higher
    score first, the earlier position on ties. A total order makes the selection independent of
    the partition kernel (and lets an exact pruned search reproduce it, see dosa.py)."""
    score = mx.where(score == 0, 0.0, score)  # -0 ties with +0
    score = mx.where(mx.isnan(score), -mx.inf, score)  # a NaN score is never selected
    b = score.astype(mx.bfloat16).view(mx.uint16).astype(mx.int64)
    key = mx.where(b >= 0x8000, 0xFFFF - b, b | 0x8000)  # monotone in the bf16 value
    pos = mx.arange(score.shape[-1], dtype=mx.int64)
    return mx.argpartition(-((key << 32) | (0x7FFFFFFF - pos)), kth=k - 1, axis=-1)[..., :k]


def select_candidate_blocks(logits: mx.array, visible: mx.array, topk_blocks: int, block: int) -> mx.array:
    """Level one of the two-level top-k: a [L, T] bool mask of the best `topk_blocks` blocks."""
    L, T = logits.shape
    pad = -T % block
    if pad:
        logits = mx.concatenate([logits, mx.full((L, pad), -mx.inf)], axis=-1)
    scores = logits.reshape(L, -1, block).max(axis=-1)
    nb = scores.shape[-1]
    last = (visible - 1) // block
    scores = mx.where(mx.arange(nb)[None, :] == last[:, None], mx.inf, scores)
    k = min(topk_blocks, nb)
    if k < nb:
        top = topk_positions(scores, k)
        keep = mx.zeros((L, nb), dtype=mx.bool_)
        keep = mx.put_along_axis(keep, top, mx.take_along_axis(scores, top, axis=-1) > -mx.inf, axis=-1)
    else:
        keep = scores > -mx.inf
    return mx.repeat(keep, block, axis=-1)[:, :T]


# ------------------------------------------------------------------------------ MoE


class MoE:
    EXPERT_BATCH = 16  # x6 must fit the smallest slab (96 slots): pins of two calls + this batch + a prefetched one
    OVERLAP = True  # decode: compute resident experts while the misses load
    LOOKAHEAD = False
    LOOKAHEAD_K = 0  # 0 = all predicted experts
    SPEC_K = 4  # idle-window speculation: guess k next-layer experts, read after this layer's misses (0 = off); opt-iter3: 3 -> 4 (87% precision, +10% decode)
    SPEC_HI = int(os.environ.get("DEEPINFER_SPEC_HI", "0"))  # top next-layer guesses read at demand priority
    SPEC_K2 = 0  # opt-iter4: second-level speculation, k experts of layer l+2 (0 = off); measured: any k>0 adds bytes and SSD wait on this machine
    SKIP_MISS_BELOW = 0.0  # opt-in, see _prune
    PREFILL_TOPK = 0  # opt-in, see _prune
    PREFILL_KEEP = 140  # measured no gain when SSD-bound; flash-moe saw speculative routing cost 38%
    FIXED_EXPERTS = None  # benchmark only (mk_bench --mode fixed): override decode routing
    ASYNC_LAST = True  # decode: async_eval the last expert group as well (overlaps next layer's graph build)
    # decode, layers that need a full read: start it (and promote guesses in flight) before launching the
    # resident experts. Measured 2026-11-17 (interleaved A/B, --fast, 1548 tokens): no gain on top of
    # ENGRAM_EARLY + DEFER_MISS + the timed hot-wait (-3.7 vs -4.1 ms/token), so off.
    IO_FIRST = os.environ.get("DEEPINFER_IO_FIRST", "0") == "1"
    # the routing sync waits for the router only; the shared expert (~35 MB of mxfp8 weights) runs after it
    SPLIT_SHARED = os.environ.get("DEEPINFER_SPLIT_SHARED", "1") != "0"
    # GPU work that does not depend on the residual stream (the Engram value projections of this
    # token), launched at the first layer that waits for a fresh read: {layer: thunk -> array}
    fill: dict = {}
    # set by Transformer.forward_mk only: a layer's misses may return their MoE graph unlaunched, with
    # (finish, y) in `pending`; the caller must call finish() before anything evaluates y
    defer_ok = False
    pending = None
    next_moe = None
    # prefill, cross-layer lookahead: a layer reads its experts in batches, and once its last batch is under way it
    # has nothing more to read, so the SSD idles through that batch's compute and the next layer's attention and
    # routing (the routing sync). Read the next layer's k most likely experts meanwhile: its router applied to this
    # layer's input, counted over the chunk's rows (one host sync together with this layer's routing). Only the
    # reads move; the batches and the arithmetic are unchanged. 0 = off.
    # The gap grows with the chunk (its attention and its last batch): ~25 ms a layer at 176 rows, 200-300 ms at 1,585,
    # where ~350 of 384 experts are needed anyway. So read max(PREFILL_LOOKAHEAD, rows // PREFILL_LOOKAHEAD_ROWS)
    # experts, at most half the target slab and never into the room EXPERT_BATCH reserves; guesses not yet started
    # when the layer has routed are cancelled (cancel_unneeded).
    PREFILL_LOOKAHEAD = int(os.environ.get("DEEPINFER_PREFILL_LOOKAHEAD", "16"))
    PREFILL_LOOKAHEAD_ROWS = int(os.environ.get("DEEPINFER_PREFILL_LOOKAHEAD_ROWS", "12"))
    look_from = None  # set by Transformer.forward in a prefill: the rows of this chunk the next layer processes (None: off)

    def __init__(self, a: Args, layer_id: int, d: dict, experts, key: str):
        self.a, self.key, self.experts = a, key, experts
        self.layer_id = layer_id
        self.n_routed, self.topk = a.moe(layer_id)
        self.gate_bf16 = d["ffn.gate.weight"]  # bf16 as stored: the fused decode router reads half the bytes
        self.gate_w = None  # fp32 view for the MLX paths, materialized lazily (prefill / non-MK decode)
        self.bias = d["ffn.gate.bias"].astype(mx.float32)
        self.bias_vl = d.get("ffn.gate.bias_vl")
        w1, w2, w3 = (Linear(d, f"ffn.shared_experts.{w}") for w in ("w1", "w2", "w3"))
        self.shared_w13, self.shared_w2 = MergedLinear(w1, w3), w2  # opt-iter5: gate and up in one matmul

    def _route_shared(self, x, bias):
        """Gate (sqrt-softplus scores, bias picks, raw scores weigh) and the shared expert."""
        scores = mx.sqrt(mx.logaddexp(x.astype(mx.float32) @ self.gate_bf16.astype(mx.float32).T, 0.0))
        idx = mx.argpartition(-(scores + bias), kth=self.topk - 1, axis=-1)[:, : self.topk]
        w = mx.take_along_axis(scores, idx, axis=-1)
        if self.topk > 1:
            w = w / (w.sum(-1, keepdims=True) + 1e-20)
        xq = act_quant(x)
        g, u = self.shared_w13(x)
        y = self.shared_w2(swiglu(g, u, self.a.swiglu_limit).astype(x.dtype)).astype(mx.float32)
        return w * self.a.route_scale, idx, xq, y, scores

    # opt-in, lossy: cache-aware substitution at decode (see _substitute)
    SUB_RANK = None  # selected experts ranked >= SUB_RANK (0-based, by biased score) may be substituted
    SUB_GAP = float("inf")  # ... only by a resident expert whose biased score is within SUB_GAP
    SUB_FREE_RANK = 99  # ranks >= SUB_FREE_RANK are substituted regardless of SUB_GAP
    SUB_MODE = "sub"  # "sub": best resident substitute; "drop": the missing expert is dropped (weights renormalized)
    # deadline-aware substitution: with SUB_TARGET_MS set, a layer whose token is behind a linear
    # schedule (target x layer fraction) uses SUB_RANK, one on schedule uses SUB_RANK_MILD (None = exact)
    SUB_TARGET_MS = float(os.environ.get("DEEPINFER_SUB_TARGET_MS", "0"))
    SUB_RANK_MILD = None
    tok_t0 = 0.0
    layer_frac = 0.0
    sub_stats = {"tokens_layers": 0, "subs": 0, "considered": 0}

    def _substitute(self, scores_np: np.ndarray, idx_np: np.ndarray, bias_np: np.ndarray, rank: int | None = None):
        """Replace selected experts at rank >= SUB_RANK that are neither resident nor being read by the
        best-scoring resident experts outside the selection (biased score within SUB_GAP of the one
        replaced). Routing weights are renormalized over the new set, as the router normalizes over
        whatever set it picks. Returns (new idx [1, k], new weights [1, k] fp32) or (None, None)."""
        st = self.experts
        b = scores_np + bias_np
        sel = idx_np[0].tolist()
        ranked = sorted(sel, key=lambda e: -b[e])
        MoE.sub_stats["tokens_layers"] += 1
        sub_rank = self.SUB_RANK if rank is None else rank
        miss = [e for r, e in enumerate(ranked) if r >= sub_rank and not st.resident(self.key, e)
                and (self.key, e) not in st.inflight]
        if not miss:
            return None, None
        MoE.sub_stats["considered"] += len(miss)
        if self.SUB_MODE == "drop":
            keep = [e for e in sel if e not in miss]
            MoE.sub_stats["subs"] += len(miss)
            raw = scores_np[np.array(keep)].astype(np.float32)
            w = raw / (raw.sum() + np.float32(1e-20)) * np.float32(self.a.route_scale)
            return np.array([keep], dtype=idx_np.dtype), w[None]
        taken = set(sel)
        order = np.argsort(-b, kind="stable")
        need = len(miss)
        cands = []
        free = any(rank_of_r >= self.SUB_FREE_RANK for rank_of_r in (ranked.index(e) for e in miss))
        floor = -np.inf if free else b[miss[-1]] - self.SUB_GAP  # misses are in descending b; the weakest bounds the search
        for e in order[len(sel):].tolist():
            if b[e] < floor:
                break
            if e not in taken and st.resident(self.key, e):
                cands.append(e)
                if len(cands) == need:
                    break
        rank_of = {e: r for r, e in enumerate(ranked)}
        new, ci = list(sel), 0
        for e in miss:  # strongest miss gets the strongest substitute
            gap_ok = rank_of[e] >= self.SUB_FREE_RANK or b[e] - b[cands[ci]] <= self.SUB_GAP if ci < len(cands) else False
            if ci < len(cands) and gap_ok:
                new[new.index(e)] = cands[ci]
                ci += 1
                MoE.sub_stats["subs"] += 1
        if new == sel:
            return None, None
        raw = scores_np[np.array(new)].astype(np.float32)
        w = raw / (raw.sum() + np.float32(1e-20)) * np.float32(self.a.route_scale)
        return np.array([new], dtype=idx_np.dtype), w[None]

    def _prune(self, x, w, idx_np):
        """Opt-in byte savers for SSD-bound runs. Both renormalize the surviving routing weights to
        the original sum and mark dropped (token, expert) pairs with -1.
          PREFILL_TOPK: prompt tokens before the last PREFILL_KEEP keep only their top-k experts
            (the last tokens -- those the decoder replays -- keep all of them).
          SKIP_MISS_BELOW: at decode, an expert that is not cached and carries less than this share
            of the token's routing weight is skipped instead of read."""
        L = x.shape[0]
        drop = np.zeros(idx_np.shape, dtype=bool)
        if L > 1 and self.PREFILL_TOPK and self.PREFILL_TOPK < idx_np.shape[1]:
            wn = np.array(w.astype(mx.float32))
            rank = np.argsort(np.argsort(-wn, axis=1), axis=1)
            early = np.arange(L)[:, None] < L - self.PREFILL_KEEP
            drop |= early & (rank >= self.PREFILL_TOPK)
        if L == 1 and self.SKIP_MISS_BELOW > 0 and hasattr(self.experts, "resident"):
            wn = np.array(w.astype(mx.float32))[0]
            share = wn / wn.sum()
            order = np.argsort(share)  # skip at most one expert per token: the weakest miss
            for j in order[:1]:
                if share[j] < self.SKIP_MISS_BELOW and not self.experts.resident(self.key, int(idx_np[0, j])):
                    drop[0, j] = True
        if not drop.any():
            return w, idx_np
        keep = mx.array(~drop)
        w2 = mx.where(keep, w, 0.0)
        w2 = w2 * (w.sum(-1, keepdims=True) / mx.maximum(w2.sum(-1, keepdims=True), 1e-20))
        idx2 = idx_np.astype(np.int64)  # argpartition gives uint32; -1 marks dropped pairs
        idx2[drop] = -1
        return w2, idx2

    def _slab_moe(self, x, xq, w, idx_np, y):
        """All (token, expert) pairs of a layer through one gather_qmm per projection, over the
        store's slab slots. Decode starts every read, computes the experts already resident while
        the misses land, then the misses. Prefill works through the experts in batches so the
        working set stays within the slab; each batch's reads overlap the previous batch's compute."""
        ids = [e for e in np.unique(idx_np).tolist() if e >= 0]
        if x.shape[0] == 1 and self.OVERLAP:
            if hasattr(self.experts, "cancel_unneeded"):
                self.experts.cancel_unneeded(self.key, ids)
            self.experts.prefetch(self.key, ids)
            spec = getattr(self, "_spec", None)
            if spec:  # after this layer's demand reads, never ahead of them
                self._spec = None
                after = [self.experts.inflight.get((self.key, e)) for e in ids]
                for skey, sids in spec:
                    self.experts.speculate(skey, sids, after)
            hits = [e for e in ids if self.experts.resident(self.key, e)]
            groups = [g for g in (hits, [e for e in ids if e not in hits]) if g]
        elif x.shape[0] == 1:
            groups = [ids]
        else:
            B = self.EXPERT_BATCH
            groups = [ids[i : i + B] for i in range(0, len(ids), B)]
        look, self._look = getattr(self, "_look", None), None
        if x.shape[0] > 1 and self.PREFILL_LOOKAHEAD and hasattr(self.experts, "cancel_unneeded"):
            self.experts.cancel_unneeded(self.key, ids)  # the previous layer's guesses for this one that missed
        for gi, group in enumerate(groups):
            if x.shape[0] > 1 and gi + 1 < len(groups):
                self.experts.prefetch(self.key, groups[gi + 1], optional=True)
            elif x.shape[0] > 1 and look is not None and look[1]:
                # the last batch: nothing of this layer left to read (see PREFILL_LOOKAHEAD)
                self.experts.prefetch(look[0], look[1], optional=True)
            y = self._experts_into(y, x, xq, w, idx_np, group)
            if x.shape[0] == 1 and self.ASYNC_LAST:
                # decode: submit every group, the last one too, so the GPU computes this layer's
                # experts while Python builds the next layer's graph (no idle gap until the next sync)
                mx.async_eval(y)
            elif gi + 1 < len(groups):
                mx.async_eval(y) if x.shape[0] == 1 else mx.eval(y)
        return y.astype(x.dtype)

    def _experts_into(self, y, x, xq, w, idx_np, group):
        slab, slots = self.experts.get_slots(self.key, group)
        slot_of = dict(zip(group, slots))
        rows, cols = np.nonzero(np.isin(idx_np, group))
        order = np.argsort(np.array([slot_of[e] for e in idx_np[rows, cols]]), kind="stable")
        rows, cols = rows[order], cols[order]
        rhs = mx.array(np.array([slot_of[e] for e in idx_np[rows, cols]], dtype=np.uint32))[:, None]
        r = mx.array(rows.astype(np.int32))
        xr = xq[r][:, None, None, :]  # [n, 1, 1, dim]
        q1, q3, q2 = slab.proj("w1"), slab.proj("w3"), slab.proj("w2")
        wk = w[r, mx.array(cols.astype(np.int32))].astype(mx.float32)[:, None, None, None]
        if x.shape[0] > 1:  # prefill: each expert's rows as one matmul (1.67x vs per-pair gather_qmm)
            pair_slots = [slot_of[e] for e in idx_np[rows, cols]]
            o = _per_expert_ffn(xq[r], wk.reshape(-1, 1), pair_slots, q1, q3, q2, self.a.swiglu_limit, xq.dtype)
            return y.at[r].add(o)
        key = (q1[3], q3[3], q2[3])
        f = _ffn_fns.get(key)
        if f is None:
            f = _ffn_fns[key] = mx.compile(lambda xr, rhs, wk, lim, a1, b1, c1, a3, b3, c3, a2, b2, c2: _slab_ffn(
                xr, rhs, wk, lim, (a1, b1, c1, key[0]), (a3, b3, c3, key[1]), (a2, b2, c2, key[2])))
        o = f(xr, rhs, wk, mx.array(self.a.swiglu_limit, dtype=mx.float32), *q1[:3], *q3[:3], *q2[:3])
        return y + o.sum(axis=0, keepdims=True) if x.shape[0] == 1 else y.at[r].add(o)

    def route(self, x: mx.array, image_mask: mx.array | None = None):
        w, idx, _, _, _ = self._route_shared(x, self._bias(x, image_mask))
        return w, idx

    MK = True  # fused decode kernels (mk.router_shared + mk.moe_experts)

    def _decode_mk(self, x, bias):
        """One-token MoE with the fused kernels: router + shared expert (+ next layer's prediction for
        speculation) in two dispatches, one host sync for the routing, then the routed experts of
        the resident slots and of the misses (after their reads land) in two dispatches each."""
        from . import mk

        nxt = self.next_moe
        speck = self.SPEC_K if (nxt is not None and self.SPEC_K and hasattr(self.experts, "speculate")) else 0
        if self.FIXED_EXPERTS is not None:
            speck = 0
        if not hasattr(self, "_mk_consts"):
            self._mk_consts = (mx.array(self.a.route_scale, dtype=mx.float32), mx.array(self.a.swiglu_limit, dtype=mx.float32))
        rsc, lim = self._mk_consts
        sw13, sw2 = self.shared_w13, self.shared_w2
        nxt2 = nxt.next_moe if (speck and self.SPEC_K2 and nxt is not None) else None
        speck2 = self.SPEC_K2 if nxt2 is not None else 0
        split = self.SPLIT_SHARED
        idx, w, scores, pred, pred2, xq, y = mk.router_shared(
            x, self.gate_bf16, sw13.w, sw13.scales, sw2.w, sw2.scales, bias, rsc, lim, topk=self.topk,
            gate_next=nxt.gate_bf16 if speck else None, bias_next=nxt.bias if speck else None, spec_k=speck,
            gate_next2=nxt2.gate_bf16 if speck2 else None, bias_next2=nxt2.bias if speck2 else None, spec_k2=speck2,
            split=split)
        rank = self.SUB_RANK
        if rank is not None and self.SUB_TARGET_MS > 0:
            import time as _t

            behind = (_t.perf_counter() - MoE.tok_t0) * 1e3 > self.SUB_TARGET_MS * self.layer_frac
            if not behind:
                rank = self.SUB_RANK_MILD
                MoE.sub_stats["mild_layers"] = MoE.sub_stats.get("mild_layers", 0) + 1
        sub = rank is not None and hasattr(self.experts, "resident_ids")
        routing = (idx, w, *((pred,) if speck else ()), *((pred2,) if speck2 else ()), *((scores,) if sub else ()))
        if split:  # the shared expert is queued right behind the routing and runs while the host reads it back
            mx.async_eval(*routing)
            mx.async_eval(xq, y)
        mx.eval(*routing)
        idx_np = np.array(idx)[None]
        w_np = np.array(w)[None]
        if self.FIXED_EXPERTS is not None:  # benchmark only: compute path without SSD
            idx_np = np.array([self.FIXED_EXPERTS[: self.topk]], dtype=idx_np.dtype)
        if speck:
            self._spec = [(nxt.key, np.array(pred).tolist())]
            if speck2:
                self._spec.append((nxt2.key, np.array(pred2).tolist()))
        if sub:
            new_idx, new_w = self._substitute(np.array(scores), idx_np, self._bias_np(bias), rank)
            if new_idx is not None:
                idx_np, w_np = new_idx, new_w
        return self._slab_moe_mk(x, xq, w_np[0], idx_np, y, lim)

    def _slab_moe_mk(self, x, xq, w_np, idx_np, y, lim):
        """Resident experts are launched first (the GPU computes them while the IO bookkeeping of
        this layer -- cancels, demand reads, speculation -- runs on the CPU), then the misses once
        their reads land. With IO_FIRST a layer that needs a full read starts it before launching the
        resident experts; with MoE.defer_ok the misses' graph is returned unlaunched (MoE.pending)."""
        from . import mk

        ids = idx_np[0].tolist()
        st = self.experts
        wmap = dict(zip(ids, w_np.tolist()))
        hits = [e for e in ids if st.resident(self.key, e)]
        misses = [e for e in ids if e not in hits]

        def build(group, last, reserved=None):
            slab, slots = reserved if reserved is not None else st.get_slots(self.key, group)
            order = np.argsort(np.array(slots), kind="stable")  # slot order, like the gather_qmm path
            sl = mx.array(np.array(slots, dtype=np.uint32)[order])
            wk = mx.array(np.array([wmap[group[i]] for i in order], dtype=np.float32))
            return mk.moe_experts(xq, sl, wk, lim, slab.proj("w1"), slab.proj("w3"), slab.proj("w2"), y,
                                  out_dtype=x.dtype if last else mx.float32)

        def launch(group, last):
            out = build(group, last)
            mx.async_eval(out)
            return out

        # a miss with no read in flight gets a full read now (>= ~2 ms ahead): its layer is SSD-bound
        fresh = any((self.key, e) not in st.inflight for e in misses)
        io_first = fresh and self.IO_FIRST

        def io():
            if hasattr(st, "cancel_unneeded"):
                st.cancel_unneeded(self.key, ids)
            st.prefetch(self.key, ids)
            if misses and self.IO_FIRST and hasattr(st, "promote"):  # needed guesses jump the queue now
                st.promote(self.key, misses)
            self._speculate(st, ids)

        if io_first:  # the reads start before the resident experts are launched
            io()
        if hits:
            y = launch(hits, not misses)
        if not io_first:  # the GPU computes the resident experts while the IO bookkeeping runs
            io()
        if not misses:
            return y[None]
        if fresh and MoE.fill:  # the GPU would idle until the read lands: give it this token's spare work
            fill, MoE.fill = MoE.fill, {}
            mx.async_eval(*[f() for f in fill.values()])
        if MoE.defer_ok and hasattr(st, "reserve_slots") and not st.all_done(self.key, misses):
            # the decode loop builds the next layer's attention graph while the reads land, then
            # waits (MoE.pending[0]) and launches this graph together with that attention
            slab, slots, finish = st.reserve_slots(self.key, misses)
            y = build(misses, True, (slab, slots))
            MoE.pending = (finish, y)
            return y[None]
        y = launch(misses, True)
        return y[None]

    def _speculate(self, st, ids):
        spec = getattr(self, "_spec", None)
        if spec:
            self._spec = None
            after = [st.inflight.get((self.key, e)) for e in ids]
            for j, (skey, sids) in enumerate(spec):
                if j == 0 and self.SPEC_HI:  # the most confident next-layer guesses at demand priority
                    st.prefetch(skey, sids[: self.SPEC_HI])
                    sids = sids[self.SPEC_HI :]
                if sids:
                    st.speculate(skey, sids, after)

    def _look_ids(self, key: str, look_np, k: int) -> list[int]:
        """PREFILL_LOOKAHEAD's reads for layer `key`: its predicted experts, the most often predicted first, that are
        neither resident nor already being read."""
        counts = np.bincount(np.asarray(look_np, dtype=np.int64).ravel(), minlength=self.a.n_routed_experts)
        order = np.argsort(-counts, kind="stable")[: int((counts > 0).sum())]
        slabs = getattr(self.experts, "slabs", None)
        lru, out = (slabs[key].lru if slabs else {}), []
        for e in order.tolist():
            if (key, e) not in lru:
                out.append(e)
                if len(out) == k:
                    break
        return out

    def _bias_np(self, bias):
        if bias is self.bias:
            if getattr(self, "_bias_cache", None) is None:
                self._bias_cache = np.array(self.bias, dtype=np.float32)
            return self._bias_cache
        return np.array(bias, dtype=np.float32)[0]

    def _bias(self, x, image_mask):
        if image_mask is not None and self.bias_vl is not None:
            return mx.where(image_mask[:, None], self.bias_vl.astype(mx.float32), self.bias)
        return self.bias

    def __call__(self, x: mx.array, image_mask=None) -> mx.array:
        if not hasattr(self, "_rs_c"):
            self._rs_c = mx.compile(self._route_shared)
        bias = self._bias(x, image_mask)
        if (self.MK and x.shape[0] == 1 and hasattr(self.experts, "get_slots") and _mk_supported(self.a)
                and self.shared_w13.merged and self.shared_w13.mode == "mxfp8" and self.shared_w2.mode == "mxfp8"
                and self.layer_id < self.a.n_layers):
            return self._decode_mk(x, bias)
        w, idx, xq, y, scores = self._rs_c(x, bias)
        if self.FIXED_EXPERTS is not None and x.shape[0] == 1:  # benchmark only: compute path without SSD
            idx = mx.array([self.FIXED_EXPERTS[: self.topk]], dtype=mx.uint32)
        sub = self.SUB_RANK is not None and x.shape[0] == 1 and hasattr(self.experts, "resident_ids")
        nxt = self.next_moe
        if nxt is not None and self.LOOKAHEAD and hasattr(self.experts, "prefetch"):
            # router lookahead: the next layer's gate on this layer's input predicts most of its
            # experts; reading them now overlaps the SSD with this layer's and the next attention's
            # compute
            # LOOKAHEAD_K: prefetch only the k most confident predictions (mispredictions cost reads)
            k = min(self.LOOKAHEAD_K or nxt.topk, nxt.topk)
            sc = mx.sqrt(mx.logaddexp(x[-1:].astype(mx.float32) @ nxt.gate_bf16.astype(mx.float32).T, 0.0)) + nxt.bias  # the router's scoring
            pred = mx.argpartition(-sc, kth=k - 1, axis=-1)[:, :k]
            idx_np, pred_np = (np.array(a) for a in (idx, pred))
            self.experts.prefetch(nxt.key, pred_np[0].tolist(), optional=True)
        elif nxt is not None and self.SPEC_K and x.shape[0] == 1 and hasattr(self.experts, "speculate"):
            # the next layer's router (its exact scoring) on this layer's input; one sync for both
            sc = mx.sqrt(mx.logaddexp(x[-1:].astype(mx.float32) @ nxt.gate_bf16.astype(mx.float32).T, 0.0)) + nxt.bias
            pred = mx.argpartition(-sc, kth=self.SPEC_K - 1, axis=-1)[:, : self.SPEC_K]
            # opt-iter4: second-level speculation -- layer l+2's router on the same input is still
            # 92% precise for its top-2 (measured), so two more experts per layer can be read while
            # the SSD would otherwise idle. One host sync for everything.
            nxt2 = nxt.next_moe if self.SPEC_K2 else None
            if nxt2 is not None:
                sc2 = mx.sqrt(mx.logaddexp(x[-1:].astype(mx.float32) @ nxt2.gate_bf16.astype(mx.float32).T, 0.0)) + nxt2.bias
                pred2 = mx.argpartition(-sc2, kth=self.SPEC_K2 - 1, axis=-1)[:, : self.SPEC_K2]
                mx.eval(idx, pred, pred2)
                self._spec = [(nxt.key, np.array(pred)[0].tolist()), (nxt2.key, np.array(pred2)[0].tolist())]
            else:
                mx.eval(idx, pred, *((scores,) if sub else ()))  # one host sync for both (was two)
                self._spec = [(nxt.key, np.array(pred)[0].tolist())]
            idx_np = np.array(idx)
        else:
            look = None
            if (x.shape[0] > 1 and nxt is not None and self.PREFILL_LOOKAHEAD and self.look_from is not None
                    and hasattr(self.experts, "get_slots")):
                xl = x[self.look_from:] if self.look_from else x
                if xl.shape[0]:
                    sc = mx.sqrt(mx.logaddexp(xl.astype(mx.float32) @ nxt.gate_bf16.astype(mx.float32).T, 0.0)) + nxt.bias
                    look = mx.argpartition(-sc, kth=nxt.topk - 1, axis=-1)[:, : nxt.topk]
            if sub:
                mx.eval(idx, scores)
            if look is not None:
                mx.eval(idx, look)  # the same host sync as the routing
                k = max(self.PREFILL_LOOKAHEAD, look.shape[0] // max(1, self.PREFILL_LOOKAHEAD_ROWS))
                slab = getattr(self.experts, "slabs", {}).get(nxt.key)
                if slab is not None:
                    # guesses in flight cannot be evicted: leave the slab room for this layer's last batch, the two
                    # pinned calls and the next layer's first batches (EXPERT_BATCH's invariant), or a demand read
                    # finds no slot (MemoryError; seen with 4,096-row chunks of a 12K-token prompt at 8 GiB)
                    k = min(k, slab.slots // 2, max(0, slab.slots - 5 * self.EXPERT_BATCH))
                self._look = (nxt.key, self._look_ids(nxt.key, np.array(look), k))
            idx_np = np.array(idx)  # the one host sync per layer: which experts to fetch
        if sub:
            new_idx, new_w = self._substitute(np.array(scores)[0], idx_np, self._bias_np(bias))
            if new_idx is not None:
                idx_np, w = new_idx, mx.array(new_w)
        if hasattr(self.experts, "get_slots"):
            w, idx_np = self._prune(x, w, idx_np)
            return self._slab_moe(x, xq, w, idx_np, y)
        if x.shape[0] == 1:  # decode: every routed expert sees the single token
            order = np.argsort(idx_np[0], kind="stable")  # ascending expert id, as in the prefill path
            ids = idx_np[0][order].tolist()
            for k, ew in zip(order.tolist(), self.experts.get(self.key, ids)):
                y = y + run_expert(xq, ew, w[:, k : k + 1], self.a.swiglu_limit).astype(mx.float32)
            return y.astype(x.dtype)
        ids = np.unique(idx_np).tolist()
        # expert-major: each needed expert is fetched once for all of its tokens. Batches bound the
        # working set during long prefills (a chunk can touch every expert of the layer) and let
        # the next batch's reads overlap this batch's compute.
        B = self.EXPERT_BATCH
        batches = [ids[i : i + B] for i in range(0, len(ids), B)]
        prefetch = getattr(self.experts, "prefetch", None)
        for bi, batch in enumerate(batches):
            if prefetch is not None and bi + 1 < len(batches):
                prefetch(self.key, batches[bi + 1])
            for e, ew in zip(batch, self.experts.get(self.key, batch)):
                rows, col = np.nonzero(idx_np == e)
                r = mx.array(rows.astype(np.int32))
                out = run_expert(xq[r], ew, w[r, mx.array(col.astype(np.int32))][:, None], self.a.swiglu_limit)
                y = y.at[r].add(out.astype(mx.float32))
            if len(batches) > 1:
                mx.eval(y)
        return y.astype(x.dtype)


# ------------------------------------------------------------------------------ engram


class Engram:
    def __init__(self, a: Args, layer_id: int, d: dict, table):
        self.a, self.layer_id, self.table = a, layer_id, table
        self.wkv = Linear(d, "engram.wkv")
        self.qk = (d["engram.q_weight"].astype(mx.float32) * d["engram.k_weight"].astype(mx.float32))

    def __call__(self, h: mx.array, hash_ids: np.ndarray, token_mask: mx.array | None) -> mx.array:
        return self.apply(h, self.kv(hash_ids), token_mask)

    def kv(self, hash_ids: np.ndarray) -> mx.array:
        """Key / value projection of the table rows: depends on the tokens only, not on h."""
        rows = self.table.lookup(self.layer_id, hash_ids)  # [L, n_cols, head_dim] bf16
        return self.wkv(rows.reshape(rows.shape[0], -1))

    def apply(self, h: mx.array, kv: mx.array, token_mask: mx.array | None) -> mx.array:
        a = self.a
        key = kv[:, : a.hc_mult * a.dim].astype(mx.float32).reshape(-1, a.hc_mult, a.dim)
        value = kv[:, a.hc_mult * a.dim :].astype(mx.float32)
        hf = h.astype(mx.float32)
        eps = a.norm_eps
        rstd = mx.rsqrt(mx.square(hf).mean(-1) + eps) * mx.rsqrt(mx.square(key).mean(-1) + eps)
        dot = (hf * self.qk * key).sum(-1) * rstd * a.dim**-0.5
        gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
        if token_mask is not None:
            gate = mx.where(token_mask[:, None], gate, 0.0)
        return (hf + gate[..., None] * value[:, None, :]).astype(h.dtype)


# ------------------------------------------------------------------------------ blocks


class Block:
    def __init__(self, a: Args, layer_id: int, d: dict, experts, engram_table=None, key=None, is_backbone=True):
        self.a, self.layer_id = a, layer_id
        self.attn = Attention(a, layer_id, d, is_backbone)
        self.ffn = MoE(a, layer_id, d, experts, key or f"L{layer_id:02d}")
        self.engram = Engram(a, layer_id, d, engram_table) if "engram.wkv.weight" in d else None
        self.attn_norm, self.ffn_norm = d["attn_norm.weight"], d["ffn_norm.weight"]
        self.hc = {k: d[f"hc_{k}"].astype(mx.float32) for k in ("attn_fn", "ffn_fn", "attn_base", "ffn_base", "attn_scale", "ffn_scale")}
        assert (a.hc_mult, a.hc_sinkhorn_iters, a.hc_eps) == (4, 20, 1e-6), "_hc_mixes_c is specialized"

    def hc_mixes(self, x, kind):
        a = self.a
        fn, sc, base = self.hc[f"{kind}_fn"], self.hc[f"{kind}_scale"], self.hc[f"{kind}_base"]
        return _hc_mixes_c(x, fn, sc, base, mx.array(a.norm_eps, dtype=mx.float32))

    @staticmethod
    def hc_pre(x, pre):
        return _hc_pre_c(x, pre)

    @staticmethod
    def hc_post(x, residual, post, comb):
        return _hc_post_c(x, residual, post, comb)

    @staticmethod
    def _hc_post(x, residual, post, comb):
        # fp32 products summed over the residual streams in order, like the reference's torch.sum
        prod = comb[..., None] * residual.astype(mx.float32)[:, :, None, :]  # [L, j, k, d]
        acc = prod[:, 0]
        for j in range(1, prod.shape[1]):
            acc = acc + prod[:, j]
        y = post[..., None] * x.astype(mx.float32)[:, None, :] + acc
        return y.astype(x.dtype)

    def __call__(self, x, positions, pre_mix, st: SeqState, ring: Ring, sh: Shared, image_mask=None, start: int = 0, floor: int = 0):
        # opt-iter2: the elementwise chains around attention and the MoE are each one compiled
        # graph (mHC mixes + Sinkhorn + residual pre-mix + RMSNorm, and hc_post + the next chain),
        # instead of 7 separate compiled calls per layer -- same math, same op order.
        eps = mx.array(self.a.norm_eps, dtype=mx.float32)
        hc = self.hc
        h, attn_pre, attn_post, attn_comb = _block_pre_attn_c(x, pre_mix, hc["attn_fn"], hc["attn_scale"], hc["attn_base"], self.attn_norm, eps)
        h = self.attn(h, positions, st, ring, sh, start, floor)
        x, h, ffn_pre, ffn_post, ffn_comb = _block_post_attn_pre_ffn_c(
            h, x, attn_post, attn_comb, attn_pre, hc["ffn_fn"], hc["ffn_scale"], hc["ffn_base"], self.ffn_norm, eps)
        h = self.ffn(h, image_mask)
        x = self.hc_post(h, x, ffn_post, ffn_comb)
        return x, ffn_pre


@mx.compile
def _hc_mixes_c(x, fn, sc, base, eps):
    xf = x.reshape(x.shape[0], -1).astype(mx.float32)
    rs = mx.rsqrt(mx.square(xf).mean(-1, keepdims=True) + eps)
    return ops._hc_split_sinkhorn((xf @ fn.T) * rs, sc, base, 4, 20, 1e-6)


@mx.compile
def _hc_pre_c(x, pre):
    return (pre[..., None] * x.astype(mx.float32)).sum(axis=1).astype(x.dtype)


_hc_post_c = mx.compile(Block._hc_post)
_ONEHOT4 = mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)


def _rms_f32(x, w, eps):
    xf = x.astype(mx.float32)
    y = xf * mx.rsqrt(mx.square(xf).mean(-1, keepdims=True) + eps)
    return (w.astype(mx.float32) * y).astype(x.dtype)


def _hc_mixes_f(x, fn, sc, base, eps):
    xf = x.reshape(x.shape[0], -1).astype(mx.float32)
    rs = mx.rsqrt(mx.square(xf).mean(-1, keepdims=True) + eps)
    return ops._hc_split_sinkhorn((xf @ fn.T) * rs, sc, base, 4, 20, 1e-6)


@mx.compile
def _block_pre_attn_c(x, pre_mix, fn, sc, base, norm_w, eps):
    """hc_mixes(attn) + hc_pre(pre_mix) + attn RMSNorm as one graph."""
    pre, post, comb = _hc_mixes_f(x, fn, sc, base, eps)
    h = (pre_mix[..., None] * x.astype(mx.float32)).sum(axis=1).astype(x.dtype)
    return _rms_f32(h, norm_w, eps), pre, post, comb


@mx.compile
def _block_post_attn_pre_ffn_c(h, residual, attn_post, attn_comb, attn_pre, fn, sc, base, norm_w, eps):
    """hc_post(attn) + hc_mixes(ffn) + hc_pre(attn_pre) + ffn RMSNorm as one graph."""
    x = Block._hc_post(h, residual, attn_post, attn_comb)
    pre, post, comb = _hc_mixes_f(x, fn, sc, base, eps)
    hf = (attn_pre[..., None] * x.astype(mx.float32)).sum(axis=1).astype(x.dtype)
    return x, _rms_f32(hf, norm_w, eps), pre, post, comb


# ------------------------------------------------------------------------------ the model


def materialize(*objs) -> None:
    """Evaluate every mx.array reachable through the attributes of `objs`. mx.load is lazy and
    pins arrays to the loading thread's stream; materializing makes them plain data any thread
    can use, and front-loads the reads."""
    seen, arrays = set(), []

    def walk(o, depth=0):
        if depth > 6 or id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, mx.array):
            arrays.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v, depth + 1)
        elif hasattr(o, "__dict__") and not isinstance(o, type):
            for v in vars(o).values():
                walk(v, depth + 1)

    for o in objs:
        walk(o)
    for i in range(0, len(arrays), 64):
        mx.eval(arrays[i : i + 64])


class Transformer:
    prefilling = False  # set by LLM._prefill / _prefill_vl around their forwards (MoE.PREFILL_LOOKAHEAD)

    def __init__(self, a: Args, weights, ngram=None):
        self.a, self.w, self.ngram = a, weights, ngram
        self.layers = [
            Block(a, i, weights.layer(i), weights.experts, weights.engram) for i in range(a.n_layers)
        ]
        g = weights.globals
        self.norm = g["norm.weight"]
        self.head = Linear(g, "head")
        self.head.w = self.head.w if self.head.scales is not None else self.head.w.astype(mx.float32)
        materialize(self.layers, self.head, self.norm)
        for cur, nxt in zip(self.layers, self.layers[1:]):  # linked after materialize: the walk is depth-limited
            cur.ffn.next_moe = nxt.ffn

    def vision_tower(self):
        """Loaded on first use: text-only sessions never pay its 0.9 GB."""
        if getattr(self, "_vision", None) is None:
            from .vision import VisionTower

            self._vision = VisionTower(self.a, self.w.vision())
        return self._vision

    def new_state(self) -> SeqState:
        a = self.a
        comp = {}
        for i in a.kv_source_layers:
            r = a.compress_ratios[i]
            comp[i] = CompressorState(r, Growable(a.head_dim), Growable(a.index_head_dim) if i in a.index_source_layers else None)
        return SeqState(rings=[Ring(a.window_size, a.head_dim) for _ in range(a.n_layers)], comp=comp)

    def embed_tokens(self, tokens: list[int]) -> mx.array:
        return self.w.embed(np.asarray(tokens, dtype=np.int64))

    MK = True  # fused decode path (mk.py) for single-token text decode
    ASYNC_ATTN = os.environ.get('DEEPINFER_ASYNC_ATTN', '1') == '1'
    # the Engram value projections (2 x 162 MB GEMV) leave the routing path of layers 1 / 14 and fill a
    # GPU-idle SSD wait of an earlier layer instead (MoE.fill)
    ENGRAM_EARLY = os.environ.get("DEEPINFER_ENGRAM_EARLY", "1") != "0"
    # a layer that waits for SSD reads hands its misses' MoE back unlaunched; the next layer's hc +
    # attention graph is built during the wait and launched with it (MoE.pending)
    DEFER_MISS = os.environ.get("DEEPINFER_DEFER_MISS", "1") != "0"

    @staticmethod
    def _resolve_pending(launch: bool = True):
        p = MoE.pending
        if p is not None:
            MoE.pending = None
            finish, y = p
            finish()
            if launch:
                mx.async_eval(y)

    def _mk_ok(self) -> bool:
        ok = getattr(self, "_mk_supported", None)
        if ok is None:
            from . import mk

            ok = self._mk_supported = mk.supported(self.a)
        return ok

    def forward_mk(self, st: SeqState, token: int):
        """Single-token decode with the fused kernels of mk.py. Same state updates and math as
        forward(st, [token]) (up to fp32 summation order); returns logits [1, vocab]."""
        from . import mk

        a = self.a
        start = st.pos
        positions = mx.arange(start, start + 1)
        hash_ids = self.ngram(st, [token], None) if self.ngram is not None else None
        tab = self.w.engram if hash_ids is not None else None
        if tab is not None and hasattr(tab, "prefetch"):  # rows read while the first layers run
            for j, lid in enumerate(a.engram_layer_ids):
                tab.prefetch(lid, hash_ids[:, j])
        kvs = {}
        if tab is not None and self.ENGRAM_EARLY:  # the value projections run while an early layer waits for SSD
            def early(i, j):
                def go():
                    kvs[i] = self.layers[i].engram.kv(hash_ids[:, j])
                    return kvs[i]
                return go

            MoE.fill = {lid: early(lid, j) for j, lid in enumerate(a.engram_layer_ids)}
        st.tokens.append(token)
        h0 = self.embed_tokens([token])[0]
        X = mx.broadcast_to(h0[None], (a.hc_mult, a.dim))
        pre_mix = _ONEHOT4
        eps = mx.array(a.norm_eps, dtype=mx.float32)
        sh = Shared()
        carry = None
        if MoE.SUB_TARGET_MS > 0:
            import time as _t

            MoE.tok_t0 = _t.perf_counter()
        MoE.pending, MoE.defer_ok = None, self.DEFER_MISS
        try:
            carry, pre_mix = self._layers_mk(st, X, pre_mix, carry, positions, start, eps, sh, hash_ids, kvs)
            self._resolve_pending()
        finally:
            MoE.defer_ok = False
            if MoE.pending is not None:  # an exception mid-token: release the reservation
                self._resolve_pending(launch=False)
        MoE.fill = {}
        st.pos = start + 1
        X = _hc_post_c(carry[0][None], carry[1][None], carry[2][None], carry[3][None])
        h = Block.hc_pre(X, pre_mix[None])
        return self.head(rms_norm(h, self.norm, a.norm_eps)).astype(mx.float32)

    def _layers_mk(self, st, X, pre_mix, carry, positions, start, eps, sh, hash_ids, kvs):
        from . import mk

        a = self.a
        for i, layer in enumerate(self.layers):
            hc = layer.hc
            layer.ffn.layer_frac = (i + 0.6) / len(self.layers)
            if layer.engram is not None:
                if carry is not None:
                    X = _hc_post_c(carry[0][None], carry[1][None], carry[2][None], carry[3][None])[0]
                    carry = None
                MoE.fill.pop(i, None)
                kv = kvs.pop(i, None)
                if kv is None:
                    kv = layer.engram.kv(hash_ids[:, a.engram_layer_ids.index(i)])
                X = layer.engram.apply(X[None], kv, None)[0]
            ca, cf = mk.hc_counter((i, 0)), mk.hc_counter((i, 1))
            if carry is not None:
                X, h, a_pre, a_post, a_comb = mk.hc_stage(carry[1], pre_mix, hc["attn_fn"], hc["attn_scale"], hc["attn_base"],
                                                          layer.attn_norm, eps, hin=carry[0], post=carry[2], comb=carry[3], counter=ca)
            else:
                X, h, a_pre, a_post, a_comb = mk.hc_stage(X, pre_mix, hc["attn_fn"], hc["attn_scale"], hc["attn_base"], layer.attn_norm, eps,
                                                          counter=ca)
            ha = layer.attn(h[None], positions, st, st.rings[i], sh, start)
            self._resolve_pending(launch=not self.ASYNC_ATTN)  # previous layer's reads, then its misses' MoE
            if self.ASYNC_ATTN:  # the GPU starts on attention while Python builds the rest of the layer
                mx.async_eval(ha)
            X, h, f_pre, f_post, f_comb = mk.hc_stage(X, a_pre, hc["ffn_fn"], hc["ffn_scale"], hc["ffn_base"], layer.ffn_norm, eps,
                                                      hin=ha[0], post=a_post, comb=a_comb, counter=cf)
            hm = layer.ffn(h[None])
            carry = (hm[0], X, f_post, f_comb)
            pre_mix = f_pre
        return carry, pre_mix

    def forward(
        self,
        st: SeqState,
        tokens: list[int],
        replay_from: int | None = None,
        all_logits: bool = False,
        want_hidden: bool = False,
        images: list | None = None,
        token_types: np.ndarray | None = None,
    ):
        """Feed `tokens` at positions st.pos.. and return logits (last position, or every position).

        replay_from: SWA Bounded Replay. Layers up to the last KV source (the "encoder") see every
        token; the layers after it (the "decoder", which read only that source's compressed KV
        plus their own window) see only tokens at index >= replay_from of this chunk.

        images / token_types: a vision prompt (vision.expand_images); image spans must lie in this
        chunk. Image positions route with the VL bias and take no part in Engram n-grams.
        """
        a = self.a
        L = len(tokens)
        if (L == 1 and self.MK and not all_logits and not want_hidden and not images and token_types is None
                and replay_from is None and self._mk_ok()):
            return self.forward_mk(st, tokens[0])
        start = st.pos
        positions = mx.arange(start, start + L)
        is_img = None if token_types is None else np.asarray(token_types) >= 0
        image_mask = None if is_img is None or not is_img.any() else mx.array(is_img)
        engram_mask = None if image_mask is None else mx.array(~is_img)
        hash_ids = self.ngram(st, tokens, None if is_img is None else ~is_img) if self.ngram is not None else None
        st.tokens.extend(tokens)

        h = self.embed_tokens(tokens)
        if images:
            h = self.vision_tower().merge(h, images)
        h = mx.repeat(h[:, None, :], a.hc_mult, axis=1)
        pre_mix = mx.zeros((L, a.hc_mult), dtype=mx.float32)
        pre_mix[:, 0] = 1.0
        sh = Shared()
        last_source = max(a.kv_source_layers)
        fast_index = Attention.FAST_INDEXER
        if fast_index and replay_from and a.candidate_source_layer >= last_source:
            sh.cand_from = min(replay_from, L)  # level-one candidates only for the rows the decoder replays (none: L)
        hiddens = []
        for i, layer in enumerate(self.layers):
            if replay_from and i == last_source + 1 and replay_from >= L:
                st.pos = start + L  # a non-final prefill chunk: the decoder replays nothing
                return (None, None) if want_hidden else None
            if replay_from and i == last_source + 1:
                h, pre_mix, positions = h[replay_from:], pre_mix[replay_from:], positions[replay_from:]
                if sh.topk is not None:
                    sh.topk = sh.topk[replay_from:]
                if sh.candidates is not None and not fast_index:  # the fast indexer made them for these rows only
                    sh.candidates = sh.candidates[replay_from:]
                hash_ids = None if hash_ids is None else hash_ids[replay_from:]
                image_mask = None if image_mask is None else image_mask[replay_from:]
                engram_mask = None if engram_mask is None else engram_mask[replay_from:]
            if layer.engram is not None:
                h = layer.engram(h, hash_ids[:, a.engram_layer_ids.index(i)], engram_mask)
            if i in a.dspark_target_layer_ids:
                hiddens.append(h.mean(axis=1))
            replayed = bool(replay_from) and i > last_source
            q0 = start + (replay_from if replayed else 0)
            # which rows of this chunk the next layer sees (MoE.PREFILL_LOOKAHEAD; prefills only): past the last KV source
            # only the replayed rows, none at all for a chunk whose replay is empty
            layer.ffn.look_from = (None if not self.prefilling else
                                   (None if replay_from >= L else replay_from) if (replay_from and i == last_source) else 0)
            h, pre_mix = layer(h, positions, pre_mix, st, st.rings[i], sh, image_mask, start=q0, floor=q0 if replayed else 0)
        st.pos = start + L
        h = Block.hc_pre(h, pre_mix)
        if not all_logits:
            h = h[-1:]
        logits = self.head(rms_norm(h, self.norm, a.norm_eps)).astype(mx.float32)
        if want_hidden:
            # DSpark's input: the target layers' (mean over hc copies) inputs, for every position
            # the decoder processed -- the last rows of this chunk
            return logits, mx.concatenate(hiddens, axis=-1) if hiddens else None
        return logits
