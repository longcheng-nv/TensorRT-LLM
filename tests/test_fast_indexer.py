"""The fast indexer (DEEPINFER_FAST_INDEXER, default on) gives the same top-k as the original path, element for element:
ops.topk_sorted vs topk_positions -> sort -> the -inf / visible checks; ops.candidate_blocks vs the [L, T] candidate
mask; scoring only the candidate blocks vs scoring every key and masking the rest."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx  # noqa: E402

from deepinfer_mac.model import ops  # noqa: E402
from deepinfer_mac.model.model import select_candidate_blocks, topk_positions  # noqa: E402


def old_select(score: mx.array, k_top: int, visible: mx.array) -> np.ndarray:
    """Attention._index_block's selection before the fast path (score: float32 holding bf16 values)."""
    n, T = score.shape
    score = mx.where(mx.arange(T)[None, :] < visible[:, None], score, -mx.inf)
    k = min(k_top, T)
    idx = topk_positions(score, k) if k < T else mx.broadcast_to(mx.arange(T), (n, T))
    idx = mx.sort(idx.astype(mx.int32), axis=-1)
    ok = mx.take_along_axis(score, idx, axis=-1) > -mx.inf
    idx = mx.where(ok & (idx < visible[:, None]), idx, -1).astype(mx.int32)
    if k < k_top:
        idx = mx.concatenate([idx, mx.full((n, k_top - k), -1, dtype=mx.int32)], axis=-1)
    return np.array(idx)


def new_select(score: mx.array, k_top: int, visible: mx.array) -> np.ndarray:
    n, T = score.shape
    k = min(k_top, T)
    idx = ops.topk_sorted(score, k, visible)
    if k < k_top:
        idx = mx.concatenate([idx, mx.full((n, k_top - k), -1, dtype=mx.int32)], axis=-1)
    return np.array(idx)


def scores(rng, R: int, T: int, distinct: int) -> np.ndarray:
    """bf16 values with heavy ties, plus -inf / NaN / +-0 / +inf / negatives sprinkled in."""
    s = rng.integers(-distinct, distinct + 1, size=(R, T)).astype(np.float32) * 0.375
    s = np.array(mx.array(s).astype(mx.bfloat16).astype(mx.float32))
    for r in range(R):
        for val, frac in ((-np.inf, 0.05), (np.nan, 0.01), (-0.0, 0.02), (np.inf, 0.0005)):
            m = rng.random(T) < frac
            s[r, m] = val
    return s


@pytest.mark.parametrize("T", [5, 64, 600, 8191, 8192, 8193, 20000, 70001])
def test_topk_sorted_matches_original(T):
    rng = np.random.default_rng(T)
    for R, distinct in ((1, 3), (4, 40), (5, 2000)):
        s = scores(rng, R, T, distinct)
        vis = mx.array(np.concatenate([[T, 0], rng.integers(0, T + 1, size=R)])[:R].astype(np.int32))
        for k_top in sorted({1, 6, 512, 2048, max(1, T - 1), T, T + 3}):
            for dtype in (mx.float32, mx.bfloat16):
                sc = mx.array(s).astype(dtype)
                a = old_select(mx.array(s), k_top, vis)
                b = new_select(sc, k_top, vis)
                assert np.array_equal(a, b), (T, R, distinct, k_top, dtype)


def test_topk_sorted_random_values():
    rng = np.random.default_rng(7)
    s = np.array(mx.array(rng.standard_normal((4, 300000)).astype(np.float32) * 30).astype(mx.bfloat16).astype(mx.float32))
    vis = mx.array([300000, 299999, 123457, 5000], dtype=mx.int32)
    assert np.array_equal(old_select(mx.array(s), 512, vis), new_select(mx.array(s), 512, vis))


@pytest.mark.parametrize("T", [7, 64, 1000, 16389])
def test_candidate_blocks_match_mask(T):
    rng = np.random.default_rng(T + 1)
    for topk_blocks, block in ((2, 4), (3, 8), (64, 8), (2048, 8)):
        s = scores(rng, 6, T, 50)
        s[np.isnan(s)] = 0.0  # the indexer's scores are finite
        vis = mx.array(np.concatenate([[T, 1], rng.integers(1, T + 1, size=4)]).astype(np.int32))
        sm = mx.where(mx.arange(T)[None, :] < vis[:, None], mx.array(s), -mx.inf)  # the old path masks first
        mask = np.array(select_candidate_blocks(sm, vis, topk_blocks, block))
        got = np.array(ops.candidate_blocks(mx.array(s).astype(mx.bfloat16), vis, topk_blocks, block))
        assert got.shape == (6, topk_blocks)
        for r in range(6):
            want = sorted(set((np.flatnonzero(mask[r]) // block).tolist()))
            ids = got[r][got[r] >= 0].tolist()
            assert ids == want, (T, topk_blocks, block, r)
            assert (got[r][len(ids):] == -1).all()


def _attention(index_topk: int, topk_blocks: int, block: int, **flags):
    from deepinfer_mac.model.model import Args, Attention

    att = Attention.__new__(Attention)
    att.a = Args(index_topk=index_topk, candidate_topk_blocks=topk_blocks, candidate_block_size=block)
    att.is_candidate_source, att.uses_candidates = False, True
    for k, v in flags.items():
        setattr(att, k, v)
    return att


@pytest.mark.parametrize("T", [600, 4000, 20011])
def test_candidate_only_scoring_matches_masked(T):
    """Rows of a layer after the candidate source: scoring the candidate blocks' keys only == scoring all T keys and
    masking the rest (fp4-valued q and keys, as the indexer's; realistic sizes, rows with tiny `visible` included)."""
    from deepinfer_mac.model.model import Shared

    rng = np.random.default_rng(T)
    H, D, n, k_top, nb, bs = 32, 128, 40, 512, 128, 8
    q = ops.fp4_act_quant(mx.array(rng.standard_normal((n, H, D)).astype(np.float32))).astype(mx.bfloat16)
    keys = ops.fp4_act_quant(mx.array(rng.standard_normal((T, D)).astype(np.float32))).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((n, H)).astype(np.float32) * 0.05).astype(mx.bfloat16)
    visible = mx.array(np.concatenate([[1, 3, 100, 511, 512, 513], rng.integers(1, T + 1, size=n - 6)]).astype(np.int32))
    src = scores(rng, n, T, 300)  # the candidate source's scores for the same rows
    src[~np.isfinite(src)] = 0.0
    sm = mx.where(mx.arange(T)[None, :] < visible[:, None], mx.array(src), -mx.inf)
    old_sh, new_sh = Shared(), Shared()
    old_sh.candidates = select_candidate_blocks(sm, visible, nb, bs)
    new_sh.candidates = ops.candidate_blocks(mx.array(src).astype(mx.bfloat16), visible, nb, bs)
    att = _attention(k_top, nb, bs)
    a, _ = att._index_block(q, w, visible, keys, T, old_sh, 0, n)
    b = att._index_candidates(q, w, visible, keys, T, new_sh)
    assert np.array_equal(np.array(a), np.array(b))


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory):
    sys.path.insert(0, str(Path(__file__).parent))
    import test_parity as P
    import tiny_ckpt

    rm, _ = P.build()
    return tiny_ckpt.write(rm, P.tiny_args(), tmp_path_factory.mktemp("tiny"), P.TOKENIZER, bits=(8, 8, 8))


@pytest.mark.parametrize("compact", [False, True])
def test_model_indexer_fast_equals_original(tiny_root, compact):
    """Inside real forwards (bounded-replay chunks, the last chunk, decode tokens), every indexer call's fast result
    equals the original path's on the same inputs. compact=True widens the tiny model's level one so the layer after
    the candidate source scores candidate blocks only."""
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M

    llm = LLM(tiny_root, expert_cache_gb=0.01, bounded_replay=True, prefill_chunk=16, keep_tokens=14)
    a = llm.model.a
    saved_args = (a.index_topk, a.candidate_topk_blocks)
    if compact:
        a.index_topk, a.candidate_topk_blocks = 6, 3  # (3 - 1) * 4 + 1 >= 6
    assert M._compact_candidates(a) == compact
    orig = M.Attention._indexer
    calls, bad = [], []

    def dual(self, x, qr, latent, first_group, positions, sh, c, end):
        M.Attention.FAST_INDEXER = True
        new = orig(self, x, qr, latent, first_group, positions, sh, c, end)
        fast_cand = sh.candidates
        M.Attention.FAST_INDEXER = False
        sh.candidates = getattr(sh, "cand_old", None)
        old = orig(self, x, qr, None, first_group, positions, sh, c, end)  # same inputs, no second key append
        if self.is_candidate_source and sh.candidates is not None:
            sh.cand_old = sh.candidates[sh.cand_from:]  # the rows the decoder sees
        sh.candidates = fast_cand
        M.Attention.FAST_INDEXER = True
        calls.append(self.layer_id)
        if not np.array_equal(np.array(new), np.array(old)):
            bad.append((self.layer_id, x.shape[0], int(end)))
        return new

    M.Attention._indexer = dual
    try:
        rng = np.random.default_rng(9)
        st = llm.model.new_state()
        llm._feed(st, rng.integers(100, 120000, size=75).tolist())  # chunks of 16 rows + a 14-row replayed tail
        for t in rng.integers(100, 120000, size=4).tolist():
            llm.model.forward(st, [t])
    finally:
        M.Attention._indexer = orig
        M.Attention.FAST_INDEXER = True
        a.index_topk, a.candidate_topk_blocks = saved_args
    assert calls and not bad, bad


@pytest.mark.parametrize("budget", [1 << 27, 1 << 16, 777])
def test_sliced_scoring_matches_original_blocks(budget):
    """The fast path's row blocks scored in key slices ([rows, heads, slice] within INDEX_SCORE_BUDGET) equal the
    original query blocks over all keys; small budgets force many slices, uneven last ones included."""
    from deepinfer_mac.model.model import Attention, Shared

    rng = np.random.default_rng(budget)
    H, D, n, T = 32, 128, 70, 5003
    q = ops.fp4_act_quant(mx.array(rng.standard_normal((n, H, D)).astype(np.float32))).astype(mx.bfloat16)
    keys = ops.fp4_act_quant(mx.array(rng.standard_normal((T, D)).astype(np.float32))).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((n, H)).astype(np.float32) * 0.05).astype(mx.bfloat16)
    visible = mx.array(rng.integers(1, T + 1, size=n).astype(np.int32))
    att = _attention(512, 2048, 8, is_candidate_source=False, uses_candidates=False)
    saved = Attention.INDEX_SCORE_BUDGET
    Attention.INDEX_SCORE_BUDGET = budget
    try:
        new = np.array(att._index_block_fast(q, w, visible, keys, T, Shared(), 0, n)[0])
    finally:
        Attention.INDEX_SCORE_BUDGET = saved
    old = np.array(att._index_block(q, w, visible, keys, T, Shared(), 0, n)[0])
    assert np.array_equal(new, old)


@pytest.mark.parametrize("compressed", [True, False])
def test_gathered_attention_matches_core(compressed):
    """ops.gathered_attn (keys read by index, 8x8 MMA) == Attention._core's gather + fp32 GEMMs, bit for bit, at the
    model's sizes (64 heads, D 512, 128 window + 512 compressed keys), masked slots included."""
    rng = np.random.default_rng(3 + compressed)
    L, H, D, W, C = 96, 64, 512, 128, 512
    q = mx.array(rng.standard_normal((L, H, D)).astype(np.float32) * 0.6).astype(mx.bfloat16)
    wsrc = mx.array(rng.standard_normal((700, D)).astype(np.float32) * 0.6).astype(mx.bfloat16)
    comp = mx.array(rng.standard_normal((5000, D)).astype(np.float32) * 0.6).astype(mx.bfloat16)
    widx = rng.integers(0, 700, size=(L, W))
    widx[rng.random((L, W)) < 0.15] = -1
    cidx = np.sort(rng.integers(0, 5000, size=(L, C)), axis=1)
    cidx[rng.random((L, C)) < 0.1] = -1
    widx, cidx = mx.array(widx.astype(np.int32)), (mx.array(cidx.astype(np.int32)) if compressed else None)
    sink = mx.array(rng.standard_normal(H).astype(np.float32))
    scale = D ** -0.5
    g = wsrc[mx.maximum(widx, 0)]
    valid = widx >= 0
    if compressed:
        g = mx.concatenate([g, comp[mx.maximum(cidx, 0)]], axis=1)
        valid = mx.concatenate([valid, cidx >= 0], axis=1)
    s = (q.astype(mx.float32) @ g.astype(mx.float32).swapaxes(-1, -2)) * scale
    s = mx.where(valid[:, None, :], s, -mx.inf)
    m = mx.maximum(s.max(-1, keepdims=True), -1e30)
    p = mx.exp(s - m)
    denom = p.sum(-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
    ref = ((p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom).astype(mx.bfloat16)
    got = ops.gathered_attn(q, wsrc, widx, comp if compressed else None, cidx, sink, scale)
    assert np.array_equal(np.array(got.view(mx.uint16)), np.array(ref.view(mx.uint16)))
