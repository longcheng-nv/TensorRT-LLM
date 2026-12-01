"""End-to-end engine on a tiny on-disk checkpoint: SSD expert streaming, engram table, prefix
reuse, chunked prefill, bounded replay, structured output."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_parity as T  # noqa: E402  (skips the module when the reference is unavailable)
import tiny_ckpt  # noqa: E402

from deepinfer_mac.engine import LLM, SamplingParams  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    rm, mm = T.build()
    # 8-bit experts: near-lossless, so disk vs memory checks the plumbing, not quantization noise
    root = tiny_ckpt.write(rm, rm_args(rm), tmp_path_factory.mktemp("tiny"), T.TOKENIZER, bits=(8, 8, 8))
    llm = LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=16)
    return mm, llm


def rm_args(rm):
    return T.tiny_args()


def _cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


def test_disk_matches_memory(setup):
    mm, llm = setup
    toks = np.random.default_rng(3).integers(100, 120000, size=40).tolist()
    a = mm.forward(mm.new_state(), toks)
    st, b, _, _ = llm._prefill(toks, want_hidden=False)
    c = _cos(np.array(a), np.array(b))
    print("disk vs memory (8-bit experts, 4-bit engram, chunked):", c, llm.weights.experts.stats)
    # catches wiring errors (wrong experts/rows give ~0.3); finer differences here are fp8 activation
    # rounding flips amplified by the tiny random model -- strict parity lives in test_parity and
    # scripts/real_check.py (real weights, >= 0.99997)
    assert c > 0.95


def test_prefix_reuse_and_generate(setup):
    """Reuse must equal building the same state by hand. (It need not equal a one-shot prefill:
    decode and prefill differ in the last ulps, and this tiny random router -- top-2 of 8 --
    has near-ties that such ulps flip.)"""
    _, llm = setup
    llm.reset()
    p = np.random.default_rng(4).integers(100, 120000, size=30).tolist()
    sp = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    out1 = [o.token_id for o in llm.stream(p, sp)]
    assert llm.last_stats["reused_tokens"] == 0
    p2 = p + out1 + [500, 600]
    out2 = [o.token_id for o in llm.stream(p2, sp)]
    assert llm.last_stats["reused_tokens"] == len(p) + len(out1) - 1  # the final token is never fed
    m = llm.model
    tail = llm.BOUND_TAIL
    st = m.new_state()
    m.forward(st, p[:-tail])  # prefill = prompt body (the boundary snapshot point), then its tail in one forward
    m.forward(st, p[-tail:])
    for t in out1[:-1]:
        m.forward(st, [t])
    rest = p2[len(st.tokens):]  # 3 tokens past the live state: fewer than the tail, so one final forward
    logits = m.forward(st, rest)
    manual = [int(np.argmax(np.array(logits[-1])))]
    print("reuse", out2[:1], "manual", manual, llm.last_stats)
    assert out2[:1] == manual


def test_bounded_replay_runs(setup):
    _, llm = setup
    llm.reset()
    llm.bounded_replay, llm.keep_tokens = True, 12
    p = np.random.default_rng(5).integers(100, 120000, size=60).tolist()
    out = [o.token_id for o in llm.stream(p, SamplingParams(temperature=0, max_tokens=4, ignore_eos=True))]
    llm.bounded_replay = False
    assert len(out) == 4


def test_structured_regex(setup):
    _, llm = setup
    llm.reset()
    sp = SamplingParams(temperature=1.0, max_tokens=12, seed=0, so_args={"schema_type": "regex", "schema": r"[0-9]{3}-[a-z]{2}"})
    text = "".join(o.text for o in llm.stream([0, 1000, 2000], sp))
    print("constrained:", repr(text))
    assert re.fullmatch(r"[0-9]{3}-[a-z]{2}(<｜end▁of▁sentence｜>)?", text)


def test_byte_saver_knobs(setup):
    """PREFILL_TOPK / SKIP_MISS_BELOW / LOOKAHEAD_K run end to end and stay close to the exact
    model (tiny model: top-2 of 8, so effects are large; this guards plumbing, not quality)."""
    from deepinfer_mac.model.model import MoE

    _, llm = setup
    p = np.random.default_rng(11).integers(100, 120000, size=40).tolist()
    sp = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
    llm.reset()
    base = [o.token_id for o in llm.stream(p, sp)]
    saved = (MoE.PREFILL_TOPK, MoE.PREFILL_KEEP, MoE.SKIP_MISS_BELOW, MoE.LOOKAHEAD, MoE.LOOKAHEAD_K)
    try:
        MoE.PREFILL_TOPK, MoE.PREFILL_KEEP = 1, 8
        MoE.SKIP_MISS_BELOW = 0.45
        MoE.LOOKAHEAD, MoE.LOOKAHEAD_K = True, 1
        llm.reset()
        out = [o.token_id for o in llm.stream(p, sp)]
    finally:
        MoE.PREFILL_TOPK, MoE.PREFILL_KEEP, MoE.SKIP_MISS_BELOW, MoE.LOOKAHEAD, MoE.LOOKAHEAD_K = saved
    print("exact", base, "with byte savers", out)
    assert len(out) == 6


def test_snapshot_reuse_when_history_diverges(setup):
    """Thinking-mode follow-ups drop the previous reasoning from the prompt, so the new prompt
    diverges right after the old prompt's last tokens. The boundary snapshot (BOUND_TAIL tokens before
    the old prompt's end) must be reused, and restoring it -- after generation moved the state on --
    must reproduce exactly the state built by hand with the same chunking (rings, compressor tails,
    engram history all rolled back)."""
    _, llm = setup
    llm.reset()
    p = np.random.default_rng(12).integers(100, 120000, size=30).tolist()
    sp = SamplingParams(temperature=0, max_tokens=5, ignore_eos=True)
    list(llm.stream(p, sp))
    p2 = p[:-1] + [777, 888, 999]  # shares only p[:-1] with the previous prompt
    st, logits, _, reused = llm._prefill(p2, want_hidden=False)
    cut = len(p) - llm.BOUND_TAIL
    assert reused == cut
    m = llm.model
    ref = m.new_state()
    m.forward(ref, p[:cut])  # same chunking: old body, new body up to the new tail, the new tail
    m.forward(ref, p2[cut : len(p2) - llm.BOUND_TAIL])
    ref_logits = m.forward(ref, p2[len(p2) - llm.BOUND_TAIL :])
    a, b = np.array(logits[-1]), np.array(ref_logits[-1])
    print("snapshot restore vs hand-built: max abs diff", float(np.abs(a - b).max()))
    assert np.allclose(a, b, atol=1e-4) and int(a.argmax()) == int(b.argmax())


def test_shared_prefix_anchor(setup):
    """A new conversation that starts with an earlier one's system prompt (everything up to the first
    <｜User｜>) restores the anchor state kept for it and prefills only the rest. The anchor is made the second
    time the prefix starts a conversation; the call that makes it reports no reuse. Restoring must give exactly
    the state built by hand with the same chunking -- also the second time, after decoding wrote into the
    restored state (the anchor's rings are copied on restore)."""
    _, llm = setup
    llm.reset()
    llm.ANCHOR_MIN = 8
    try:
        rng = np.random.default_rng(21)
        user = llm._user_id
        assert user is not None
        prefix = rng.integers(100, 120000, size=20).tolist() + [user]
        sp = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
        a = prefix + rng.integers(100, 120000, size=7).tolist()
        list(llm.stream(a, sp))
        assert llm.last_stats["reused_tokens"] == 0 and not llm._anchors  # seen once: no anchor yet
        a2 = prefix + rng.integers(100, 120000, size=5).tolist()
        list(llm.stream(a2, sp))
        assert llm.last_stats["reused_tokens"] == 0  # this call made the anchor
        assert len(llm._anchors) == 1 and llm._anchors[0][1] == prefix
        m = llm.model
        for seed in (22, 23):
            b = prefix + np.random.default_rng(seed).integers(100, 120000, size=6).tolist()
            assert llm.cached_prefix_len(b) == len(prefix)
            st, logits, _, reused = llm._prefill(b, want_hidden=False)
            assert reused == len(prefix)
            ref = m.new_state()
            m.forward(ref, prefix)  # same chunking: anchor, rest of the body (none: 6 tokens follow), the tail
            cut = max(len(prefix), len(b) - llm.BOUND_TAIL)
            if cut > len(prefix):
                m.forward(ref, b[len(prefix) : cut])
            ref_logits = m.forward(ref, b[cut:])
            x, y = np.array(logits[-1]), np.array(ref_logits[-1])
            print(f"anchor restore #{seed - 21} vs hand-built: max abs diff", float(np.abs(x - y).max()))
            assert np.allclose(x, y, atol=1e-4) and int(x.argmax()) == int(y.argmax())
            llm._state = st
            list(llm.stream(b + [5, 6], sp))  # decode moves the restored state on before the next restore
    finally:
        del llm.ANCHOR_MIN
        llm.reset()


def test_chunked_bounded_prefill_matches_hand_built(setup):
    """_feed's chunking with bounded replay: earlier chunks skip the decoder, the last one (at least keep_tokens)
    replays it over its tail -- the same as forwarding those chunks by hand."""
    _, llm = setup
    llm.reset()
    saved = llm.bounded_replay, llm.keep_tokens, llm.prefill_chunk
    llm.bounded_replay, llm.keep_tokens, llm.prefill_chunk = True, 8, 20
    try:
        p = np.random.default_rng(31).integers(100, 120000, size=61).tolist()
        st, logits, _, reused = llm._prefill(p, want_hidden=False)
        assert reused == 0
        m = llm.model
        ref = m.new_state()
        body = p[: -llm.BOUND_TAIL]  # 55 tokens -> chunks of 20, 20, 15 (the last keeps >= 8 for the decoder)
        m.forward(ref, body[:20], replay_from=20)
        m.forward(ref, body[20:40], replay_from=20)
        m.forward(ref, body[40:], replay_from=7)
        ref_logits = m.forward(ref, p[-llm.BOUND_TAIL :])  # the tail: one full forward
        x, y = np.array(logits[-1]), np.array(ref_logits[-1])
        print("chunked bounded prefill vs hand-built: max abs diff", float(np.abs(x - y).max()))
        assert np.allclose(x, y, atol=1e-4) and int(x.argmax()) == int(y.argmax())
    finally:
        llm.bounded_replay, llm.keep_tokens, llm.prefill_chunk = saved
        llm.reset()


def test_boundary_snapshot_for_a_partial_repeat(setup):
    """DeepSeek Harness's compaction summary request repeats the conversation up to the end of an earlier tool
    result -- whose last token re-tokenizes, merged with the "\\n\\n" before the instruction appended to the same
    user turn -- and adds the summary instruction. It must restore the snapshot taken where the answer before that
    tool result ended (the end of that request's generation) and prefill only the tool result and instruction;
    the result equals the state built by hand with the conversation's own chunking. Restoring drops the snapshots
    past it; the snapshot stays restorable after decoding moved the restored state on."""
    _, llm = setup
    llm.reset()
    tail = llm.BOUND_TAIL
    rng = np.random.default_rng(41)
    sp = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    gen_prefix = [128804, 128821]  # <｜Assistant｜><think>, as a chat prompt ends
    p1 = rng.integers(100, 120000, size=40).tolist() + gen_prefix
    out1 = [o.token_id for o in llm.stream(p1, sp)]
    tool2 = rng.integers(100, 120000, size=30).tolist()
    p2 = p1 + out1 + tool2 + gen_prefix  # step 2: the answer (a tool call), its result, the generation prefix
    out2 = [o.token_id for o in llm.stream(p2, sp)]
    p3 = p2 + out2 + rng.integers(100, 120000, size=30).tolist() + gen_prefix  # step 3
    list(llm.stream(p3, sp))
    ends = [len(p) + 3 for p in (p1, p2, p3)]  # where each generation ended (the last sampled token is not fed)
    # one snapshot per generation end, and only the newest prompt's (before its tail)
    assert [(n, k) for n, _, k in llm._bounds] == [(ends[0], "gen"), (ends[1], "gen"), (len(p3) - tail, "prompt"), (ends[2], "gen")]
    n1 = ends[0]
    m = llm.model
    for attempt in range(2):
        instruction = np.random.default_rng(50 + attempt).integers(100, 120000, size=12).tolist()
        summary = p2[: n1 + 1 + len(tool2) - 1] + [99999] + instruction  # ..., tool2 with its last token re-tokenized
        assert llm.cached_prefix_len(summary) == n1
        st, logits, _, reused = llm._prefill(summary, want_hidden=False)
        assert reused == n1
        if attempt == 0:  # the snapshots past the rewind are gone; the summary prompt's own boundary is new
            assert [n for n, _, _ in llm._bounds] == [n1, len(summary) - tail]
        ref = m.new_state()  # how request 1 built the state, then the summary prompt
        m.forward(ref, p1[:-tail])
        m.forward(ref, p1[-tail:])
        for t in out1[:-1]:
            m.forward(ref, [t])
        m.forward(ref, summary[n1:-tail])
        ref_logits = m.forward(ref, summary[-tail:])
        x, y = np.array(logits[-1]), np.array(ref_logits[-1])
        print(f"boundary restore #{attempt} vs hand-built: max abs diff", float(np.abs(x - y).max()))
        assert np.allclose(x, y, atol=1e-4) and int(x.argmax()) == int(y.argmax())
        llm._state = st
        list(llm.stream(summary + [7, 8], sp))  # decode moves the restored state on before the next restore
    llm.reset()


def test_feed_merges_a_short_tail_into_the_last_chunk(setup):
    """A remainder of up to 1/8 chunk past a whole chunk rides with the last chunk (one forward for an agent step
    slightly longer than a chunk); a longer remainder is a chunk of its own, still holding >= keep_tokens."""
    _, llm = setup
    saved = llm.bounded_replay, llm.keep_tokens, llm.prefill_chunk
    llm.bounded_replay, llm.keep_tokens, llm.prefill_chunk = True, 8, 16
    sizes = []
    orig = llm.model.forward

    def rec(st, toks, **kw):
        sizes.append(len(toks))
        return orig(st, toks, **kw)

    llm.model.forward = rec
    try:
        for n, want in ((18, [18]), (19, [11, 8]), (40, [16, 16, 8]), (50, [16, 16, 18])):
            sizes.clear()
            llm._feed(llm.model.new_state(), list(range(100, 100 + n)))
            assert sizes == want, (n, sizes)
    finally:
        llm.model.forward = orig
        llm.bounded_replay, llm.keep_tokens, llm.prefill_chunk = saved
