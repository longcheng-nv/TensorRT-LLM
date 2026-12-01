"""Session states on SSD (deepinfer_mac/kvstore.py) on the tiny checkpoint: a conversation that another one replaced,
or that a restarted process continues, is loaded from disk and must equal the state built by hand; a saved boundary
snapshot serves a partial repeat; the store keeps to its budget and to its fingerprint."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402

from deepinfer_mac.engine import LLM, SamplingParams  # noqa: E402

SP = SamplingParams(temperature=0, max_tokens=5, ignore_eos=True)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    rm, _ = T.build()
    return tiny_ckpt.write(rm, T.tiny_args(), tmp_path_factory.mktemp("tiny"), T.TOKENIZER, bits=(8, 8, 8))


def make(root, kv_dir) -> LLM:
    llm = LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=16, kv_dir=kv_dir)
    llm.KV_DISK_MIN, llm.KV_DISK_GAIN = 8, 4  # tiny conversations
    return llm


def same(logits, ref_logits, what: str) -> None:
    x, y = np.array(logits[-1]), np.array(ref_logits[-1])
    print(f"{what}: max abs diff", float(np.abs(x - y).max()))
    assert np.allclose(x, y, atol=1e-4) and int(x.argmax()) == int(y.argmax())


def reference(m, p, out, rest):
    """The state request p (then its generation `out`) left, continued by `rest` the way _prefill feeds it."""
    ref = m.new_state()
    m.forward(ref, p[:-1])
    m.forward(ref, p[-1:])
    for t in out[:-1]:
        m.forward(ref, [t])
    m.forward(ref, rest[:-1])
    return m.forward(ref, rest[-1:])


def test_conversation_comes_back_from_disk(root, tmp_path):
    llm = make(root, tmp_path)
    rng = np.random.default_rng(61)
    pa = rng.integers(100, 120000, size=30).tolist()
    out_a = [o.token_id for o in llm.stream(pa, SP)]
    n = len(pa) + len(out_a) - 1  # the last sampled token is not fed
    pb = rng.integers(100, 120000, size=30).tolist()
    list(llm.stream(pb, SP))  # another conversation replaces A: A is written out first
    assert llm.last_stats["kv_disk"]["saved_tokens"] == n
    pa2 = pa + out_a + [701, 702, 703]
    st, logits, _, reused = llm._prefill(pa2, want_hidden=False)
    assert reused == n and llm._kv_event["loaded_tokens"] == n
    assert llm._kv_event["saved_tokens"] == len(pb) + 4  # B, replaced in turn
    same(logits, reference(llm.model, pa, out_a, pa2[n:]), "A back from disk vs hand-built")


def test_restart_continues_from_disk(root, tmp_path):
    llm = make(root, tmp_path)
    pa = np.random.default_rng(62).integers(100, 120000, size=30).tolist()
    out_a = [o.token_id for o in llm.stream(pa, SP)]
    llm.persist_live()  # what the server does at shutdown
    n = len(pa) + len(out_a) - 1
    fresh = make(root, tmp_path)  # a new process on the same store
    pa2 = pa + out_a + [801, 802]
    assert fresh.cached_prefix_len(pa2) == 0  # memory knows nothing: the disk is consulted by _prefill
    st, logits, _, reused = fresh._prefill(pa2, want_hidden=False)
    assert reused == n and fresh._kv_event["loaded_tokens"] == n
    same(logits, reference(fresh.model, pa, out_a, pa2[n:]), "after a restart vs hand-built")


def test_boundary_snapshot_from_disk(root, tmp_path):
    """A compaction-style partial repeat of a conversation that was replaced: the snapshot where its first answer
    ended is saved with it and restored from disk."""
    llm = make(root, tmp_path)
    rng = np.random.default_rng(63)
    gen_prefix = [128804, 128821]  # <｜Assistant｜><think>
    p1 = rng.integers(100, 120000, size=40).tolist() + gen_prefix
    out1 = [o.token_id for o in llm.stream(p1, SP)]
    tool2 = rng.integers(100, 120000, size=30).tolist()
    p2 = p1 + out1 + tool2 + gen_prefix
    list(llm.stream(p2, SP))
    list(llm.stream(rng.integers(100, 120000, size=30).tolist(), SP))  # another conversation: the first is saved
    n1 = len(p1) + len(out1) - 1
    for attempt in range(2):
        summary = p2[: n1 + 1 + len(tool2) - 1] + [99999] + np.random.default_rng(70 + attempt).integers(100, 120000, size=12).tolist()
        st, logits, _, reused = llm._prefill(summary, want_hidden=False)
        assert reused == n1
        if attempt == 0:
            assert llm._kv_event["loaded_tokens"] == n1
        same(logits, reference(llm.model, p1, out1, summary[n1:]), f"snapshot from disk #{attempt} vs hand-built")
        llm._state = st
        list(llm.stream(summary + [7, 8], SP))


def test_budget_and_fingerprint(root, tmp_path):
    from deepinfer_mac.model.model import MoE

    llm = make(root, tmp_path)
    rng = np.random.default_rng(64)
    pa = rng.integers(100, 120000, size=30).tolist()
    list(llm.stream(pa, SP))
    llm.persist_live()
    assert len(llm.kv_store.entries) == 1
    llm.kv_store.budget = int(llm.kv_store.entries[0].nbytes * 1.5)  # room for one state
    pb = rng.integers(100, 120000, size=30).tolist()
    out_b = [o.token_id for o in llm.stream(pb, SP)]
    llm.persist_live()
    assert [len(e.tokens) for e in llm.kv_store.entries] == [len(pb) + len(out_b) - 1]  # A went, least recently used
    pb2 = pb + out_b + [5, 6]
    llm.reset()  # memory forgets: only the disk could serve pb2
    assert llm._kv_match(pb2)[1] == len(pb) + len(out_b) - 1
    saved = MoE.SUB_RANK
    try:
        MoE.SUB_RANK = 3  # another lossy routing setting changes the KV values: none of these states apply
        assert llm._kv_match(pb2) == (None, 0)
    finally:
        MoE.SUB_RANK = saved


def test_checkpoint_saves_a_growing_conversation(root, tmp_path):
    """checkpoint() saves the live conversation once it grew KV_CHECKPOINT tokens past its last save (the server calls
    it after every request); a process that dies afterwards, never reaching persist_live, is continued from disk."""
    llm = make(root, tmp_path)
    llm.KV_CHECKPOINT = 40
    rng = np.random.default_rng(66)
    pa = rng.integers(100, 120000, size=30).tolist()
    out_a = [o.token_id for o in llm.stream(pa, SP)]
    assert not llm.checkpoint()  # 34 tokens: not 40 yet
    pb = pa + out_a + rng.integers(100, 120000, size=12).tolist()
    out_b = [o.token_id for o in llm.stream(pb, SP)]
    n1 = len(pb) + len(out_b) - 1
    assert llm.checkpoint() and llm.last_stats["kv_disk"]["saved_tokens"] == n1
    assert not llm.checkpoint()  # saved at this length
    pc = pb + out_b + rng.integers(100, 120000, size=40).tolist()
    out_c = [o.token_id for o in llm.stream(pc, SP)]
    n2 = len(pc) + len(out_c) - 1
    assert llm.checkpoint()
    assert [len(e.tokens) for e in llm.kv_store.entries] == [n2]  # the earlier save of this conversation was replaced
    fresh = make(root, tmp_path)  # the old process is gone without a shutdown save
    pd = pc + out_c + [901, 902]
    st, logits, _, reused = fresh._prefill(pd, want_hidden=False)
    assert reused == n2 and fresh._kv_event["loaded_tokens"] == n2
