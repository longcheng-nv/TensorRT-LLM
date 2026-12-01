"""The indexer on real long-context data: load a saved conversation state from the SSD store (dsv41's
~/Models/dsh/kvcache) and feed one more 4K chunk, timing the indexer's parts in place (head-sum, candidate
selection, top-k; the score einsum and glue are the rest of each indexer call), plus MoE and attention.

usage: profile_real_state.py [--entry ID] [--chunk 4096] [--cache-gb 16]

2026-12-01, the 993K multi-turn state, one 4K chunk (fast): with a 10 GB expert cache 81.4 s = indexer 44.1 (top-k
22.4, score einsum + glue 16.4, head-sum 3.9, candidate blocks 1.3) + MoE 21.5 + attention 9.4 + other 6.5, peak
footprint 33.4 GB; with 16 GB 91.4 s (MoE 25.2, attention 11.0, other 11.9; peak 38.6 GB, 2.8x the page reclaims):
at long context the smaller expert cache is faster.
With the fast indexer (DEEPINFER_FAST_INDEXER, default; 10 GB): 54.7 s (79.3 original) -- indexer 18.0 s (43.1): top-k
1.9 (21.9), candidate blocks 0.03 (1.3), layers 24-36 0.09 (3.7), score einsum + glue 12.4 (16.1), head-sum 3.6.
8K new tokens at 1,002,029 (--chunk 8192): 16 GB with 4K chunks 107.8 s, with 8K chunks 103.1 s (99.4 s with the
64-row indexer blocks); 10 GB: 96.9 / 90.0 s (peak footprint 31.8 GB vs 38.4 at 16 GB).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/loncheng/Models/DeepInfer-Mac")
MODEL = "/Users/loncheng/Models/dsv41-mac"
STORE = Path("/Users/loncheng/Models/dsh/kvcache")
CAPTURE = "/Users/loncheng/Models/logs/mk/agent/capture-20261127.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", default=None, help="state directory in the store (default: the longest saved state)")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--cache-gb", type=float, default=16.0)
    ap.add_argument("--prefill-chunk", type=int, default=None, help="LLM.prefill_chunk (default: the engine's)")
    a = ap.parse_args()

    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode
    from deepinfer_mac.model import model as M

    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb, kv_dir=STORE)
    if a.prefill_chunk:
        llm.prefill_chunk = a.prefill_chunk
    entry_dir = (next(STORE.glob(f"*/{a.entry}")) if a.entry else
                 max((d for d in STORE.glob("*/*") if (d / "tokens.npy").exists()), key=lambda d: (d / "tokens.npy").stat().st_size))
    saved = np.load(entry_dir / "tokens.npy").tolist()
    new = [int(t) for line in open(CAPTURE) for t in json.loads(line)["prompt"]][5000 : 5000 + a.chunk]
    e, n = llm._kv_match(saved + new)
    assert e is not None and e.path == entry_dir, (e, n)
    t = time.perf_counter()
    st = llm._kv_load(e, n)
    mx.eval([r.kv for r in st.rings] + [x for c in st.comp.values() for x in (c.kv.buf, c.index_k.buf)])
    print(f"loaded {n:,} tokens from {entry_dir.name} in {time.perf_counter() - t:.1f} s", flush=True)

    acc = collections.defaultdict(float)
    calls = collections.Counter()

    inside = []

    def wrap(name, fn):
        def w(*args, **kw):
            if inside:  # the block top-k inside select_candidate_blocks counts as candidate selection
                return fn(*args, **kw)
            inside.append(name)
            mx.eval([x for x in args if isinstance(x, mx.array)])
            t0 = time.perf_counter()
            out = fn(*args, **kw)
            mx.eval(out)
            acc[name] += time.perf_counter() - t0
            calls[name] += 1
            inside.pop()
            return out
        return w

    # the original path's parts (model module) and the fast indexer's (ops module; DEEPINFER_FAST_INDEXER)
    orig = {(M, k): getattr(M, k) for k in ("topk_positions", "index_head_sum", "select_candidate_blocks")}
    orig.update({(M.ops, k): getattr(M.ops, k) for k in ("topk_sorted", "candidate_blocks")})
    for (mod, k), fn in orig.items():
        setattr(mod, k, wrap(k, fn))
    names = [k for _, k in orig]
    o_idx, o_moe, o_attn = M.Attention._indexer, M.MoE.__call__, M.Attention.__call__

    def timed(name, fn):
        def w(self, x, *args, **kw):
            if x.shape[0] == 1:
                return fn(self, x, *args, **kw)
            mx.eval(x)
            t0 = time.perf_counter()
            out = fn(self, x, *args, **kw)
            mx.eval(out)
            key = f"{name}_L{self.layer_id}" if name == "indexer" else name
            acc[key] += time.perf_counter() - t0
            return out
        return w

    M.Attention._indexer = timed("indexer", o_idx)
    M.MoE.__call__ = timed("moe", o_moe)
    M.Attention.__call__ = timed("attention_incl_indexer", o_attn)

    t = time.perf_counter()
    llm._feed(st, new)
    feed = time.perf_counter() - t
    idx = {k: round(v, 2) for k, v in sorted(acc.items()) if k.startswith("indexer_L")}
    total_idx = sum(acc[k] for k in acc if k.startswith("indexer_L"))
    parts = {k: round(acc[k], 2) for k in names if calls[k]}
    r = {"context": n, "chunk": a.chunk, "prefill_chunk": llm.prefill_chunk, "cache_gb": a.cache_gb,
         "fast_indexer": M.Attention.FAST_INDEXER, "feed_s": round(feed, 2),
         "indexer_s": round(total_idx, 2), "indexer_by_layer": idx,
         "indexer_parts_s": {**parts, "score_einsum_and_glue": round(total_idx - sum(acc[k] for k in names), 2)},
         "calls": dict(calls), "moe_s": round(acc["moe"], 2),
         "attention_excl_indexer_s": round(acc["attention_incl_indexer"] - total_idx, 2),
         "other_s": round(feed - acc["attention_incl_indexer"] - acc["moe"], 2)}
    print("RESULT " + json.dumps(r), flush=True)
    json.dump(r, open(f"/Users/loncheng/Models/logs/longctx/profile-real-state-{'fast' if M.Attention.FAST_INDEXER else 'original'}-{int(a.cache_gb)}gb-{a.chunk}-{llm.prefill_chunk}.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
