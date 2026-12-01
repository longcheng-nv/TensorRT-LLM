"""The fused prefill attention (ops.gathered_attn, DEEPINFER_FUSED_PREFILL_ATTN) on the real model: every query block
of a prefill chunk runs both Attention._attend paths on the same inputs (through the output projections) and any
difference is reported; then the chunk is timed with the fused path on and off.

usage: check_fused_attn.py [--entry ID] [--chunk 8192] [--cache-gb 16]   (default entry: the shortest saved state of
       at least 100K tokens, so the compressed keys come from a real long context)

2026-12-01 (fast, 16 GB, on battery): at 184,841 context, 1,382 query blocks of an 8K chunk, no difference (through
the output projections). Attention time of a 4K chunk, interleaved runs: 16.1 s fused vs 18.7 s original (-14%);
whole-chunk times varied +-10% between runs, too much to show the ~5 s per 8K this saves.
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--entry", default=None)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--cache-gb", type=float, default=16.0)
    a = ap.parse_args()

    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode
    from deepinfer_mac.model import model as M

    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb, kv_dir=STORE)
    entries = [d for d in STORE.glob("*/*") if (d / "tokens.npy").exists()]
    sizes = {d: len(np.load(d / "tokens.npy")) for d in entries}
    d = next(STORE.glob(f"*/{a.entry}")) if a.entry else min((x for x in entries if sizes[x] >= 100_000), key=sizes.get)
    saved = np.load(d / "tokens.npy").tolist()
    new = [int(t) for line in open(CAPTURE) for t in json.loads(line)["prompt"]][5000 : 5000 + a.chunk]

    def load():
        e, n = llm._kv_match(saved + new)
        st = llm._kv_load(e, n)
        mx.eval([r.kv for r in st.rings] + [x for c in st.comp.values() for x in (c.kv.buf, c.index_k.buf)])
        return st

    orig = M.Attention._attend
    stats = {"blocks": 0, "different": 0}

    def both(self, q, wsrc, wi, comp, ci, cos, sin):
        M.Attention.FUSED_ATTN = True
        fused = orig(self, q, wsrc, wi, comp, ci, cos, sin)
        M.Attention.FUSED_ATTN = False
        ref = orig(self, q, wsrc, wi, comp, ci, cos, sin)
        M.Attention.FUSED_ATTN = True
        stats["blocks"] += 1
        stats["different"] += int(not bool(mx.all(fused == ref)))
        return fused

    st = load()
    M.Attention._attend = both
    llm._feed(st, new)
    M.Attention._attend = orig
    print(f"exact: {stats['blocks']} query blocks at {sizes[d]:,} context, {stats['different']} with any difference", flush=True)
    out = {"context": sizes[d], **stats}
    for fused in (True, False, True):
        M.Attention.FUSED_ATTN = fused
        st = load()
        t = time.perf_counter()
        llm._feed(st, new)
        dt = time.perf_counter() - t
        out.setdefault("fused_s" if fused else "original_s", []).append(round(dt, 2))
        print(f"{a.chunk} new tokens ({'fused' if fused else 'original'} attention): {dt:.1f} s", flush=True)
    print("RESULT " + json.dumps(out))
    return 1 if stats["different"] else 0


if __name__ == "__main__":
    sys.exit(main())
