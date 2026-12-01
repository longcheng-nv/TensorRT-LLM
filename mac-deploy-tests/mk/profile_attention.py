"""Where a prefill chunk's attention time goes (short context): the projections (compiled _proj), the compressor, the
indexer, the core (gathered window + compressed keys, fp32 scores, softmax, PV, inverse RoPE, output projections:
compiled _core) and the rest of Attention.__call__ (window indices, the gather of the keys, the ring update).

usage: profile_attention.py [--chunk 8192] [--cache-gb 16]

2026-12-01 (fast, 16 GB; an 8K chunk after a 4K prefill; syncs around every timed call, so 81 s instead of ~50 s):
attention 27.7 s = core 16.9 + projections 5.4 + gather / window indices / ring 4.1 + indexer 1.2 + compressor 0.1.
One core block (128 rows, 64 heads, 640 keys, D 512): the reference's fp32 math 6.55 ms, about half of it converting
the gathered keys to fp32 (168 MB written, read twice); mx.fast.scaled_dot_product_attention (with sinks) 17.9 ms at
D 512; bf16 matmuls 3.24 ms but with scores rounded to bf16, unlike the reference kernel's fp32.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time

sys.path.insert(0, "/Users/loncheng/Models/DeepInfer-Mac")
MODEL = "/Users/loncheng/Models/dsv41-mac"
CAPTURE = "/Users/loncheng/Models/logs/mk/agent/capture-20261127.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--cache-gb", type=float, default=16.0)
    a = ap.parse_args()

    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode
    from deepinfer_mac.model import model as M

    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb)
    toks = [int(t) for line in open(CAPTURE) for t in json.loads(line)["prompt"]]
    st = llm.model.new_state()
    llm._feed(st, toks[:4096])  # a short context to start from

    acc = collections.defaultdict(float)

    def timed(name, fn):
        def w(*args, **kw):
            mx.eval([x for x in args if isinstance(x, mx.array)])
            t = time.perf_counter()
            out = fn(*args, **kw)
            mx.eval(out)
            acc[name] += time.perf_counter() - t
            return out
        return w

    o_compiled, o_call, o_comp, o_idx = M.Attention._compiled, M.Attention.__call__, M.Attention._compress, M.Attention._indexer

    def compiled(self):
        proj, core = o_compiled(self)
        return timed("proj", proj), timed("core", core)

    def call(self, x, *args, **kw):
        if x.shape[0] == 1:
            return o_call(self, x, *args, **kw)
        return timed("attention_total", o_call)(self, x, *args, **kw)

    M.Attention._compiled = compiled
    M.Attention.__call__ = call
    M.Attention._compress = lambda self, x, c: timed("compressor", o_comp)(self, x, c)
    M.Attention._indexer = lambda self, *args: timed("indexer", o_idx)(self, *args)
    t = time.perf_counter()
    llm._feed(st, toks[5000 : 5000 + a.chunk])
    feed = time.perf_counter() - t
    rest = acc["attention_total"] - acc["proj"] - acc["core"] - acc["compressor"] - acc["indexer"]
    r = {"chunk": a.chunk, "feed_s": round(feed, 2), **{k: round(v, 2) for k, v in acc.items()},
         "gather_windows_ring_s": round(rest, 2)}
    print("RESULT " + json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
