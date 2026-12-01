"""The fast indexer on the real model and a real long state (the 993K multi-turn check, from dsv41's SSD store):
  exact   every indexer call of a 2-chunk prefill (a chunk whose decoder replays nothing, then the last chunk with its
          140 replayed rows) and of a few decode tokens runs both paths on the same inputs; any difference is reported
  decode  ms per token with DEEPINFER_FAST_INDEXER on and off, each on a fresh load of the state, with the expert bytes
          read per token (decode time follows them; compare at similar reads)

usage: check_fast_indexer.py [--entry ID] [--cache-gb 10] [--decode 24]

2026-12-01 (fast decode mode, 10 GB): 44 indexer calls (layers 2/8/14/20 in both chunks, 24-36 in the last chunk's
140 rows, all 8 in 4 decode tokens), no difference. Decode at 993K: 114.6-119.1 ms/token fast vs 133.8 original at
similar expert reads (~505-550 MB/token).
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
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
    ap.add_argument("--cache-gb", type=float, default=10.0)
    ap.add_argument("--decode", type=int, default=24)
    a = ap.parse_args()

    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode
    from deepinfer_mac.model import model as M

    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb, kv_dir=STORE)
    stats = llm.weights.experts.stats
    entry_dir = (next(STORE.glob(f"*/{a.entry}")) if a.entry else
                 max((d for d in STORE.glob("*/*") if (d / "tokens.npy").exists()), key=lambda d: (d / "tokens.npy").stat().st_size))
    saved = np.load(entry_dir / "tokens.npy").tolist()
    toks = [int(t) for line in open(CAPTURE) for t in json.loads(line)["prompt"]]
    body = toks[5000 : 5000 + 4396]  # chunks: 4,096 (decoder skipped) + 300 (the last 140 replayed)

    def load():
        e, n = llm._kv_match(saved + body)
        assert e is not None and e.path == entry_dir
        st = llm._kv_load(e, n)
        mx.eval([r.kv for r in st.rings] + [x for c in st.comp.values() for x in (c.kv.buf, c.index_k.buf)])
        return st

    # ---- exactness
    orig = M.Attention._indexer
    calls, bad = collections.Counter(), []

    def dual(self, x, qr, latent, first_group, positions, sh, c, end):
        M.Attention.FAST_INDEXER = True
        new = orig(self, x, qr, latent, first_group, positions, sh, c, end)
        fast_cand = sh.candidates
        M.Attention.FAST_INDEXER = False
        sh.candidates = getattr(sh, "cand_old", None)
        old = orig(self, x, qr, None, first_group, positions, sh, c, end)
        if self.is_candidate_source and sh.candidates is not None:
            sh.cand_old = sh.candidates[sh.cand_from:]
        sh.candidates = fast_cand
        M.Attention.FAST_INDEXER = True
        calls[(self.layer_id, "prefill" if x.shape[0] > 1 else "decode")] += 1
        n, o = np.array(new), np.array(old)
        if not np.array_equal(n, o):
            bad.append({"layer": self.layer_id, "rows": int(x.shape[0]), "end": int(end), "diff_rows": int((n != o).any(-1).sum())})
        return new

    st = load()
    M.Attention._indexer = dual
    t = time.perf_counter()
    llm._feed(st, body)
    for tok in toks[300:304]:
        np.array(llm.model.forward(st, [tok])[-1])
    M.Attention._indexer = orig
    print(f"exact: {sum(calls.values())} indexer calls compared in {time.perf_counter() - t:.0f} s: "
          f"{json.dumps({f'L{k[0]}_{k[1]}': v for k, v in sorted(calls.items())})}; mismatches: {bad or 'none'}", flush=True)

    # ---- decode speed, fast vs original, each on a fresh load
    out = {"exact_calls": sum(calls.values()), "mismatches": bad}
    for fast in (True, False, True):
        M.Attention.FAST_INDEXER = fast
        st = load()
        ts, bs = [], []
        for j in range(a.decode + 3):
            b0, t0 = stats["bytes"], time.perf_counter()
            np.array(llm.model.forward(st, [toks[300 + j]])[-1])
            ts.append(time.perf_counter() - t0)
            bs.append(stats["bytes"] - b0)
        r = {"ms": round(1000 * statistics.median(ts[3:]), 1), "ssd_mb_per_token": round(statistics.median(bs[3:]) / 1e6, 1)}
        out.setdefault("decode_fast" if fast else "decode_original", []).append(r)
        print(f"decode at {len(st.tokens) - a.decode - 3:,} ({'fast' if fast else 'original'}): {json.dumps(r)}", flush=True)
    M.Attention.FAST_INDEXER = True
    json.dump(out, open("/Users/loncheng/Models/logs/longctx/check-fast-indexer-20261201.json", "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
