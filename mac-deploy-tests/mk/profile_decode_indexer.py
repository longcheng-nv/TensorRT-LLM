"""Follow-up to profile_long_context.py: the indexer's cost per decode token without changing the routing, the
parts of one indexer layer for a single query row, and the attention share of a prefill chunk's non-MoE time.

Decode: plain; with every indexer call run twice (the second, with no new index keys, kept alive by a zero-cost
dependency): the difference is one indexer pass per token, on the same routing; with the stub (fixed top-k) for
comparison, and the expert bytes read per token in each mode.

usage: profile_decode_indexer.py [--sizes 4096,1048576] [--decode 10] [--cache-gb 16]

2026-12-01 (fast, 16 GB): decode time follows the expert bytes read per token (~0.12 ms per MB); normalized for that,
the indexer adds ~20-23 ms per token at 1M and a few ms at 4K. One indexer layer, one query row, T = 1M: einsum
2.6 ms, top-k 2.0 ms, head-sum 0.5 ms, candidate blocks 0.4 ms (layer 20). A 4K prefill chunk: at 4K context 34.6 s
= attention 9.1 + indexer 0.4 + MoE 19.7 + other 5.4; at 1M 85.3 s = attention 11.0 + indexer 46.6 + MoE 20.8 + other 6.9.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, "/Users/loncheng/Models/DeepInfer-Mac")
MODEL = "/Users/loncheng/Models/dsv41-mac"
CAPTURE = "/Users/loncheng/Models/logs/mk/agent/capture-20261127.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="4096,1048576")
    ap.add_argument("--decode", type=int, default=10)
    ap.add_argument("--cache-gb", type=float, default=16.0)
    a = ap.parse_args()

    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode
    from deepinfer_mac.model import model as M

    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)  # fast, as served
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb)
    m, stats = llm.model, llm.weights.experts.stats
    toks = [int(t) for line in open(CAPTURE) for t in json.loads(line)["prompt"]]
    st = m.new_state()
    base = toks[:4096]
    llm._feed(st, base)

    def restore(snap):
        st.restore({**snap, "rings": [r.copy() for r in snap["rings"]], "mtp_rings": [r.copy() for r in snap["mtp_rings"]]})

    def inflate(n_to: int):
        n0 = st.pos
        for c in st.comp.values():
            add = n_to // c.ratio - c.kv.n
            for g in (c.kv, c.index_k):
                real = g.buf[: len(base) // c.ratio]
                g.append(mx.tile(real, (add // real.shape[0] + 1, 1))[:add])
        reps = (n_to - n0) // len(base) + 1
        st.tokens.extend((base * reps)[: n_to - n0])
        st.compressed_ids.extend((st.compressed_ids[: len(base)] * reps)[: n_to - n0])
        st.pos = n_to
        win = st.rings[0].pos.shape[0]
        last = np.arange(n_to - win, n_to)
        for r in st.rings:
            r.pos = np.full(win, -1, dtype=np.int64)
            r.pos[last % win] = last
        mx.eval([x for c in st.comp.values() for x in (c.kv.buf, c.index_k.buf)])

    orig_indexer, orig_attn = M.Attention._indexer, M.Attention.__call__
    mode = {"m": "plain"}
    acc = collections.defaultdict(float)

    def indexer(self, x, qr, latent, first_group, positions, sh, c, end):
        if mode["m"] == "double":
            out = orig_indexer(self, x, qr, latent, first_group, positions, sh, c, end)
            dup = orig_indexer(self, x, qr, None, first_group, positions, sh, c, end)
            return out + 0 * dup[:, :1]
        if mode["m"] == "stub":
            if self.owns_index_k:
                if latent is not None:
                    gpos = mx.arange(first_group, first_group + latent.shape[0]) * self.ratio
                    k = M.rms_norm(self.i_wk(latent), self.i_k_norm, self.a.norm_eps)
                    c.index_k.append(M.fp4_act_quant(M.rope_tail(k, self.rope.cos_sin(gpos), self.a.rope_head_dim)))
                sh.index_k = c.index_k
            return mx.broadcast_to(M._all_keys(min(end // self.ratio, self.a.index_topk), self.a.index_topk), (x.shape[0], self.a.index_topk))
        if mode["m"] == "attn" and x.shape[0] > 1:
            mx.eval(x, qr)
            t = time.perf_counter()
            out = orig_indexer(self, x, qr, latent, first_group, positions, sh, c, end)
            mx.eval(out)
            acc["indexer"] += time.perf_counter() - t
            return out
        return orig_indexer(self, x, qr, latent, first_group, positions, sh, c, end)

    def attn(self, x, *args, **kw):
        if mode["m"] != "attn" or x.shape[0] == 1:
            return orig_attn(self, x, *args, **kw)
        mx.eval(x)
        t = time.perf_counter()
        out = orig_attn(self, x, *args, **kw)
        mx.eval(out)
        acc["attention_incl_indexer"] += time.perf_counter() - t
        return out

    orig_moe = M.MoE.__call__

    def moe(self, x, *args, **kw):
        if mode["m"] != "attn" or x.shape[0] == 1:
            return orig_moe(self, x, *args, **kw)
        mx.eval(x)
        t = time.perf_counter()
        out = orig_moe(self, x, *args, **kw)
        mx.eval(out)
        acc["moe"] += time.perf_counter() - t
        return out

    M.Attention._indexer, M.Attention.__call__, M.MoE.__call__ = indexer, attn, moe

    def decode(kind: str) -> dict:
        snap = st.snapshot()
        mode["m"] = kind
        ts, bs = [], []
        for j in range(a.decode + 3):
            b0, t = stats["bytes"], time.perf_counter()
            np.array(m.forward(st, [toks[300 + j]])[-1])
            ts.append(time.perf_counter() - t)
            bs.append(stats["bytes"] - b0)
        mode["m"] = "plain"
        restore(snap)
        return {"ms": round(1000 * statistics.median(ts[3:]), 1), "ssd_mb_per_token": round(statistics.median(bs[3:]) / 1e6, 1)}

    out = {}
    for n in [int(x) for x in a.sizes.split(",")]:
        if n > st.pos:
            inflate(n)
        row = {k: decode(k) for k in ("plain", "double", "stub", "plain2")}
        row["indexer_ms_per_token"] = round(row["double"]["ms"] - (row["plain"]["ms"] + row["plain2"]["ms"]) / 2, 1)
        # one indexer layer for a single query row, part by part (layer 20: the candidate source, T = context)
        ia, T = m.a, st.pos
        index_k = st.comp[20].index_k.view(T).astype(mx.bfloat16)
        rng = np.random.default_rng(0)
        q = mx.array(rng.standard_normal((1, ia.index_n_heads, ia.index_head_dim)).astype(np.float32)).astype(mx.bfloat16)
        w = mx.array(rng.standard_normal((1, ia.index_n_heads)).astype(np.float32) * 0.05).astype(mx.bfloat16)
        visible = mx.array([T], dtype=mx.int32)
        mx.eval(index_k, q, w, visible)

        def med(fn, reps=21):
            ts = []
            for _ in range(reps):
                t = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t)
            return round(1000 * statistics.median(ts[1:]), 3)

        s1 = mx.einsum("lhd,td->lht", q, index_k)
        s2 = M.index_head_sum(s1, w).astype(mx.float32)
        mx.eval(s2)
        parts = {
            "einsum": med(lambda: mx.eval(mx.einsum("lhd,td->lht", q, index_k))),
            "head_sum": med(lambda: mx.eval(M.index_head_sum(s1, w))),
            "candidates": med(lambda: mx.eval(M.select_candidate_blocks(s2, visible, ia.candidate_topk_blocks, ia.candidate_block_size))),
            "topk": med(lambda: mx.eval(M.topk_positions(s2, ia.index_topk))),
            "argpartition_f32_only": med(lambda: mx.eval(mx.argpartition(-s2, kth=ia.index_topk - 1, axis=-1)[..., :ia.index_topk])),
        }
        row["one_row_layer20_ms"] = parts
        # one 4K prefill chunk: attention (incl. indexer), MoE, everything else
        chunk = toks[5000 : 5000 + 4097]
        snap = st.snapshot()
        acc.clear()
        mode["m"] = "attn"
        t = time.perf_counter()
        llm._feed(st, chunk[:-1])
        feed = time.perf_counter() - t
        mode["m"] = "plain"
        restore(snap)
        row["prefill"] = {"feed_s": round(feed, 2), "attention_incl_indexer_s": round(acc["attention_incl_indexer"], 2),
                          "indexer_s": round(acc["indexer"], 2), "moe_s": round(acc["moe"], 2),
                          "other_s": round(feed - acc["attention_incl_indexer"] - acc["moe"], 2)}
        out[n] = row
        print(f"== context {n:,}: {json.dumps(row)}", flush=True)
    json.dump(out, open("/Users/loncheng/Models/logs/longctx/profile-decode-indexer-fast-20261201.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
