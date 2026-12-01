"""Where a long-context step's time goes: one prefill chunk and decode tokens at several context sizes.

A real 4K prefill of a recorded agent prompt is inflated to each size with copies of its own compressed KV and
indexer-key rows (bench_long_context.py's tile fill: realistic values, so attention and expert routing behave
like a real prompt's). At each size:
  prefill  one chunk of --chunk new tokens fed as LLM._prefill feeds a prompt, three ways:
           plain (true total); instrumented (syncs around every Attention._indexer and MoE call: per-layer indexer
           time, MoE time, the rest); indexer stubbed (fixed top-k, index keys still appended: what the step
           costs without indexer scoring and selection).
  decode   --decode tokens plain and with the indexer stubbed (decode keeps the indexer lazy; no syncs added).
Then micro-benchmarks of one indexer layer at the largest size: the current query-block loop split into its
parts, scoring only the 2,048 candidate blocks (what the official engine does for layers after the candidate
source), and the GPU's bf16 matmul peak for reference.

usage: profile_long_context.py [--sizes 4096,131072,262144,524288,1048576] [--chunk 4096] [--decode 8] [--cache-gb 16]
                               [--out logs/longctx/profile-<date>.json]

2026-12-01 (fast, 16 GB cache, tile fill): one 4K prefill chunk 35 s at 4K context (indexer 0.5 s, MoE 20 s) -> 91 s at
1M (indexer 47 s: layers 2/8/14 8 s each at T/2, layer 20 19 s; decoder layers 24-36 0.7 s each, because the decoder
sees only the last 140 rows of a prompt's final chunk). Indexer stubbed: 34-40 s at every size. One full-scoring
indexer layer at T = 1M, per 4-row query block (1,024 per chunk): einsum 4.9 ms (7.1 TFLOPS; bf16 matmul peak 7.4),
head-sum 1.5 ms, top-k 8.6 ms. Decode with the stub is no measure of the indexer (it changes the outputs, hence the
speculation and the routing): see profile_decode_indexer.py.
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
    ap.add_argument("--sizes", default="4096,131072,262144,524288,1048576")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--cache-gb", type=float, default=16.0)
    ap.add_argument("--out", default=f"/Users/loncheng/Models/logs/longctx/profile-{time.strftime('%Y%m%d-%H%M')}.json")
    a = ap.parse_args()

    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode
    from deepinfer_mac.model import model as M

    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb)
    m = llm.model
    stats = llm.weights.experts.stats
    toks = [int(t) for line in open(CAPTURE) for t in json.loads(line)["prompt"]]
    st = m.new_state()
    base = toks[:4096]
    t0 = time.perf_counter()
    llm._feed(st, base)
    print(f"real prefill of {len(base):,} tokens: {time.perf_counter() - t0:.1f} s", flush=True)

    def sync():
        mx.eval([r.kv for r in st.rings] + [x for c in st.comp.values() for x in (c.kv.buf, c.index_k.buf)])

    def restore(snap):
        st.restore({**snap, "rings": [r.copy() for r in snap["rings"]], "mtp_rings": [r.copy() for r in snap["mtp_rings"]]})

    def inflate(n_to: int):
        n0 = st.pos
        for c in st.comp.values():
            add = n_to // c.ratio - c.kv.n
            assert c.tail_kv is None and add > 0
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
        sync()

    # ---- instrumentation: syncs around the indexer and the MoE (prefill only)
    acc = collections.defaultdict(float)
    mode = {"profile": False, "stub": False}
    orig_indexer, orig_moe = M.Attention._indexer, M.MoE.__call__

    def stub_indexer(self, x, qr, latent, first_group, positions, sh, c, end):
        ia = self.a
        if self.owns_index_k:
            if latent is not None:
                gpos = mx.arange(first_group, first_group + latent.shape[0]) * self.ratio
                k = M.rms_norm(self.i_wk(latent), self.i_k_norm, ia.norm_eps)
                k = M.fp4_act_quant(M.rope_tail(k, self.rope.cos_sin(gpos), ia.rope_head_dim))
                c.index_k.append(k)
            sh.index_k = c.index_k
        T = end // self.ratio
        return mx.broadcast_to(M._all_keys(min(T, ia.index_topk), ia.index_topk), (x.shape[0], ia.index_topk))

    def indexer(self, x, qr, *args):
        if mode["stub"]:
            return stub_indexer(self, x, qr, *args)
        if not mode["profile"] or x.shape[0] == 1:
            return orig_indexer(self, x, qr, *args)
        mx.eval(x, qr)
        t = time.perf_counter()
        out = orig_indexer(self, x, qr, *args)
        mx.eval(out)
        acc[f"indexer_L{self.layer_id}"] += time.perf_counter() - t
        return out

    def moe(self, x, *args, **kw):
        if not mode["profile"] or x.shape[0] == 1:
            return orig_moe(self, x, *args, **kw)
        mx.eval(x)
        t = time.perf_counter()
        out = orig_moe(self, x, *args, **kw)
        mx.eval(out)
        acc["moe"] += time.perf_counter() - t
        return out

    M.Attention._indexer = indexer
    M.MoE.__call__ = moe

    chunk = toks[5000 : 5000 + a.chunk + 1]  # a full chunk for _feed, then the last token as _prefill feeds it

    def prefill_step(kind: str) -> dict:
        snap = st.snapshot()
        acc.clear()
        mode["profile"], mode["stub"] = kind == "profiled", kind == "stub"
        b0 = stats["bytes"]
        t = time.perf_counter()
        llm._feed(st, chunk[:-1])
        t_feed = time.perf_counter() - t
        np.array(m.forward(st, chunk[-1:])[-1])
        total = time.perf_counter() - t
        mode["profile"] = mode["stub"] = False
        restore(snap)
        r = {"total_s": round(total, 2), "feed_s": round(t_feed, 2), "ssd_gb": round((stats["bytes"] - b0) / 1e9, 1)}
        if kind == "profiled":
            idx = {k: round(v, 2) for k, v in sorted(acc.items()) if k.startswith("indexer")}
            r.update(indexer_s=round(sum(idx.values()), 2), indexer_by_layer=idx, moe_s=round(acc["moe"], 2),
                     rest_s=round(t_feed - sum(idx.values()) - acc["moe"], 2))
        return r

    def decode(stub: bool) -> float:
        snap = st.snapshot()
        mode["stub"] = stub
        times = []
        for j in range(a.decode + 3):
            t = time.perf_counter()
            np.array(m.forward(st, [toks[300 + j]])[-1])
            times.append(time.perf_counter() - t)
        mode["stub"] = False
        restore(snap)
        return round(1000 * statistics.median(times[3:]), 1)

    rows = []
    for n in [int(x) for x in a.sizes.split(",")]:
        if n > st.pos:
            t = time.perf_counter()
            inflate(n)
            print(f"\n== context {n:,} (inflated in {time.perf_counter() - t:.0f} s)", flush=True)
        else:
            print(f"\n== context {n:,}", flush=True)
        row = {"context": n}
        for kind in ("plain", "profiled", "stub"):
            row[f"prefill_{kind}"] = prefill_step(kind)
            print(f"  prefill {a.chunk} ({kind}): {json.dumps(row[f'prefill_{kind}'])}", flush=True)
        row["decode_ms"], row["decode_stub_ms"] = decode(False), decode(True)
        print(f"  decode: {row['decode_ms']} ms/token; indexer stubbed: {row['decode_stub_ms']} ms/token", flush=True)
        rows.append(row)
        json.dump({"rows": rows}, open(a.out, "w"), indent=1)

    # ---- micro-benchmarks of one indexer layer at the largest size (layer 24: candidate user, T = context)
    M.Attention._indexer, M.MoE.__call__ = orig_indexer, orig_moe
    ia = m.a
    c20 = st.comp[20]
    T = st.pos // c20.ratio
    index_k = c20.index_k.view(T).astype(mx.bfloat16)
    H, D, L = ia.index_n_heads, ia.index_head_dim, a.chunk
    rng = np.random.default_rng(0)
    q = mx.array(rng.standard_normal((L, H, D)).astype(np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((L, H)).astype(np.float32) * 0.05).astype(mx.bfloat16)
    mx.eval(index_k, q, w)
    micro = {"T": T}

    def timed(fn, reps=3):
        fn()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    QB = max(1, M.Attention.INDEX_SCORE_BUDGET // (H * T))
    micro["query_block_rows"] = QB
    qb, wb = q[:QB], w[:QB]
    s_ein = [None]

    def ein():
        s_ein[0] = mx.einsum("lhd,td->lht", qb, index_k)
        mx.eval(s_ein[0])

    def hsum():
        mx.eval(M.index_head_sum(s_ein[0], wb))

    sc = M.index_head_sum(s_ein[0] if s_ein[0] is not None else mx.einsum("lhd,td->lht", qb, index_k), wb).astype(mx.float32)
    mx.eval(sc)

    def topk():
        mx.eval(M.topk_positions(sc, ia.index_topk))

    blocks = (L + QB - 1) // QB
    micro["per_block_ms"] = {"einsum": round(1000 * timed(ein), 2), "head_sum": round(1000 * timed(hsum), 2), "topk": round(1000 * timed(topk), 2)}
    micro["blocks_per_chunk"] = blocks
    micro["einsum_tflops"] = round(2 * QB * H * D * T / (micro["per_block_ms"]["einsum"] / 1000) / 1e12, 2)

    # scoring only the candidate blocks (2,048 blocks of 8 keys per row), 64 rows at a time
    nb, bs, kb = ia.candidate_topk_blocks, ia.candidate_block_size, 64
    kblocks = index_k[: T // bs * bs].reshape(T // bs, bs, D)
    cand = mx.array(np.sort(rng.choice(T // bs, size=(kb, nb), replace=True), axis=1).astype(np.int32))
    mx.eval(kblocks, cand)

    def cand_block():
        keys = kblocks[cand].reshape(kb, nb * bs, D)  # [rows, 16K, D]
        s = mx.einsum("lhd,lkd->lhk", q[:kb], keys)
        s = M.index_head_sum(s, w[:kb]).astype(mx.float32)
        idx = M.topk_positions(s, ia.index_topk)
        mx.eval(idx)

    micro["candidate_64rows_ms"] = round(1000 * timed(cand_block), 2)
    micro["candidate_chunk_s_est"] = round(micro["candidate_64rows_ms"] * (L / kb) / 1000, 2)

    # the GPU's bf16 matmul peak for reference
    x1 = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
    x2 = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
    mx.eval(x1, x2)
    mm = timed(lambda: mx.eval(x1 @ x2), reps=5)
    micro["bf16_matmul_tflops"] = round(2 * 4096**3 / mm / 1e12, 2)
    print("\nMICRO " + json.dumps(micro), flush=True)
    json.dump({"rows": rows, "micro": micro}, open(a.out, "w"), indent=1)
    print(f"\nRESULT {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
