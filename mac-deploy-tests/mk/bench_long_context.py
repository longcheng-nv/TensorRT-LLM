"""Long-context cost on this Mac without hours of prefill. A real prefill of a recorded agent prompt gives a
well-formed state; its compressed KV and indexer keys are then inflated with random rows to N tokens
(positions, window rings and token histories kept consistent), and at each N this times decode tokens and
agent steps (an L-token chunk fed as LLM._prefill feeds a prompt: body chunk(s), then the last token), then
rolls the state back. Random contents cost what real ones do -- the work depends on the sizes only -- but
say nothing about quality.

--fill random (default) or tile (copies of the real prefill's own rows: realistic value ranges, so the
attention outputs and the expert routing stay like a real prompt's; random rows change them).

usage: bench_long_context.py [--sizes 4096,131072,262144,524288,1048576] [--steps 512,2048] [--fill random|tile]
                             [--decode 12] [--cache-gb 8]
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--steps", default="512,2048", help="agent-step sizes (new tokens) to time at each context size")
    ap.add_argument("--max-step-work", type=float, default=float("inf"), help="skip a step whose step x context^2 exceeds this")
    ap.add_argument("--fill", choices=["random", "tile"], default="random")
    ap.add_argument("--decode", type=int, default=12)
    ap.add_argument("--cache-gb", type=float, default=8.0)
    a = ap.parse_args()

    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode

    mem = {k: getattr(mx, k, None) or getattr(mx.metal, k) for k in ("get_active_memory", "get_peak_memory", "reset_peak_memory")}
    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb)
    m = llm.model
    toks = [int(t) for line in open(CAPTURE) for t in json.loads(line)["prompt"]]  # real ids to feed
    st = m.new_state()
    base = toks[:4096]
    t0 = time.perf_counter()
    llm._feed(st, base)
    print(f"real prefill of {len(base):,} tokens: {time.perf_counter() - t0:.1f} s", flush=True)

    def restore(snap):
        st.restore({**snap, "rings": [r.copy() for r in snap["rings"]], "mtp_rings": [r.copy() for r in snap["mtp_rings"]]})

    def sync():
        mx.eval([r.kv for r in st.rings] + [x for c in st.comp.values() for x in (c.kv.buf, c.index_k.buf)])

    def kv_bytes():
        return sum(c.kv.n * c.kv.buf.shape[1] * c.kv.buf.itemsize + c.index_k.n * c.index_k.buf.shape[1] * c.index_k.buf.itemsize
                   for c in st.comp.values())

    def inflate(n_to: int):
        """Grow the state to n_to tokens: random compressed latents and indexer keys, real token ids."""
        n0 = st.pos
        for c in st.comp.values():
            add = n_to // c.ratio - c.kv.n
            assert c.tail_kv is None and add > 0
            for g in (c.kv, c.index_k):
                if a.fill == "random":
                    g.append(mx.random.normal((add, g.buf.shape[1])).astype(mx.bfloat16))
                else:  # the real rows of the first len(base) tokens, repeated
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

    def decode_ms() -> float:
        snap = st.snapshot()
        times = []
        for j in range(a.decode + 3):
            t = time.perf_counter()
            np.array(m.forward(st, [toks[300 + j]])[-1])
            times.append(time.perf_counter() - t)
        restore(snap)
        return 1000 * statistics.median(times[3:])

    def step_s(n_new: int):
        """An agent step: n_new prompt tokens as _prefill feeds them, then the first decode token."""
        snap = st.snapshot()
        chunk = toks[5000 : 5000 + n_new]
        mem["reset_peak_memory"]()
        t = time.perf_counter()
        llm._feed(st, chunk[:-1])
        lg = m.forward(st, chunk[-1:])
        np.array(lg[-1])
        t1 = time.perf_counter()
        np.array(m.forward(st, [toks[400]])[-1])
        t2 = time.perf_counter()
        peak = mem["get_peak_memory"]()
        restore(snap)
        return t1 - t, t2 - t1, peak

    steps = [int(x) for x in a.steps.split(",") if x]
    rows = []
    for n in [int(x) for x in a.sizes.split(",")]:
        if n > st.pos:
            t = time.perf_counter()
            inflate(n)
            print(f"\n== context {n:,} tokens (inflated in {time.perf_counter() - t:.1f} s): KV state {kv_bytes() / 2**30:.2f} GiB, "
                  f"MLX active {mem['get_active_memory']() / 2**30:.1f} GiB", flush=True)
        else:
            print(f"\n== context {n:,} tokens: KV state {kv_bytes() / 2**30:.2f} GiB, MLX active {mem['get_active_memory']() / 2**30:.1f} GiB", flush=True)
        row = {"context": n, "kv_gib": round(kv_bytes() / 2**30, 3), "decode_ms": round(decode_ms(), 1)}
        print(f"  decode: {row['decode_ms']:.1f} ms/token ({1000 / row['decode_ms']:.2f} tok/s)", flush=True)
        for s in steps:
            if s * n * n > a.max_step_work:
                print(f"  step {s:,} tokens: skipped (step x context^2 = {s * n * n:.1e} > {a.max_step_work:.0e})", flush=True)
                continue
            pre, first, peak = step_s(s)
            row[f"step{s}_s"], row[f"step{s}_first_s"], row[f"step{s}_peak_gib"] = round(pre, 2), round(first, 2), round(peak / 2**30, 1)
            print(f"  step {s:,} tokens: prefill {pre:.1f} s, first decode token {first:.2f} s, MLX peak {peak / 2**30:.1f} GiB", flush=True)
        rows.append(row)
    print("\nRESULT " + json.dumps(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
