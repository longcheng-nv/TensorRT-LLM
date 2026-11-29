"""Cost of the boundary-snapshot tail (LLM.BOUND_TAIL) on an agent step: the prompt's last tokens go into one
exact final forward instead of the body's last chunk plus a single-token (fused decode) forward. Same process,
alternating tail 1 (the old way: body up to the last token, then the last token alone) and 6, on one recorded
agent prompt extended by a tool-result-sized step; reports the step's prefill time and its first decode token.

usage: bench_boundary_tail.py [CAPTURE.jsonl] [--record 3] [--step 300] [--rounds 4] [--cache-gb 8]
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
    ap.add_argument("capture", nargs="?", default=CAPTURE)
    ap.add_argument("--record", type=int, default=3, help="which recorded request's prompt is the conversation so far")
    ap.add_argument("--step", type=int, default=300, help="tokens the next step adds (a tool result)")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cache-gb", type=float, default=8.0)
    a = ap.parse_args()

    from deepinfer_mac import LLM
    from deepinfer_mac.__main__ import build_parser, decode_mode

    print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", str(a.cache_gb)])), flush=True)
    llm = LLM(MODEL, expert_cache_gb=a.cache_gb)
    recs = [json.loads(line) for line in open(a.capture)]
    base = [int(t) for t in recs[a.record]["prompt"]]
    extra = [int(t) for t in recs[a.record + 1]["prompt"]][len(base) : len(base) + a.step] if a.record + 1 < len(recs) else []
    if len(extra) < a.step:  # the next request does not extend this one: reuse its own text as the step
        extra = base[-a.step :]
    nxt = base + extra + base[-2:]  # ... + a tool result + the generation prefix (<｜Assistant｜><think>)
    print(f"conversation {len(base):,} tokens, next step +{len(nxt) - len(base)} tokens", flush=True)
    st, _, _, _ = llm._prefill(base, want_hidden=False)  # the conversation so far (also warms the cache)
    snap = st.snapshot()
    times = {1: [], 6: []}
    for r in range(a.rounds):
        for tail in ((1, 6) if r % 2 == 0 else (6, 1)):
            st.restore({**snap, "rings": [x.copy() for x in snap["rings"]], "mtp_rings": [x.copy() for x in snap["mtp_rings"]]})
            llm._state, llm.BOUND_TAIL = st, tail
            t0 = time.perf_counter()
            _, logits, _, reused = llm._prefill(nxt, want_hidden=False)
            np.array(logits[-1])
            t1 = time.perf_counter()
            np.array(llm.model.forward(st, [int(np.argmax(np.array(logits[-1])))])[-1])  # the first decode token
            t2 = time.perf_counter()
            times[tail].append((t1 - t0, t2 - t1))
            print(f"round {r} tail {tail}: reused {reused:,}, step prefill {t1 - t0:.2f} s, first decode token {t2 - t1:.2f} s", flush=True)
    for tail, v in times.items():
        print(f"tail {tail}: prefill median {statistics.median(x for x, _ in v):.2f} s, first token median "
              f"{statistics.median(y for _, y in v):.2f} s, sum {statistics.median(x + y for x, y in v):.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
