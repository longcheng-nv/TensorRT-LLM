"""Cold prefill throughput vs prefill chunk size (same process, same 16K-token prompt, fast mode, 8 GiB).

2026-11-30, M4 Pro 48 GB: chunk 4,096: 137-146 tok/s, 472 GB read from SSD (4.0-4.2 GB/s); 8,192: 163 tok/s,
268 GB (2.7 GB/s); 16,384: 165 tok/s, 161 GB (1.6 GB/s). Bigger chunks amortize expert reads, but past 8K
the GPU is the limit (~165 tok/s with these kernels): a cold 1M-token prompt needs ~1.7 h of it before any
context-dependent attention cost.

usage: bench_prefill_chunk.py
"""
import json, sys, time
sys.path.insert(0, "/Users/loncheng/Models/DeepInfer-Mac")
import numpy as np
from deepinfer_mac import LLM
from deepinfer_mac.__main__ import build_parser, decode_mode
print(decode_mode(build_parser().parse_args(["bench", "--cache-gb", "8"])), flush=True)
llm = LLM("/Users/loncheng/Models/dsv41-mac", expert_cache_gb=8.0)
toks = [int(t) for line in open("/Users/loncheng/Models/logs/mk/agent/capture-20261127.jsonl") for t in json.loads(line)["prompt"]]
prompt = (toks * 2)[:16384]
stats = llm.weights.experts.stats
for chunk in (4096, 8192, 16384, 4096):
    llm.reset(); llm.prefill_chunk = chunk
    st = llm.model.new_state()
    b0, t = stats["bytes"], time.perf_counter()
    llm._feed(st, prompt[:-1])
    np.array(llm.model.forward(st, prompt[-1:])[-1])
    dt = time.perf_counter() - t
    gb = (stats["bytes"] - b0) / 1e9
    print(f"chunk {chunk:>6}: {dt:6.1f} s, {len(prompt) / dt:6.1f} tok/s, SSD read {gb:6.1f} GB ({gb / dt:.1f} GB/s)", flush=True)
