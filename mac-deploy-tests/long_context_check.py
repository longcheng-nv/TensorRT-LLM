"""Long-context retrieval on the running server (dsv41 serve): is the model still right past the
64K tokens it was pre-trained on (YaRN takes it to 1M)? Before raising the agent's window.

The prompt is this checkout's own source files (agent-like content: a tool output of code), about
--tokens long, with --needles short facts ("the release codename of build N is X") at depths spread
over the whole prompt, half of them past 64K. Turn 1 asks for every codename; turn 2 continues the
same conversation (the server reuses turn 1's prefix) and asks two reverse lookups plus one question
about real code near the end. Thinking off, greedy. Prints prefill time, decode speed and the score.

usage: long_context_check.py [--tokens 110000] [--needles 6] [--base http://127.0.0.1:8000] [--dry-run]
                             [--dirs deepinfer_mac,harness,...] [--timeout 14400]
Past ~100K tokens add more sources (--dirs accepts paths relative to this checkout, e.g. ../DeepInfer for the
official engine's ~2.5M characters of code); the server must allow the length (server.py CONTEXT_LIMIT).

2026-11-29 (fast, cache 14 GB): 107,059-token prompt, 5 notes (the 6th fell past the last file then;
notes now go in at line boundaries), all found including 73K and 85K; reverse lookups and the code
question right. Cold prefill 804 s (133 tok/s); turn 2 reused 107,098 tokens; decode ~8-9 tok/s.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # DeepInfer-Mac
TOKENIZER = ROOT.parent / "dsv41-mac" / "tokenizer.json"
WORDS = ["amber", "basil", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "juniper", "kestrel", "lumen",
         "mistral", "nectar", "onyx", "pumice", "quartz", "russet", "sable", "tundra", "umber", "vesper", "willow", "zephyr"]


def post(base: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.loads(r.read())


def stats(base: str) -> dict:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(base + "/stats", timeout=10) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=110000)
    ap.add_argument("--needles", type=int, default=6)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dirs", default="deepinfer_mac,harness,mac-deploy-tests,tests",
                    help="source directories (relative to this checkout), in order; .py and .md files")
    ap.add_argument("--timeout", type=float, default=14400, help="seconds to wait for one answer (a cold 512K prefill: ~75 min)")
    ap.add_argument("--dry-run", action="store_true", help="build the prompt, print where the notes went, and exit")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER))
    files = [p for d in a.dirs.split(",") for p in sorted((ROOT / d).rglob("*"))
             if p.suffix in (".py", ".md") and p.is_file() and not ({".venv", "__pycache__", "node_modules"} & set(p.parts))]
    chunks, n = [], 0
    for p in files:  # whole files, in a fixed order, until the budget is reached
        text = f"=== {p.resolve().relative_to(ROOT.parent)} ===\n{p.read_text(errors='replace')}\n"
        k = len(tok.encode(text, add_special_tokens=False).ids)
        if n + k > a.tokens:
            break
        chunks.append((text, k))
        n += k
    rng = random.Random(a.seed)
    names = rng.sample(WORDS, a.needles)
    builds = rng.sample(range(1000, 9999), a.needles)
    depths = [0.04 + i * (0.92 / (a.needles - 1)) for i in range(a.needles)]
    needles = {}
    out, pos, j = [], 0.0, 0
    for text, k in chunks:  # notes go in at line boundaries (inside files too), so every depth is met
        for line in text.splitlines(keepends=True):
            while j < a.needles and pos >= depths[j] * n:
                fact = f"=== RELEASE NOTE ===\nThe release codename of build {builds[j]} is \"{names[j]}-{builds[j] % 97}\".\n"
                needles[builds[j]] = (f"{names[j]}-{builds[j] % 97}", int(pos))
                out.append(fact)
                j += 1
            out.append(line)
            pos += k * len(line) / max(1, len(text))
    # a code question about the last whole file in the prompt (real content near the end)
    last = chunks[-1][0].splitlines()[0].strip("= ").strip()
    haystack = "".join(out)
    q1 = ("The text above is a dump of source files with a few RELEASE NOTE entries between them. "
          "List the release codename of every build mentioned in those notes, one per line as `build: codename`, "
          "in the order they appear. Nothing else.")
    msgs = [{"role": "user", "content": haystack + "\n\n" + q1}]
    n_prompt = len(tok.encode(msgs[0]["content"], add_special_tokens=False).ids)
    print(f"prompt ~{n_prompt:,} tokens ({len(chunks)} files); needles at token " +
          ", ".join(f"{p:,}" for _, p in needles.values()), flush=True)
    if a.dry_run:
        return 0

    def ask(messages, max_tokens):
        t = time.time()
        r = post(a.base, {"model": "deepseek-flash", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                          "thinking": {"type": "disabled"}}, a.timeout)
        s = stats(a.base)
        return r["choices"][0]["message"]["content"], time.time() - t, s

    ans1, dt1, s1 = ask(msgs, 300)
    print(f"\n--- turn 1 ({dt1:.0f} s; stats {json.dumps({k: s1[k] for k in s1 if k in ('prompt_tokens', 'reused_tokens', 'prefill_s', 'prefill_tok_s', 'output_tokens', 'decode_tok_s')})})\n{ans1}", flush=True)
    found = {b: (code in ans1) for b, (code, _) in needles.items()}
    rev = rng.sample(sorted(needles), 2)
    q2 = (f"Two more questions about the same text. (1) Which build has the codename \"{needles[rev[0]][0]}\"? "
          f"(2) Which build has the codename \"{needles[rev[1]][0]}\"? (3) The last source file in the dump is {last}: "
          "name one function or class defined in it. Answer as three short lines.")
    msgs2 = msgs + [{"role": "assistant", "content": ans1}, {"role": "user", "content": q2}]
    ans2, dt2, s2 = ask(msgs2, 200)
    print(f"\n--- turn 2 ({dt2:.0f} s; stats {json.dumps({k: s2[k] for k in s2 if k in ('prompt_tokens', 'reused_tokens', 'prefill_s', 'prefill_tok_s', 'output_tokens', 'decode_tok_s')})})\n{ans2}", flush=True)
    last_src = chunks[-1][0]
    defs = [ln.split()[1].split("(")[0].rstrip(":") for ln in last_src.splitlines() if ln.startswith(("def ", "class "))]
    rev_ok = [str(b) in ans2 for b in rev]
    code_ok = any(d in ans2 for d in defs)
    print("\n=== score")
    for b, (code, p) in needles.items():
        print(f"  build {b} @ token {p:>7,} ({'past 64K' if p > 65536 else 'within 64K'}): {code:14s} {'FOUND' if found[b] else 'MISSED'}")
    print(f"  reverse lookups: {rev_ok}; code question ({last}, defines {defs[:6]}): {code_ok}")
    ok = all(found.values()) and all(rev_ok) and code_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
