"""Multi-turn growth to a long context on the running server (dsv41 serve), the way an agent session grows: tools
declared and thinking on, so every earlier step keeps its reasoning (DeepSeek-V4.1's encoding drops old reasoning
only when no tools are declared) and each request extends the previous one. The server's cache grows step by step,
instead of reading one long prompt as long_context_check.py does.

Each step the model calls read_next(), gets the next ~--turn-tokens of this checkout's sources (a few RELEASE NOTE
facts sit in some batches), writes one sentence about the batch and calls read_next() again. Every --check-every
tokens a user question asks for every release codename seen so far and for the first file of the first batch; the
last check also asks about a file from the middle of the session. Every request is logged (JSONL): prompt, reused and
prefilled tokens (a cache miss shows up as a prefill much larger than one batch), prefill and decode time, output size,
whether the sentence names a file or function of its batch, repeated output, the server's memory footprint and swap.
The conversation is saved after every step (<log>.state.json); --resume continues it.

usage: multiturn_context_check.py [--tokens 1000000] [--turn-tokens 8192] [--check-every 125000] [--effort low]
                                  [--dirs deepinfer_mac,harness,...] [--log PATH] [--resume] [--summary] [--dry-run]

2026-11-30..12-01 (fast; 15 GB cache after the resume): 993,462 tokens in 135 requests (119 batches) and 4.5 h of
requests (3.9 h prefill, 0.6 h decode); 128K after 27 min, 256K after 56 min, 512K after 2.0 h. Every step prefilled
only its own batch; 119/119 sentences named their batch; no loops, cut-offs or nudges; all 8 checks right (facts 1/1
up to 8/8, the first file, and at the end a function of a file read at ~480K). A batch's prefill per 8K went from 81 s
below 125K to 154 s at 875K-1M (~1.2x the per-token time of one cold 1M prompt); decode 8.5 -> 7.1 tok/s; a step
96 -> 167 s. Paused at 176K for a day: after a server restart the 184,682-token state came back from SSD and that
step's first token took 3.8 s. Server footprint 26.7 -> 32.3 GB, swap 6-15 GB.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # DeepInfer-Mac
TOKENIZER = ROOT.parent / "dsv41-mac" / "tokenizer.json"
PID_FILE = ROOT.parent / "dsh" / "run" / "server.pid"
WORDS = ["amber", "basil", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "juniper", "kestrel", "lumen",
         "mistral", "nectar", "onyx", "pumice", "quartz", "russet", "sable", "tundra", "umber", "vesper", "willow", "zephyr"]
SYSTEM = ("You are reviewing a large codebase one batch at a time. Call the read_next tool to get the next batch of source "
          "files. After each batch, write ONE short sentence on what its code does, naming at least one file or function "
          "from it, then call read_next again. Keep going until the queue is empty. Some batches contain RELEASE NOTE "
          "entries; remember them, you will be asked about them.")
TOOLS = [{"type": "function", "function": {"name": "read_next", "description": "Return the next batch of source files from the review queue.",
                                           "parameters": {"type": "object", "properties": {}, "required": []}}}]
COMMON = {"setup", "build", "start", "close", "write", "parse", "check", "model", "token", "state", "print", "tests", "update",
          "config", "forward", "reset", "apply", "value", "items", "format", "loads", "dumps", "__init__", "__call__", "main"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(base: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def stats(base: str) -> dict:
    with OPENER.open(base + "/stats", timeout=10) as r:
        return json.loads(r.read())


class _RU(ctypes.Structure):  # struct rusage_info_v2
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(18)]


def footprint_gb(pid: int | None) -> float | None:
    """The server's physical footprint (Activity Monitor's "Memory"), GB."""
    if pid is None:
        return None
    ru = _RU()
    try:
        if ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage(pid, 2, ctypes.byref(ru)) != 0:
            return None
    except OSError:
        return None
    return round(ru.f7 / 2**30, 2)


def swap_used_gb() -> float | None:
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        return round(float(re.search(r"used = ([\d.]+)M", out).group(1)) / 1024, 2)
    except (AttributeError, ValueError, OSError):
        return None


def repeated(text: str, width: int = 40, times: int = 4) -> bool:
    """A degenerate loop: some `width`-character piece occurs `times` or more times."""
    return any(text.count(text[i:i + width]) >= times for i in range(0, max(0, len(text) - width), width // 2))


def build_batches(a, tok) -> tuple[list[dict], list[dict]]:
    """Whole files in a fixed order, cut into batches of ~turn_tokens at line boundaries; facts at fixed depths."""
    files = [p for d in a.dirs.split(",") for p in sorted((ROOT / d).rglob("*"))
             if p.suffix in (".py", ".md") and p.is_file() and not ({".venv", "__pycache__", "node_modules"} & set(p.parts))
             and not p.name.endswith("context_check.py")]  # the checks' own source would hold the fact template
    rng = random.Random(a.seed)
    names = rng.sample(WORDS, a.needles)
    builds = rng.sample(range(1000, 9999), a.needles)
    depths = [0.03 + i * (0.87 / max(1, a.needles - 1)) for i in range(a.needles)]
    budget = 0.97 * a.tokens  # source tokens; the rest is the model's own turns and the chat format
    batches: list[dict] = []
    needles: list[dict] = []
    cur: list[str] = []
    cur_k, cur_files, cur_names, cur_defs = 0.0, [], set(), {}
    pos, j = 0.0, 0

    def close() -> None:
        nonlocal cur, cur_k, cur_files, cur_names, cur_defs
        if cur:
            batches.append({"text": "".join(cur), "tokens": int(cur_k), "files": cur_files, "names": sorted(cur_names), "defs": cur_defs})
        cur, cur_k, cur_files, cur_names, cur_defs = [], 0.0, [], set(), {}

    for p in files:
        rel = str(p.resolve().relative_to(ROOT.parent))
        text = f"=== {rel} ===\n{p.read_text(errors='replace')}\n"
        per_char = len(tok.encode(text, add_special_tokens=False).ids) / max(1, len(text))
        for li, line in enumerate(text.splitlines(keepends=True)):
            if cur_k >= a.turn_tokens:
                close()
                if li > 0:
                    cur.append(f"=== {rel} (continued) ===\n")
            if not cur_files or cur_files[-1] != rel:
                cur_files.append(rel)
                cur_names.add(p.name)
            while j < a.needles and pos >= depths[j] * budget:
                code = f"{names[j]}-{builds[j] % 97}"
                cur.append(f"=== RELEASE NOTE ===\nThe release codename of build {builds[j]} is \"{code}\".\n")
                needles.append({"build": builds[j], "codename": code, "pos": int(pos), "batch": len(batches)})
                j += 1
            cur.append(line)
            m = re.match(r"(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", line.lstrip())
            if m:
                cur_defs.setdefault(rel, []).append(m.group(1))
                if len(m.group(1)) >= 5 and m.group(1) not in COMMON:
                    cur_names.add(m.group(1))
            cur_k += per_char * len(line)
            pos += per_char * len(line)
        if pos >= budget:
            break
    close()
    return batches, needles


def question(final: bool, mid: str | None) -> str:
    q = ("Pause the review and answer from memory, without calling tools: (1) list the release codename of every build in "
         "the RELEASE NOTE entries you have seen so far, one per line as `build: codename`; (2) name the first file of "
         "the first batch.")
    if final and mid:
        q += f" (3) Name one function or class defined in {mid}."
    return q


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", type=int, default=1_000_000, help="stop when the conversation reaches about this many tokens")
    ap.add_argument("--turn-tokens", type=int, default=8192, help="source tokens per read_next result")
    ap.add_argument("--check-every", type=int, default=125_000)
    ap.add_argument("--needles", type=int, default=8)
    ap.add_argument("--effort", default="low", help="reasoning effort of every step (dsv41's default is high)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--dirs", default="deepinfer_mac,harness,mac-deploy-tests,tests,../DeepInfer,../DeepSeek-V4.1-Flash-ref",
                    help="source directories (relative to this checkout), in order; .py and .md files")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds to wait for one step")
    ap.add_argument("--log", default=None, help="JSONL of every request (default logs/longctx/multiturn-<tokens>-<date>.jsonl)")
    ap.add_argument("--resume", action="store_true", help="continue the conversation saved in <log>.state.json")
    ap.add_argument("--dry-run", action="store_true", help="build the batches, print where the facts went, and exit")
    ap.add_argument("--summary", action="store_true", help="print the summary of the run in --log and exit")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    log_path = Path(a.log or ROOT.parent / "logs" / "longctx" / f"multiturn-{a.tokens}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    state_path, batches_path = log_path.with_suffix(".state.json"), log_path.with_suffix(".batches.json")
    if a.summary:
        return 0 if summarize(log_path, json.loads(state_path.read_text()), a.check_every) else 1
    if a.resume and batches_path.exists():  # the run's own batches: edits to the sources since then change nothing
        saved = json.loads(batches_path.read_text())
        batches, needles = saved["batches"], saved["needles"]
    else:
        batches, needles = build_batches(a, Tokenizer.from_file(str(TOKENIZER)))
    print(f"{len(batches)} batches of ~{a.turn_tokens:,} source tokens ({sum(b['tokens'] for b in batches):,} in all); "
          "facts in batches " + ", ".join(f"{n['batch']} (~{n['pos']:,})" for n in needles), flush=True)
    if a.dry_run:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not batches_path.exists():
        batches_path.write_text(json.dumps({"batches": batches, "needles": needles}))
    if a.resume:
        S = json.loads(state_path.read_text())
    else:
        S = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Start the review: call read_next."}],
             "nb": 0, "next_check": a.check_every, "step": 0, "mode": "reading", "batch": None, "final": False, "checks": [], "nudges": 0}
    pid = int(PID_FILE.read_text().strip()) if PID_FILE.exists() else None
    with open(log_path, "a") as log:
        while True:
            msgs = S["messages"]
            body = {"model": "deepseek-flash", "messages": msgs, "tools": TOOLS, "max_tokens": a.max_tokens, "temperature": 0,
                    "thinking": {"type": "enabled"}, "reasoning_effort": a.effort}
            t = time.time()
            r = post(a.base, body, a.timeout)
            dt = time.time() - t
            s = stats(a.base)
            choice = r["choices"][0]
            msg = choice["message"]
            content, reasoning, calls = msg.get("content") or "", msg.get("reasoning_content") or "", msg.get("tool_calls") or []
            ctx = s["prompt_tokens"] + s["output_tokens"]
            rec = {"step": S["step"], "mode": S["mode"], "t": round(time.time()), "dt": round(dt, 1), "ctx": ctx,
                   "prompt_tokens": s["prompt_tokens"], "reused": s["reused_tokens"], "prefilled": s["prompt_tokens"] - s["reused_tokens"],
                   "prefill_s": s.get("prefill_s"), "output_tokens": s["output_tokens"], "decode_tok_s": s.get("decode_tok_s"),
                   "finish": choice.get("finish_reason"), "calls": [c["function"]["name"] for c in calls], "kv_disk": s.get("kv_disk"),
                   "mem_gb": footprint_gb(pid), "swap_gb": swap_used_gb(), "repeats": repeated(reasoning + content),
                   "reasoning_chars": len(reasoning), "content": content}
            if S["mode"] == "reading" and S["batch"] is not None:
                b = batches[S["batch"]]
                rec.update(batch=S["batch"], batch_tokens=b["tokens"], named=any(n in content for n in b["names"]))
            msgs.append({"role": "assistant", "content": content, **({"reasoning_content": reasoning} if reasoning else {}),
                         **({"tool_calls": calls} if calls else {})})  # as the model wrote it: reasoning stays (tools are declared)
            print(f"{S['step']:4d} {S['mode'][:4]} ctx {ctx:>9,} prefilled {rec['prefilled']:>6,} in {rec['prefill_s'] or 0:6.1f}s  "
                  f"out {s['output_tokens']:4d} at {s.get('decode_tok_s') or 0:4.1f} tok/s  "
                  f"{'named' if rec.get('named') else '-----' if 'named' in rec else '     '} "
                  f"{'LOOP ' if rec['repeats'] else ''}{'LENGTH ' if rec['finish'] == 'length' else ''}"
                  f"mem {rec['mem_gb']} GB swap {rec['swap_gb']} GB | {content[:110]!r}", flush=True)
            S["step"] += 1
            if S["mode"] == "asking":
                given = [n for n in needles if n["batch"] < S["nb"]]
                found = [n["codename"] in content for n in given]
                first = Path(batches[0]["files"][0]).name in content
                chk = {"ctx": ctx, "facts_seen": len(given), "facts_found": sum(found), "first_file": first}
                if S["final"] and S.get("mid"):
                    chk["mid_file"] = S["mid"]
                    chk["mid_def"] = any(d in content for d in S["mid_defs"])
                S["checks"].append(chk)
                rec["check"] = chk
                print(f"=== check at {ctx:,} tokens: facts {sum(found)}/{len(given)}, first file {'yes' if first else 'NO'}"
                      + (f", function of {chk['mid_file']}: {'yes' if chk['mid_def'] else 'NO'}" if "mid_def" in chk else ""), flush=True)
                for c in calls:
                    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": "The review is paused; wait for the user."})
                if not S["final"]:
                    msgs.append({"role": "user", "content": "Thanks. Resume the review: call read_next."})
                    S["mode"], S["batch"] = "reading", None
            else:
                out_of_room = S["nb"] >= len(batches) or ctx + batches[S["nb"]]["tokens"] + 3000 > a.tokens
                if ctx >= S["next_check"] or out_of_room:
                    for c in calls:
                        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": "The review is paused for a question from the user."})
                    S["final"] = out_of_room
                    if S["final"]:  # a file from the middle of what was read, with a few definitions of its own
                        for b in batches[S["nb"] // 2: S["nb"]]:
                            cand = [(f, d) for f, d in b["defs"].items() if len(d) >= 3 and f.endswith(".py")]
                            if cand:
                                S["mid"], S["mid_defs"] = cand[0]
                                break
                    msgs.append({"role": "user", "content": question(S["final"], S.get("mid"))})
                    while S["next_check"] <= ctx:
                        S["next_check"] += a.check_every
                    S["mode"], S["batch"] = "asking", None
                else:
                    served = False
                    for c in calls:
                        if not served and c["function"]["name"] == "read_next":
                            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": batches[S["nb"]]["text"]})
                            S["batch"], served = S["nb"], True
                            S["nb"] += 1
                        else:
                            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": "Only one read_next call is served at a time."})
                    if not served:
                        msgs.append({"role": "user", "content": "Continue the review: call read_next."})
                        S["batch"] = None
                        S["nudges"] += 1
            log.write(json.dumps(rec) + "\n")
            log.flush()
            state_path.write_text(json.dumps(S))
            if S["mode"] == "asking" and S["final"] and S["checks"] and S["checks"][-1]["ctx"] == ctx:
                break

    return 0 if summarize(log_path, S, a.check_every) else 1


def summarize(log_path: Path, S: dict, band: int) -> bool:
    """Per-band costs, cache misses, SSD loads, memory and the checks of a run's log; True when every check was right."""
    recs = [json.loads(line) for line in open(log_path)]
    reads = [x for x in recs if "named" in x]
    print("\n=== summary")
    print(f"  {len(recs)} requests, {S['nb']} batches read, {S['nudges']} nudges, final context {recs[-1]['ctx']:,} tokens "
          f"after {sum(x['dt'] for x in recs) / 3600:.1f} h of requests")
    for lo in range(0, recs[-1]["ctx"] + 1, band):
        rs = [x for x in reads if lo <= x["ctx"] < lo + band]
        if rs:
            full = [x for x in rs if x["prefill_s"] and x["prefilled"] >= 1024]  # not a state that came back from SSD
            pre = sum(x["prefill_s"] for x in full) / max(1, sum(x["prefilled"] for x in full)) * 8192
            dec = [x["decode_tok_s"] for x in rs if x["decode_tok_s"]]
            print(f"  {lo // 1000:>4}K-{(lo + band) // 1000:>4}K: {len(rs):3d} steps, named {sum(x['named'] for x in rs)}/{len(rs)}, "
                  f"prefill per 8K {pre:5.1f} s, decode {sum(dec) / max(1, len(dec)):4.1f} tok/s, "
                  f"step {sum(x['dt'] for x in rs) / len(rs):5.1f} s, loops {sum(x['repeats'] for x in rs)}, "
                  f"cut {sum(x['finish'] == 'length' for x in rs)}, {sum(x['dt'] for x in recs if x['ctx'] < lo + band) / 60:4.0f} min so far")
    misses = [x for x in recs if x["prefilled"] > x.get("batch_tokens", 0) + 4096 and x["step"] > 0]
    print(f"  cache: {len(misses)} requests prefilled more than their new batch + 4K" + (f" (steps {[x['step'] for x in misses][:10]})" if misses else ""))
    for x in recs:
        if (x.get("kv_disk") or {}).get("loaded_tokens"):
            print(f"  SSD: step {x['step']} continued from {x['kv_disk']['loaded_tokens']:,} saved tokens, prefilled {x['prefilled']:,}, "
                  f"first token after {x['prefill_s']} s, step {x['dt']} s")
    print(f"  memory: server footprint up to {max((x['mem_gb'] or 0) for x in recs)} GB, swap up to {max((x['swap_gb'] or 0) for x in recs)} GB")
    for c in S["checks"]:
        print(f"  check at {c['ctx']:>9,}: facts {c['facts_found']}/{c['facts_seen']}, first file {c['first_file']}"
              + (f", mid-file function {c['mid_def']}" if "mid_def" in c else ""))
    ok = all(c["facts_found"] == c["facts_seen"] and c["first_file"] and c.get("mid_def", True) for c in S["checks"])
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(main())
