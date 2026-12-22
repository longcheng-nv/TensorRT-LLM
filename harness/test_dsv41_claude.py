#!/usr/bin/env python3
"""End-to-end acceptance test for dsv41 (Claude Code + local DeepInfer-Mac server).

Runs against the live model server on $DSV41_PORT (default 8000) using an isolated temporary
CLAUDE_CONFIG_DIR and workspace so it never pollutes real sessions.

Usage:
  dsv41 test [--quick] [--only NAME ...]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
ENGINE = HARNESS.parent
MODELS = ENGINE.parent
DSV41 = HARNESS / "dsv41"
PORT = int(os.environ.get("DSV41_PORT", "8000"))
BASE = f"http://127.0.0.1:{PORT}"
LOGS = MODELS / "logs" / "claude-code"


def http_json(path: str, payload: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method="POST" if data is not None else "GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def run_dsv41(args: list[str], cwd: Path, cfg_dir: Path, timeout: float = 300.0) -> tuple[int, dict | None, str, str, float]:
    env = {
        **os.environ,
        "DSV41_CLAUDE_DIR": str(cfg_dir),
        "DSV41_PORT": str(PORT),
        "DSV41_WEB_SEARCH": "0",
        "DSV41_BROWSER": "0",
    }
    t0 = time.monotonic()
    res = subprocess.run([str(DSV41), *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.monotonic() - t0
    parsed = None
    if "--output-format" in args:
        for line in reversed(res.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
    return res.returncode, parsed, res.stdout, res.stderr, dt


def result_text(parsed: dict | None, stdout: str) -> str:
    if isinstance(parsed, dict) and isinstance(parsed.get("result"), str):
        return parsed["result"]
    return stdout


def test_api_count_tokens(_ws: Path, _cfg: Path) -> tuple[bool, dict]:
    code, body = http_json("/v1/messages/count_tokens", {
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}, {"type": "text", "text": "hi"}]},
            {"role": "user", "content": "count this"},
        ],
    })
    bad_code, _ = http_json("/v1/messages/count_tokens", {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
    })
    ok = code == 200 and body.get("input_tokens", 0) > 0 and bad_code == 400
    return ok, {"status": code, "input_tokens": body.get("input_tokens"), "bad_model_status": bad_code}


def test_qa_basic(ws: Path, cfg: Path) -> tuple[bool, dict]:
    rc, parsed, out, err, dt = run_dsv41(
        ["--effort", "off", "-p", "Reply with ONLY the exact integer result of 17 * 23 + 89.", "--no-session-persistence", "--output-format", "json"],
        ws, cfg,
    )
    txt = result_text(parsed, out).strip()
    _, stats = http_json("/stats")
    ok = rc == 0 and "480" in txt
    return ok, {"rc": rc, "elapsed_s": round(dt, 2), "answer": txt[:200], "stats": stats, "stderr": err[:200] if not ok else ""}


def test_qa_chinese_thinking(ws: Path, cfg: Path) -> tuple[bool, dict]:
    rc, parsed, out, err, dt = run_dsv41(
        ["--effort", "low", "-p", "用一句中文简要解释什么是 KV Cache，不超过 50 字。", "--no-session-persistence", "--output-format", "json"],
        ws, cfg,
    )
    txt = result_text(parsed, out).strip()
    has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
    _, stats = http_json("/stats")
    ok = rc == 0 and has_zh and len(txt) >= 6
    return ok, {"rc": rc, "elapsed_s": round(dt, 2), "answer": txt[:200], "stats": stats, "stderr": err[:200] if not ok else ""}


def test_tool_read(ws: Path, cfg: Path) -> tuple[bool, dict]:
    secret = "COBALT-7391-DELTA"
    (ws / "secret.txt").write_text(f"TOKEN={secret}\n")
    rc, parsed, out, err, dt = run_dsv41(
        ["--effort", "low", "-p", "Use the Read tool to read secret.txt and reply with ONLY the TOKEN value.", "--no-session-persistence", "--output-format", "json"],
        ws, cfg,
    )
    txt = result_text(parsed, out).strip()
    ok = rc == 0 and secret in txt
    return ok, {"rc": rc, "elapsed_s": round(dt, 2), "answer": txt[:200], "stderr": err[:200] if not ok else ""}


def test_tool_bash(ws: Path, cfg: Path) -> tuple[bool, dict]:
    rc, parsed, out, err, dt = run_dsv41(
        ["--effort", "low", "--full-access", "-p", "Use the Bash tool to run: python3 -c 'print(2**16 + 7)'. Reply with ONLY the printed integer.", "--no-session-persistence", "--output-format", "json"],
        ws, cfg,
    )
    txt = result_text(parsed, out).strip()
    ok = rc == 0 and "65543" in txt
    return ok, {"rc": rc, "elapsed_s": round(dt, 2), "answer": txt[:200], "stderr": err[:200] if not ok else ""}


def test_tool_write_edit(ws: Path, cfg: Path) -> tuple[bool, dict]:
    target = ws / "note.txt"
    rc, parsed, out, err, dt = run_dsv41(
        ["--effort", "low", "-p", "Use Write to create note.txt with exact content 'alpha-one', then use Edit to replace 'alpha-one' with 'beta-two'. Reply DONE.", "--no-session-persistence", "--output-format", "json"],
        ws, cfg,
    )
    content = target.read_text().strip() if target.exists() else ""
    ok = rc == 0 and "beta-two" in content
    return ok, {"rc": rc, "elapsed_s": round(dt, 2), "file_content": content[:200], "answer": result_text(parsed, out)[:120], "stderr": err[:200] if not ok else ""}


def test_multiturn_resume(ws: Path, cfg: Path) -> tuple[bool, dict]:
    sid = str(uuid.uuid4())
    fact = "ORCHID-9421"
    rc1, p1, out1, err1, dt1 = run_dsv41(
        ["--effort", "low", "--session-id", sid, "-p", f"Remember this project code for later: {fact}. Reply only OK.", "--output-format", "json"],
        ws, cfg,
    )
    rc2, p2, out2, err2, dt2 = run_dsv41(
        ["--effort", "low", "--resume", sid, "-p", "What project code did I ask you to remember? Reply with ONLY the code.", "--output-format", "json"],
        ws, cfg,
    )
    txt2 = result_text(p2, out2).strip()
    _, stats = http_json("/stats")
    cached = stats.get("reused_tokens", 0) or stats.get("cached_tokens", 0) or 0
    ok = rc1 == 0 and rc2 == 0 and fact in txt2 and cached > 1000
    return ok, {
        "rc1": rc1, "rc2": rc2, "t1_s": round(dt1, 2), "t2_s": round(dt2, 2),
        "answer2": txt2[:200], "reused_tokens": cached, "stats": stats,
        "stderr": (err1 + err2)[:200] if not ok else "",
    }


def test_vision_read_image(ws: Path, cfg: Path) -> tuple[bool, dict]:
    img_src = HARNESS / "testdata" / "corn.jpeg"
    img_dst = ws / "sample.jpeg"
    shutil.copy2(img_src, img_dst)
    rc, parsed, out, err, dt = run_dsv41(
        ["--effort", "low", "-p", "Use the Read tool to inspect sample.jpeg and say in one short phrase what vegetable/food is shown.", "--no-session-persistence", "--output-format", "json"],
        ws, cfg,
    )
    txt = result_text(parsed, out).strip()
    low = txt.lower()
    ok = rc == 0 and ("corn" in low or "maize" in low or "玉米" in txt)
    return ok, {"rc": rc, "elapsed_s": round(dt, 2), "answer": txt[:200], "stderr": err[:200] if not ok else ""}


ALL_TESTS = [
    ("api_count_tokens", test_api_count_tokens, True),
    ("qa_basic", test_qa_basic, True),
    ("qa_chinese_thinking", test_qa_chinese_thinking, True),
    ("tool_read", test_tool_read, True),
    ("tool_bash", test_tool_bash, True),
    ("tool_write_edit", test_tool_write_edit, False),
    ("multiturn_resume", test_multiturn_resume, True),
    ("vision_read_image", test_vision_read_image, False),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Acceptance tests for dsv41 (Claude Code + DeepInfer-Mac)")
    ap.add_argument("--quick", action="store_true", help="run core subset only")
    ap.add_argument("--only", nargs="+", help="run only named tests")
    args = ap.parse_args()

    selected = []
    for name, fn, in_quick in ALL_TESTS:
        if args.only and name not in args.only:
            continue
        if args.quick and not in_quick and not args.only:
            continue
        selected.append((name, fn))
    if not selected:
        print(f"No matching tests. Available: {[n for n, _, _ in ALL_TESTS]}", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="dsv41_cc_test_"))
    cfg = tmp / "claude-cfg"
    ws = tmp / "workspace"
    cfg.mkdir()
    ws.mkdir()

    results = []
    t_all = time.monotonic()
    try:
        for name, fn in selected:
            print(f"[RUN ] {name} ...", flush=True)
            try:
                ok, info = fn(ws, cfg)
            except Exception as e:  # noqa: BLE001
                ok, info = False, {"error": repr(e)}
            status = "PASS" if ok else "FAIL"
            results.append({"name": name, "ok": ok, **info})
            extra = f" ({info.get('elapsed_s', info.get('t2_s', ''))}s)" if ("elapsed_s" in info or "t2_s" in info) else ""
            print(f"[{status}] {name}{extra}: {json.dumps(info, ensure_ascii=False)[:240]}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "server_mode": os.environ.get("DSV41_SERVER_MODE", "unknown"),
        "passed": passed,
        "total": total,
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "results": results,
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    out_path = LOGS / f"test-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSummary: {passed}/{total} PASSED in {summary['elapsed_s']}s (report: {out_path})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
