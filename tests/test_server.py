"""The OpenAI-compatible server on the tiny checkpoint (protocol plumbing, not text quality)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402

from deepinfer_mac.engine import LLM  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from deepinfer_mac.server import create_app

    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path_factory.mktemp("tiny"), T.TOKENIZER)
    return TestClient(create_app(LLM(root, expert_cache_gb=0.05)))


def test_chat_completion(client):
    r = client.post("/v1/chat/completions", json={
        "model": "deepseek-flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0,
        "thinking": {"type": "disabled"},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    print(json.dumps(body)[:400])
    assert body["object"] == "chat.completion" and body["usage"]["completion_tokens"] >= 1


def test_streaming_and_prefix_cache(client):
    msgs = [{"role": "user", "content": "hello there"}]
    with client.stream("POST", "/v1/chat/completions", json={"model": "deepseek-flash", "messages": msgs, "max_tokens": 5, "stream": True,
                                                             "temperature": 0, "thinking": {"type": "disabled"}}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1].strip() == "data: [DONE]"
    stats = client.get("/stats").json()
    print(stats)
    assert stats["output_tokens"] >= 1


def test_logprobs(client):
    r = client.post("/v1/chat/completions", json={
        "model": "deepseek-flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "temperature": 0.8,
        "logprobs": True, "top_logprobs": 3, "thinking": {"type": "disabled"}, "seed": 1,
    })
    assert r.status_code == 200, r.text
    lp = r.json()["choices"][0]["logprobs"]["content"]
    print(json.dumps(lp[0])[:300])
    assert len(lp) >= 1 and len(lp[0]["top_logprobs"]) == 3 and lp[0]["logprob"] <= 0


@pytest.mark.parametrize("protocol, body, effort, want", [
    ("chat_completions", {}, "low", (True, "low")),
    ("chat_completions", {}, "off", (False, None)),
    ("chat_completions", {"reasoning_effort": "max"}, "low", (True, "max")),  # the request's own effort wins
    ("chat_completions", {"thinking": {"type": "disabled"}}, "high", (False, None)),
    ("chat_completions", {"thinking": {"type": "enabled"}}, "off", (True, "high")),  # asked to think: API default
    ("chat_completions", {"thinking": {"type": "enabled"}}, "low", (True, "low")),
    ("chat_completions", {}, None, (True, "high")),  # no serve --effort: the API default
    ("messages", {}, "low", (True, "low")),
    ("messages", {}, "off", (False, None)),
    ("messages", {"output_config": {"effort": "max"}}, "low", (True, "max")),
    ("messages", {"thinking": {"type": "enabled"}}, "max", (True, "max")),
    ("responses", {}, "max", (True, "max")),
    ("responses", {}, "off", (False, None)),
    ("responses", {"reasoning": {"effort": "low"}}, "high", (True, "low")),
])
def test_default_effort(protocol, body, effort, want):
    """serve --effort fills in the effort of a request that names none, in each protocol's own field."""
    from deepinfer_mac.server import PROTOCOLS, apply_default_effort, conversion_options

    req = {"model": "deepseek-flash", **body}
    if protocol == "responses":
        req["input"] = "hi"
    else:
        req["messages"] = [{"role": "user", "content": "hi"}]
    if protocol == "messages":
        req["max_tokens"] = 8
    req_t, _ = PROTOCOLS[protocol]
    conv = req_t(json.dumps(apply_default_effort(protocol, req, effort)).encode()).convert(conversion_options()).conversation
    assert (conv.thinking_mode, conv.reasoning_effort) == want


def test_reserved_image_token_is_bad_request(client):
    r = client.post("/v1/chat/completions", json={
        "model": "deepseek-flash", "messages": [{"role": "user", "content": "<｜deepseek_image｜>"}],
        "max_tokens": 6, "thinking": {"type": "disabled"},
    })
    assert r.status_code == 400, r.text
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_messages_claude_compat_and_count_tokens(client):
    req = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 6,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "tools": [
            {"type": "web_search_20250305", "name": "web_search"},
            {"type": "custom", "name": "Read", "description": "read a file",
             "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}, "defer_loading": True},
        ],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque"}, {"type": "text", "text": "hello"}]},
            {"role": "user", "content": "again"},
        ],
    }
    rc = client.post("/v1/messages/count_tokens", json={k: v for k, v in req.items() if k != "max_tokens"})
    assert rc.status_code == 200, rc.text
    assert rc.json()["input_tokens"] > 0

    r = client.post("/v1/messages", json=req)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["type"] == "message" and body["model"] == "claude-sonnet-4-6" and body["usage"]["output_tokens"] >= 1

    with client.stream("POST", "/v1/messages?beta=true", json={**req, "stream": True}) as rs:
        assert rs.status_code == 200
        events = [l.split(": ", 1)[1] for l in rs.iter_lines() if l.startswith("event: ")]
    assert "message_start" in events and events[-1] == "message_stop"

    bad = client.post("/v1/messages", json={"model": "gpt-4o", "max_tokens": 6, "messages": [{"role": "user", "content": "hi"}]})
    assert bad.status_code == 400
