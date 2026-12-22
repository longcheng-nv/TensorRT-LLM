"""OpenAI / Anthropic / Responses-compatible server on deepseek-recipe (the same request
conversion, prompt rendering and output parsing as DeepSeek's API), backed by the local engine.

DeepInfer's public release is offline-only; this follows deepseek-recipe's server-py example with
the mock backend replaced by `LLM.stream`. One sequence runs at a time (a 24 GB Mac streams
experts for one), requests queue on a lock, and a follow-up chat turn reuses the previous turn's
state when its prompt extends it.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from time import time
from uuid import uuid4

from deepseek_recipe import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ConversionError,
    ConversionOptions,
    InferenceChunk,
    InferenceFinishReason,
    MessagesRequest,
    MessagesResponse,
    ModelVersion,
    PromptUsage,
    ResponsesRequest,
    ResponsesResponse,
    StreamProcessor,
    Tokenizer,
)
from fastapi import FastAPI, Request

from deepseek_recipe import ImageError, ImageQuota, ImageResolver, OpenCvImagePreprocessor, ReqwestImageFetcher
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .engine import EOS_ID, LLM, SamplingParams, encode_conversation

PROTOCOLS = {
    "chat_completions": (ChatCompletionRequest, ChatCompletionResponse),
    "responses": (ResponsesRequest, ResponsesResponse),
    "messages": (MessagesRequest, MessagesResponse),
}
CONTEXT_LIMIT = 1048576  # the model's window (YaRN 64K x 16); the harness plans a smaller one (DSV41_CONTEXT)
THINK_END_ID = 128822  # </think>
# Where each protocol names the reasoning effort (deepseek-recipe); the value "none" turns thinking off.
_EFFORT_FIELD = {"chat_completions": ("reasoning_effort",), "messages": ("output_config", "effort"), "responses": ("reasoning", "effort")}


def apply_default_effort(protocol: str, body, effort: str | None):
    """`serve --effort`: the reasoning effort of a request that names none (the API's own default is
    high = 75). A request that sets an effort or turns thinking off is left alone; one that turns
    thinking on without an effort gets the default unless the default is off."""
    if not effort or not isinstance(body, dict):
        return body
    *parents, leaf = _EFFORT_FIELD[protocol]
    holder = body.get(parents[0]) if parents else body
    if isinstance(holder, dict) and holder.get(leaf) is not None:
        return body
    thinking = body.get("thinking")
    thinking = thinking.get("type") if isinstance(thinking, dict) else None
    if thinking == "disabled" or (thinking == "enabled" and effort == "off"):
        return body
    value = "none" if effort == "off" else effort
    if not parents:
        return {**body, leaf: value}
    return {**body, parents[0]: {**(holder if isinstance(holder, dict) else {}), leaf: value}}


def normalize_messages_request(body):
    if not isinstance(body, dict):
        return body
    out = dict(body)
    model = out.get("model")
    if isinstance(model, str) and model.lower().startswith("claude-"):
        out["model"] = "deepseek-flash"
    msgs = out.get("messages")
    if isinstance(msgs, list):
        new_msgs = []
        changed = False
        for m in msgs:
            if isinstance(m, dict) and isinstance(m.get("content"), list):
                kept = [b for b in m["content"] if not (isinstance(b, dict) and b.get("type") == "redacted_thinking")]
                if len(kept) != len(m["content"]):
                    changed = True
                    m = {**m, "content": kept or [{"type": "text", "text": ""}]}
            new_msgs.append(m)
        if changed:
            out["messages"] = new_msgs
    tools = out.get("tools")
    if isinstance(tools, list):
        kept_tools = []
        for t in tools:
            if not isinstance(t, dict):
                kept_tools.append(t)
                continue
            ttype = t.get("type")
            if ttype is not None:
                if ttype == "custom" and "input_schema" in t:
                    t = {k: v for k, v in t.items() if k != "type"}
                elif "input_schema" not in t:
                    continue
            kept_tools.append(t)
        if kept_tools and all(isinstance(t, dict) and t.get("defer_loading") for t in kept_tools):
            kept_tools = [{k: v for k, v in t.items() if k != "defer_loading"} for t in kept_tools]
        if kept_tools:
            out["tools"] = kept_tools
        else:
            out.pop("tools", None)
            out.pop("tool_choice", None)
    return out


def conversion_options() -> ConversionOptions:
    return ConversionOptions().with_model_alias("deepseek-flash", ModelVersion.DeepseekV41Flash).with_model_alias(
        "deepseek-v4-flash", ModelVersion.DeepseekV41Flash
    )


def _public_only(host: str, address: str) -> bool:
    """Image URLs may only reach public addresses (no loopback, private, link-local, ...)."""
    import ipaddress

    ip = ipaddress.ip_address(address)
    return ip.is_global and not ip.is_multicast


_resolver = None


def resolve_images(sources) -> list[bytes]:
    """The API's image pipeline (deepseek-recipe): fetch (public hosts only), alpha onto #FDFDFD,
    cubic resize to the token grid, size caps, WebP -- the engine then gets bytes, never paths."""
    global _resolver
    if not sources:
        return []
    if _resolver is None:
        _resolver = ImageResolver(ReqwestImageFetcher().with_destination_filter(_public_only), OpenCvImagePreprocessor())
    return [bytes(img.data) for img in _resolver.resolve(sources, ImageQuota()).images]


def sampling_from(conv, n_prompt: int) -> SamplingParams:
    o = conv.inference_options
    sp = SamplingParams(
        temperature=o.temperature if o.temperature is not None else 1.0,
        top_p=o.top_p if o.top_p is not None else 1.0,
        max_tokens=conv.resolve_max_tokens(n_prompt, CONTEXT_LIMIT),
        seed=o.seed,
        top_logprobs=(o.top_logprobs or 0) if o.logprobs else 0,
    )
    sp.want_logprobs = bool(o.logprobs)
    c = o.output_constraint
    if c is not None and c.kind in ("json", "regex"):
        # json without a schema is JSON mode (json_object); in thinking mode the reasoning comes
        # first, so the grammar only starts after </think> (DeepInfer's trigger_token_ids)
        kind = "json_object" if c.kind == "json" and not c.schema else c.kind
        sp.so_args = {"schema_type": kind, "schema": c.schema}
        if conv.parsing_options.thinking_initial_stage is not None:
            sp.so_args["trigger_token_ids"] = [THINK_END_ID]
    return sp


def create_app(llm: LLM, default_effort: str | None = None) -> FastAPI:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        yield
        if llm.kv_store is not None:  # save the live conversation, on the engine thread (MLX streams are per thread)
            try:
                await asyncio.get_running_loop().run_in_executor(engine_worker, llm.persist_live)
            except Exception as e:  # noqa: BLE001 - shutting down anyway
                print(f"KV store: the live conversation was not saved: {e}", flush=True)

    app = FastAPI(title="DeepInfer-Mac", version="0.1.0", lifespan=lifespan)
    tok = Tokenizer.from_file(str(llm.root / "tokenizer.json"))
    gate = threading.Lock()
    # Local fix (2026-10-28): MLX streams are bound to the thread that created them, so a decode
    # thread spawned per request cannot touch arrays (KV snapshots for prefix reuse) made by the
    # previous request's thread -> "There is no Stream(gpu, N) in current thread" on turn 2 of a
    # conversation. Run every request's engine work on one persistent worker thread instead.
    from concurrent.futures import ThreadPoolExecutor

    engine_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="deepinfer-engine")
    if llm.kv_store is not None:
        print(f"KV store: {llm.kv_store.base} (up to {llm.KV_DISK_GB:g} GB; states of {llm.KV_DISK_MIN:,}+ tokens)", flush=True)
    # The request on the engine right now, for terminal clients whose agent protocol only delivers
    # whole model steps (DeepSeek Harness SDK): GET /live shows prefill/decode progress and the text
    # generated so far. Replaced (never mutated across requests) when the engine picks up a request.
    live: dict = {"id": None, "phase": "idle"}

    @app.exception_handler(ConversionError)
    async def conversion_error(_req: Request, exc: ConversionError) -> Response:
        return Response(content=exc.body, status_code=exc.status_code, media_type="application/json")

    async def infer(prompt_ids: list[int], sp: SamplingParams, images=None) -> AsyncIterator[InferenceChunk]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def run():
            nonlocal live
            with gate:
                cached = llm.cached_prefix_len(prompt_ids)
                cur = {"id": str(uuid4()), "phase": "prefill", "prompt_tokens": len(prompt_ids), "cached": cached,
                       "images": len(images or []), "t0": time(), "t_first": None, "t_end": None, "tokens": []}
                live = cur
                loop.call_soon_threadsafe(q.put_nowait, ("ready", cached))
                n, last = 0, None
                try:
                    for out in llm.stream(prompt_ids, sp, images):
                        if stop.is_set():
                            break
                        n, last = n + 1, out.token_id
                        if cur["t_first"] is None:
                            cur["t_first"], cur["phase"] = time(), "decode"
                        if last != EOS_ID:
                            cur["tokens"].append(last)
                            lps = [(out.token_logprobs, out.top_logprobs)] if getattr(sp, "want_logprobs", False) else None
                            loop.call_soon_threadsafe(q.put_nowait, ("tok", (out.token_id, lps)))
                except Exception as e:  # noqa: BLE001 - surfaced to the client as a finish
                    loop.call_soon_threadsafe(q.put_nowait, ("err", repr(e)))
                cur["t_end"], cur["phase"] = time(), "done"
                reason = InferenceFinishReason.Stop if last == EOS_ID or n < sp.max_tokens else InferenceFinishReason.Length
                loop.call_soon_threadsafe(q.put_nowait, ("end", reason))
                try:  # the client has its answer; a long conversation is saved every KV_CHECKPOINT new tokens
                    llm.checkpoint()
                except Exception as e:  # noqa: BLE001 - a failed save must not fail the request
                    print(f"KV store: checkpoint failed: {e}", flush=True)

        engine_worker.submit(run)
        try:
            while True:
                kind, val = await q.get()
                if kind == "ready":
                    yield InferenceChunk.ready(prompt_usage=PromptUsage(prompt_tokens=len(prompt_ids), prompt_cache_hit_tokens=val))
                elif kind == "tok":
                    tid, lps = val
                    yield InferenceChunk.tokens([tid], logprobs=lps) if lps else InferenceChunk.tokens([tid])
                elif kind == "err":
                    raise RuntimeError(val)
                else:
                    yield InferenceChunk.finish(finish_reason=val)
                    return
        finally:
            stop.set()

    async def body(protocol: str, conv, model: str, prompt_ids, sp, images=None) -> AsyncIterator[str]:
        req_t, resp_t = PROTOCOLS[protocol]
        rid = str(uuid4())
        proc = StreamProcessor(req_t.chunk_generator(conv, rid, model), conv.parsing_options, tok)
        resp = None if conv.stream else resp_t(rid, model, int(time()), 0, 0)
        try:
            it = aiter(infer(prompt_ids, sp, images))
            while True:
                try:
                    chunk = await anext(it)
                except StopAsyncIteration:
                    outs = proc.finish()
                else:
                    outs = proc.push(chunk)
                for o in outs:
                    if conv.stream:
                        ev = resp_t.sse_event_name(o)
                        yield (f"event: {ev}\n" if ev else "") + f"data: {o.to_json()}\n\n"
                    else:
                        resp.accumulate(o)
                if proc.finished:
                    break
            if conv.stream:
                done = resp_t.sse_done_data()
                if done is not None:
                    yield f"data: {done}\n\n"
            else:
                yield resp.to_json()
        finally:
            try:
                await it.aclose()  # stop the decode thread now (stop sequence / disconnect), not at GC
            finally:
                proc.close()

    def route(protocol: str):
        async def handler(request: Request) -> Response:
            req_t, _ = PROTOCOLS[protocol]
            raw = await request.body()
            response_model = None
            if default_effort or protocol == "messages":
                try:
                    parsed = json.loads(raw)
                    if protocol == "messages":
                        if isinstance(parsed, dict) and isinstance(parsed.get("model"), str):
                            response_model = parsed["model"]
                        parsed = normalize_messages_request(parsed)
                    if default_effort:
                        parsed = apply_default_effort(protocol, parsed, default_effort)
                    raw = json.dumps(parsed).encode()
                except ValueError:
                    pass  # not JSON: the request parser below reports it
            try:
                req = req_t(raw)
                model = response_model or req.model or "deepseek-flash"
                conv = req.convert(conversion_options())
                prompt_ids, sources = encode_conversation(conv.conversation, llm.root, raw_sources=True)
                images = resolve_images(sources)
            except (ValueError, ImageError) as e:
                return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}}, status_code=400)
            sp = sampling_from(conv, len(prompt_ids))
            out = body(protocol, conv, model, prompt_ids, sp, images)
            if conv.stream:
                return StreamingResponse(out, media_type="text/event-stream")
            return Response("".join([p async for p in out]), media_type="application/json")

        return handler

    for path, protocol in (("/v1/chat/completions", "chat_completions"), ("/v1/responses", "responses"), ("/v1/messages", "messages")):
        app.add_api_route(path, route(protocol), methods=["POST"])

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        raw = await request.body()
        try:
            parsed = normalize_messages_request(json.loads(raw))
            if isinstance(parsed, dict):
                parsed.setdefault("max_tokens", 1)
                if default_effort:
                    parsed = apply_default_effort("messages", parsed, default_effort)
            raw = json.dumps(parsed).encode()
            req = MessagesRequest(raw)
            conv = req.convert(conversion_options())
            prompt_ids, _ = encode_conversation(conv.conversation, llm.root, raw_sources=True)
        except ValueError as e:
            return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}}, status_code=400)
        return JSONResponse({"input_tokens": len(prompt_ids)})

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "deepseek-flash", "object": "model", "owned_by": "local"}]}

    @app.get("/stats")
    async def stats():
        return {**llm.last_stats, "expert_cache_GB": round(llm.weights.experts.used / 2**30, 2)}

    @app.get("/live")
    async def live_view(offset: int = 0):
        """Progress of the request on the engine (or the last one): phase idle|prefill|decode|done,
        prompt/cached/generated token counts, timings, and the generated text from char `offset`
        (special tokens kept, so a client can split <think> reasoning and DSML tool-call markup)."""
        cur = live
        if cur.get("id") is None:
            return {"id": None, "phase": "idle"}
        toks = list(cur["tokens"])
        text = llm.tokenizer.decode(toks, skip_special_tokens=False) if toks else ""
        now = cur["t_end"] or time()
        return {
            "id": cur["id"], "phase": cur["phase"], "prompt_tokens": cur["prompt_tokens"], "cached": cur["cached"],
            "images": cur["images"], "generated": len(toks), "elapsed_s": round(now - cur["t0"], 2),
            "ttft_s": round(cur["t_first"] - cur["t0"], 2) if cur["t_first"] else None,
            "decode_tps": round((len(toks) - 1) / (now - cur["t_first"]), 2) if cur["t_first"] and len(toks) > 1 and now > cur["t_first"] else None,
            "text_len": len(text), "text": text[max(0, offset):],
        }

    return app
