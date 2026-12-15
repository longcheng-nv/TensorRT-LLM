"""DeepInfer-shaped offline engine: `LLM`, `SamplingParams`, per-token outputs.

Single-sequence, Mac-sized version of what DeepInfer does on a GPU cluster:
  * SWA Bounded Replay -- prefill runs the "encoder" (layers <= the last KV source) over the whole
    prompt but replays only the last `keep_tokens` (DeepInfer default 140) through the decoder
    layers, which see the prompt only through the shared compressed KV and a 128-token window.
  * chunked, expert-major prefill and prefix reuse across calls (multi-turn chat pays only for
    the new tokens), plus shared-prefix anchors: a new conversation that starts with a system prompt
    seen before (DeepSeek Harness: ~1,500 tokens of instructions and tool definitions) restores the
    state after it and prefills only the rest (`_from_anchor`), and boundary snapshots: a prompt that
    repeats only the leading part of the conversation (DeepSeek Harness's context-compaction summary
    request) restores the state at the latest step boundary inside it (`_bound_add`); and, with a KV
    directory (DEEPINFER_KV_DIR), session states on SSD: the live conversation is saved before another one
    replaces it, before a rewind cuts off a long tail and at shutdown, and loaded when a prompt continues it
    (kvstore.py) -- a 1M-token conversation comes back in seconds instead of hours of prefill.
  * structured output (regex / JSON schema / EBNF / JSON object) via xgrammar.
  * DSpark speculative decoding (engine/dspark.py), opt-in.

Environment knobs mirror DeepInfer's names where one exists:
  DEEPINFER_YOCO_PREFILL_KEEP_TOKENS (140), DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE (compact|off),
  DEEPINFER_ENABLE_MTP_VARLEN (0), DEEPINFER_USE_NEXTN_DECODE (5).
Local: DEEPINFER_PREFIX_ANCHOR (1 = on), DEEPINFER_PREFIX_ANCHOR_MIN (512 tokens), DEEPINFER_BOUNDARY_KEEP
(48 boundary snapshots; each pins its 40 layers' window KV, 5 MiB: 240 MiB in all), DEEPINFER_KV_DIR (unset = no
SSD store), DEEPINFER_KV_DISK_GB (20), DEEPINFER_KV_DISK_MIN (4096 tokens: shorter states are not saved).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import mlx.core as mx
import numpy as np

from .model.engram import NgramHasher
from .model.model import Args, SeqState, Transformer
from .weights import DiskWeights

DEFAULT_MODEL_DIR = Path(os.environ.get("DEEPINFER_HF_MODEL_DIR", "~/models/dsv41-mac")).expanduser()
EOS_ID = 1


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    max_tokens: int = 1024
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    seed: int | None = None
    seq_seed: int | None = None  # DeepInfer's name for the per-request seed
    so_args: dict | None = None  # {"schema_type": "json"|"regex"|"ebnf"|"json_object", "schema": str,
    #                              "trigger_token_ids": [...]}: the grammar starts after the trigger
    #                              (DeepInfer; e.g. </think> so reasoning stays free)
    blacklist: tuple = (0, 2, 129262, 129263, 129264)  # BOS, pad, image specials: never generated (DeepInfer eval)
    top_logprobs: int = 0  # alternatives reported per token


@dataclass
class RequestOutput:
    """One generated token, with the fields DeepInfer's examples read."""

    token_id: int
    token_logprobs: float
    prompt_len: int
    draft_tok: int = 0
    accept_tok: int = 0
    text: str = ""
    top_logprobs: list = field(default_factory=list)  # [(token_id, logprob)] after sampling filters


# ------------------------------------------------------------------------------ sampling


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - m - math.log(np.exp(x - m).sum())


def _distribution(logits: np.ndarray, sp: SamplingParams, mask: np.ndarray | None) -> np.ndarray:
    """Log-probabilities after masking, temperature, then top-p, then top-k (DeepInfer's order).
    Greedy (temperature 0) keeps the raw distribution."""
    x = logits.astype(np.float64, copy=True)
    if mask is not None:
        x[~mask] = -np.inf
    if sp.blacklist:
        x[list(sp.blacklist)] = -np.inf
    if sp.temperature > 0:
        x /= sp.temperature
    m = x.max()
    lp = x - m - math.log(np.exp(x - m).sum())
    if sp.temperature <= 0:
        return lp
    if sp.top_p < 1.0:
        # the nucleus almost always lies in the few hundred most likely tokens: sort only the top
        # candidates (argpartition) instead of the whole vocabulary (~10 ms -> ~1 ms per token);
        # fall back to the full sort when the candidates' mass does not reach top_p
        k = min(2048, lp.size)
        cand = np.argpartition(-lp, k - 1)[:k] if k < lp.size else np.arange(lp.size)
        order = cand[np.argsort(-lp[cand])]
        c = np.cumsum(np.exp(lp[order]))
        if c[-1] >= sp.top_p or k == lp.size:
            keep = order[: np.searchsorted(c, sp.top_p) + 1]
            out = np.full_like(lp, -np.inf)
            out[keep] = lp[keep]
            lp = out
        else:
            order = np.argsort(-lp)
            c = np.cumsum(np.exp(lp[order]))
            lp[order[np.searchsorted(c, sp.top_p) + 1 :]] = -np.inf
    if sp.top_k and sp.top_k < lp.size:
        lp[lp < np.partition(lp, -sp.top_k)[-sp.top_k]] = -np.inf
    m = lp.max()
    return lp - m - math.log(np.exp(lp - m).sum())


def sample_lp(logits: np.ndarray, sp: SamplingParams, rng: np.random.Generator, mask: np.ndarray | None = None):
    """-> (token, its logprob, top_logprobs [(id, logprob)])."""
    lp = _distribution(logits, sp, mask)
    tok = int(np.argmax(lp)) if sp.temperature <= 0 else int(rng.choice(lp.size, p=np.exp(lp)))
    top = []
    if sp.top_logprobs:
        ids = np.argpartition(-lp, sp.top_logprobs)[: sp.top_logprobs]
        ids = ids[np.argsort(-lp[ids])]
        top = [(int(i), float(lp[i])) for i in ids]
    return tok, float(lp[tok]), top


def sample(logits: np.ndarray, sp: SamplingParams, rng: np.random.Generator, mask: np.ndarray | None = None) -> int:
    return sample_lp(logits, sp, rng, mask)[0]


class Grammar:
    """xgrammar-backed constraint for one request."""

    _compiler = None

    def __init__(self, so_args: dict, tokenizer_json: Path, vocab_size: int):
        import xgrammar as xgr

        if Grammar._compiler is None:
            vocab = json.loads(Path(tokenizer_json).read_text())
            enc = [""] * vocab_size
            for tok, i in vocab["model"]["vocab"].items():
                if i < vocab_size:
                    enc[i] = tok
            for t in vocab.get("added_tokens", []):
                if t["id"] < vocab_size:
                    enc[t["id"]] = t["content"]
            info = xgr.TokenizerInfo(enc, vocab_type=xgr.VocabType.BYTE_LEVEL, vocab_size=vocab_size, stop_token_ids=[EOS_ID])
            Grammar._compiler = xgr.GrammarCompiler(info)
        c = Grammar._compiler
        kind, schema = so_args.get("schema_type", "json"), so_args.get("schema", "")
        if kind == "json":
            compiled = c.compile_json_schema(schema if isinstance(schema, str) else json.dumps(schema))
        elif kind == "json_object":
            compiled = c.compile_builtin_json_grammar()
        elif kind == "regex":
            compiled = c.compile_regex(schema)
        elif kind in ("ebnf", "grammar"):
            compiled = c.compile_grammar(schema)
        else:
            raise ValueError(f"unknown schema_type {kind!r}")
        self.xgr = xgr
        self.matcher = xgr.GrammarMatcher(compiled)
        self.vocab_size = vocab_size
        self.bitmask = xgr.allocate_token_bitmask(1, vocab_size)
        self.trigger = list(so_args.get("trigger_token_ids") or [])
        self.active = not self.trigger
        self._tail: list[int] = []

    def mask(self) -> np.ndarray | None:
        if not self.active:  # free text until the trigger sequence has been generated
            return None
        self.matcher.fill_next_token_bitmask(self.bitmask)
        bits = self.bitmask.numpy().view(np.uint8)
        return np.unpackbits(bits, bitorder="little")[: self.vocab_size].astype(bool)

    def accept(self, tok: int) -> bool:
        if not self.active:
            self._tail = (self._tail + [tok])[-len(self.trigger):]
            self.active = self._tail == self.trigger
            return True
        return self.matcher.accept_token(tok)

    def done(self) -> bool:
        return self.active and self.matcher.is_terminated()


# ------------------------------------------------------------------------------ prompts

IMAGE_PLACEHOLDER = "<｜image｜>"  # what deepseek-recipe renders
IMAGE_TOKEN = "<｜deepseek_image｜>"  # how this checkpoint's tokenizer spells image_token_id
_GROUNDING = re.compile(r"<｜/?(?:box|point|polygon|ref)｜>")


@lru_cache(maxsize=2)
def _prompt_tokenizer(root: Path):
    """The 1214 reference encodes literal spans without the added vocabulary."""
    from tokenizers import Tokenizer

    data = json.loads((root / "tokenizer.json").read_bytes())
    controls = {t["content"]: t["id"] for t in data["added_tokens"]}
    controls[IMAGE_PLACEHOLDER] = controls[IMAGE_TOKEN]
    data["added_tokens"] = []
    data["padding"] = data["truncation"] = None
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False)), controls


def _prompt_ids(rendered, root: Path) -> list[int]:
    """Keep recipe's template boundaries, including the positions of genuine images."""
    plain, controls = _prompt_tokenizer(root)
    text = rendered.prompt
    ids = []
    cursor = 0
    assistant = parameter = False
    for start, end in rendered.special_ranges:
        # recipe 0.2.0 marks grounding in assistant content, but omits it in tool
        # arguments. Only a template-generated DSML parameter can open this span.
        if parameter:
            for m in _GROUNDING.finditer(text, cursor, start):
                ids.extend(plain.encode(text[cursor:m.start()], add_special_tokens=False).ids)
                ids.append(controls[m.group()])
                cursor = m.end()
        if start > cursor:
            ids.extend(plain.encode(text[cursor:start], add_special_tokens=False).ids)
        token = text[start:end]
        ids.append(controls[token])
        if token == "<｜Assistant｜>":
            assistant = True
        elif token in ("<｜end▁of▁sentence｜>", "<｜User｜>", "<｜System｜>", "<｜latest_reminder｜>"):
            assistant = False
        parameter = assistant and token == "｜DSML｜" and text.startswith(" parameter ", end)
        cursor = end
    if cursor < len(text):
        ids.extend(plain.encode(text[cursor:], add_special_tokens=False).ids)
    if ids.count(controls[IMAGE_TOKEN]) != len(rendered.image_sources):
        raise ValueError("Image tokens do not match the number of supplied images")
    return ids


def encode_conversation(conversation, root: Path, raw_sources: bool = False) -> tuple[list[int], list]:
    """Return prompt token IDs and image sources in placeholder order."""
    from deepseek_recipe import DeepseekV41Encoding

    rendered = DeepseekV41Encoding().render_conversation(conversation)
    if IMAGE_TOKEN in rendered.prompt and any(
        IMAGE_TOKEN in msg.content or IMAGE_TOKEN in (msg.reasoning_content or "") for msg in conversation.messages
    ):
        raise ValueError(f"Reserved token {IMAGE_TOKEN} in text. Supply images as image blocks.")
    ids = _prompt_ids(rendered, root)
    if raw_sources:
        return ids, list(rendered.image_sources)
    images = []
    for src in rendered.image_sources:
        if getattr(src, "data", None):
            images.append(bytes(src.data))
        else:
            images.append({"url": src.data_url or src.url})
    return ids, images


def build_chat(root: Path, messages: list[dict], thinking: bool = False, **request):
    """An OpenAI-style conversation rendered as DeepSeek's API renders it (deepseek-recipe):
    -> (prompt ids, images in placeholder order, converted request)."""
    from deepseek_recipe import ChatCompletionRequest, ConversionOptions, ModelVersion

    body = {"model": "deepseek-flash", "messages": messages, "thinking": {"type": "enabled" if thinking else "disabled"}, **request}
    conv = ChatCompletionRequest(json.dumps(body).encode()).convert(
        ConversionOptions().with_model_alias("deepseek-flash", ModelVersion.DeepseekV41Flash)
    )
    return (*encode_conversation(conv.conversation, Path(root)), conv)


# ------------------------------------------------------------------------------ engine


class LLM:
    PREFIX_ANCHOR = os.environ.get("DEEPINFER_PREFIX_ANCHOR", "1") != "0"
    ANCHOR_MIN = int(os.environ.get("DEEPINFER_PREFIX_ANCHOR_MIN", "512"))  # shorter shared prefixes are not kept
    ANCHOR_KEEP = 2  # anchors kept, most recently used first (one per distinct system prompt)
    # Boundary snapshots (_bound_add): the live state is snapshotted where each prompt's last BOUND_TAIL tokens start
    # and where each generation ends; the most recent BOUND_KEEP are kept (each pins 40 window rings, 128 x 512 bf16: 5 MiB).
    BOUND_KEEP = int(os.environ.get("DEEPINFER_BOUNDARY_KEEP", "48"))
    # The tail is fed with the prompt's final forward: 1 token, as before boundary snapshots, is free (the body is one
    # pass, the last token a fused decode step). A snapshot right before a message's end would need 6 (the generation
    # prefix <｜Assistant｜><think> plus the message's last tokens, which tokenize differently when the next prompt
    # appends another message to the same turn: a tool result's closing ">" and the "\n\n" after it become ">ĊĊ"),
    # but the tail then takes a second pass over every layer's experts: +2.2 s an agent step at 8 GiB
    # (mac-deploy-tests/mk/bench_boundary_tail.py). The generation-end snapshots cover that case instead: a request
    # that repeats the conversation up to the end of a tool result restores the end of the answer before it and
    # prefills that one tool result again.
    BOUND_TAIL = int(os.environ.get("DEEPINFER_BOUNDARY_TAIL", "1"))
    # Session states on SSD (kvstore.py): off unless a directory is given.
    KV_DIR = os.environ.get("DEEPINFER_KV_DIR", "")
    KV_DISK_GB = float(os.environ.get("DEEPINFER_KV_DISK_GB", "20"))
    KV_DISK_MIN = int(os.environ.get("DEEPINFER_KV_DISK_MIN", "4096"))  # a shorter state is cheap to prefill again
    KV_DISK_GAIN = 1024  # load from disk only when it covers this many more tokens than memory does
    # checkpoint(): save the live conversation again once it grew this much past its last save (0: only when replaced,
    # rewound or at shutdown). At 1M context 64K tokens are ~12 min of prefill; a save there writes ~3.3 GB
    KV_CHECKPOINT = int(os.environ.get("DEEPINFER_KV_CHECKPOINT", "65536"))

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL_DIR,
        expert_cache_gb: float | None = None,
        keep_tokens: int | None = None,
        bounded_replay: bool | None = None,
        prefill_chunk: int | None = None,
        speculative: bool | None = None,
        draft_len: int | None = None,
        moe_topk: int | None = None,
        kv_dir: str | Path | None = None,
    ):
        self.root = root = Path(model).expanduser()
        mx.set_cache_limit(1 << 30)  # freed buffers go back to macOS instead of MLX's cache
        cfg = json.loads((root / "inference_config.json").read_text())
        self.args = args = Args.from_dict(cfg)
        if moe_topk:
            args.n_activated_experts = moe_topk
        budget = None if expert_cache_gb is None else int(expert_cache_gb * (1 << 30))
        self.weights = DiskWeights(root, args.dim, args.engram_layer_ids, budget)
        hasher = NgramHasher.load(args, root, cfg["engram_vocab_size"]) if args.engram_layer_ids else None
        self.model = Transformer(args, self.weights, hasher)
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        mode = os.environ.get("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "compact")
        self.bounded_replay = (mode != "off") if bounded_replay is None else bounded_replay
        self.keep_tokens = keep_tokens or int(os.environ.get("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "140"))
        # DeepInfer: the retained suffix must cover the SWA window plus the maximum backtracking length
        assert self.keep_tokens >= args.window_size + 6, "keep_tokens must cover the SWA window + backtracking"
        # 8K chunks (DEEPINFER_PREFILL_CHUNK): each chunk reads most experts of the layers it runs, so twice the rows per
        # read; 2026-12-01 at 1M context, 8K new tokens: 4-7% faster than two 4K chunks (+3-4 GB peak)
        chunk = prefill_chunk or int(os.environ.get("DEEPINFER_PREFILL_CHUNK", "8192"))
        self.prefill_chunk = max(chunk, self.keep_tokens)
        spec = os.environ.get("DEEPINFER_ENABLE_MTP_VARLEN", "0") == "1" if speculative is None else speculative
        self.draft_len = draft_len or int(os.environ.get("DEEPINFER_USE_NEXTN_DECODE", str(args.dspark_block_size)))
        self.dspark = None
        if spec:
            from .dspark import DSpark

            self.dspark = DSpark(args, self.weights, self.model)
        self._state: SeqState | None = None
        self._bounds: list = []  # [(token count, snapshot, kind)] of _bounds_st, oldest first, see _bound_add
        self._bounds_st: SeqState | None = None
        self._anchors: list = []  # [(snapshot, its tokens, the state it belongs to)], see _from_anchor
        self._anchor_seen: list[int] = []  # hashes of prefixes that started a conversation once, most recent first
        self._user_id = self.tokenizer.token_to_id("<｜User｜>")
        self.last_stats: dict = {}
        kv_dir = self.KV_DIR if kv_dir is None else kv_dir
        self.kv_store = None
        if kv_dir:
            from .kvstore import KVStore

            self.kv_store = KVStore(Path(kv_dir).expanduser(), int(self.KV_DISK_GB * 2**30))
        self._kv_saved = None  # (state, token count) last written to the store
        self._kv_event: dict | None = None  # what the store did for the current request (in last_stats)

    # -- prefill

    def _prefill(self, prompt: list[int], want_hidden: bool):
        """Feed `prompt`, reusing earlier work. Returns (state, last logits, main hidden or None,
        number of reused tokens).

        Reuse points: the live sequence when the new prompt extends it; else the longest boundary
        snapshot whose tokens begin the prompt (_bound_add) -- e.g. a follow-up turn whose template
        drops the previous turn's reasoning (it diverges right after the previous prompt's last
        token; DeepInfer keeps its cache the same way), or a context-compaction summary request (the
        conversation's leading part plus an instruction); for a new conversation a shared-prefix
        anchor (_from_anchor), when it is longer.

        The prompt's last BOUND_TAIL tokens go into its final forward; the state before them is a
        boundary snapshot."""
        st, reused = self._state, 0
        if st is not None and len(st.tokens) < len(prompt) and prompt[: len(st.tokens)] == st.tokens:
            start = reused = len(st.tokens)
        else:
            j = self._best_bound(prompt)
            n_bound = 0 if j is None else self._bounds[j][0]
            _, a = self._matching_anchor(prompt)
            n_anchor = len(a[1]) if a is not None else 0
            e, n_disk = self._kv_match(prompt)
            if e is not None and n_disk >= max(n_bound, n_anchor) + self.KV_DISK_GAIN:
                self._persist()  # the live conversation is about to be replaced: keep it
                st, start = self._kv_load(e, n_disk), n_disk
                reused = start
            elif j is not None and n_bound >= n_anchor:
                st, (start, snap, _) = self._bounds_st, self._bounds[j]
                if len(st.tokens) - start >= self.KV_DISK_MIN:
                    self._persist(st)  # a long tail is about to be cut off (a compaction summary request): keep it
                self._restore(st, snap, start)
                reused = start
            else:
                self._persist()  # another conversation replaces the live one
                st, start, reused = self._from_anchor(prompt)
        b = max(start, len(prompt) - self.BOUND_TAIL)
        self._feed(st, prompt[start:b])
        self._bound_add(st, "prompt")
        self.model.prefilling = True
        try:
            out = self.model.forward(st, prompt[b:], want_hidden=want_hidden)
        finally:
            self.model.prefilling = False
        logits, hidden = out if want_hidden else (out, None)
        return st, logits, hidden, reused

    # -- boundary snapshots

    def _bound_add(self, st: SeqState, kind: str):
        """Snapshot `st` as it stands (its first len(st.tokens) tokens) for prompts that repeat only part of this
        conversation. Snapshots of one state, oldest first: every one is a prefix of st.tokens, as a rewind drops
        those past it (_rewound). Taken before each prompt's tail and after each generation. DeepSeek Harness's
        compaction summary request repeats system, tools and the conversation up to the end of a tool result or of
        an answer, then adds the summary instruction (to the same user turn, after a tool result): it restores the
        end of the last answer it repeats and prefills the one tool result after it plus the instruction, instead
        of the whole part it repeats (~80K tokens, 10 min, at a 128K window). Only the newest prompt snapshot is
        kept (`kind` "prompt"): it ends inside the generation prefix, which no later request repeats except a
        follow-up to that very prompt; generation-end snapshots ("gen") are what such summary requests restore."""
        if st is not self._bounds_st:
            self._bounds, self._bounds_st = [], st
        n = len(st.tokens)
        if self._bounds and self._bounds[-1][0] >= n:
            return
        if kind == "prompt":
            self._bounds = [b for b in self._bounds if b[2] != "prompt"]
        self._bounds.append((n, st.snapshot(), kind))
        del self._bounds[: max(0, len(self._bounds) - max(1, self.BOUND_KEEP))]

    def _best_bound(self, prompt: list[int]) -> int | None:
        """Index of the longest boundary snapshot whose tokens begin `prompt` and leave at least one token to feed."""
        toks, lo, hi, best = getattr(self._bounds_st, "tokens", None), 0, len(self._bounds) - 1, None
        while toks is not None and lo <= hi:  # the snapshots' prefixes are nested: binary search over them
            mid = (lo + hi) // 2
            n = self._bounds[mid][0]
            if n < len(prompt) and prompt[:n] == toks[:n]:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        return best

    def _restore(self, st: SeqState, snap: dict, n: int):
        """Rewind `st` to `snap`, a snapshot of its first n tokens. restore() hands the snapshot's rings to the state
        and the forward pass rebinds their arrays (Ring.kv, Ring.pos): copies keep the snapshot restorable."""
        st.restore({**snap, "rings": [r.copy() for r in snap["rings"]], "mtp_rings": [r.copy() for r in snap["mtp_rings"]]})
        self._rewound(st, n)

    # -- session states on SSD (kvstore.py)

    def _kv_fingerprint(self) -> str:
        """Saved states are only reused under the same model files and the settings that change the KV values (lossy
        decode routing, fused kernels, bounded replay)."""
        import hashlib

        from . import kvstore
        from .model.model import MoE, Transformer

        if not hasattr(self, "_kv_files_hash"):
            h = hashlib.sha1()
            for name in ("inference_config.json", "layout.json", "source.json"):
                f = self.root / name
                h.update(f.read_bytes() if f.exists() else b"-")
            self._kv_files_hash = h.hexdigest()
        knobs = {"format": kvstore.FORMAT, "files": self._kv_files_hash, "sub_rank": MoE.SUB_RANK, "sub_gap": MoE.SUB_GAP,
                 "sub_rank_mild": MoE.SUB_RANK_MILD, "sub_target_ms": MoE.SUB_TARGET_MS, "skip_miss": getattr(MoE, "SKIP_MISS_BELOW", 0),
                 "prefill_topk": MoE.PREFILL_TOPK, "topk": self.args.n_activated_experts, "mk": Transformer.MK,
                 "bounded": self.bounded_replay, "keep": self.keep_tokens}
        return hashlib.sha1(json.dumps(knobs, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def _kv_match(self, prompt: list[int]):
        if self.kv_store is None or self.args.image_token_id in prompt:
            return None, 0
        self.kv_store.open(self._kv_fingerprint())
        return self.kv_store.match(prompt)

    def _kv_load(self, e, n: int) -> SeqState:
        """The saved state `e` becomes the live one (with its boundary snapshots), cut back to n tokens if n is one of
        its snapshots rather than its full length."""
        t = time.perf_counter()
        st, bounds = self.kv_store.load(e, self.model)
        self._state, self._bounds_st, self._bounds = st, st, bounds
        self._kv_saved = (st, len(st.tokens))
        if n < len(st.tokens):
            snap = next(s for b, s, _ in bounds if b == n)
            self._restore(st, snap, n)
        self._kv_event = {**(self._kv_event or {}), "loaded_tokens": n, "load_s": round(time.perf_counter() - t, 2)}
        return st

    def _persist(self, st: SeqState | None = None) -> None:
        """Write `st` (default: the live state) and its boundary snapshots to the SSD store, if it is long enough and
        not saved at this length yet."""
        st = self._state if st is None else st
        if self.kv_store is None or st is None or len(st.tokens) < self.KV_DISK_MIN or st.tokens[-1] < 0:
            return  # images mark their tokens -1: such a state never matches a text prompt
        if self._kv_saved is not None and self._kv_saved[0] is st and self._kv_saved[1] == len(st.tokens):
            return
        t = time.perf_counter()
        self.kv_store.open(self._kv_fingerprint())
        self.kv_store.save(st, self._bounds if st is self._bounds_st else [])
        self._kv_saved = (st, len(st.tokens))
        self._kv_event = {**(self._kv_event or {}), "saved_tokens": len(st.tokens), "save_s": round(time.perf_counter() - t, 2)}

    def persist_live(self) -> None:
        """Save the live conversation to the SSD store now (the server calls this at shutdown)."""
        self._persist()

    def checkpoint(self) -> bool:
        """Save the live conversation if it grew KV_CHECKPOINT tokens past its last save, so a crash or power loss costs
        at most that much prefill again rather than the whole conversation (hours at 1M). The server calls this after
        each request, once the client has the answer; True if it saved."""
        st = self._state
        if self.kv_store is None or st is None or self.KV_CHECKPOINT <= 0:
            return False
        saved = self._kv_saved[1] if self._kv_saved is not None and self._kv_saved[0] is st else 0
        if len(st.tokens) - saved < self.KV_CHECKPOINT:
            return False
        self._persist()
        if self._kv_event and "saved_tokens" in self._kv_event:
            self.last_stats["kv_disk"] = self._kv_event
        return self._kv_saved is not None and self._kv_saved[0] is st and self._kv_saved[1] == len(st.tokens)

    def _rewound(self, st: SeqState, n: int):
        """`st` was cut back to n tokens: what follows will be overwritten, so its snapshots and anchors past n go."""
        if st is self._bounds_st:
            self._bounds = [b for b in self._bounds if b[0] <= n]
        self._anchors = [a for a in self._anchors if a[2] is not st or len(a[1]) <= n]

    def _feed(self, st: SeqState, body: list[int]):
        """Prefill `body` into `st` in chunks. The last chunk carries at least keep_tokens and replays the
        decoder over them (bounded replay), so the state ends valid for any continuation; earlier chunks
        skip the decoder."""
        chunks, i = [], 0
        # a remainder of up to 1/8 chunk rides with the last chunk instead of being a chunk of its own: an agent step of
        # 8.2K tokens is one forward, not 8K + 140 (a short chunk still reads most experts of its layers)
        while len(body) - i > self.prefill_chunk + self.prefill_chunk // 8:
            cut = min(self.prefill_chunk, len(body) - i - self.keep_tokens)
            chunks.append(body[i : i + cut])
            i += cut
        if i < len(body):
            chunks.append(body[i:])
        self.model.prefilling = True
        try:
            for ci, ch in enumerate(chunks):
                if not self.bounded_replay:
                    replay = None
                elif ci < len(chunks) - 1:
                    replay = len(ch)  # decoder skipped entirely for this chunk
                else:
                    replay = max(0, len(ch) - self.keep_tokens)
                self.model.forward(st, ch, replay_from=replay)
        finally:
            self.model.prefilling = False

    # -- shared-prefix anchors

    def _anchor_len(self, prompt: list[int]) -> int:
        """Where an anchor would end in `prompt`: just after its first <｜User｜>, if what comes before it (the
        system prompt and tool definitions, the same in every conversation of a client) is at least ANCHOR_MIN
        tokens, holds no image and is not the whole prompt; else 0."""
        if not self.PREFIX_ANCHOR or self._user_id is None or self._user_id not in prompt:
            return 0
        end = prompt.index(self._user_id) + 1
        if end < self.ANCHOR_MIN or end >= len(prompt) - 1 or self.args.image_token_id in prompt[:end]:
            return 0
        return end

    def _matching_anchor(self, prompt: list[int]):
        for j, a in enumerate(self._anchors):
            if len(a[1]) < len(prompt) and prompt[: len(a[1])] == a[1]:
                return j, a
        return None, None

    def _from_anchor(self, prompt: list[int]):
        """The start for a prompt that neither the live state nor the snapshot covers -> (state, tokens already in
        it, of which reused from an earlier call).

        A new conversation of the same client starts with the same system prompt and tool definitions (DeepSeek
        Harness: ~1,500 tokens) while the live state holds the previous conversation. The second time such a
        prefix starts a conversation it is prefilled on its own -- its last chunk replaying the decoder, so the
        state there is valid for any continuation, as at the end of any prompt -- and a snapshot of it is kept with
        its state; later prompts that start with it restore that state and prefill only what follows. (Making one
        costs that conversation an extra decoder replay and a second pass over the experts for what follows --
        ~9 s on a 1,500-token prefix -- so a prefix seen once, which may hold a per-session date, is not kept.) Prompts with images
        use it too (their image spans come after the text prefix). Same reuse semantics as a multi-turn
        follow-up: the decoder replays from the prefix's tail instead of the whole prompt's."""
        j, a = self._matching_anchor(prompt)
        if a is not None:
            snap, toks, st = a
            self._anchors.insert(0, self._anchors.pop(j))
            self._restore(st, snap, len(toks))
            st.tokens[:] = toks  # a prompt with images marks the tokens it fed as -1
            return st, len(toks), len(toks)
        st = self.model.new_state()
        end = self._anchor_len(prompt)
        if not end:
            return st, 0, 0
        key = hash(tuple(prompt[:end]))
        if key not in self._anchor_seen:
            self._anchor_seen = ([key] + self._anchor_seen)[:8]
            return st, 0, 0
        self._feed(st, prompt[:end])
        self._anchors.insert(0, (st.snapshot(), list(prompt[:end]), st))
        del self._anchors[self.ANCHOR_KEEP :]
        return st, end, 0

    def _prefill_vl(self, prompt: list[int], images: list, want_hidden: bool):
        """A prompt with images: spans expanded, one chunk. No reuse of the live state or the snapshot (image
        positions all carry the same token id, so token-level prefix matching cannot tell images apart); a
        shared-prefix anchor (text only, before the first <｜User｜>) is reused or made."""
        from .model.vision import expand_images

        self._persist()  # the live text conversation is about to be replaced: keep it
        st, start, reused = self._from_anchor(prompt)
        if st is self._bounds_st:  # its tokens become -1 below: no text prompt matches its snapshots again
            self._bounds, self._bounds_st = [], None
        toks, types, inputs = expand_images(prompt[start:], images, self.args)
        replay = max(0, len(toks) - self.keep_tokens) if self.bounded_replay else None
        self.model.prefilling = True
        try:
            out = self.model.forward(st, toks, replay_from=replay, want_hidden=want_hidden, images=inputs, token_types=types)
        finally:
            self.model.prefilling = False
        logits, hidden = out if want_hidden else (out, None)
        st.tokens[:] = [-1] * len(st.tokens)  # never reused as a text prefix
        return st, logits, hidden, reused

    # -- generation

    def stream(self, prompt_token_ids: list[int], sp: SamplingParams | None = None, images: list | None = None) -> Iterator[RequestOutput]:
        """`images`: one per image placeholder token in the prompt (bytes, path, URL, or an
        OpenAI/Anthropic image record)."""
        sp = sp or SamplingParams()
        seed = sp.seq_seed if sp.seq_seed is not None else sp.seed
        rng = np.random.default_rng(seed)
        grammar = Grammar(sp.so_args, self.root / "tokenizer.json", self.args.vocab_size) if sp.so_args else None
        stops = set(sp.stop_token_ids) | (set() if sp.ignore_eos else {EOS_ID})
        t0 = time.perf_counter()
        io0 = dict(self.weights.experts.stats)
        self._kv_event = None
        if images:
            st, logits, hidden, reused = self._prefill_vl(list(prompt_token_ids), images, want_hidden=self.dspark is not None)
        else:
            st, logits, hidden, reused = self._prefill(list(prompt_token_ids), want_hidden=self.dspark is not None)
        t_prefill = time.perf_counter() - t0
        n_prompt = len(prompt_token_ids)
        produced = 0
        if self.dspark is not None:
            gen = self.dspark.generate(self, st, logits, hidden, sp, rng, grammar, stops, n_prompt)
        else:
            gen = self._plain_decode(st, logits, sp, rng, grammar, stops, n_prompt)
        t1 = time.perf_counter()
        try:
            for out in gen:
                produced += 1
                yield out
        finally:
            self._state = st
            if not images:
                self._bound_add(st, "gen")  # the generation's end: a later prompt may repeat the conversation up to here
            io = self.weights.experts.stats
            dt = time.perf_counter() - t1
            self.last_stats = {
                "prompt_tokens": n_prompt, "reused_tokens": reused, "prefill_s": round(t_prefill, 2),
                "prefill_tok_s": round((n_prompt - reused) / max(t_prefill, 1e-9), 1),
                "output_tokens": produced, "decode_s": round(dt, 2), "decode_tok_s": round(produced / max(dt, 1e-9), 2),
                "expert_hit_rate": round(self.weights.experts.hit_rate(), 3),
                "expert_GB_read": round((io["bytes"] - io0["bytes"]) / 1e9, 2),
                **({"kv_disk": self._kv_event} if self._kv_event else {}),
            }

    def _plain_decode(self, st, logits, sp, rng, grammar, stops, n_prompt):
        for i in range(sp.max_tokens):
            lg = np.array(logits[-1], dtype=np.float32)
            tok, lp, top = sample_lp(lg, sp, rng, grammar.mask() if grammar else None)
            if grammar is not None:
                grammar.accept(tok)
            yield RequestOutput(tok, lp, n_prompt, text=self.tokenizer.decode([tok], skip_special_tokens=False), top_logprobs=top)
            if tok in stops or (grammar is not None and grammar.done()) or i == sp.max_tokens - 1:
                return  # the last token is not fed: that forward would only serve a token never sampled
            logits = self.model.forward(st, [tok])

    def generate(
        self,
        prompts: list[str] | str | None = None,
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
        prompt_token_ids: list[list[int]] | None = None,
        use_tqdm: bool = False,
        **_,
    ) -> list[list[RequestOutput]]:
        if isinstance(prompts, str):
            prompts = [prompts]
        if prompt_token_ids is None:
            prompt_token_ids = [self.encode(p) for p in prompts]
        sps = sampling_params if isinstance(sampling_params, list) else [sampling_params or SamplingParams()] * len(prompt_token_ids)
        return [list(self.stream(ids, sp)) for ids, sp in zip(prompt_token_ids, sps)]

    def encode(self, text: str) -> list[int]:
        """Raw text -> ids with BOS (special tokens in the text are honoured)."""
        return [0] + self.tokenizer.encode(text, add_special_tokens=False).ids

    def chat_prompt(self, messages: list[dict], thinking: bool = False, **request) -> tuple[list[int], object]:
        """Render an OpenAI-style conversation exactly as DeepSeek's API does (deepseek-recipe)."""
        ids, images, conv = self.chat_inputs(messages, thinking, **request)
        if images:
            raise ValueError("the conversation has images: use chat_inputs() and stream(ids, sp, images)")
        return ids, conv

    def chat_inputs(self, messages: list[dict], thinking: bool = False, **request):
        """-> (prompt ids, images, converted request). Images are returned in placeholder order,
        ready for `stream(ids, sp, images)`."""
        return build_chat(self.root, messages, thinking, **request)

    def cached_prefix_len(self, prompt: list[int]) -> int:
        """Prompt tokens the next stream() of `prompt` will not prefill (the servers' cached-token count)."""
        n = 0
        if self.args.image_token_id not in prompt:  # prompts with images reuse anchors only (_prefill_vl)
            st = self._state
            if st is not None and len(st.tokens) < len(prompt) and prompt[: len(st.tokens)] == st.tokens:
                return len(st.tokens)
            j = self._best_bound(prompt)
            n = 0 if j is None else self._bounds[j][0]
        _, a = self._matching_anchor(prompt)
        return max(n, len(a[1]) if a is not None else 0)

    def reset(self):
        """Forget every reusable state: the live one, the boundary snapshots and the shared-prefix anchors."""
        self._state = None
        self._bounds, self._bounds_st = [], None
        self._anchors = []
        self._anchor_seen = []

    def close(self):
        self._state = None
        self._bounds, self._bounds_st = [], None
        self._anchors = []
