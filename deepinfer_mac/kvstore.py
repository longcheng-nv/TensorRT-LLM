"""Session KV states on SSD, so a long conversation survives being replaced by another one and server restarts.

DeepSeek-V4.1's state is small -- compressed KV and indexer keys of 4 layers plus 40 fixed 128-token window rings,
~3.2 KB a token (1M tokens: 3.1 GiB) -- so writing it out takes a second or two, where prefilling it again from
scratch takes hours at a million tokens (the Mac prefills ~150 tok/s, GPU-bound). LLM saves its live state here
before another conversation replaces it, before a rewind would cut off a long tail, and at shutdown; a prompt that
the memory states do not cover is matched against the saved ones (their full length or one of their boundary
snapshots, which are saved with them) and the longest one is loaded.

One directory per saved state, under a subdirectory per fingerprint (model files + the settings that change the
KV values: lossy decode routing, kernels, bounded replay), so fast and lossless states never mix:
  state.safetensors  rings, compressor KV / indexer keys / tails, and each snapshot's rings and tails
  tokens.npy         int32 tokens (matched against prompts)
  compressed.npy     int32 Engram token history
  meta.json          sizes, positions, snapshot list, bytes, last use
Written to a temporary directory and renamed, so a crash never leaves a half state. Least recently used states
go first when the store is over budget.
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

FORMAT = 1


@dataclass
class Entry:
    path: Path
    tokens: np.ndarray  # int32: the saved state's tokens, all of them
    bounds: list  # [(token count, kind)] of the boundary snapshots saved with it
    nbytes: int
    used: float


def _ring(kv: mx.array, pos: np.ndarray):
    from .model.model import Ring

    r = object.__new__(Ring)
    r.kv, r.pos = kv, pos
    return r


class KVStore:
    def __init__(self, root: Path, budget_bytes: int):
        self.base, self.budget = Path(root), budget_bytes
        self.root: Path | None = None
        self.entries: list[Entry] = []

    # -- index

    def open(self, fingerprint: str) -> None:
        """Use the states saved under `fingerprint`; scan them (dropping incomplete or stale ones) on first use."""
        if self.root is not None and self.root.name == fingerprint:
            return
        self.root = self.base / fingerprint
        self.root.mkdir(parents=True, exist_ok=True)
        self.entries = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir():
                continue
            try:
                if d.name.startswith(".tmp-"):
                    raise ValueError("unfinished save")
                meta = json.loads((d / "meta.json").read_text())
                if meta.get("format") != FORMAT:
                    raise ValueError("old format")
                self.entries.append(Entry(d, np.load(d / "tokens.npy"), [(b["n"], b["kind"]) for b in meta["bounds"]],
                                          meta["nbytes"], meta["used"]))
            except (OSError, ValueError, KeyError):
                shutil.rmtree(d, ignore_errors=True)

    def match(self, prompt: list[int]) -> tuple[Entry | None, int]:
        """The saved state covering the longest prefix of `prompt` -- its full length, or one of its snapshots --
        that leaves at least one token to feed: (entry, token count) or (None, 0)."""
        best, best_n = None, 0
        if not self.entries:
            return best, best_n
        p = np.asarray(prompt, dtype=np.int32)
        for e in self.entries:
            m = min(len(e.tokens), len(p))
            diff = np.flatnonzero(e.tokens[:m] != p[:m])
            common = int(diff[0]) if diff.size else m
            if common == len(e.tokens) and len(e.tokens) < len(p):
                n = len(e.tokens)
            else:
                n = max((b for b, _ in e.bounds if b <= common and b < len(p)), default=0)
            if n > best_n:
                best, best_n = e, n
        return best, best_n

    # -- save / load

    def save(self, st, bounds: list) -> Entry:
        """Write `st` (and `bounds`, its boundary snapshots [(n, snapshot, kind)]). A saved state that this one
        extends -- the same conversation, saved earlier -- is replaced."""
        assert self.root is not None, "open() first"
        toks = np.asarray(st.tokens, dtype=np.int32)
        superseded = []  # removed only once the new state is on disk: a crash mid-write keeps the older save
        for e in list(self.entries):
            if len(e.tokens) <= len(toks) and np.array_equal(e.tokens, toks[: len(e.tokens)]):
                if len(e.tokens) == len(toks):
                    self._touch(e)
                    return e
                superseded.append(e)
        arrays: dict[str, mx.array] = {}

        def put_rings(prefix: str, rings: list) -> None:
            for i, r in enumerate(rings):
                arrays[f"{prefix}{i}.kv"], arrays[f"{prefix}{i}.pos"] = r.kv, mx.array(r.pos)

        put_rings("ring.", st.rings)
        put_rings("mtp.", st.mtp_rings)
        comp = {}
        for k, c in st.comp.items():
            arrays[f"comp.{k}.kv"] = c.kv.buf[: c.kv.n]
            if c.index_k is not None:
                arrays[f"comp.{k}.index_k"] = c.index_k.buf[: c.index_k.n]
            if c.tail_kv is not None:
                arrays[f"comp.{k}.tail_kv"], arrays[f"comp.{k}.tail_score"] = c.tail_kv, c.tail_score
            comp[str(k)] = {"kv": c.kv.n, "index_k": None if c.index_k is None else c.index_k.n, "tail": c.tail_kv is not None}
        bmeta = []
        for j, (n, snap, kind) in enumerate(bounds):
            put_rings(f"b{j}.ring.", snap["rings"])
            put_rings(f"b{j}.mtp.", snap["mtp_rings"])
            bc = {}
            for k, (kn, ikn, tk, ts) in snap["comp"].items():
                if tk is not None:
                    arrays[f"b{j}.comp.{k}.tail_kv"], arrays[f"b{j}.comp.{k}.tail_score"] = tk, ts
                bc[str(k)] = [kn, ikn, tk is not None]
            bmeta.append({"n": n, "kind": kind, "tokens": snap["tokens"], "compressed": snap["compressed"], "pos": snap["pos"],
                          "rings": len(snap["rings"]), "mtp": len(snap["mtp_rings"]), "comp": bc})
        tmp = self.root / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            mx.save_safetensors(str(tmp / "state.safetensors"), arrays)
            np.save(tmp / "tokens.npy", toks)
            np.save(tmp / "compressed.npy", np.asarray(st.compressed_ids, dtype=np.int32))
            nbytes = sum(f.stat().st_size for f in tmp.iterdir())
            meta = {"format": FORMAT, "n": len(toks), "pos": st.pos, "rings": len(st.rings), "mtp": len(st.mtp_rings),
                    "comp": comp, "bounds": bmeta, "nbytes": nbytes, "used": time.time(), "created": time.time()}
            (tmp / "meta.json").write_text(json.dumps(meta))
            final = self.root / uuid.uuid4().hex[:12]
            tmp.rename(final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        e = Entry(final, toks, [(b["n"], b["kind"]) for b in bmeta], nbytes, meta["used"])
        self.entries.append(e)
        for old in superseded:  # the write above read any lazily loaded arrays of these, so nothing points at them now
            self._delete(old)
        self._evict(keep=e)
        return e

    def load(self, e: Entry, model):
        """-> (state, its boundary snapshots [(n, snapshot, kind)]), rebuilt from disk."""
        meta = json.loads((e.path / "meta.json").read_text())
        arrays = mx.load(str(e.path / "state.safetensors"))

        def rings(prefix: str, count: int) -> list:
            return [_ring(arrays[f"{prefix}{i}.kv"], np.array(arrays[f"{prefix}{i}.pos"], dtype=np.int64)) for i in range(count)]

        st = model.new_state()
        st.rings, st.mtp_rings = rings("ring.", meta["rings"]), rings("mtp.", meta["mtp"])
        for k, c in st.comp.items():
            cm = meta["comp"][str(k)]
            c.kv.buf, c.kv.n = arrays[f"comp.{k}.kv"], cm["kv"]
            if c.index_k is not None:
                c.index_k.buf, c.index_k.n = arrays[f"comp.{k}.index_k"], cm["index_k"]
            c.tail_kv = arrays[f"comp.{k}.tail_kv"] if cm["tail"] else None
            c.tail_score = arrays[f"comp.{k}.tail_score"] if cm["tail"] else None
        st.tokens = e.tokens.tolist()
        st.compressed_ids = np.load(e.path / "compressed.npy").tolist()
        st.pos = meta["pos"]
        bounds = []
        for j, b in enumerate(meta["bounds"]):
            comp = {int(k): (kn, ikn, arrays[f"b{j}.comp.{k}.tail_kv"] if has else None, arrays[f"b{j}.comp.{k}.tail_score"] if has else None)
                    for k, (kn, ikn, has) in b["comp"].items()}
            snap = {"rings": rings(f"b{j}.ring.", b["rings"]), "mtp_rings": rings(f"b{j}.mtp.", b["mtp"]), "comp": comp,
                    "tokens": b["tokens"], "compressed": b["compressed"], "pos": b["pos"]}
            bounds.append((b["n"], snap, b["kind"]))
        self._touch(e)
        return st, bounds

    # -- housekeeping

    def _touch(self, e: Entry) -> None:
        e.used = time.time()
        try:
            meta = json.loads((e.path / "meta.json").read_text())
            meta["used"] = e.used
            (e.path / "meta.json").write_text(json.dumps(meta))
        except OSError:
            pass

    def _delete(self, e: Entry) -> None:
        shutil.rmtree(e.path, ignore_errors=True)
        self.entries.remove(e)

    def _evict(self, keep: Entry) -> None:
        """Least recently used states go until the store fits its budget (the one just saved stays)."""
        for e in sorted(self.entries, key=lambda x: x.used):
            if sum(x.nbytes for x in self.entries) <= self.budget:
                break
            if e is not keep:
                self._delete(e)
