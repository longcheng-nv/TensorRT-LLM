"""Local Mac checkpoint compressor (non-destructive: writes into a new staging directory).

Supports:
  * Dropping unused DSpark MTP weights (M0..M2) from layout.json (~5.16 GiB saved, zero quality loss)
  * Quantizing mmap'd embed.bf16 -> symmetric int8 g64 embed.q8 (~0.62 GiB saved, >0.99998 cosine)
  * Compressing Engram L01/L14 4-bit g32 tables -> 1D Lloyd-Max codebook (2-bit: 47.2 GiB, -67.2 GiB;
    3-bit: 70.1 GiB, -44.3 GiB) using Metal GPU streaming (~1-2 min on M4 Pro)
  * Symlinking all unmodified files (dense, experts, vision, tokenizer, configs) so the source
    checkpoint is never modified until the user explicitly swaps it in.

Example:
    python -m deepinfer_mac.convert.compress_local \
        --src ~/Models/dsv41-mac \
        --out ~/Models/dsv41-mac-stage \
        --drop-mtp --quant-embed --engram-bits 3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .. import format as F
from ..doctor import check_outputs


def fit_lloyd_max(z: np.ndarray, bits: int, iters: int = 40) -> np.ndarray:
    """Fit optimal 1D Lloyd-Max centroids on standardized samples `z` (float32)."""
    K = 1 << bits
    zf = np.asarray(z, dtype=np.float32).ravel()
    cb = np.quantile(zf, np.linspace(0.5 / K, 1.0 - 0.5 / K, K)).astype(np.float32)
    for _ in range(iters):
        th = 0.5 * (cb[:-1] + cb[1:])
        idx = np.searchsorted(th, zf)
        for k in range(K):
            m = idx == k
            if m.any():
                cb[k] = float(zf[m].mean())
    return cb


def sample_affine_engram_rows(path: Path, n_rows: int, dim: int, bits: int, group: int, n_samples: int = 40000, seed: int = 42) -> np.ndarray:
    """Read `n_samples` spread across an affine Engram file and dequantize to float32."""
    qb = dim * bits // 8
    g = dim // group
    row_b = qb + 4 * g
    n_samples = min(n_samples, n_rows)
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(n_rows, size=n_samples, replace=False))
    raw = np.empty((n_samples, row_b), dtype=np.uint8)
    with open(path, "rb") as f:
        for i, r in enumerate(ids):
            f.seek(int(r) * row_b)
            raw[i] = np.frombuffer(f.read(row_b), dtype=np.uint8)
    q = mx.array(raw[:, :qb]).view(mx.uint32)
    s = mx.array(raw[:, qb : qb + 2 * g]).view(mx.bfloat16)
    b = mx.array(raw[:, qb + 2 * g :]).view(mx.bfloat16)
    return np.array(mx.dequantize(q, s, b, group_size=group, bits=bits).astype(mx.float32))


def _pack_codes_mx(codes: mx.array, bits: int) -> mx.array:
    """Pack uint8 codes [N, D] on GPU into uint8 [N, D*bits//8], matching engram.pack_codebook_codes."""
    n, d = codes.shape
    if bits == 2:
        c = codes.reshape(n, d // 4, 4)
        return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).astype(mx.uint8)
    if bits == 3:
        c = codes.astype(mx.uint32).reshape(n, d // 8, 8)
        w = (
            c[..., 0]
            | (c[..., 1] << 3)
            | (c[..., 2] << 6)
            | (c[..., 3] << 9)
            | (c[..., 4] << 12)
            | (c[..., 5] << 15)
            | (c[..., 6] << 18)
            | (c[..., 7] << 21)
        )
        b0 = (w & 0xFF).astype(mx.uint8)
        b1 = ((w >> 8) & 0xFF).astype(mx.uint8)
        b2 = ((w >> 16) & 0xFF).astype(mx.uint8)
        return mx.stack([b0, b1, b2], axis=-1).reshape(n, d * 3 // 8)
    if bits == 4:
        c = codes.reshape(n, d // 2, 2)
        return (c[..., 0] | (c[..., 1] << 4)).astype(mx.uint8)
    raise ValueError(f"unsupported bits: {bits}")


def compress_engram_file(
    src_path: Path,
    dst_path: Path,
    n_rows: int,
    dim: int,
    src_bits: int,
    src_group: int,
    dst_bits: int,
    dst_group: int,
    codebook: np.ndarray,
    chunk_rows: int = 1 << 18,
) -> dict:
    """Stream an affine Engram .bin file -> codebook_1d .bin file on Metal GPU."""
    src_qb = dim * src_bits // 8
    src_g = dim // src_group
    src_row = src_qb + 4 * src_g
    dst_row = F.engram_codebook_row_bytes(dim, dst_bits, dst_group)
    dst_g = dim // dst_group
    th = (0.5 * (codebook[:-1] + codebook[1:])).astype(np.float32)
    th_mx = [mx.array(float(t), dtype=mx.float32) for t in th]
    cb_mx = mx.array(codebook.astype(np.float32))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".bin.tmp")
    t0 = time.time()
    done = 0
    err_sum = 0.0
    ref_sum = 0.0
    stat_rows = 0

    with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
        while done < n_rows:
            cur = min(chunk_rows, n_rows - done)
            buf = fin.read(cur * src_row)
            if len(buf) != cur * src_row:
                raise IOError(f"short read on {src_path} at row {done}")
            raw = np.frombuffer(buf, dtype=np.uint8).reshape(cur, src_row)
            q = mx.array(raw[:, :src_qb]).view(mx.uint32)
            s = mx.array(raw[:, src_qb : src_qb + 2 * src_g]).view(mx.bfloat16)
            b = mx.array(raw[:, src_qb + 2 * src_g :]).view(mx.bfloat16)
            x = mx.dequantize(q, s, b, group_size=src_group, bits=src_bits).astype(mx.float32)
            xg = x.reshape(cur, dst_g, dst_group)
            rms = mx.sqrt(mx.mean(xg * xg, axis=-1, keepdims=True)).astype(mx.float16)
            rms_f = rms.astype(mx.float32)
            z = (xg / mx.maximum(rms_f, 1e-8)).reshape(cur, dim)
            codes = mx.zeros((cur, dim), dtype=mx.uint8)
            for t in th_mx:
                codes = codes + (z > t).astype(mx.uint8)
            packed = _pack_codes_mx(codes, dst_bits)
            rms_bytes = rms.reshape(cur, dst_g).view(mx.uint8)
            out_row = mx.concatenate([packed, rms_bytes], axis=1)
            mx.eval(out_row)
            out_np = np.array(out_row)
            assert out_np.shape == (cur, dst_row)
            fout.write(out_np.tobytes())

            # Sample reconstruction MSE on first chunk + every 100th chunk
            if done == 0 or (done // chunk_rows) % 100 == 0:
                xh = (cb_mx[codes.astype(mx.int32)].reshape(cur, dst_g, dst_group) * rms_f).reshape(cur, dim)
                diff = xh - x
                e_val, r_val = mx.sum(diff * diff), mx.sum(x * x)
                mx.eval(e_val, r_val)
                err_sum += float(e_val)
                ref_sum += float(r_val)
                stat_rows += cur

            done += cur
            mx.clear_cache()
            if done == n_rows or (done // chunk_rows) % 128 == 0:
                dt = max(time.time() - t0, 1e-6)
                pct = 100.0 * done / n_rows
                rate_gb = (done * src_row) / dt / 1e9
                print(
                    f"  [engram] {dst_path.name}: {done:,}/{n_rows:,} ({pct:5.1f}%) | "
                    f"{rate_gb:.2f} GB/s in | elapsed {dt:.1f}s",
                    flush=True,
                )
        fout.flush()
        os.fsync(fout.fileno())
    tmp_path.replace(dst_path)
    return {
        "rows": n_rows,
        "row_bytes": dst_row,
        "bytes": n_rows * dst_row,
        "rel_l2_vs_src": err_sum / max(ref_sum, 1e-12),
        "elapsed_s": time.time() - t0,
    }


def quantize_embed_q8(src_path: Path, dst_path: Path, vocab: int, dim: int, group: int = F.EMBED_Q8_GROUP) -> dict:
    """Quantize embed.bf16 [vocab, dim] -> symmetric int8 per-group embed.q8."""
    assert dim % group == 0
    ng = dim // group
    row_b = F.embed_q8_row_bytes(dim, group)
    src = np.memmap(src_path, dtype=np.uint16, mode="r").reshape(vocab, dim)
    tmp = dst_path.with_suffix(".q8.tmp")
    t0 = time.time()
    cos_sum = 0.0
    rel_sum = 0.0
    chunk = 8192
    with open(tmp, "wb") as fout:
        for r0 in range(0, vocab, chunk):
            r1 = min(vocab, r0 + chunk)
            # bf16 -> float32 via uint32 shift
            u32 = src[r0:r1].astype(np.uint32) << 16
            x = u32.view(np.float32).reshape(r1 - r0, ng, group)
            amax = np.abs(x).max(axis=-1, keepdims=True)
            s = np.maximum(amax / 127.0, 1e-12).astype(np.float16)
            sf = s.astype(np.float32)
            q = np.clip(np.rint(x / sf), -127, 127).astype(np.int8)
            raw = np.empty((r1 - r0, row_b), dtype=np.uint8)
            raw[:, :dim] = q.reshape(r1 - r0, dim).view(np.uint8)
            raw[:, dim:] = s.reshape(r1 - r0, ng).view(np.uint8)
            fout.write(raw.tobytes())
            # Exact accuracy telemetry
            xh = (q.astype(np.float32) * sf).reshape(r1 - r0, dim)
            xf = x.reshape(r1 - r0, dim)
            dot = (xh * xf).sum(axis=1)
            nrm = np.maximum(np.linalg.norm(xh, axis=1) * np.linalg.norm(xf, axis=1), 1e-12)
            cos_sum += float((dot / nrm).sum())
            rel_sum += float((((xh - xf) ** 2).sum(axis=1) / np.maximum((xf ** 2).sum(axis=1), 1e-12)).sum())
        fout.flush()
        os.fsync(fout.fileno())
    tmp.replace(dst_path)
    return {
        "vocab": vocab,
        "dim": dim,
        "group": group,
        "row_bytes": row_b,
        "bytes": vocab * row_b,
        "mean_cos": cos_sum / vocab,
        "mean_rel_l2": rel_sum / vocab,
        "elapsed_s": time.time() - t0,
    }


def _link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def build_compressed_staging(
    src: Path,
    out: Path,
    drop_mtp: bool = True,
    quant_embed: bool = True,
    engram_bits: int | None = 3,
    engram_group: int = 256,
    experts_dir: Path | None = None,
    experts_layout: dict | None = None,
) -> dict:
    """Create a self-contained compressed staging checkpoint at `out` without touching `src`."""
    src, out = Path(src).expanduser().resolve(), Path(out).expanduser().resolve()
    if src == out:
        raise ValueError("refusing to overwrite src in-place; pass a separate --out staging directory")
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("dense", "experts", "engram"):
        (out / sub).mkdir(exist_ok=True)

    inf = json.loads((src / "inference_config.json").read_text())
    layout = json.loads((src / "layout.json").read_text())

    # Symlink static metadata & vision
    for name in ("config.json", "inference_config.json", "source.json", "progress.log",
                 "tokenizer.json", "tokenizer_config.json", "encoding.py",
                 "engram_token_map.npy", "vision.safetensors"):
        if (src / name).exists():
            _link(src / name, out / name)

    # Dense weights
    _link(src / "dense" / "globals.safetensors", out / "dense" / "globals.safetensors")
    for i in range(inf["n_layers"]):
        _link(src / "dense" / f"L{i:02d}.safetensors", out / "dense" / f"L{i:02d}.safetensors")
    if not drop_mtp:
        for i in range(inf["n_mtp_layers"]):
            p = src / "dense" / f"M{i}.safetensors"
            if p.exists():
                _link(p, out / "dense" / f"M{i}.safetensors")

    # Experts
    new_experts = {}
    for i in range(inf["n_layers"]):
        key = f"L{i:02d}"
        if experts_dir is not None and (experts_dir / f"{key}.bin").exists():
            _link(experts_dir / f"{key}.bin", out / "experts" / f"{key}.bin")
            new_experts[key] = experts_layout[key]
        else:
            _link(src / "experts" / f"{key}.bin", out / "experts" / f"{key}.bin")
            new_experts[key] = layout["experts"][key]
    if not drop_mtp:
        for i in range(inf["n_mtp_layers"]):
            key = f"M{i}"
            if key in layout["experts"] and (src / "experts" / f"{key}.bin").exists():
                _link(src / "experts" / f"{key}.bin", out / "experts" / f"{key}.bin")
                new_experts[key] = layout["experts"][key]
    layout["experts"] = new_experts

    report: dict = {"src": str(src), "out": str(out), "drop_mtp": drop_mtp}

    # Embedding
    if quant_embed:
        print("[compress] quantizing embed.bf16 -> embed.q8 (symmetric int8 g64)...", flush=True)
        emb_stat = quantize_embed_q8(src / "embed.bf16", out / "embed.q8", inf["vocab_size"], inf["dim"])
        layout["embed"] = {
            "format": "q8",
            "group": emb_stat["group"],
            "dim": inf["dim"],
            "row_bytes": emb_stat["row_bytes"],
        }
        report["embed"] = emb_stat
        print(
            f"  [embed] done in {emb_stat['elapsed_s']:.1f}s: {emb_stat['bytes'] / (1<<20):.1f} MiB "
            f"(cos={emb_stat['mean_cos']:.6f}, rel_l2={emb_stat['mean_rel_l2']:.6f})",
            flush=True,
        )
    else:
        _link(src / "embed.bf16", out / "embed.bf16")
        layout.pop("embed", None)

    # Engram tables
    src_eg = layout["engram"]
    if engram_bits is not None:
        assert src_eg.get("format", "affine") == "affine", "source engram must be affine"
        codebooks: dict[str, list[float]] = {}
        eg_stats = {}
        for lid, n_rows in zip(inf["engram_layer_ids"], inf["engram_num_embeddings"], strict=True):
            src_file = src / "engram" / f"L{lid:02d}.bin"
            dst_file = out / "engram" / f"L{lid:02d}.bin"
            print(f"[compress] fitting {engram_bits}-bit Lloyd-Max codebook for engram L{lid:02d}...", flush=True)
            samp = sample_affine_engram_rows(src_file, n_rows, src_eg["dim"], src_eg["bits"], src_eg["group"])
            sg = src_eg["dim"] // engram_group
            xg = samp.reshape(-1, sg, engram_group)
            rms = np.sqrt((xg ** 2).mean(axis=-1, keepdims=True))
            cb = fit_lloyd_max(xg / np.maximum(rms, 1e-8), engram_bits)
            codebooks[str(lid)] = [float(v) for v in cb]
            print(f"  [engram] L{lid:02d} codebook = {np.round(cb, 5).tolist()}", flush=True)
            eg_stats[f"L{lid:02d}"] = compress_engram_file(
                src_file,
                dst_file,
                n_rows,
                src_eg["dim"],
                src_eg["bits"],
                src_eg["group"],
                engram_bits,
                engram_group,
                cb,
            )
        layout["engram"] = {
            "format": "codebook_1d",
            "bits": engram_bits,
            "group": engram_group,
            "dim": src_eg["dim"],
            "row_bytes": F.engram_codebook_row_bytes(src_eg["dim"], engram_bits, engram_group),
            "layers": list(inf["engram_layer_ids"]),
            "codebooks": codebooks,
        }
        report["engram"] = eg_stats
    else:
        for lid in inf["engram_layer_ids"]:
            _link(src / "engram" / f"L{lid:02d}.bin", out / "engram" / f"L{lid:02d}.bin")

    # Atomic layout.json write + verification
    tmp_lay = out / "layout.json.tmp"
    tmp_lay.write_text(json.dumps(layout, indent=1))
    tmp_lay.replace(out / "layout.json")
    check_outputs(out)
    print(f"[compress] staging checkpoint verified OK at {out}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drop-mtp", action="store_true")
    ap.add_argument("--quant-embed", action="store_true")
    ap.add_argument("--engram-bits", type=int, choices=[2, 3, 4], default=None)
    ap.add_argument("--engram-group", type=int, default=256)
    a = ap.parse_args()
    rep = build_compressed_staging(
        a.src,
        a.out,
        drop_mtp=a.drop_mtp,
        quant_embed=a.quant_embed,
        engram_bits=a.engram_bits,
        engram_group=a.engram_group,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
