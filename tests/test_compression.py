"""Unit tests for compressed checkpoint formats (codebook_1d Engram, embed.q8, optional MTP)."""

import json

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac import format as F
from deepinfer_mac.convert.compress_local import (
    _pack_codes_mx,
    compress_engram_file,
    fit_lloyd_max,
    quantize_embed_q8,
)
from deepinfer_mac.doctor import check_outputs
from deepinfer_mac.model.engram import SSDEngramTable, pack_codebook_codes, unpack_codebook_codes
from deepinfer_mac.weights import DiskWeights


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_codebook_pack_unpack_roundtrip(bits):
    rng = np.random.default_rng(100 + bits)
    codes = rng.integers(0, 1 << bits, size=(37, 256), dtype=np.uint8)
    packed_np = pack_codebook_codes(codes, bits)
    packed_mx = np.array(_pack_codes_mx(mx.array(codes), bits))
    assert np.array_equal(packed_np, packed_mx), "GPU packer must match NumPy packer bit-for-bit"
    unpacked = unpack_codebook_codes(packed_np, bits, 256)
    assert np.array_equal(codes, unpacked)


@pytest.mark.parametrize("bits,group", [(2, 256), (3, 256), (2, 64), (3, 32), (4, 256)])
def test_ssd_engram_codebook_1d_lookup(tmp_path, bits, group):
    rng = np.random.default_rng(7)
    n_rows, dim = 512, 256
    # Build synthetic affine source file first, then compress via compress_engram_file
    x = rng.standard_normal((n_rows, dim), dtype=np.float32) * 0.2
    q, s, b = mx.quantize(mx.array(x).astype(mx.bfloat16), group_size=32, bits=4)
    src_raw = np.array(mx.concatenate([q.view(mx.uint8), s.view(mx.uint8), b.view(mx.uint8)], axis=1))
    (tmp_path / "src_engram").mkdir()
    src_path = tmp_path / "src_engram" / "L01.bin"
    src_path.write_bytes(src_raw.tobytes())

    ng = dim // group
    xg = x.reshape(n_rows, ng, group)
    rms = np.sqrt((xg ** 2).mean(axis=-1, keepdims=True))
    cb = fit_lloyd_max(xg / np.maximum(rms, 1e-8), bits)

    dst_root = tmp_path / "dst"
    dst_path = dst_root / "engram" / "L01.bin"
    stat = compress_engram_file(
        src_path, dst_path, n_rows, dim, src_bits=4, src_group=32, dst_bits=bits, dst_group=group, codebook=cb, chunk_rows=128
    )
    assert dst_path.stat().st_size == n_rows * F.engram_codebook_row_bytes(dim, bits, group)
    assert stat["rel_l2_vs_src"] < (0.14 if bits == 2 else 0.05)

    tab = SSDEngramTable(dst_root, [1], dim=dim, bits=bits, group=group, fmt="codebook_1d", codebooks={"1": cb.tolist()})
    ids = np.array([[0, 17, 17, 511, 128]], dtype=np.int64)
    tab.prefetch(1, ids)
    got = np.array(tab.lookup(1, ids).astype(mx.float32))[0]
    # Second lookup hits LRU cache and must be identical
    got2 = np.array(tab.lookup(1, ids).astype(mx.float32))[0]
    assert np.array_equal(got, got2)

    ref = x[ids[0]]
    cos = (got * ref).sum(axis=1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1))
    assert float(cos.mean()) > (0.93 if bits == 2 else 0.975)


def test_embed_q8_and_optional_mtp_doctor(tmp_path):
    vocab, dim = 256, 128
    rng = np.random.default_rng(11)
    emb = (rng.standard_normal((vocab, dim)) * 0.05).astype(np.float32)
    emb_bf16 = np.array(mx.array(emb).astype(mx.bfloat16).view(mx.uint16))
    src_emb = tmp_path / "embed.bf16"
    src_emb.write_bytes(emb_bf16.tobytes())

    dst_emb = tmp_path / "embed.q8"
    stat = quantize_embed_q8(src_emb, dst_emb, vocab, dim, group=64)
    assert stat["mean_cos"] > 0.9999
    assert dst_emb.stat().st_size == vocab * F.embed_q8_row_bytes(dim, 64)

    # Build minimal directory layout with NO MTP files, embed.q8, and codebook_1d engram
    for sub in ("dense", "experts", "engram"):
        (tmp_path / sub).mkdir()
    lay_e = F.ExpertLayout(2, 2, 3, dim=dim, inter=64)
    (tmp_path / "experts" / "L00.bin").write_bytes(bytes(4 * lay_e.stride))
    mx.save_safetensors(str(tmp_path / "dense" / "globals.safetensors"), {"norm.weight": mx.ones((dim,), dtype=mx.bfloat16)})
    mx.save_safetensors(str(tmp_path / "dense" / "L00.safetensors"), {"x": mx.ones((1,), dtype=mx.bfloat16)})
    eg_rows = 32
    eg_row_b = F.engram_codebook_row_bytes(256, 3, 256)
    (tmp_path / "engram" / "L00.bin").write_bytes(bytes(eg_rows * eg_row_b))
    for name in ("vision.safetensors", "tokenizer.json", "tokenizer_config.json", "config.json", "encoding.py"):
        (tmp_path / name).write_bytes(b"x")

    inf = {
        "vocab_size": vocab, "dim": dim, "n_layers": 1, "n_mtp_layers": 3,
        "n_routed_experts": 4, "dspark_n_routed_experts": 2,
        "engram_layer_ids": [0], "engram_num_embeddings": [eg_rows],
    }
    layout = {
        "format": "deepinfer-mac/1",
        "group_size": 64,
        "embed": {"format": "q8", "group": 64, "dim": dim, "row_bytes": F.embed_q8_row_bytes(dim, 64)},
        "experts": {"L00": lay_e.to_json()},  # M0..M2 intentionally omitted
        "engram": {
            "format": "codebook_1d", "bits": 3, "group": 256, "dim": 256, "row_bytes": eg_row_b,
            "layers": [0], "codebooks": {"0": [-2.0, -1.3, -0.7, -0.2, 0.2, 0.7, 1.3, 2.0]},
        },
    }
    (tmp_path / "inference_config.json").write_text(json.dumps(inf))
    (tmp_path / "layout.json").write_text(json.dumps(layout))

    # check_outputs must pass with missing MTP + embed.q8 + codebook_1d
    check_outputs(tmp_path)

    # DiskWeights must load cleanly, report has_mtp=False, and dequantize embed.q8 accurately
    w = DiskWeights(tmp_path, dim=dim, engram_layers=[0], expert_budget=1 << 24)
    assert not w.has_mtp(3)
    got_emb = np.array(w.embed(np.array([0, 5, 255])).astype(mx.float32))
    ref_emb = np.array(mx.array(emb_bf16[[0, 5, 255]]).view(mx.bfloat16).astype(mx.float32))
    cos = (got_emb * ref_emb).sum(axis=1) / (np.linalg.norm(got_emb, axis=1) * np.linalg.norm(ref_emb, axis=1))
    assert float(cos.min()) > 0.9999
