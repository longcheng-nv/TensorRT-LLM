"""Spot-check the converted Engram tables: random rows from the local 4-bit files vs. the original
fp8 rows range-read from the Hub. Catches offset/layout mistakes and measures quantization error."""
import os
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
from deepinfer_mac.model.engram import RemoteEngramTable, SSDEngramTable

root = Path(os.environ.get("DSV41_MODEL", os.path.expanduser("~/Models/dsv41-mac"))).expanduser()
lay = json.loads((root / "layout.json").read_text())["engram"]
cfg = json.loads((root / "inference_config.json").read_text())
local = SSDEngramTable(
    root,
    cfg["engram_layer_ids"],
    dim=lay["dim"],
    bits=lay["bits"],
    group=lay.get("group", 64),
    fmt=lay.get("format", "affine"),
    codebooks=lay.get("codebooks"),
)
remote = RemoteEngramTable()
rng = np.random.default_rng(0)
worst = 0.0
for layer, rows in zip(cfg["engram_layer_ids"], cfg["engram_num_embeddings"]):
    ids = np.sort(rng.integers(0, rows, size=200)).reshape(1, -1)  # spread over the whole table
    a = np.array(local.lookup(layer, ids).astype(mx.float32))[0]
    b = np.array(remote.lookup(layer, ids).astype(mx.float32))[0]
    rel = ((a - b) ** 2).sum(1) / np.maximum((b ** 2).sum(1), 1e-12)
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    if not np.isfinite(rel).all() or not np.isfinite(cos).all():
        raise ValueError(f"non-finite Engram check for layer {layer}")
    worst = max(worst, rel.max())
    print(f"layer {layer}: 200 rows | mean rel err {rel.mean():.4f}, max {rel.max():.4f} | min cos {cos.min():.4f}")
limit = 0.05 if lay.get("format", "affine") == "affine" else (0.08 if lay["bits"] >= 3 else 0.16)
print("ENGRAM CHECK", "OK" if worst < limit else "FAILED")
if worst >= limit:
    raise SystemExit(1)
