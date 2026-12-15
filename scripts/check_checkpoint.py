"""Verify the 1214 staged or complete Mac checkpoint without running inference.

Use --first-eight after converting dense weights, images, embeddings and the first
eight expert layers. --sample-hub additionally checks selected source data by Range.
"""
import argparse
import json
import re
import struct
from pathlib import Path

from deepinfer_mac import doctor, format as fmt
from deepinfer_mac.convert import hf, remote


def header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n < 32 << 20:
            raise ValueError(f"{path}: bad header")
        items = json.loads(f.read(n))
    items.pop("__metadata__", None)
    end = 0
    for start, stop in sorted(m["data_offsets"] for m in items.values()):
        if start != end or stop <= start:
            raise ValueError(f"{path}: invalid offsets")
        end = stop
    if n + 8 + end != path.stat().st_size:
        raise ValueError(f"{path}: truncated file")
    return items, n + 8


def check(root, first_eight=False, sample_hub=False):
    remote.check_source(root)
    c = remote.Converter.__new__(remote.Converter)
    c.idx = json.loads(remote.INDEX.read_bytes())
    c.inf = json.loads((root / "inference_config.json").read_bytes())
    layout = json.loads((root / "layout.json").read_bytes())
    tasks = c.tasks()
    if first_eight:
        tasks = [t for t in tasks if re.fullmatch(r"globals|L-\d+|M-\d+|embed|vision|XL-[0-7]-\d+", t[0])]
    done = (root / "progress.log").read_text().split()
    if len(done) != len(tasks) or set(done) != {t[0] for t in tasks}:
        raise ValueError("Checkpoint progress does not cover the expected tasks exactly once")
    if not first_eight:
        doctor.check_outputs(root)
    for tid, kind, payload in tasks:
        if kind == "embed":
            m = payload["embed.weight"]
            if (root / "embed.bf16").stat().st_size != m["end"] - m["start"]:
                raise ValueError("Embedding size mismatch")
        elif kind == "vision":
            path = root / "vision.safetensors"
            image, base = header(path)
            if image.keys() != payload.keys():
                raise ValueError("Vision tensor names differ")
            for key, src in payload.items():
                if any(image[key][f] != src[f] for f in ("shape", "dtype")):
                    raise ValueError(key)
        elif kind in ("L", "M", "globals"):
            tag = "globals" if kind == "globals" else (f"L{int(tid[2:]):02d}" if kind == "L" else "M" + tid[2:])
            h, _ = header(root / "dense" / f"{tag}.safetensors")
            if not h:
                raise ValueError(f"Empty {tag}")
        elif kind in ("XL", "XM"):
            _, layer, chunk = tid.split("-")
            name = f"L{int(layer):02d}" if kind == "XL" else "M" + layer
            size = layout["experts"][name]["stride"]
            count = c.inf["n_routed_experts" if kind == "XL" else "dspark_n_routed_experts"]
            binary = root / "experts" / (name + ".bin")
            with binary.open("rb") as f:
                f.seek(int(chunk) * remote.EXPERT_CHUNK * size)
                if binary.stat().st_size != size * count or not any(f.read(1024)):
                    raise ValueError(f"Missing or empty chunk {tid}")
        elif kind == "EG":
            with (root / "engram" / f"L{payload['layer']:02d}.bin").open("rb") as f:
                f.seek(payload["r0"] * layout["engram"]["row_bytes"])
                if not any(f.read(4096)):
                    raise ValueError(f"Missing Engram chunk {tid}")
    print(f"{len(tasks)} tasks verified, {len(image)} vision tensors, {hf.REPO}@{hf.REVISION}", flush=True)
    if sample_hub:
        with (root / "vision.safetensors").open("rb") as f:
            for key in ("vision.blocks.0.norm1.weight", "vision.blocks.31.norm1.weight", "aligner.w1.bias"):
                m = c.idx[key]
                f.seek(base + image[key]["data_offsets"][0])
                if f.read(m["end"] - m["start"]) != hf.get_range(m["shard"], m["start"], m["end"]):
                    raise ValueError(f"{key}: different from HF")
        for layer in (0, 7) if first_eight else (39,):
            prefix = f"layers.{layer}.ffn.experts.0."
            src = remote.fetch({k: v for k, v in c.idx.items() if k.startswith(prefix)})
            expected = remote.convert_expert({k[len(prefix):]: a for k, a in src.items()}, fmt.expert_layout_for(layer))
            with (root / "experts" / f"L{layer:02d}.bin").open("rb") as f:
                if f.read(len(expected)) != expected:
                    raise ValueError(f"Expert {layer}.0 does not match fresh conversion")
        print("Vision source bytes and requantized expert samples match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--first-eight", action="store_true")
    parser.add_argument("--sample-hub", action="store_true")
    args = parser.parse_args()
    check(args.root, args.first_eight, args.sample_hub)
