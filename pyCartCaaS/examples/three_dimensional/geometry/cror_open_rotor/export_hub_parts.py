"""Keep the complete CROR geometry (blades, hub, spinner, nacelle) of the Zenodo dataset for later studies.

The current cases use the two blade rows only (camber surfaces, no hub). This script stores the other
parts so a later hub/nacelle study can start from them:

* every named STL solid as its own binary STL under output/three_dimensional/geometry/cror_zenodo/parts/
  (metres, rotation axis +x, the source frame of front_row.json / rear_row.json);
* hub_parts.json next to this script: per solid the triangle/vertex counts, open edges (closed or not),
  connected pieces with their axial/radial extent, the axisymmetry deviation, the outer/inner radius
  profile r(x) of the axisymmetric parts, and the rigid motion each part would follow.

    python examples/three_dimensional/geometry/cror_open_rotor/export_hub_parts.py

The full dataset record (this STL, the authors' waLBerla scripts and the CROR movie) is kept unchanged
under output/three_dimensional/geometry/cror_zenodo/ (record/), see README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True       # no __pycache__ beside the geometry files

from build_camber_rows import MD5, SOURCE, md5  # noqa: E402
from pycartcaas.geometry3d.camber import connected_components, stl_solids  # noqa: E402

# Rigid motion each solid would follow in a hub study (front row +omega, rear row -omega about +x).
MOTION = {"rotor": "front_row (+omega)", "base_rotor": "front_row (+omega): hub ring under the front blades",
          "stator": "rear_row (-omega): the second, counter-rotating blade row",
          "base_stator": "rear_row (-omega): hub ring under the rear blades",
          "engine": "spinner (nose, x < -0.169) turns with the front row; the hub piece between the rows and the "
                    "nacelle behind the rear row are stationary unless a study assigns them to a row",
          "engine_rear": "stationary nacelle/tail; extends to x = 17 m and must be truncated and closed in a "
                         "Cartesian domain"}


def write_binary_stl(path, vertices, faces):
    triangles = vertices[faces].astype(np.float32)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
    record = np.zeros(len(faces), dtype=np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]))
    record["normal"], record["vertices"] = normals, triangles
    with open(path, "wb") as stream:
        stream.write(b"pyCartCaaS CROR part (Zenodo 10.5281/zenodo.15189973, CC BY 4.0)".ljust(80, b" "))
        stream.write(np.uint32(len(faces)).tobytes())
        stream.write(record.tobytes())


def open_edges(faces):
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    return int((count == 1).sum()), int((count > 2).sum())


def radius_profile(vertices, bins):
    """Outer and inner radius per axial bin, and the azimuthal spread at the outer surface."""
    x, r = vertices[:, 0], np.hypot(vertices[:, 1], vertices[:, 2])
    edges = np.linspace(x.min(), x.max(), bins + 1)
    index = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    rows = []
    for k in range(bins):
        sel = index == k
        if not sel.any():
            continue
        rk = r[sel]
        outer = rk.max()
        near_outer = rk[rk > outer - .25 * max(outer - rk.min(), 1e-9)]
        rows.append([round(float(.5 * (edges[k] + edges[k + 1])), 6), round(float(rk.min()), 6), round(float(outer), 6),
                     round(float(np.ptp(near_outer)), 6)])
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stl", type=Path, default=ROOT / "output/three_dimensional/geometry/cror_zenodo/CROR.stl")
    parser.add_argument("--parts-dir", type=Path, default=ROOT / "output/three_dimensional/geometry/cror_zenodo/parts")
    parser.add_argument("--profile-bins", type=int, default=160)
    args = parser.parse_args(argv)
    if md5(args.stl) != MD5:
        raise SystemExit(f"{args.stl}: MD5 differs from the published file ({MD5}); run build_camber_rows.py --download")
    args.parts_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "pycartcaas.cror-parts.v1", "source": SOURCE, "units": "m", "axis": [1., 0., 0.],
                "frame": "source frame of front_row.json/rear_row.json; the cases place it by x' = R (s x) + t",
                "parts_directory": str(args.parts_dir.relative_to(ROOT)), "solids": {}}
    for name, (vertices, faces) in stl_solids(args.stl).items():
        path = args.parts_dir / f"{name}.stl"
        write_binary_stl(path, vertices, faces)
        boundary, nonmanifold = open_edges(faces)
        pieces = []
        for v, f in connected_components(vertices, faces):
            r = np.hypot(v[:, 1], v[:, 2])
            piece = {"vertices": int(len(v)), "faces": int(len(f)),
                     "x": [round(float(v[:, 0].min()), 6), round(float(v[:, 0].max()), 6)],
                     "r": [round(float(r.min()), 6), round(float(r.max()), 6)],
                     "azimuth_degrees": round(math.degrees(math.atan2(v[:, 2].mean(), v[:, 1].mean())), 3)}
            if name not in ("rotor", "stator") and np.ptp(v[:, 0]) > 0:
                # Surfaces of revolution: the radius profile of every piece over its own axial range.
                profile = radius_profile(v, args.profile_bins)
                piece["radius_profile_columns"] = ["x", "r_inner", "r_outer", "outer_azimuthal_spread"]
                piece["radius_profile"] = profile
                piece["max_outer_azimuthal_spread"] = max(row[3] for row in profile)
            pieces.append(piece)
        pieces.sort(key=lambda p: (p["x"][0], p["azimuth_degrees"]))
        entry = {"file": path.name, "triangles": int(len(faces)), "vertices": int(len(vertices)),
                 "open_edges": boundary, "nonmanifold_edges": nonmanifold, "closed": boundary == 0,
                 "connected_pieces": len(pieces), "motion": MOTION.get(name, "unassigned"), "pieces": pieces}
        spreads = [p["max_outer_azimuthal_spread"] for p in pieces if "max_outer_azimuthal_spread" in p]
        if spreads:
            entry["max_outer_azimuthal_spread"] = max(spreads)
        manifest["solids"][name] = entry
        print(f"{name:12s} {len(faces):7d} tris {len(vertices):7d} verts open edges {boundary:5d} pieces {len(pieces):3d} "
              f"-> {path.relative_to(ROOT)}" + (f"  axisymmetry spread {entry['max_outer_azimuthal_spread']:.2e} m"
                                                  if "max_outer_azimuthal_spread" in entry else ""))
    (HERE / "hub_parts.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"manifest -> {(HERE / 'hub_parts.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
