"""Build the camber-surface tables of the two rows of the public CROR geometry.

Source (CC BY 4.0): Suffa, Kemmler, Koestler, Ruede, "Large-Scale Simulations of Fully Resolved
Complex Moving Geometries with Partially Saturated Cells", dataset CROR.stl,
https://doi.org/10.5281/zenodo.15189973 (record https://zenodo.org/records/15189973).

The STL holds six named solids (engine, rotor, stator, base_rotor, base_stator, engine_rear) in
metres with the rotation axis along +x. ``rotor`` is the front row (11 blades) and ``stator`` the
rear, counter-rotating row (9 blades). Each blade is a closed surface with thickness, open only at
its root. For each row one blade is cut by cylinders about the axis and its mean camber line is
extracted at every station (pycartcaas.geometry3d.camber.extract_camber_table); the row is the
table repeated around the axis. Hub, spinner and nacelle are not part of the rows.

    python examples/three_dimensional/geometry/cror_open_rotor/build_camber_rows.py [--download]

writes front_row.json and rear_row.json (geometry type ``camber_row``, source units: metres, axis +x)
next to this script. The STL is read from (or downloaded to) output/three_dimensional/geometry/
cror_zenodo/CROR.stl and verified by its MD5 checksum.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from pycartcaas.geometry3d.camber import connected_components, extract_camber_table, stl_solids  # noqa: E402

URL = "https://zenodo.org/records/15189973/files/CROR.stl?download=1"
MD5 = "c3d6875e346e747fa23ff62211754698"
SOURCE = {
    "dataset": "Large-Scale Simulations of Fully Resolved Complex Moving Geometries with Partially Saturated Cells",
    "authors": "Suffa, Philipp; Kemmler, Samuel; Koestler, Harald; Ruede, Ulrich",
    "doi": "10.5281/zenodo.15189973", "record": "https://zenodo.org/records/15189973", "file": "CROR.stl",
    "md5": MD5, "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "changes": "Mean camber surfaces extracted from one blade per row; hub, spinner and nacelle omitted.",
}
ROWS = (("front_row", "rotor"), ("rear_row", "stator"))


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stl", type=Path, default=ROOT / "output/three_dimensional/geometry/cror_zenodo/CROR.stl")
    parser.add_argument("--download", action="store_true", help="download the STL from Zenodo if it is missing")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--stations", type=int, default=41)
    parser.add_argument("--chord-points", type=int, default=41)
    parser.add_argument("--root-margin", type=float, default=.02, help="fraction of the span skipped at the blade root")
    parser.add_argument("--tip-cut", type=float, default=.99, help="outermost station as a fraction of the tip radius")
    args = parser.parse_args(argv)
    if not args.stl.exists():
        if not args.download:
            parser.error(f"{args.stl} is missing; pass --download to fetch it from Zenodo ({URL})")
        args.stl.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.stl.with_suffix(".part")
        urllib.request.urlretrieve(URL, temporary)
        temporary.replace(args.stl)
    if md5(args.stl) != MD5:
        raise SystemExit(f"{args.stl}: MD5 differs from the published file ({MD5})")
    solids = stl_solids(args.stl)
    for row_name, solid in ROWS:
        blades = connected_components(*solids[solid])
        angles = np.array([math.atan2(v[:, 2].mean(), v[:, 1].mean()) for v, _ in blades])
        count = len(blades)
        # Blades must be congruent copies (same radial and axial extent; their triangulations differ by
        # a few vertices), equally spaced about the x axis.
        order = np.argsort(angles)
        spacing = np.diff(np.concatenate((angles[order], [angles[order][0] + 2 * math.pi])))
        deviation = float(np.degrees(np.abs(spacing - 2 * math.pi / count).max()))
        extents = np.array([[np.hypot(v[:, 1], v[:, 2]).min(), np.hypot(v[:, 1], v[:, 2]).max(), v[:, 0].min(), v[:, 0].max()]
                            for v, _ in blades])
        mismatch = float(np.ptp(extents, axis=0).max())
        if deviation > .05 or mismatch > 1e-5:
            raise SystemExit(f"{solid}: blades are not equally spaced congruent copies "
                             f"(spacing deviation {deviation:.3f} deg, extent mismatch {mismatch:.2e} m)")
        chosen = int(np.argmin(np.abs(np.angle(np.exp(1j * (angles - math.pi / 2))))))
        table = extract_camber_table(*blades[chosen], axis=(1., 0., 0.), center=(0., 0., 0.), stations=args.stations,
                                     chord_points=args.chord_points, root_margin=args.root_margin, tip_cut=args.tip_cut)
        payload = {"type": "camber_row", "name": row_name, "units": "m", "blades": count,
                   "axis": table["axis"], "center": table["center"], "frame_e1": table["frame_e1"], "azimuth_degrees": 0.,
                   "source_name": f"Zenodo 15189973 CROR.stl solid '{solid}'", "source": SOURCE,
                   "extraction": {"method": "cylindrical cuts r=const, leading/trailing edge = farthest section points, "
                                            "mean of the two sides at equal chord fractions",
                                  "solid": solid, "blade_index": chosen, "stations": args.stations,
                                  "chord_points": args.chord_points, "root_margin": args.root_margin,
                                  "tip_cut": args.tip_cut, "blade_spacing_deviation_degrees": deviation,
                                  "blade_extent_mismatch_m": mismatch},
                   "blade_root_radius": table["blade_root_radius"], "blade_tip_radius": table["blade_tip_radius"],
                   "xi": table["xi"], "stations": table["stations"]}
        path = args.output_dir / f"{row_name}.json"
        path.write_text(json.dumps(payload, indent=1) + "\n")
        stations = table["stations"]
        print(f"{row_name}: {count} blades from solid '{solid}', r {table['blade_root_radius']:.4f}-{table['blade_tip_radius']:.4f} m, "
              f"chord {min(s['chord'] for s in stations):.4f}-{max(s['chord'] for s in stations):.4f} m, "
              f"max t/c {max(s['max_thickness_over_chord'] for s in stations):.3f} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
