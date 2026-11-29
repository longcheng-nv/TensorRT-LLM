"""CLI: python -m pycartcaas.geometry3d geometry.json --target-edge 0.1 -o mesh.obj."""
import argparse
import json
from pathlib import Path
from . import load_geometry, plot_mesh, save_mesh

parser = argparse.ArgumentParser(description="Generate a near-uniform triangular surface mesh from JSON, OBJ or STL")
parser.add_argument("geometry", type=Path)
parser.add_argument("--target-edge", type=float, default=None)
parser.add_argument("-o", "--output", type=Path, required=True)
parser.add_argument("--plot", type=Path)
parser.add_argument("--report", type=Path)
args = parser.parse_args()
mesh = load_geometry(args.geometry, args.target_edge)
save_mesh(mesh, args.output)
if args.plot:
    plot_mesh(mesh, args.plot)
report = mesh.quality_report()
if args.report:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
