"""Reproduce editable geometry inputs, meshes, previews and import audit.

Run from pyCartCaaS: ``python -m pycartcaas.geometry3d.gallery``.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from . import generate_surface, load_geometry, plot_mesh, save_mesh


def _report(mesh):
    report = mesh.quality_report()
    nearest = cKDTree(mesh.vertices).query(mesh.vertices, k=2)[0][:, 1]
    _, _, area = mesh.vertex_quadrature()
    report["marker_nearest_neighbor_min"] = float(nearest.min())
    report["marker_nearest_neighbor_mean"] = float(nearest.mean())
    report["marker_nearest_neighbor_max"] = float(nearest.max())
    report["marker_nearest_neighbor_cv"] = float(nearest.std() / nearest.mean())
    report["quadrature_area_min"] = float(area.min())
    report["quadrature_area_mean"] = float(area.mean())
    report["quadrature_area_max"] = float(area.max())
    report["notes"] = (
        "Requested edge size is approximate. Icosahedral sphere levels are discrete; "
        "sharp corners and open rims constrain local sizes. IB conditioning should "
        "use actual marker spacing and quadrature areas. Mesh-quality evidence alone "
        "does not establish spatial convergence of an immersed-boundary simulation."
    )
    return report


def build_gallery(output, target_edge=.1):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    specs = {
        "sphere": {"type": "sphere", "radius": .5, "center": [0, 0, 0]},
        "car": {"type": "car", "length": 2., "width": .8, "height": .7, "center": [0, 0, 0]},
        "flat_rotor": {"type": "rotor", "blades": 3, "radius": 1., "root_radius": .2,
                       "chord": .35, "pitch_degrees": 18, "camber": 0., "axis": [0, 0, 1]},
        "cambered_rotor": {"type": "rotor", "blades": 3, "radius": 1., "root_radius": .2,
                           "chord": .35, "pitch_degrees": 18, "camber": .03,
                           "camber_position": .4, "axis": [0, 0, 1]},
    }
    reports = {}
    for name, spec in specs.items():
        (output / f"{name}.geometry.json").write_text(json.dumps(dict(spec, target_edge=target_edge), indent=2))
        mesh = generate_surface(spec, target_edge)
        save_mesh(mesh, output / f"{name}.obj")
        save_mesh(mesh, output / f"{name}.stl")
        save_mesh(mesh, output / f"{name}.vtk")
        plot_mesh(mesh, output / f"{name}.png")
        reports[name] = _report(mesh)
    coarse = generate_surface(specs["car"], .3)
    coarse_file = save_mesh(coarse, output / "import_car_coarse.obj")
    imported = load_geometry(coarse_file, target_edge)
    save_mesh(imported, output / "import_car_remeshed.obj")
    save_mesh(imported, output / "import_car_remeshed.stl")
    plot_mesh(imported, output / "import_car_remeshed.png")
    reports["import_car_coarse"] = _report(coarse)
    reports["import_car_remeshed"] = _report(imported)
    reports["import_pipeline"] = {"input": str(coarse_file), "requested_edge": target_edge,
                                  "output": str(output / "import_car_remeshed.obj"),
                                  "algorithm": "conforming split / link-safe collapse / edge flip / tangent relaxation / input-surface projection"}
    (output / "mesh_quality.json").write_text(json.dumps(reports, indent=2))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/three_dimensional/geometry_gallery"))
    parser.add_argument("--target-edge", type=float, default=.1)
    args = parser.parse_args()
    results = build_gallery(args.output, args.target_edge)
    print(json.dumps({name: {k: result[k] for k in ("vertices", "triangles", "closed", "edge_cv")}
                      for name, result in results.items() if "triangles" in result}, indent=2))
