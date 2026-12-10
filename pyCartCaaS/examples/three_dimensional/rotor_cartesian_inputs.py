"""Load the prepared R/256 blade geometry and reconstruct the original 11+9 mesh."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.mesh import physical_axes, wall_config, wall_ib_spacing
from pycartcaas.core3d.sampled_exterior import SampledExterior


def case_inputs(manifest_path):
    manifest_path = Path(manifest_path)
    root = manifest_path.resolve().parent
    inputs = json.loads(manifest_path.read_text())
    spec = json.loads((root / inputs["case"]).read_text())
    mesh_file = (root / inputs["parent_case"] if "parent_case" in inputs else
                 Path(__file__).parent / "configs/cror_11x9/cror_11x9_ns_h128_t30_8gpu_les_wale.json")
    parent = json.loads(json.loads(mesh_file.read_text())["config"]["mesh"])
    parent["h"] = 1 / 128
    excluded = {"mesh", "nx", "ny", "nz", "length_x", "length_y", "length_z", "origin",
                "pml_cells", "boundary_condition", "wall_refinement"}
    opts = {k: v for k, v in spec["config"].items() if k not in excluded}
    refinement = dict(ratio=2, axes="xyz", padding=3, transition=6, regions=inputs["swept_bounds_R"])
    cfg = wall_config(replace(CaseConfig3D.with_mesh(parent, 40, **opts), wall_refinement=refinement))
    if [cfg.nx, cfg.ny, cfg.nz] != inputs["shape_xyz"]:
        raise ValueError("Reconstructed Cartesian shape differs from the input manifest")

    vertices, faces, rows, bodies, hashes = [], [], [], [], {}
    rotors = spec["bodies"][:2]
    if len(rotors) != 2 or set(inputs["rows"]) != {body["name"] for body in rotors}:
        raise ValueError("The manifest rows must match the first two named bodies in the case")
    for body in rotors:
        name = body["name"]
        row = inputs["rows"][name]
        path = root / row["markers"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["markers_sha256"]:
            raise ValueError(f"Marker SHA-256 mismatch for {name}: {path}")
        hashes[name] = digest
        with np.load(path, allow_pickle=False) as data:
            points, normals, areas = (data[k] for k in ("points", "normals", "areas"))
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or normals.shape != points.shape or areas.shape != (len(points),)
                or not all(np.isfinite(a).all() for a in (points, normals, areas))
                or not (areas > 0).all()):
            raise ValueError(f"Invalid oriented quadrature arrays for {name}")
        rows.append((points, normals, areas))
        stl = root / row["stl"]
        with stl.open("rb") as stream:
            stream.seek(80)
            count, = struct.unpack("<I", stream.read(4))
        if count < 1 or stl.stat().st_size < 84 + 50 * count:
            raise ValueError(f"Invalid binary STL triangle count for {name}: {stl}")
        with np.load(root / row["skin"], allow_pickle=False) as skin:
            all_faces, all_vertices = skin["faces"], skin["vertices"]
            if (all_faces.ndim != 2 or all_faces.shape[1] != 3 or len(all_faces) < count
                    or not np.issubdtype(all_faces.dtype, np.integer)
                    or all_vertices.ndim != 2 or all_vertices.shape[1] != 3):
                raise ValueError(f"Skin does not contain the expected blade triangles for {name}")
            ids, inverse = np.unique(all_faces[:count], return_inverse=True)
            if ids[0] < 0 or ids[-1] >= len(all_vertices):
                raise ValueError(f"Out-of-range vertex index in {name}")
            v = all_vertices[ids]
        v0, f0 = sum(map(len, vertices)), sum(map(len, faces))
        vertices.append(v)
        faces.append(v0 + inverse.reshape(-1, 3))
        bodies.append(dict(name=name, omega=body["omega"], rotation_center=body["rotation_center"],
                           translation_velocity=[0., 0., 0.], vertex_start=v0, vertex_stop=v0+len(v),
                           face_start=f0, face_stop=f0+count))
    points, normals, areas = (np.concatenate(parts) for parts in zip(*rows))
    ids = np.repeat(np.arange(2), [len(row[0]) for row in rows])
    mesh = SampledExterior(np.vstack(vertices), np.vstack(faces), dict(bodies=bodies),
                           points, normals, areas, ids, None)
    return cfg, physical_axes(cfg), tuple(wall_ib_spacing(cfg)), mesh, spec, hashes
