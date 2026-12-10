"""Cases with several rigid bodies, e.g. the rows of a multi-row (counter-rotating) rotor.

A case lists ``bodies`` instead of the single ``geometry``/``omega``/``rotation_center``::

    "bodies": [
      {"name": "front", "geometry": {...analytic spec...} or "front_row.json" (.obj/.stl/.json file),
       "omega": [0, 0, 0.24], "rotation_center": [0, 0, 0],
       "translation_velocity": [0, 0, 0],        # optional, default 0
       "surface_edge": 0.018,                     # optional, default: the case surface_edge
       "transform": {"scale": 3.24,               # optional placement x' = R (s x) + t
                     "rotation": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
                     "translation": [0, 0, 0.2]}},
      {"name": "rear", ...}]

Every body is meshed on its own (at ``surface_edge / scale`` in its source units, so the placed
surface has the requested edge length), placed by its transform and appended to one surface mesh.
``mesh.metadata["bodies"]`` records each body's vertex/face range, rigid motion and generator
metadata. The immersed boundary moves the markers of every body with that body's own rigid motion
(all markers still form one coupled influence system) and reports per-body loads
(``body_force``/``body_torque``, torque about the body's own centre).

``omega``, ``rotation_center`` and ``translation_velocity`` are given in the placed (case) frame.
Bodies must not overlap or touch; every surface triangle belongs to exactly one body.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .ib import rotation_matrix

LEGACY_MOTION_KEYS = ("geometry", "omega", "rotation_center", "translation_velocity")


def has_bodies(spec):
    return isinstance(spec, dict) and spec.get("bodies") is not None


def _vector(value, name):
    out = np.asarray(value, dtype=float)
    if out.shape != (3,) or not np.isfinite(out).all():
        raise ValueError(f"{name} must contain three finite values")
    return out


def normalize_bodies(spec, base=None):
    """Validated copy of ``spec['bodies']``; relative geometry paths are resolved against ``base``."""
    bodies = spec.get("bodies")
    if not isinstance(bodies, list) or not bodies:
        raise ValueError("bodies must be a nonempty list of body mappings")
    clash = [key for key in LEGACY_MOTION_KEYS if spec.get(key) is not None]
    if clash:
        raise ValueError(f"a case with bodies must not also set {', '.join(clash)}; give them per body")
    result, names = [], set()
    for k, entry in enumerate(bodies):
        if not isinstance(entry, dict):
            raise ValueError(f"bodies[{k}] must be a mapping")
        body = dict(entry)
        name = str(body.get("name", f"body{k}"))
        if name in names:
            raise ValueError(f"duplicate body name {name!r}")
        names.add(name)
        body["name"] = name
        geometry = body.get("geometry")
        if isinstance(geometry, str):
            path = Path(geometry)
            if not path.is_absolute() and base is not None:
                path = (Path(base) / path).resolve()
            body["geometry"] = str(path)
        elif not isinstance(geometry, dict):
            raise ValueError(f"body {name!r} needs a geometry mapping or a surface file path")
        for key in ("omega", "rotation_center", "translation_velocity"):
            body[key] = _vector(body.get(key, (0., 0., 0.)), f"body {name!r} {key}").tolist()
        if "surface_edge" in body:
            edge = float(body["surface_edge"])
            if not math.isfinite(edge) or edge <= 0:
                raise ValueError(f"body {name!r} surface_edge must be positive and finite")
        transform = body.get("transform")
        if transform is not None:
            if not isinstance(transform, dict) or set(transform) - {"scale", "rotation", "translation"}:
                raise ValueError(f"body {name!r} transform accepts only scale, rotation and translation")
            scale = float(transform.get("scale", 1.))
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"body {name!r} transform scale must be positive and finite")
            rotation = np.asarray(transform.get("rotation", np.eye(3)), dtype=float)
            if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10) or np.linalg.det(rotation) < 0):
                raise ValueError(f"body {name!r} transform rotation must be a proper 3x3 rotation matrix")
            _vector(transform.get("translation", (0., 0., 0.)), f"body {name!r} transform translation")
        result.append(body)
    return result


def resolve_case_paths(spec, config_path):
    """Make the geometry paths of a case (single geometry or bodies) absolute, relative to the config."""
    base = Path(config_path).resolve().parent
    if has_bodies(spec):
        spec["bodies"] = normalize_bodies(spec, base)
    elif isinstance(spec.get("geometry"), str):
        path = Path(spec["geometry"])
        spec["geometry"] = str(path if path.is_absolute() else (base / path).resolve())
    return spec


def _mesh_body(body, case_edge):
    from ..geometry3d import SurfaceMesh, generate_surface, load_geometry
    edge = float(body.get("surface_edge", case_edge))
    transform = body.get("transform") or {}
    scale = float(transform.get("scale", 1.))
    geometry = body["geometry"]
    source_edge = edge / scale
    mesh = load_geometry(geometry, source_edge) if isinstance(geometry, str) else generate_surface(geometry, source_edge)
    if transform:
        rotation = np.asarray(transform.get("rotation", np.eye(3)), dtype=float)
        translation = np.asarray(transform.get("translation", (0., 0., 0.)), dtype=float)
        mesh = SurfaceMesh(mesh.vertices * scale, mesh.faces, mesh.metadata).transformed(rotation, translation)
    return mesh, edge


def build_bodies_mesh(spec):
    """One surface mesh holding every body; ``metadata['bodies']`` gives ranges and motions."""
    from ..geometry3d import SurfaceMesh
    bodies = normalize_bodies(spec)
    case_edge = float(spec["surface_edge"])
    if any('geometry_part' in body for body in bodies):
        if not all(isinstance(b['geometry'],str) and b.get('geometry_sha256') and b.get('geometry_part') for b in bodies):
            raise ValueError("Sampled exterior components require geometry, geometry_part and geometry_sha256")
        from .sampled_exterior import load_sampled_exterior
        return load_sampled_exterior(bodies,case_edge)
    vertices, faces, entries = [], [], []
    vertex_count = face_count = 0
    for body in bodies:
        mesh, edge = _mesh_body(body, case_edge)
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + vertex_count)
        generator = {key: value for key, value in mesh.metadata.items()
                     if isinstance(value, (str, int, float, bool)) or key in ("center", "axis")}
        entries.append({"name": body["name"], "vertex_start": vertex_count, "vertex_stop": vertex_count + len(mesh.vertices),
                        "face_start": face_count, "face_stop": face_count + len(mesh.faces),
                        "omega": body["omega"], "rotation_center": body["rotation_center"],
                        "translation_velocity": body["translation_velocity"], "surface_edge": edge,
                        "transform": body.get("transform"), "generator": generator,
                        "blades": generator.get("blades")})
        vertex_count += len(mesh.vertices)
        face_count += len(mesh.faces)
    metadata = {"type": "multi_body", "bodies": entries, "target_edge": case_edge,
                "zero_thickness": all(bool(e["generator"].get("zero_thickness", False)) for e in entries)}
    combined = SurfaceMesh(np.vstack(vertices), np.vstack(faces), metadata)
    _check_disjoint(combined)
    return combined


def _check_disjoint(mesh):
    """Bodies must not overlap or touch at t=0, and coaxial rows rotating at different rates must
    keep their swept annuli apart (axially or radially) for all times."""
    from scipy.spatial import cKDTree
    entries = mesh.metadata["bodies"]
    for a in range(len(entries)):
        pa = mesh.vertices[entries[a]["vertex_start"]:entries[a]["vertex_stop"]]
        tree = cKDTree(pa)
        for b in range(a + 1, len(entries)):
            pb = mesh.vertices[entries[b]["vertex_start"]:entries[b]["vertex_stop"]]
            gap = float(tree.query(pb, k=1)[0].min())
            edge = min(entries[a]["surface_edge"], entries[b]["surface_edge"])
            if gap < .5 * edge:
                raise ValueError(f"bodies {entries[a]['name']!r} and {entries[b]['name']!r} overlap or touch "
                                 f"(nearest marker gap {gap:.4g} < half the surface edge)")
            relative = np.asarray(entries[a]["omega"], dtype=float) - np.asarray(entries[b]["omega"], dtype=float)
            axis = _common_axis(entries[a], entries[b])
            if axis is None or not np.any(relative):
                continue
            ea, eb = _annulus(pa, axis, entries[a]["rotation_center"]), _annulus(pb, axis, entries[a]["rotation_center"])
            axial_gap = max(eb[0] - ea[1], ea[0] - eb[1])
            radial_gap = max(eb[2] - ea[3], ea[2] - eb[3])
            if max(axial_gap, radial_gap) < .5 * edge:
                raise ValueError(f"coaxial bodies {entries[a]['name']!r} and {entries[b]['name']!r} rotate relative to "
                                 "each other and their swept annuli overlap; separate them axially or radially")


def _common_axis(a, b):
    """Shared rotation axis of two bodies (unit vector), or None if they are not coaxial."""
    oa, ob = np.asarray(a["omega"], dtype=float), np.asarray(b["omega"], dtype=float)
    axes = [o / np.linalg.norm(o) for o in (oa, ob) if np.any(o)]
    if not axes:
        return None
    axis = axes[0]
    if any(np.linalg.norm(np.cross(axis, other)) > 1e-9 for other in axes[1:]):
        return None
    offset = np.asarray(b["rotation_center"], dtype=float) - np.asarray(a["rotation_center"], dtype=float)
    if np.linalg.norm(offset - np.dot(offset, axis) * axis) > 1e-9:
        return None
    return axis


def _annulus(points, axis, center):
    rel = np.asarray(points, dtype=float) - np.asarray(center, dtype=float)
    axial = rel @ axis
    radius = np.linalg.norm(rel - axial[:, None] * axis, axis=1)
    return float(axial.min()), float(axial.max()), float(radius.min()), float(radius.max())


def build_case_mesh(spec):
    """The case surface: the single geometry, or every body of a multi-body case."""
    from ..geometry3d import generate_surface, load_geometry
    if has_bodies(spec):
        return build_bodies_mesh(spec)
    geometry = spec["geometry"]
    return load_geometry(geometry, spec["surface_edge"]) if isinstance(geometry, str) else generate_surface(geometry, spec["surface_edge"])


def mesh_bodies(mesh):
    """Body entries of a multi-body surface, or None."""
    return getattr(mesh, "metadata", {}).get("bodies")


def submesh(mesh, indices):
    """Surface of the bodies ``indices`` (in that order) of a multi-body surface, with rebased
    ``metadata['bodies']`` ranges, e.g. for an immersed-boundary group with its own root."""
    from ..geometry3d import SurfaceMesh
    entries = mesh_bodies(mesh)
    vertices, faces, selected = [], [], []
    vertex_count = face_count = 0
    for index in indices:
        e = dict(entries[int(index)])
        v0, v1, f0, f1 = (int(e[key]) for key in ("vertex_start", "vertex_stop", "face_start", "face_stop"))
        vertices.append(mesh.vertices[v0:v1])
        faces.append(mesh.faces[f0:f1] - v0 + vertex_count)
        e.update(vertex_start=vertex_count, vertex_stop=vertex_count + v1 - v0, face_start=face_count, face_stop=face_count + f1 - f0)
        selected.append(e)
        vertex_count += v1 - v0
        face_count += f1 - f0
    metadata = dict(mesh.metadata,bodies=selected)
    if hasattr(mesh,'wall_marker_ids'):
        from .sampled_exterior import SampledExterior
        points, normals, areas, ids = [], [], [], []
        offset = 0
        for new,old in enumerate(indices):
            ii = np.flatnonzero(mesh.wall_marker_ids==int(old))
            points.append(mesh.wall_points[ii]); normals.append(mesh.wall_normals[ii]); areas.append(mesh.wall_areas[ii])
            ids.append(np.full(len(ii),new,dtype=np.int32))
            selected[new].update(marker_start=offset,marker_stop=offset+len(ii))
            offset+=len(ii)
        return SampledExterior(np.vstack(vertices),np.vstack(faces),metadata,np.vstack(points),np.vstack(normals),
                               np.concatenate(areas),np.concatenate(ids),None)
    return SurfaceMesh(np.vstack(vertices), np.vstack(faces), metadata)


def motion_list(mesh):
    """``bodies`` argument of the immersed boundary for a multi-body surface."""
    return [{key: e[key] for key in ("name", "omega", "rotation_center", "translation_velocity")} for e in mesh_bodies(mesh)]


def ib_motion_kwargs(spec, mesh, *, with_translation=True):
    """Constructor arguments of the immersed boundary describing the case's rigid motion."""
    entries = mesh_bodies(mesh)
    if has_bodies(spec):
        if not entries:
            raise ValueError("a multi-body case needs the surface built by build_bodies_mesh")
        return {"bodies": [{key: entry[key] for key in ("name", "omega", "rotation_center", "translation_velocity")}
                           for entry in entries]}
    kwargs = {"omega": spec.get("omega", (0., 0., 0.)), "rotation_center": spec.get("rotation_center")}
    if with_translation:
        kwargs["translation_velocity"] = spec.get("translation_velocity", (0., 0., 0.))
    return kwargs


def swept_box(points, omega, center):
    """Axis-aligned box swept by ``points`` rotating about ``center`` with ``omega`` (stationary if 0)."""
    points = np.asarray(points, dtype=float)
    omega = np.asarray(omega, dtype=float)
    if not np.any(omega):
        return points.min(axis=0), points.max(axis=0)
    axis = omega / np.linalg.norm(omega)
    center = np.asarray(center, dtype=float)
    rel = points - center
    axial = (rel @ axis)[:, None] * axis
    radius = np.linalg.norm(rel - axial, axis=1)
    reach = np.sqrt(np.clip(1 - axis * axis, 0., 1.))
    lo = center + np.min(axial - radius[:, None] * reach[None, :], axis=0)
    hi = center + np.max(axial + radius[:, None] * reach[None, :], axis=0)
    return lo, hi


def swept_bounds(mesh):
    """Union of every body's swept box (multi-body surfaces only)."""
    entries = mesh_bodies(mesh)
    boxes = [swept_box(mesh.vertices[e["vertex_start"]:e["vertex_stop"]], e["omega"], e["rotation_center"])
             for e in entries]
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def translating(mesh):
    return any(np.any(np.asarray(e["translation_velocity"], dtype=float)) for e in mesh_bodies(mesh) or ())


def signature(mesh):
    """Motion part of a run's boundary signature (restart guard) for a multi-body surface."""
    return [{key: e[key] for key in ("name", "vertex_start", "vertex_stop", "omega", "rotation_center",
                                     "translation_velocity")} for e in mesh_bodies(mesh)]


def write_bodies_json(path, mesh):
    """Vertex ranges and motions of the stored surface (renderers and post-processing read it)."""
    payload = {"schema": "pycartcaas.core3d.bodies.v1", "bodies": mesh_bodies(mesh),
               "surface_vertices": int(len(mesh.vertices)), "surface_faces": int(len(mesh.faces))}
    Path(path).write_text(json.dumps(payload, indent=2, default=float))


def read_bodies_json(directory):
    path = Path(directory) / "bodies.json"
    return json.loads(path.read_text())["bodies"] if path.exists() else None


def pose_vertices(vertices, entries, time):
    """Vertices of every body at ``time`` (rigid rotation about its centre plus translation)."""
    vertices = np.asarray(vertices, dtype=float)
    posed = vertices.copy()
    for e in entries:
        start, stop = int(e["vertex_start"]), int(e["vertex_stop"])
        omega = np.asarray(e["omega"], dtype=float)
        center = np.asarray(e["rotation_center"], dtype=float)
        translation = np.asarray(e["translation_velocity"], dtype=float)
        posed[start:stop] = (vertices[start:stop] - center) @ rotation_matrix(omega, time).T + center + translation * time
    return posed


def vertex_poser(directory, case, mesh):
    """Callable ``time -> posed vertices`` for a stored multi-body run surface, or None."""
    if not has_bodies(case):
        return None
    entries = read_bodies_json(directory) or mesh_bodies(mesh)
    if not entries or int(entries[-1]["vertex_stop"]) != len(mesh.vertices):
        raise ValueError("the stored multi-body surface does not match bodies.json")
    return lambda time: pose_vertices(mesh.vertices, entries, time)


def rotor_rows(mesh):
    """Per-body rotation summary: blades, |omega|, blade-passing frequency and swept tip radius."""
    rows = []
    for e in mesh_bodies(mesh) or ():
        omega = np.asarray(e["omega"], dtype=float)
        speed = float(np.linalg.norm(omega))
        points = mesh.vertices[e["vertex_start"]:e["vertex_stop"]]
        if speed:
            axis = omega / speed
            rel = points - np.asarray(e["rotation_center"], dtype=float)
            radius = float(np.linalg.norm(rel - (rel @ axis)[:, None] * axis, axis=1).max())
        else:
            radius = None
        blades = e.get("blades")
        rows.append({"name": e["name"], "blades": blades, "omega_norm": speed,
                     "omega_sign_along_first_axis": None,
                     "blade_passing_frequency": (blades * speed / (2 * math.pi)) if blades and speed else None,
                     "tip_radius": radius})
    if rows and rows[0]["omega_norm"]:
        first = np.asarray(mesh_bodies(mesh)[0]["omega"], dtype=float)
        first /= np.linalg.norm(first)
        for row, e in zip(rows, mesh_bodies(mesh)):
            row["omega_sign_along_first_axis"] = float(np.sign(np.dot(np.asarray(e["omega"], dtype=float), first)))
    return rows


def dominant_blade_rate(entries):
    """(blades, |omega|) of the body with the highest blade-passing frequency (frame sampling checks)."""
    best = (3, 0.)
    for e in entries or ():
        speed = float(np.linalg.norm(np.asarray(e["omega"], dtype=float)))
        blades = int(e.get("blades") or 1)
        if blades * speed > best[0] * best[1]:
            best = (blades, speed)
    return best


def body_load_header(names):
    columns = ["step", "time"]
    for name in names:
        columns += [f"{name}_{c}" for c in ("fx", "fy", "fz", "tx", "ty", "tz")]
    return ",".join(columns)


def body_load_row(iteration, time, diagnostic, count):
    """One body-load history row; zeros before the first measured step."""
    forces = diagnostic.get("body_force") or [[0., 0., 0.]] * count
    torques = diagnostic.get("body_torque") or [[0., 0., 0.]] * count
    row = [float(iteration), float(time)]
    for f, t in zip(forces, torques):
        row += [float(v) for v in f] + [float(v) for v in t]
    return row


__all__ = ["has_bodies", "normalize_bodies", "resolve_case_paths", "build_bodies_mesh", "build_case_mesh",
           "mesh_bodies", "submesh", "motion_list", "ib_motion_kwargs", "swept_box", "swept_bounds", "translating", "signature",
           "write_bodies_json", "read_bodies_json", "pose_vertices", "vertex_poser", "rotor_rows",
           "dominant_blade_rate", "body_load_header", "body_load_row"]
