"""Mean camber (mid) surfaces of rotor blades, and blade rows meshed from them.

``extract_camber_table`` turns one closed blade surface (a triangulated solid with thickness,
e.g. from an STL) into a table of camber lines: the blade is cut by cylinders ``r = const``
about the rotation axis, every cut is chained into one closed section in the unwrapped
``(axial, r*theta)`` plane, the leading/trailing edges are the section's two farthest points,
both sides are resampled at the same chord fractions and averaged. Cylindrical cuts keep the
section of a swept, twisted blade intact.

``camber_row_surface`` (geometry type ``"camber_row"``) meshes such a table as zero-thickness
surfaces at a target edge ``h`` for every blade of a row: rows of the interpolated camber surface
about h*sqrt(3)/2 apart carry a hexagonal (staggered) marker lattice built on the 3-D surface
(nearest neighbours about h apart), joined by strip triangulation; the blade is then repeated
around the axis.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------------------------
# Surface input
# ---------------------------------------------------------------------------------------------

def weld(points, faces=None, *, decimals=10):
    """Merge coincident vertices; returns (vertices, faces)."""
    points = np.asarray(points, dtype=float)
    if faces is None:
        faces = np.arange(len(points)).reshape(-1, 3)
    scale = max(float(np.ptp(points, axis=0).max()), 1e-12)
    _, first, inverse = np.unique(np.round(points / scale, decimals), axis=0, return_index=True, return_inverse=True)
    vertices = points[first]
    faces = inverse.reshape(-1)[np.asarray(faces)]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return vertices, faces[keep]


def stl_solids(path):
    """``{name: (vertices, faces)}`` of an STL file; an ASCII file may hold several named solids."""
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
    if len(data) == 84 + 50 * count:
        dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
        triangles = np.frombuffer(data, dtype=dtype, count=count, offset=84)["vertices"].astype(float)
        return {"binary": weld(triangles.reshape(-1, 3))}
    solids = {}
    for name, body in re.findall(rb"^\s*solid\s*(\S*)(.*?)^\s*endsolid", data, re.M | re.S):
        values = np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", body), dtype="S32").astype(float)
        if len(values) % 3:
            raise ValueError("invalid STL triangle records")
        key = name.decode() or f"solid{len(solids)}"
        if key in solids:
            raise ValueError(f"duplicate STL solid name {key!r}")
        solids[key] = weld(values)
    if not solids:
        raise ValueError("no STL solid found")
    return solids


def connected_components(vertices, faces):
    """Split a surface into connected pieces; returns a list of (vertices, faces)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as components
    n = len(vertices)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    count, label = components(coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n)), directed=False)
    pieces = []
    for c in range(count):
        keep = label[faces[:, 0]] == c
        used, inverse = np.unique(faces[keep], return_inverse=True)
        pieces.append((vertices[used], inverse.reshape(-1, 3)))
    return pieces


# ---------------------------------------------------------------------------------------------
# Camber extraction
# ---------------------------------------------------------------------------------------------

def _frame(vertices, axis, center):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    rel = np.asarray(vertices, dtype=float) - np.asarray(center, dtype=float)
    radial = rel.mean(axis=0) - np.dot(rel.mean(axis=0), axis) * axis
    if np.linalg.norm(radial) < 1e-12:
        raise ValueError("the blade centroid lies on the rotation axis; cannot fix its azimuth")
    e1 = radial / np.linalg.norm(radial)
    return axis, e1, np.cross(axis, e1)


def _cylinder_section(vertices, faces, radius_of_vertex, r0):
    """Longest closed loop of the cut r = r0 (points in Cartesian space), number of loops, closed flag."""
    f = radius_of_vertex - r0
    edges = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1)
    cross = (f[edges[..., 0]] < 0) != (f[edges[..., 1]] < 0)
    keep = cross.sum(axis=1) == 2
    neighbours = {}
    for e, c in zip(edges[keep], cross[keep]):
        a, b = (tuple(sorted(pair)) for pair in e[c])
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    if not neighbours:
        return None, 0, False
    loops, seen = [], set()
    for start in neighbours:
        if start in seen:
            continue
        loop, previous, current, closed = [start], None, start, False
        seen.add(start)
        while True:
            following = [k for k in neighbours[current] if k != previous]
            if not following:
                break
            if following[0] == start:
                closed = True
                break
            if following[0] in seen:
                break
            previous, current = current, following[0]
            loop.append(current)
            seen.add(current)
        loops.append((closed, loop))
    closed, loop = max(loops, key=lambda item: len(item[1]))
    e = np.array(loop)
    t = (f[e[:, 0]] / (f[e[:, 0]] - f[e[:, 1]]))[:, None]
    points = vertices[e[:, 0]] + t * (vertices[e[:, 1]] - vertices[e[:, 0]])
    return points, len(loops), closed


def _section_camber(points2d, xi):
    """Camber line of one closed section in the developed (axial, r*theta) plane."""
    distance = np.linalg.norm(points2d[:, None, :] - points2d[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(distance), distance.shape)
    le, te = (i, j) if points2d[i, 0] <= points2d[j, 0] else (j, i)   # leading edge: smaller axial coordinate
    chord_vector = points2d[te] - points2d[le]
    chord = float(np.linalg.norm(chord_vector))
    ex = chord_vector / chord
    ey = np.array([-ex[1], ex[0]])
    n = len(points2d)
    sides = ([(le + k) % n for k in range(((te - le) % n) + 1)],
             [(le - k) % n for k in range(((le - te) % n) + 1)])
    offsets = []
    for side in sides:
        q = points2d[side] - points2d[le]
        u, v = q @ ex / chord, q @ ey
        order = np.argsort(u, kind="stable")
        offsets.append(np.interp(xi, u[order], v[order]))
    mean = .5 * (offsets[0] + offsets[1])
    thickness = np.abs(offsets[0] - offsets[1])
    camber = points2d[le] + np.outer(xi * chord, ex) + np.outer(mean, ey)
    return camber, chord, thickness / chord, mean / chord, math.degrees(math.atan2(ex[1], ex[0]))


def extract_camber_table(vertices, faces, axis, center=(0., 0., 0.), *, stations=41, chord_points=41,
                         root_margin=.02, tip_cut=.995):
    """Camber lines of one closed blade at ``stations`` radii between the root and ``tip_cut`` x tip radius.

    Returns a JSON-ready dictionary: the cylindrical frame (axis, centre, e1 = the blade's mean
    azimuth), the radii, the chord fractions and per station the camber line as axial coordinate
    and azimuth theta (radians, about e1 towards e2 = axis x e1), plus section statistics.
    """
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces)
    axis, e1, e2 = _frame(vertices, axis, center)
    rel = vertices - np.asarray(center, dtype=float)
    axial = rel @ axis
    radial = rel - axial[:, None] * axis
    radius = np.linalg.norm(radial, axis=1)
    r_root, r_tip = float(radius.min()), float(radius.max())
    if not 0 <= root_margin < .5 or not .5 < tip_cut <= 1:
        raise ValueError("root_margin must be in [0, .5) and tip_cut in (.5, 1]")
    lo, hi = r_root + root_margin * (r_tip - r_root), tip_cut * r_tip
    if hi <= lo:
        raise ValueError("no blade span left between the root margin and the tip cut")
    # Cosine clustering resolves the root junction and the rounded tip.
    radii = lo + (hi - lo) * .5 * (1 - np.cos(np.linspace(0., math.pi, int(stations))))
    xi = .5 * (1 - np.cos(np.linspace(0., math.pi, int(chord_points))))
    rows = []
    for r0 in radii:
        points, loops, closed = _cylinder_section(vertices, faces, radius, r0)
        if points is None or not closed:
            raise ValueError(f"the blade surface has no closed section at r={r0:.6g}; is it watertight there?")
        prel = points - np.asarray(center, dtype=float)
        theta = np.arctan2(prel @ e2, prel @ e1)
        if np.ptp(theta) > math.pi:
            raise ValueError("a blade section spans more than half a revolution")
        camber, chord, t_over_c, camber_over_c, stagger = _section_camber(np.column_stack((prel @ axis, r0 * theta)), xi)
        rows.append({"r": float(r0), "axial": camber[:, 0].tolist(), "theta": (camber[:, 1] / r0).tolist(),
                     "chord": chord, "max_thickness_over_chord": float(t_over_c.max()),
                     "max_camber_over_chord": float(np.abs(camber_over_c).max()),
                     "stagger_degrees_from_axis": stagger, "section_loops": int(loops), "section_points": int(len(points))})
    return {"axis": axis.tolist(), "center": list(map(float, center)), "frame_e1": e1.tolist(),
            "blade_root_radius": r_root, "blade_tip_radius": r_tip, "xi": xi.tolist(), "stations": rows}


# ---------------------------------------------------------------------------------------------
# Meshing a camber table
# ---------------------------------------------------------------------------------------------

def _station_arrays(spec):
    stations = spec["stations"]
    if len(stations) < 2:
        raise ValueError("a camber table needs at least two stations")
    radius = np.array([s["r"] for s in stations], dtype=float)
    axial = np.array([s["axial"] for s in stations], dtype=float)
    theta = np.array([s["theta"] for s in stations], dtype=float)
    if axial.shape != theta.shape or axial.ndim != 2 or axial.shape[1] < 3 or np.any(np.diff(radius) <= 0):
        raise ValueError("camber stations need increasing radii and equal-length axial/theta lines")
    if not (np.isfinite(radius).all() and np.isfinite(axial).all() and np.isfinite(theta).all()) or radius.min() <= 0:
        raise ValueError("camber stations must be finite with positive radii")
    return radius, axial, theta


def _staggered_positions(previous, curve, s, h, rim=.65, fill=1.5):
    """Arc-length positions of one lattice row on its camber line.

    The leading- and trailing-edge points are always kept. Interior points are the projections
    onto this row of the midpoints between neighbouring points of the previous row, so the rows
    form a hexagonal lattice on the actual 3-D surface (a stagger measured from each row's leading
    edge would be undone by sweep). Points closer than ``rim*h`` to a rim or to the previous kept
    point are dropped, gaps longer than ``fill*h`` are subdivided evenly.
    """
    chord = s[-1]
    if previous is None:
        candidates = np.linspace(0., chord, max(1, int(round(chord / h))) + 1)[1:-1]
    else:
        from scipy.spatial import cKDTree
        _, nearest = cKDTree(curve).query(.5 * (previous[:-1] + previous[1:]))
        candidates = np.sort(s[nearest])
    kept = [0.]
    for value in candidates:
        if value - kept[-1] >= rim * h and chord - value >= rim * h:
            kept.append(float(value))
    kept.append(float(chord))
    positions = [0.]
    for a, b in zip(kept[:-1], kept[1:]):
        parts = max(1, int(round((b - a) / h))) if b - a > fill * h else 1
        positions.extend(a + (b - a) * np.arange(1, parts + 1) / parts)
    return np.asarray(positions)


def rows_by_min_separation(curves, h):
    """Re-space a dense family of row curves so that neighbouring rows are ``h*sqrt(3)/2`` apart at
    their CLOSEST point (2nd percentile of the curve-to-curve distance), not at mid-chord: on a
    twisted, swept blade rows spaced at mid-chord come closer elsewhere along the chord."""
    from scipy.spatial import cKDTree
    gaps = [np.percentile(cKDTree(b).query(a)[0][5:-5], 2) for a, b in zip(curves[:-1], curves[1:])]
    metric = np.concatenate(([0.], np.cumsum(gaps)))
    count = max(2, int(math.ceil(metric[-1] / (h * math.sqrt(3) / 2))) + 1)
    target = np.linspace(0., metric[-1], count)
    k = np.clip(np.searchsorted(metric, target, side="right") - 1, 0, len(metric) - 2)
    w = ((target - metric[k]) / (metric[k + 1] - metric[k]))[:, None, None]
    rows = (1 - w) * curves[k] + w * curves[k + 1]
    arc = np.concatenate([np.zeros((count, 1)), np.cumsum(np.linalg.norm(np.diff(rows, axis=1), axis=2), axis=1)], axis=1)
    return rows, arc


def staggered_row_lattice(curves, arc, h):
    """Triangulated lattice on a family of row curves (rows about h*sqrt(3)/2 apart).

    ``curves[i]`` holds densely sampled 3-D points of row i from the leading to the trailing edge,
    ``arc[i]`` their cumulative arc length. Interior markers form a hexagonal lattice with nearest
    neighbours about h apart: markers closer than the delta-kernel spacing make the immersed-
    boundary influence matrix much stiffer (several times more PCG iterations). Consecutive rows are
    joined by a strip triangulation that always takes the shorter 3-D diagonal.
    """
    points, rows, previous = [], [], None
    for curve, s in zip(curves, arc):
        positions = _staggered_positions(previous, curve, s, h)
        row = np.column_stack([np.interp(positions, s, curve[:, c]) for c in range(3)])
        rows.append(np.arange(len(points), len(points) + len(row)))
        points.extend(row)
        previous = row
    points = np.asarray(points, dtype=float)
    faces = []
    for a, b in zip(rows[:-1], rows[1:]):
        i = j = 0
        while i < len(a) - 1 or j < len(b) - 1:
            if i == len(a) - 1:
                faces.append((a[i], b[j], b[j + 1])); j += 1
            elif j == len(b) - 1:
                faces.append((a[i], b[j], a[i + 1])); i += 1
            elif np.linalg.norm(points[a[i + 1]] - points[b[j]]) < np.linalg.norm(points[a[i]] - points[b[j + 1]]):
                faces.append((a[i], b[j], a[i + 1])); i += 1
            else:
                faces.append((a[i], b[j], b[j + 1])); j += 1
    # Rows run root -> tip and every row leading -> trailing edge: both triangle types of the strip
    # have the same orientation, so the surface is consistently oriented.
    return points, np.asarray(faces, dtype=np.int64)


def camber_row_surface(spec, h):
    """Zero-thickness camber surfaces of every blade of a row, meshed at edge ``h``.

    ``spec``: ``{"type": "camber_row", "blades": N, "axis": [...], "center": [...], "frame_e1": [...],
    "stations": [{"r": r, "axial": [...], "theta": [...]}, ...], "azimuth_degrees": 0}`` (the output of
    ``extract_camber_table`` plus the blade count). Blade k is the table rotated by 2*pi*k/N.
    """
    from . import SurfaceMesh
    blades = int(spec.get("blades", 1))
    if blades < 1:
        raise ValueError("camber_row needs blades >= 1")
    axis = np.asarray(spec["axis"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    center = np.asarray(spec.get("center", (0., 0., 0.)), dtype=float)
    e1 = np.asarray(spec["frame_e1"], dtype=float)
    e1 = e1 - np.dot(e1, axis) * axis
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    radius, axial, theta = _station_arrays(spec)

    def cartesian(a, th, r):
        return (center + a[..., None] * axis + (r * np.cos(th))[..., None] * e1 + (r * np.sin(th))[..., None] * e2)

    # Arc-length parametrisation of every camber line (lambda in [0, 1]).
    lam = np.linspace(0., 1., 401)
    a_lam, t_lam = [], []
    for k in range(len(radius)):
        line = cartesian(axial[k], theta[k], radius[k])
        s = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
        a_lam.append(np.interp(lam * s[-1], s, axial[k]))
        t_lam.append(np.interp(lam * s[-1], s, theta[k]))
    a_lam, t_lam = np.array(a_lam), np.array(t_lam)
    middle = cartesian(a_lam[:, 200], t_lam[:, 200], radius)
    span = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))))
    # Dense rows (camber lines interpolated between neighbouring stations in cylindrical coordinates),
    # re-spaced so that neighbouring lattice rows are h*sqrt(3)/2 apart at their closest point.
    dense = max(400, 4 * int(math.ceil(span[-1] / (h * math.sqrt(3) / 2))) + 1)
    us = np.linspace(0., span[-1], dense)
    k = np.clip(np.searchsorted(span, us, side="right") - 1, 0, len(span) - 2)
    w = ((us - span[k]) / (span[k + 1] - span[k]))[:, None]
    a_rows = (1 - w) * a_lam[k] + w * a_lam[k + 1]
    t_rows = (1 - w) * t_lam[k] + w * t_lam[k + 1]
    r_rows = ((1 - w[:, 0]) * radius[k] + w[:, 0] * radius[k + 1])[:, None] * np.ones_like(a_rows)
    curves, arc = rows_by_min_separation(cartesian(a_rows, t_rows, r_rows), h)
    blade, faces = staggered_row_lattice(curves, arc, h)
    rel = blade - center
    a = rel @ axis
    radial = rel - a[:, None] * axis
    r = np.linalg.norm(radial, axis=1)
    th = np.arctan2(radial @ e2, radial @ e1)
    offset = math.radians(float(spec.get("azimuth_degrees", 0.)))
    all_vertices, all_faces = [], []
    for b in range(blades):
        all_vertices.append(cartesian(a, th + offset + 2 * math.pi * b / blades, r))
        all_faces.append(faces + b * len(blade))
    metadata = {"type": "camber_row", "blades": blades, "target_edge": float(h), "zero_thickness": True, "shaft": False,
                "center": center.tolist(), "axis": axis.tolist(), "root_radius": float(radius[0]),
                "tip_radius": float(radius[-1]), "radius": float(radius[-1]),
                "mesher": "staggered_row_lattice_on_camber_table"}
    for key in ("name", "units", "source_name"):
        if isinstance(spec.get(key), str):
            metadata[key] = spec[key]
    return SurfaceMesh(np.vstack(all_vertices), np.vstack(all_faces), metadata)


__all__ = ["weld", "stl_solids", "connected_components", "extract_camber_table", "rows_by_min_separation",
           "staggered_row_lattice", "camber_row_surface"]
