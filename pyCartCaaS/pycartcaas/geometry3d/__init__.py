"""Self-contained, approximately isotropic triangular surface meshing.

Only NumPy/SciPy are used.  Analytic JSON descriptions and polygonal OBJ/STL
surfaces use the same public mesh object.  The remesher performs conforming
edge splitting, link-safe coarsening, quality improving edge flips and
tangential relaxation followed by projection to the input surface.  Sharp
edges and open boundaries are retained.  Quality is measured, never assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
from typing import Callable

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree


def _edges(faces):
    raw = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.unique(np.sort(raw, axis=1), axis=0)


def _triangle_quality(vertices, faces):
    t = vertices[faces]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    denominator = sum(np.sum((t[:, i] - t[:, (i + 1) % 3]) ** 2, axis=1) for i in range(3))
    return 2 * np.sqrt(3) * np.linalg.norm(cross, axis=1) / denominator


@dataclass
class SurfaceMesh:
    """Oriented triangles; coordinates are Cartesian ``(x,y,z)``.

    ``normals/areas/centroids`` are face quantities. ``vertex_quadrature``
    provides one marker per vertex with lumped area, usually preferable to
    face centroids for an immersed-boundary kernel with mesh spacing h.
    """

    vertices: np.ndarray
    faces: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or len(self.vertices) < 3:
            raise ValueError("vertices must have shape (N>=3,3)")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or len(self.faces) == 0:
            raise ValueError("faces must have shape (M>=1,3)")
        if not np.isfinite(self.vertices).all():
            raise ValueError("surface coordinates must be finite")
        if self.faces.min() < 0 or self.faces.max() >= len(self.vertices):
            raise ValueError("face vertex index is out of bounds")
        if np.any(self.areas <= np.finfo(float).eps * max(np.ptp(self.vertices, axis=0).max(), 1e-10) ** 2):
            raise ValueError("surface contains degenerate triangles")
        self.metadata = dict(self.metadata)

    @property
    def centroids(self):
        return self.vertices[self.faces].mean(axis=1)

    @property
    def areas(self):
        t = self.vertices[self.faces]
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)

    @property
    def normals(self):
        t = self.vertices[self.faces]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        return n / np.linalg.norm(n, axis=1)[:, None]

    @property
    def edges(self):
        return _edges(self.faces)

    def vertex_quadrature(self):
        area = np.zeros(len(self.vertices))
        normal = np.zeros_like(self.vertices)
        face_area, face_normal = self.areas, self.normals
        for i in range(3):
            np.add.at(area, self.faces[:, i], face_area / 3)
            np.add.at(normal, self.faces[:, i], face_normal * face_area[:, None])
        length = np.linalg.norm(normal, axis=1)
        if np.any(length <= 1e-15) or np.any(area <= 0):
            raise ValueError("undefined nodal normal or unused vertex; check surface orientation/topology")
        return self.vertices.copy(), normal / length[:, None], area

    def transformed(self, rotation=None, translation=None):
        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        translation = np.zeros(3) if translation is None else np.asarray(translation, dtype=float)
        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("rotation must be 3x3 and translation must have length 3")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10) or np.linalg.det(rotation) < 0:
            raise ValueError("rotation must be a proper orthogonal matrix")
        return SurfaceMesh(self.vertices @ rotation.T + translation, self.faces.copy(), self.metadata.copy())

    def quality_report(self):
        raw = np.concatenate((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]))
        edges, inv, count = np.unique(np.sort(raw, axis=1), axis=0, return_inverse=True, return_counts=True)
        length = np.linalg.norm(self.vertices[edges[:, 0]] - self.vertices[edges[:, 1]], axis=1)
        q = _triangle_quality(self.vertices, self.faces)
        # Two incident faces must traverse every interior edge oppositely.
        sign = np.where(raw[:, 0] < raw[:, 1], 1, -1)
        signed = np.bincount(inv, weights=sign, minlength=len(edges))
        area = self.areas
        adjacency = [[] for _ in self.vertices]
        for a, b in edges:
            adjacency[a].append(b)
            adjacency[b].append(a)
        unseen = set(np.unique(self.faces).tolist())
        components = 0
        while unseen:
            stack = [unseen.pop()]
            components += 1
            while stack:
                for j in adjacency[stack.pop()]:
                    if j in unseen:
                        unseen.remove(j)
                        stack.append(j)
        t = self.vertices[self.faces]
        sides = [np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1) for i in range(3)]
        angles = []
        for i in range(3):
            a, b, c = sides[i], sides[(i + 1) % 3], sides[(i + 2) % 3]
            angles.append(np.rad2deg(np.arccos(np.clip((a * a + b * b - c * c) / (2 * a * b), -1, 1))))
        return {
            "vertices": len(self.vertices), "triangles": len(self.faces), "edges": len(edges),
            "components": components, "boundary_edges": int(np.count_nonzero(count == 1)),
            "nonmanifold_edges": int(np.count_nonzero(count > 2)),
            "inconsistent_interior_edges": int(np.count_nonzero((count == 2) & (signed != 0))),
            "closed": bool(np.all(count == 2)),
            "surface_area": float(area.sum()),
            "signed_volume": float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)
                             if np.all(count == 2) else None,
            "edge_min": float(length.min()), "edge_mean": float(length.mean()),
            "edge_max": float(length.max()), "edge_cv": float(length.std() / length.mean()),
            "edge_p05": float(np.quantile(length, 0.05)), "edge_p95": float(np.quantile(length, 0.95)),
            "area_cv": float(area.std() / area.mean()), "triangle_quality_min": float(q.min()),
            "triangle_quality_mean": float(q.mean()), "minimum_angle_degrees": float(np.min(angles)),
            "target_edge": self.metadata.get("target_edge"),
            "edge_mean_over_target": float(length.mean() / self.metadata["target_edge"])
                                     if self.metadata.get("target_edge") else None,
            "edge_mean_relative_target_error": float(length.mean() / self.metadata["target_edge"] - 1)
                                               if self.metadata.get("target_edge") else None,
        }


def _orient_outward(vertices, faces, center):
    faces = np.asarray(faces, dtype=np.int64).copy()
    t = vertices[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    reverse = np.sum(n * (t.mean(axis=1) - center), axis=1) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return faces


def _compact(vertices, faces):
    used, inv = np.unique(faces, return_inverse=True)
    return vertices[used], inv.reshape((-1, 3))


def _split_long(vertices, faces, limit, protected):
    edges = _edges(faces)
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    selected = edges[length > limit]
    if len(selected) == 0:
        return vertices, faces, protected, False
    midpoint = {tuple(e): len(vertices) + i for i, e in enumerate(selected)}
    new_vertices = (vertices[selected[:, 0]] + vertices[selected[:, 1]]) / 2
    for a, b in selected:
        if (int(a), int(b)) in protected:
            k = midpoint[(a, b)]
            protected.remove((int(a), int(b)))
            protected.add(tuple(sorted((int(a), k))))
            protected.add(tuple(sorted((k, int(b)))))
    result = []
    for face in faces:
        v = face.tolist()
        m = [midpoint.get(tuple(sorted((v[i], v[(i + 1) % 3]))), -1) for i in range(3)]
        count = sum(k >= 0 for k in m)
        if count == 0:
            result.append(v)
        elif count == 3:
            a, b, c = v
            ab, bc, ca = m
            result.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        elif count == 1:
            i = next(i for i in range(3) if m[i] >= 0)
            a, b, c = v[i], v[(i + 1) % 3], v[(i + 2) % 3]
            result.extend(((a, m[i], c), (m[i], b, c)))
        else:
            # Rotate until ab and bc split and ca does not.
            i = next(i for i in range(3) if m[i] >= 0 and m[(i + 1) % 3] >= 0)
            a, b, c = v[i], v[(i + 1) % 3], v[(i + 2) % 3]
            ab, bc = m[i], m[(i + 1) % 3]
            result.extend(((b, bc, ab), (a, ab, c), (ab, bc, c)))
    return np.vstack((vertices, new_vertices)), np.asarray(result, dtype=np.int64), protected, True


def _edge_incidence(faces):
    incidence = {}
    for i, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            incidence.setdefault(tuple(sorted((int(u), int(v)))), []).append(i)
    return incidence


def _protected_edges(vertices, faces, feature_angle):
    t = vertices[faces]
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    threshold = math.cos(math.radians(feature_angle))
    return {edge for edge, ids in _edge_incidence(faces).items()
            if len(ids) != 2 or np.dot(normals[ids[0]], normals[ids[1]]) < threshold}


class _Projector:
    """Exact nearest point on a triangle soup, with a bounding-sphere prune."""

    def __init__(self, vertices, faces):
        self.triangles = vertices[faces].copy()
        self.centers = self.triangles.mean(axis=1)
        self.radius = np.linalg.norm(self.triangles - self.centers[:, None, :], axis=2).max()
        self.tree = cKDTree(self.centers)

    def _closest(self, point, ids):
        t = self.triangles[np.asarray(ids)]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, ac, ap = b - a, c - a, point - a
        normal = np.cross(ab, ac)
        nn = np.sum(normal * normal, axis=1)
        projection = point - normal * (np.sum(ap * normal, axis=1) / nn)[:, None]
        d00, d01, d11 = np.sum(ab * ab, axis=1), np.sum(ab * ac, axis=1), np.sum(ac * ac, axis=1)
        pp = projection - a
        d20, d21 = np.sum(pp * ab, axis=1), np.sum(pp * ac, axis=1)
        denominator = d00 * d11 - d01 * d01
        v, w = (d11 * d20 - d01 * d21) / denominator, (d00 * d21 - d01 * d20) / denominator
        candidates = [projection]
        inside = (v >= -1e-12) & (w >= -1e-12) & (v + w <= 1 + 1e-12)
        distance = [np.where(inside, np.sum((projection - point) ** 2, axis=1), np.inf)]
        for x, y in ((a, b), (b, c), (c, a)):
            edge = y - x
            s = np.clip(np.sum((point - x) * edge, axis=1) / np.sum(edge * edge, axis=1), 0, 1)
            p = x + s[:, None] * edge
            candidates.append(p)
            distance.append(np.sum((p - point) ** 2, axis=1))
        distance = np.asarray(distance)
        i, j = np.unravel_index(distance.argmin(), distance.shape)
        return candidates[i][j], distance[i, j]

    def __call__(self, points):
        out = np.empty_like(points)
        initial = self.tree.query(points, k=min(8, len(self.centers)))[1]
        initial = np.asarray(initial).reshape((len(points), -1))
        for i, point in enumerate(points):
            p, distance = self._closest(point, initial[i])
            ids = self.tree.query_ball_point(point, np.sqrt(distance) + self.radius + 1e-12)
            out[i] = self._closest(point, ids)[0] if len(ids) > len(initial[i]) else p
        return out


def _collapse_short(vertices, faces, h, protected, projector=None):
    """Independent link-condition collapses, rejecting local inversions."""
    incidence = _edge_incidence(faces)
    locked = {i for e in protected for i in e}
    feature_neighbors = {}
    for a, b in protected:
        feature_neighbors.setdefault(a, set()).add(b)
        feature_neighbors.setdefault(b, set()).add(a)
    neighbors = [set() for _ in vertices]
    vertex_faces = [set() for _ in vertices]
    for e in incidence:
        a, b = e
        neighbors[a].add(b)
        neighbors[b].add(a)
    for i, f in enumerate(faces):
        for a in f:
            vertex_faces[a].add(i)
    candidates = [(np.linalg.norm(vertices[a] - vertices[b]), a, b) for a, b in incidence]
    candidates.sort()
    parent = np.arange(len(vertices))
    touched = set()
    new_vertices = vertices.copy()
    def removable_feature_vertex(vertex):
        other = sorted(feature_neighbors.get(vertex, ()))
        if len(other) != 2:
            return False
        first, second = vertices[other] - vertices[vertex]
        denominator = np.linalg.norm(first) * np.linalg.norm(second)
        return denominator > 0 and np.dot(first, second) < (-1 + 1e-10) * denominator
    for length, a, b in candidates:
        if length >= 0.7 * h:
            break
        edge = (a, b)
        if a in touched or b in touched:
            continue
        feature_collapse = False
        if a in locked or b in locked:
            # Only a redundant collinear point can disappear from a sharp
            # crease or an open rim; real corners retain their exact position.
            if edge not in protected:
                continue
            if not removable_feature_vertex(b):
                if not removable_feature_vertex(a):
                    continue
                a, b = b, a
            far_neighbor = next(v for v in feature_neighbors[b] if v != a)
            if np.linalg.norm(vertices[a] - vertices[far_neighbor]) > 4 * h / 3:
                continue
            feature_collapse = True
        elif len(incidence[edge]) != 2:
            continue
        shared = neighbors[a] & neighbors[b]
        opposite = {int(v) for i in incidence[edge] for v in faces[i] if v != a and v != b}
        if shared != opposite:
            continue
        point = vertices[a] if feature_collapse else (vertices[a] + vertices[b]) / 2
        if projector is not None and not feature_collapse:
            point = projector(point[None, :])[0]
        patch_ids = sorted(vertex_faces[a] | vertex_faces[b])
        before = faces[patch_ids]
        after = np.where(before == b, a, before)
        keep = np.array([len(set(f)) == 3 for f in after])
        after = after[keep]
        before = before[keep]
        old_t = vertices[before]
        new_t = vertices[after].copy()
        new_t[after == a] = point
        old_n = np.cross(old_t[:, 1] - old_t[:, 0], old_t[:, 2] - old_t[:, 0])
        new_n = np.cross(new_t[:, 1] - new_t[:, 0], new_t[:, 2] - new_t[:, 0])
        if np.any(np.sum(old_n * new_n, axis=1) <= 0.1 * np.sum(old_n * old_n, axis=1)):
            continue
        parent[b] = a
        new_vertices[a] = point
        touched.update(neighbors[a] | neighbors[b] | {a, b})
    faces = parent[faces]
    faces = faces[np.array([len(set(f)) == 3 for f in faces])]
    protected = {tuple(sorted((int(parent[a]), int(parent[b])))) for a, b in protected if parent[a] != parent[b]}
    return new_vertices, faces, protected


def _flip_edges(vertices, faces, protected):
    incidence = _edge_incidence(faces)
    result = faces.copy()
    changed = set()
    for (a, b), ids in incidence.items():
        if len(ids) != 2 or (a, b) in protected or any(i in changed for i in ids):
            continue
        i, j = ids
        c = next(int(k) for k in faces[i] if k != a and k != b)
        d = next(int(k) for k in faces[j] if k != a and k != b)
        if c == d or tuple(sorted((c, d))) in incidence:
            continue
        old = faces[[i, j]]
        t = vertices[old]
        old_n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        if np.dot(old_n[0], old_n[1]) < 0.94 * np.linalg.norm(old_n[0]) * np.linalg.norm(old_n[1]):
            continue
        proposed = np.array(((c, d, a), (d, c, b)))
        t = vertices[proposed]
        new_n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        mean_normal = old_n.sum(axis=0)
        for k in range(2):
            if np.dot(new_n[k], mean_normal) < 0:
                proposed[k] = proposed[k, [0, 2, 1]]
        # A concave quadrilateral cannot be flipped while retaining its area.
        old_area = np.linalg.norm(old_n, axis=1).sum()
        new_area = np.linalg.norm(new_n, axis=1).sum()
        if new_area > old_area * 1.03:
            continue
        if _triangle_quality(vertices, proposed).min() > _triangle_quality(vertices, old).min() + 0.025:
            result[[i, j]] = proposed
            changed.update(ids)
    return result


def _relax(vertices, faces, protected, projector):
    edges = _edges(faces)
    total = np.zeros_like(vertices)
    degree = np.zeros(len(vertices))
    for a, b in ((edges[:, 0], edges[:, 1]), (edges[:, 1], edges[:, 0])):
        np.add.at(total, a, vertices[b])
        np.add.at(degree, a, 1)
    t = vertices[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(normal, faces[:, i], n)
    norm = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(norm[:, None], 1e-30)
    displacement = total / np.maximum(degree[:, None], 1) - vertices
    displacement -= np.sum(displacement * normal, axis=1)[:, None] * normal
    locked = sorted({i for edge in protected for i in edge})
    displacement[locked] = 0
    movable = np.where(np.linalg.norm(displacement, axis=1) > 1e-14)[0]
    if not len(movable):
        return vertices
    # Global line search retains triangle orientation and excludes flat elements.
    for backtrack in range(8):
        candidate = vertices.copy()
        candidate[movable] = projector(vertices[movable] + (.45 / 2 ** backtrack) * displacement[movable])
        tt = candidate[faces]
        nn = np.cross(tt[:, 1] - tt[:, 0], tt[:, 2] - tt[:, 0])
        if np.all(np.sum(n * nn, axis=1) > 0.1 * np.sum(n * n, axis=1)):
            return candidate
    return vertices


def remesh_surface(mesh: SurfaceMesh, target_edge: float, iterations: int = 4,
                   feature_angle: float = 35.0, projector: Callable | None = None):
    """Retain the input piecewise-planar geometry while regularizing sizing.

    Sharp edges/open rims stay fixed during smoothing.  This deliberately
    favors geometry retention over forcing one edge length at tiny features.
    The returned quality report exposes any unavoidable residual variation.
    """
    h = float(target_edge)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("target_edge must be finite and positive")
    report = mesh.quality_report()
    if report["nonmanifold_edges"] or report["inconsistent_interior_edges"]:
        raise ValueError("remeshing requires consistently oriented manifold surfaces")
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
    protected = _protected_edges(vertices, faces, feature_angle)
    projector = projector or _Projector(vertices, faces)
    for _ in range(16):
        vertices, faces, protected, changed = _split_long(vertices, faces, 4 * h / 3, protected)
        if not changed:
            break
        if len(vertices) > 500000:
            raise ValueError("requested target_edge would exceed 500000 vertices")
        # Curved analytic geometry needs the new midpoints projected too.
        if not isinstance(projector, _Projector):
            vertices = projector(vertices)
    else:
        raise ValueError("target_edge requires more than 16 refinement levels")
    for _ in range(max(0, int(iterations))):
        # Several independent collapse batches are needed when an imported
        # file is much finer than the requested scale.  A single batch can
        # remove only disjoint vertex stars without corrupting topology.
        for _coarsen in range(6):
            previous_count = len(faces)
            vertices, faces, protected = _collapse_short(vertices, faces, h, protected, projector)
            if len(faces) == previous_count:
                break
        faces = _flip_edges(vertices, faces, protected)
        vertices = _relax(vertices, faces, protected, projector)
    vertices, faces = _compact(vertices, faces)
    metadata = dict(mesh.metadata, target_edge=h, mesher="edge_split_collapse_flip_project")
    result = SurfaceMesh(vertices, faces, metadata)
    final = result.quality_report()
    if (final["nonmanifold_edges"] or final["inconsistent_interior_edges"]
            or final["closed"] != report["closed"] or final["components"] != report["components"]
            or final["vertices"] - final["edges"] + final["triangles"] != report["vertices"] - report["edges"] + report["triangles"]):
        raise RuntimeError("surface remeshing changed manifold topology")
    return result


def _fibonacci_sphere(spec, h, radius, center):
    """Smooth-in-h sphere sizing, with exactly N projected surface vertices.

    An equilateral surface lattice assigns sqrt(3)*h^2/2 area per vertex,
    so N=round(8*pi*r^2/(sqrt(3)*h^2)). A half-offset Fibonacci spiral gives
    near-uniform initial coverage without coincident polar points. Each
    tangential-relaxation step is projected to the analytic sphere and the
    spherical Delaunay triangulation is refreshed via its convex hull.
    """
    count = max(12, int(round(8 * np.pi * radius ** 2 / (np.sqrt(3) * h ** 2))))
    if count > 500000:
        raise ValueError("requested Fibonacci sphere target_edge would exceed 500000 vertices")
    relaxation = spec.get("relaxation_iterations", 8)
    if not isinstance(relaxation, int) or not 0 <= relaxation <= 50:
        raise ValueError("relaxation_iterations must be an integer from 0 to 50")
    i = np.arange(count)
    z = 1 - 2 * (i + .5) / count
    angle = np.pi * (3 - np.sqrt(5)) * i
    radial = np.sqrt(np.maximum(0., 1 - z * z))
    vertices = center + radius * np.column_stack((radial * np.cos(angle), radial * np.sin(angle), z))
    def project(points):
        direction = points - center
        return center + radius * direction / np.linalg.norm(direction, axis=1)[:, None]
    faces = _orient_outward(vertices, ConvexHull(vertices).simplices, center)
    for _ in range(relaxation):
        vertices = _relax(vertices, faces, set(), project)
        faces = _orient_outward(vertices, ConvexHull(vertices).simplices, center)
    return SurfaceMesh(vertices, faces, dict(spec, type="sphere", radius=radius, center=center.tolist(),
                                            target_edge=h, mesher="fibonacci_tangent_relaxation",
                                            sampling="fibonacci", relaxation_iterations=relaxation,
                                            vertex_count_from_target=count))


def _sphere(spec, h):
    radius = float(spec.get("radius", 0.5))
    center = np.asarray(spec.get("center", spec.get("centre", [0, 0, 0])), dtype=float)
    if not np.isfinite(radius) or radius <= 0 or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("sphere needs a positive radius and finite three-component center")
    if 4 * np.pi * radius ** 2 / h ** 2 > 800000:
        raise ValueError("requested sphere target_edge would exceed the surface mesh size limit")
    method = str(spec.get("mesher", spec.get("sampling", "icosphere"))).lower()
    if method in ("fibonacci", "spherical_fibonacci", "fibonacci_tangent_relaxation"):
        return _fibonacci_sphere(spec, h, radius, center)
    if method not in ("icosphere", "icosahedral", "icosahedral_tangent_relaxation"):
        raise ValueError("sphere mesher must be icosphere or fibonacci")
    golden = (1 + np.sqrt(5)) / 2
    vertices = np.array([(0, a, b * golden) for a in (-1, 1) for b in (-1, 1)]
                        + [(a, b * golden, 0) for a in (-1, 1) for b in (-1, 1)]
                        + [(b * golden, 0, a) for a in (-1, 1) for b in (-1, 1)], dtype=float)
    vertices *= radius / np.linalg.norm(vertices, axis=1)[:, None]
    vertices += center
    faces = _orient_outward(vertices, ConvexHull(vertices).simplices, center)
    def project(points):
        direction = points - center
        return center + radius * direction / np.linalg.norm(direction, axis=1)[:, None]
    # Global icosahedral levels avoid an equatorial band of half-size edges
    # when h lies between the two edge lengths of a refined icosahedron.
    for _ in range(10):
        edge = _edges(faces)
        if np.linalg.norm(vertices[edge[:, 0]] - vertices[edge[:, 1]], axis=1).max() <= 4 * h / 3:
            break
        if len(vertices) * 4 > 500000:
            raise ValueError("requested sphere target_edge would exceed 500000 vertices")
        vertices, faces, _, _ = _split_long(vertices, faces, 0, set())
        vertices = project(vertices)
    else:
        raise ValueError("sphere target_edge requires too many refinement levels")
    for _ in range(5):
        vertices = _relax(vertices, faces, set(), project)
    return SurfaceMesh(vertices, faces, dict(spec, type="sphere", radius=radius,
                                            center=center.tolist(), target_edge=h,
                                            mesher="icosahedral_tangent_relaxation"))


def _ear_clip(points):
    """Triangulate one simple planar polygon, preserving its winding."""
    points = np.asarray(points, dtype=float)
    if len(points) == 3:
        return np.array([[0, 1, 2]])
    n = np.cross(points[1] - points[0], points[2] - points[0])
    if np.linalg.norm(n) < 1e-15:
        # A polygon can start with collinear vertices.
        n = sum((np.cross(points[i], points[(i + 1) % len(points)]) for i in range(len(points))), np.zeros(3))
    norm = np.linalg.norm(n)
    scale = max(float(np.ptp(points, axis=0).max()), 1e-12)
    if norm < 1e-14 * scale ** 2:
        raise ValueError("polygon is degenerate")
    if np.max(np.abs((points - points[0]) @ (n / norm))) > 1e-8 * scale:
        raise ValueError("OBJ polygons must be planar; triangulate nonplanar faces in the source geometry")
    axis = int(np.argmax(np.abs(n)))
    p = np.delete(points, axis, axis=1)
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    orientation = 1 if area > 0 else -1
    remaining = list(range(len(p)))
    result = []
    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]
    for _ in range(len(p) ** 2):
        if len(remaining) == 3:
            result.append(remaining)
            return np.asarray(result, dtype=np.int64)
        found = False
        for i, b in enumerate(remaining):
            a, c = remaining[i - 1], remaining[(i + 1) % len(remaining)]
            if orientation * cross2(p[b] - p[a], p[c] - p[b]) <= 1e-14:
                continue
            others = [j for j in remaining if j not in (a, b, c)]
            inside = [all(orientation * cross2(p[y] - p[x], p[j] - p[x]) >= -1e-14
                          for x, y in ((a, b), (b, c), (c, a))) for j in others]
            if not any(inside):
                result.append((a, b, c))
                remaining.pop(i)
                found = True
                break
        if not found:
            break
    raise ValueError("polygon is self-intersecting, nonplanar or degenerate")


def _inside_polygon(points, polygon):
    """Ray-crossing containment, including a small boundary tolerance."""
    points = np.asarray(points)
    inside = np.zeros(len(points), dtype=bool)
    boundary = np.zeros(len(points), dtype=bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        delta = b - a
        fraction = np.clip(np.sum((points - a) * delta, axis=1) / np.dot(delta, delta), 0, 1)
        boundary |= np.linalg.norm(points - a - fraction[:, None] * delta, axis=1) < 1e-10
        crossing = (a[1] > points[:, 1]) != (b[1] > points[:, 1])
        if abs(delta[1]) > 1e-30:
            at_x = a[0] + (points[:, 1] - a[1]) * delta[0] / delta[1]
            inside ^= crossing & (points[:, 0] < at_x)
    return inside | boundary


def _mesh_planar_polygon(polygon, h, *, rim_exclusion=.35):
    """Common edge subdivision plus an interior hexagonal lattice.

    Every patch uses identical boundary subdivision on a shared edge.  The
    Delaunay triangulation is clipped against all edge midpoints, then its
    recovered boundary is checked against the prescribed polygonal rim.
    """
    origin = polygon[0]
    e1 = polygon[1] - origin
    e1 /= np.linalg.norm(e1)
    n = sum((np.cross(polygon[i] - origin, polygon[(i + 1) % len(polygon)] - origin)
             for i in range(len(polygon))), np.zeros(3))
    n /= np.linalg.norm(n)
    e2 = np.cross(n, e1)
    p = np.column_stack(((polygon - origin) @ e1, (polygon - origin) @ e2))
    boundary, prescribed = [], []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        segments = max(1, int(math.ceil(np.linalg.norm(b - a) / h)))
        start = len(boundary)
        boundary.extend(a + (b - a) * (i / segments) for i in range(segments))
        prescribed.extend((start + i, start + i + 1) for i in range(segments))
    prescribed[-1] = (len(boundary) - 1, 0)
    # End of every side is the start of the next, including corner nodes.
    points = list(boundary)
    lo, hi = p.min(axis=0), p.max(axis=0)
    for row, yy in enumerate(np.arange(lo[1] + h * np.sqrt(3) / 2, hi[1], h * np.sqrt(3) / 2)):
        xx = np.arange(lo[0] + h * (.5 if row % 2 else 1), hi[0], h)
        candidates = np.column_stack((xx, np.full(len(xx), yy)))
        candidates = candidates[_inside_polygon(candidates, p)]
        distance = np.full(len(candidates), np.inf)
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            delta = b - a
            fraction = np.clip(np.sum((candidates - a) * delta, axis=1) / np.dot(delta, delta), 0, 1)
            distance = np.minimum(distance, np.linalg.norm(candidates - a - fraction[:, None] * delta, axis=1))
        points.extend(candidates[distance >= rim_exclusion * h])
    points = np.asarray(points)
    faces = Delaunay(points).simplices
    t = points[faces]
    keep = _inside_polygon(t.mean(axis=1), p)
    for i in range(3):
        keep &= _inside_polygon((t[:, i] + t[:, (i + 1) % 3]) / 2, p)
    faces = faces[keep]
    incidence = _edge_incidence(faces)
    actual = {e for e, ids in incidence.items() if len(ids) == 1}
    expected = {tuple(sorted(e)) for e in prescribed}
    if actual != expected:
        raise ValueError("polygon rim was not recovered by lattice triangulation; use a smaller target_edge")
    vertices = origin + points[:, 0, None] * e1 + points[:, 1, None] * e2
    return vertices, faces


def _car(spec, h):
    length, width, height = (float(spec.get(k, d)) for k, d in (("length", 2.8), ("width", 1.2), ("height", 1.0)))
    center = np.asarray(spec.get("center", spec.get("centre", [0, 0, 0])), dtype=float)
    if min(length, width, height) <= 0 or not np.isfinite([length, width, height]).all():
        raise ValueError("car dimensions must be finite and positive")
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("car center must have three finite components")
    if 2 * (length * width + length * height + width * height) / h ** 2 > 400000:
        raise ValueError("requested car target_edge would exceed the surface mesh size limit")
    # One watertight extrusion, with hood, windscreen, roof and rear slope;
    # it is a simplified test geometry, without wheels, shaft or ground.
    profile = np.array([[-.5, -.5], [.5, -.5], [.5, -.02], [.29, .04],
                        [.14, .5], [-.16, .5], [-.29, .03], [-.5, -.02]])
    profile *= [length, height]
    vertices = np.array([[x, y * width / 2, z] for y in (-1, 1) for x, z in profile])
    n = len(profile)
    polygons = [vertices[:n], vertices[n:]]
    for i in range(len(profile)):
        j = (i + 1) % n
        polygons.append(vertices[[i, j, j + n, i + n]])
    all_vertices, all_faces = [], []
    for polygon in polygons:
        v, f = _mesh_planar_polygon(polygon, h)
        all_faces.append(f + len(all_vertices))
        all_vertices.extend(v)
    vertices = np.asarray(all_vertices) + center
    faces = np.vstack(all_faces)
    # Weld equal patch-rim coordinates and preserve each face's outward normal.
    _, first, inverse = np.unique(np.round(vertices / max(length, width, height), 12), axis=0,
                                  return_index=True, return_inverse=True)
    vertices, faces = vertices[first], inverse[faces]
    faces = _orient_outward(vertices, faces, center)
    return SurfaceMesh(vertices, faces, dict(spec, type="car", center=center.tolist(), target_edge=h,
                                            mesher="shared_rim_triangular_lattice"))


def _rectangle_lattice(length, width, h):
    # A triangular lattice inside an exactly preserved rectangular rim.
    nx, ny = max(1, int(math.ceil(length / h))), max(1, int(math.ceil(width / h)))
    x = np.linspace(0, length, nx + 1)
    y = np.linspace(0, width, ny + 1)
    points = [[xx, 0] for xx in x] + [[length, yy] for yy in y[1:]]
    points += [[xx, width] for xx in x[-2::-1]] + [[0, yy] for yy in y[-2:0:-1]]
    row_step = np.sqrt(3) * h / 2
    nrows = max(0, int(width / row_step) - 1)
    for j in range(1, nrows + 1):
        yy = j * width / (nrows + 1)
        offset = 0.5 * h if j % 2 else h
        for xx in np.arange(offset, length, h):
            if min(xx, length - xx, yy, width - yy) >= 0.32 * h:
                points.append([xx, yy])
    p = np.unique(np.round(np.asarray(points), 14), axis=0)
    faces = Delaunay(p).simplices
    cross = ((p[faces[:, 1], 0] - p[faces[:, 0], 0]) * (p[faces[:, 2], 1] - p[faces[:, 0], 1])
             - (p[faces[:, 1], 1] - p[faces[:, 0], 1]) * (p[faces[:, 2], 0] - p[faces[:, 0], 0]))
    faces[cross < 0] = faces[cross < 0][:, [0, 2, 1]]
    return p, faces


def _rotor(spec, h):
    blades = int(spec.get("blades", spec.get("n_blades", spec.get("B", 3))))
    radius, root = float(spec.get("radius", spec.get("tip_radius", 1.0))), float(spec.get("root_radius", 0.22))
    chord = float(spec.get("chord", 0.25))
    tip_chord = float(spec.get("tip_chord", chord))
    pitch = float(spec.get("pitch_degrees", 15.0))
    tip_pitch = float(spec.get("tip_pitch_degrees", pitch))
    camber = float(spec.get("camber", 0.0))
    camber_position = float(spec.get("camber_position", 0.4))
    center = np.asarray(spec.get("center", spec.get("centre", [0, 0, 0])), dtype=float)
    axis = np.array(spec.get("axis", [0, 0, 1]), dtype=float, copy=True)
    if blades < 1 or not (0 < root < radius) or min(chord, tip_chord) <= 0:
        raise ValueError("rotor requires blades>=1, 0<root_radius<radius and positive chords")
    if blades * (radius - root) * max(chord, tip_chord) / h ** 2 > 400000:
        raise ValueError("requested rotor target_edge would exceed the surface mesh size limit")
    if not np.isfinite([radius, root, chord, tip_chord, pitch, tip_pitch, camber, camber_position]).all() or not 0 < camber_position < 1:
        raise ValueError("invalid rotor parameters")
    if (axis.shape != (3,) or np.linalg.norm(axis) == 0 or center.shape != (3,)
            or not np.isfinite(axis).all() or not np.isfinite(center).all()):
        raise ValueError("rotor axis and center must be valid three-component vectors")
    axis /= np.linalg.norm(axis)
    # Map the local z rotor axis to the requested axis.
    reference = np.array([1., 0., 0.]) if abs(axis[0]) < .9 else np.array([0., 1., 0.])
    e1 = reference - np.dot(reference, axis) * axis
    e1 /= np.linalg.norm(e1)
    basis = np.column_stack((e1, np.cross(axis, e1), axis))
    planform_mesher = spec.get("planform_mesher", "mapped_rectangle")
    if planform_mesher == "mapped_rectangle":
        # Retain the historical coordinates and connectivity by default.
        param, faces = _rectangle_lattice(radius - root, max(chord, tip_chord), h)
        radial = root + param[:, 0]
        span_fraction = param[:, 0] / (radius - root)
        eta = param[:, 1] / max(chord, tip_chord)
    elif planform_mesher == "physical_lattice":
        # Triangulate the actual tapered planform. Mapping a max-chord
        # rectangle into a narrow root would unnecessarily compress marker
        # separations and make the immersed interpolation rows dependent.
        polygon = np.array([[root, -chord / 2, 0.],
                            [radius, -tip_chord / 2, 0.],
                            [radius, tip_chord / 2, 0.],
                            [root, chord / 2, 0.]])
        param, faces = _mesh_planar_polygon(polygon, h, rim_exclusion=.65)
        cross = np.cross(param[faces[:, 1]] - param[faces[:, 0]],
                         param[faces[:, 2]] - param[faces[:, 0]])[:, 2]
        faces[cross < 0] = faces[cross < 0][:, [0, 2, 1]]
        radial = param[:, 0]
        span_fraction = (radial - root) / (radius - root)
        local_chord = chord + (tip_chord - chord) * span_fraction
        eta = param[:, 1] / local_chord + .5
    else:
        raise ValueError("planform_mesher must be mapped_rectangle or physical_lattice")
    local_chord = chord + (tip_chord - chord) * span_fraction
    angle = np.deg2rad(pitch + (tip_pitch - pitch) * span_fraction)
    y = (eta - .5) * local_chord
    p = camber_position
    z = local_chord * np.where(eta <= p, camber / p ** 2 * (2 * p * eta - eta ** 2),
                              camber / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * eta - eta ** 2))
    local = np.column_stack((radial, y * np.cos(angle) - z * np.sin(angle), y * np.sin(angle) + z * np.cos(angle)))
    all_vertices, all_faces = [], []
    for k in range(blades):
        theta = 2 * np.pi * k / blades + np.deg2rad(float(spec.get("azimuth_degrees", 0)))
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        all_vertices.append(local @ rotation.T @ basis.T + center)
        all_faces.append(faces + k * len(local))
    metadata = dict(spec, type="rotor", target_edge=h, blades=blades, radius=radius,
                    root_radius=root, chord=chord, pitch_degrees=pitch, axis=axis.tolist(),
                    center=center.tolist(), zero_thickness=True, shaft=False,
                    mesher=("physical_planform_triangular_lattice_delaunay"
                            if planform_mesher == "physical_lattice" else "triangular_lattice_delaunay"))
    return SurfaceMesh(np.vstack(all_vertices), np.vstack(all_faces), metadata)


def generate_surface(spec: dict, target_edge: float = 0.1) -> SurfaceMesh:
    """Mesh an analytic sphere, simplified car, or shaft-free rotor midsurface."""
    h = float(target_edge)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("target_edge must be finite and positive")
    if not isinstance(spec, dict):
        raise ValueError("geometry specification must be a dictionary")
    kind = str(spec.get("type", spec.get("kind", ""))).lower()
    if kind == "camber_row":
        from .camber import camber_row_surface
        return camber_row_surface(spec, h)
    generators = {"sphere": _sphere, "car": _car, "simplified_car": _car, "rotor": _rotor}
    if kind not in generators:
        raise ValueError(f"unsupported geometry type {kind!r}; choose sphere, car, rotor, camber_row")
    return generators[kind](spec, h)


def _weld(triangles):
    vertices = np.asarray(triangles, dtype=float).reshape((-1, 3))
    scale = max(float(np.ptp(vertices, axis=0).max()), 1.0)
    _, first, inverse = np.unique(np.round(vertices / scale, 12), axis=0, return_index=True, return_inverse=True)
    vertices, faces = vertices[first], inverse.reshape((-1, 3))
    return SurfaceMesh(vertices, faces)


def load_geometry(path, target_edge=None, **remesh_options) -> SurfaceMesh:
    """Read analytic JSON, triangular/polygonal OBJ, or ASCII/binary STL.

    JSON may also contain explicit ``vertices``/``faces`` arrays.  OBJ/STL
    with a target spacing are projected onto their piecewise-linear surface.
    STEP/IGES CAD kernels are intentionally not silently approximated.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        spec = json.loads(path.read_text())
        if "vertices" not in spec:
            return generate_surface(spec, target_edge if target_edge is not None else spec.get("target_edge", 0.1))
        mesh = SurfaceMesh(spec["vertices"], spec["faces"], spec.get("metadata", {}))
    elif suffix == ".obj":
        vertices, faces = [], []
        for line in path.read_text().splitlines():
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(v) for v in fields[1:4]])
            elif fields[0] == "f":
                indices = [int(t.split("/")[0]) for t in fields[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                if min(indices) < 0 or max(indices) >= len(vertices):
                    raise ValueError("OBJ face vertex index is out of range")
                triangles = _ear_clip(np.asarray(vertices)[indices])
                faces.extend(np.asarray(indices)[triangles].tolist())
        vv, ff = _compact(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64))
        mesh = SurfaceMesh(vv, ff)
    elif suffix == ".stl":
        data = path.read_bytes()
        binary_count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
        if len(data) == 84 + 50 * binary_count:
            dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
            triangles = np.frombuffer(data, dtype=dtype, count=binary_count, offset=84)["vertices"].astype(float)
        else:
            points = []
            for line in data.decode("utf8").splitlines():
                fields = line.split()
                if fields and fields[0].lower() == "vertex":
                    points.append([float(v) for v in fields[1:4]])
            if len(points) % 3 or not points:
                raise ValueError("invalid STL triangle records")
            triangles = np.asarray(points).reshape((-1, 3, 3))
        mesh = _weld(triangles)
    else:
        raise ValueError("supported geometry extensions: .json, .obj, .stl")
    mesh.metadata.update(source=str(path), source_format=suffix[1:])
    return remesh_surface(mesh, target_edge, **remesh_options) if target_edge is not None else mesh


def save_mesh(mesh: SurfaceMesh, path):
    """Write OBJ, binary STL, explicit JSON, or legacy VTK PolyData."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".obj":
        with path.open("w") as stream:
            stream.write("# pyCartCaaS self-contained surface mesher\n")
            for v in mesh.vertices:
                stream.write("v " + " ".join(f"{x:.16g}" for x in v) + "\n")
            for f in mesh.faces + 1:
                stream.write("f " + " ".join(str(x) for x in f) + "\n")
    elif suffix == ".stl":
        with path.open("wb") as stream:
            stream.write(b"pyCartCaaS surface mesh".ljust(80, b"\0"))
            stream.write(struct.pack("<I", len(mesh.faces)))
            for n, t in zip(mesh.normals, mesh.vertices[mesh.faces]):
                stream.write(struct.pack("<12fH", *n, *t.ravel(), 0))
    elif suffix == ".json":
        path.write_text(json.dumps({"vertices": mesh.vertices.tolist(), "faces": mesh.faces.tolist(),
                                    "metadata": mesh.metadata}, indent=2))
    elif suffix == ".vtk":
        with path.open("w") as stream:
            stream.write("# vtk DataFile Version 3.0\npyCartCaaS surface\nASCII\nDATASET POLYDATA\n")
            stream.write(f"POINTS {len(mesh.vertices)} double\n")
            np.savetxt(stream, mesh.vertices, fmt="%.16g")
            stream.write(f"POLYGONS {len(mesh.faces)} {4 * len(mesh.faces)}\n")
            np.savetxt(stream, np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)), fmt="%d")
    else:
        raise ValueError("supported mesh output extensions: .obj, .stl, .json, .vtk")
    return path


def plot_mesh(mesh: SurfaceMesh, path, color="quality", elev=24, azim=-60):
    """Save a noninteractive, equal-scale surface triangulation preview."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    values = _triangle_quality(mesh.vertices, mesh.faces) if color == "quality" else mesh.areas
    collection = Poly3DCollection(mesh.vertices[mesh.faces], linewidths=.25, edgecolors="#253240", cmap="viridis")
    collection.set_array(values)
    collection.set_clim((0, 1) if color == "quality" else (values.min(), values.max()))
    ax.add_collection3d(collection)
    extent = np.ptp(mesh.vertices, axis=0)
    midpoint = (mesh.vertices.max(axis=0) + mesh.vertices.min(axis=0)) / 2
    radius = .53 * max(extent.max(), 1e-8)
    ax.set_xlim(midpoint[0] - radius, midpoint[0] + radius)
    ax.set_ylim(midpoint[1] - radius, midpoint[1] + radius)
    ax.set_zlim(midpoint[2] - radius, midpoint[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel="x", ylabel="y", zlabel="z")
    ax.view_init(elev=elev, azim=azim)
    report = mesh.quality_report()
    ax.set_title(f"{mesh.metadata.get('type', 'surface')} | {len(mesh.faces)} triangles | edge CV={report['edge_cv']:.3f}")
    fig.colorbar(collection, ax=ax, shrink=.65, pad=.08, label="triangle quality (1 = equilateral)" if color == "quality" else "triangle area")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


__all__ = ["SurfaceMesh", "generate_surface", "load_geometry", "remesh_surface", "save_mesh", "plot_mesh"]
