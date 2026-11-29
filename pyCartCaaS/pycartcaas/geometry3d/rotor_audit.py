"""Geometric clearance checks for separately meshed, repeated rotor blades.

The angular-sector certificate proves separation of whole triangles, whereas
nearest markers alone cannot rule out intersecting blade interiors. Distances
below are distances of the actual triangulated midsurfaces, not solid thickness.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _point_segment(p, a, b):
    d = b - a
    t = np.clip(np.dot(p - a, d) / np.dot(d, d), 0., 1.)
    return float(np.linalg.norm(p - a - t * d))


def _segment_distance(a, b, c, d):
    u, v, w = b - a, d - c, a - c
    aa, bb, cc = np.dot(u, u), np.dot(u, v), np.dot(v, v)
    dd, ee = np.dot(u, w), np.dot(v, w)
    best = min(_point_segment(a, c, d), _point_segment(b, c, d),
               _point_segment(c, a, b), _point_segment(d, a, b))
    den = aa * cc - bb * bb
    if den > 1e-14 * aa * cc:
        s, t = (bb * ee - cc * dd) / den, (aa * ee - bb * dd) / den
        if 0 <= s <= 1 and 0 <= t <= 1:
            best = min(best, float(np.linalg.norm(w + s * u - t * v)))
    return best


def _point_triangle(p, tri):
    a, b, c = tri
    e1, e2 = b - a, c - a
    n = np.cross(e1, e2)
    projected = p - np.dot(p - a, n) / np.dot(n, n) * n
    v = projected - a
    aa, ab, bb = np.dot(e1, e1), np.dot(e1, e2), np.dot(e2, e2)
    av, bv = np.dot(e1, v), np.dot(e2, v)
    u, w = (bb * av - ab * bv) / (aa * bb - ab * ab), (aa * bv - ab * av) / (aa * bb - ab * ab)
    if u >= -1e-14 and w >= -1e-14 and u + w <= 1 + 1e-14:
        return float(np.linalg.norm(p - projected))
    return min(_point_segment(p, tri[i], tri[(i + 1) % 3]) for i in range(3))


def _segment_intersects_triangle(a, b, tri):
    e1, e2, direction = tri[1] - tri[0], tri[2] - tri[0], b - a
    h = np.cross(direction, e2)
    det = np.dot(e1, h)
    if abs(det) < 1e-14 * np.linalg.norm(e1) * np.linalg.norm(e2) * np.linalg.norm(direction):
        return False  # Coplanar intersections are detected by the distance terms.
    s = a - tri[0]
    u = np.dot(s, h) / det
    q = np.cross(s, e1)
    v, t = np.dot(direction, q) / det, np.dot(e2, q) / det
    return -1e-13 <= u <= 1 + 1e-13 and -1e-13 <= v and u + v <= 1 + 1e-13 and -1e-13 <= t <= 1 + 1e-13


def triangle_distance(a, b):
    """Euclidean minimum of two nondegenerate closed triangles in 3-D."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if any(_segment_intersects_triangle(a[i], a[(i + 1) % 3], b) or
           _segment_intersects_triangle(b[i], b[(i + 1) % 3], a) for i in range(3)):
        return 0.
    return min([_point_triangle(p, b) for p in a] + [_point_triangle(p, a) for p in b] +
               [_segment_distance(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3])
                for i in range(3) for j in range(3)])


def blade_clearance(mesh, *, fluid_spacing=None):
    """Audit meshes produced by ``generate_surface(type='rotor')``.

    Rotation repetition means blade 0 versus offsets 1..floor(B/2) covers all
    pairs. Bounding spheres prune distance candidates without approximating
    their distances. The sector certificate is independent of this pruning.
    """
    spec = mesh.metadata
    blades = int(spec.get('blades', 0))
    if spec.get('type') != 'rotor' or blades < 2:
        raise ValueError('clearance audit requires a repeated rotor with at least two blades')
    if len(mesh.vertices) % blades or len(mesh.faces) % blades:
        raise ValueError('rotor blade blocks must have equal sizes')
    nv, nf = len(mesh.vertices) // blades, len(mesh.faces) // blades
    axis = np.asarray(spec.get('axis', [0., 0., 1.]), dtype=float)
    axis /= np.linalg.norm(axis)
    reference = np.array([1., 0., 0.]) if abs(axis[0]) < .9 else np.array([0., 1., 0.])
    e1 = reference - np.dot(reference, axis) * axis
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    first = mesh.vertices[:nv] - np.asarray(spec.get('center', [0., 0., 0.]))
    azimuth = np.deg2rad(float(spec.get('azimuth_degrees', 0.)))
    xx, yy = first @ e1, first @ e2
    angles = np.angle((xx + 1j * yy) * np.exp(-1j * azimuth))
    width = float(np.ptp(angles))
    gap = float(2 * np.pi / blades - width)
    forward_radius = float(np.min(xx * np.cos(azimuth) + yy * np.sin(azimuth)))
    certified = bool(width < np.pi and gap > 0 and forward_radius > 0)
    lower = float(2 * forward_radius * np.sin(gap / 2)) if certified else None
    tri0 = mesh.vertices[mesh.faces[:nf]]
    cent0 = tri0.mean(axis=1)
    rad0 = np.linalg.norm(tri0 - cent0[:, None], axis=2).max(axis=1)
    pair_results = []
    for offset in range(1, blades // 2 + 1):
        vertices = mesh.vertices[offset * nv:(offset + 1) * nv]
        tri = mesh.vertices[mesh.faces[offset * nf:(offset + 1) * nf]]
        cent = tri.mean(axis=1)
        rad = np.linalg.norm(tri - cent[:, None], axis=2).max(axis=1)
        upper = float(cKDTree(vertices).query(mesh.vertices[:nv])[0].min())
        tree = cKDTree(cent)
        tested = 0
        for i, ci in enumerate(cent0):
            candidates = tree.query_ball_point(ci, upper + rad0[i] + float(rad.max()) + 1e-14)
            for j in candidates:
                if np.linalg.norm(ci - cent[j]) - rad0[i] - rad[j] <= upper + 1e-14:
                    upper = min(upper, triangle_distance(tri0[i], tri[j]))
                    tested += 1
        pair_results.append({'blade_offset': offset, 'distance': upper, 'triangle_pairs_tested': tested})
    distance = min(item['distance'] for item in pair_results)
    nn = cKDTree(mesh.vertices).query(mesh.vertices, k=2)[0][:, 1]
    result = {'schema': 'pycartcaas.rotor-clearance.v1', 'blades': blades,
              'vertices_per_blade': nv, 'triangles_per_blade': nf,
              'angular_width_degrees': float(np.rad2deg(width)),
              'angular_gap_degrees': float(np.rad2deg(gap)),
              'disjoint_triangle_sector_certificate': certified,
              'sector_distance_lower_bound': lower,
              'minimum_triangle_clearance': distance,
              'collision': bool(distance < 1e-11), 'pair_distances': pair_results,
              'marker_nearest_neighbor_quantiles': np.quantile(nn, [0., .05, .5, .95, 1.]).tolist(),
              'quality': mesh.quality_report(),
              'scope': 'Zero-thickness triangulated midsurfaces. No shaft, finite thickness or manufacturing tolerance.'}
    if fluid_spacing is not None:
        result['fluid_spacing'] = float(fluid_spacing)
        result['minimum_triangle_clearance_over_h'] = distance / fluid_spacing
        result['minimum_marker_spacing_over_h'] = float(nn.min() / fluid_spacing)
    return result
