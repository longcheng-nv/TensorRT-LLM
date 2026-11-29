"""Interior (solid) momentum damping for closed immersed-boundary bodies.

Motivation
----------
The direct-forcing delta-function IB enforces the wall condition on a smeared
band (support 2.5h each side for ``distri_flag=105``) and leaves the fluid INSIDE a
closed body free. That trapped fluid is an acoustic cavity: for the radius-0.5
cylinder its Neumann eigenmodes have periods 1.71 ((1,1), net force -> C_D
oscillation), 1.03, 0.82 ((0,1), breathing) and 0.75. Any transient (impulsive
start, incident pulse, vortex passage) rings them and the ring leaks through the
smeared wall as spurious tonal radiation; this damping (sigma=20) suppresses the
ring.

Model
-----
Brinkman / penalization relaxation of the interior momentum toward the body
velocity, added to the PML/source arrays so it enters the LDDRK residual like
every other source term::

    S2 += sigma_s * (Q2 - Q1 * u_body),   S3 += sigma_s * (Q3 - Q1 * v_body)

with ``sigma_s(d) = sigma * ((d - d_in) / (d_max - d_in)) ** alpha`` for the
inward distance ``d`` to the body surface, ``d_in = margin * h`` (the ramp
starts ``margin`` cells inside the surface so the delta-kernel band itself is
left to the IB forcing), ``d_max`` the deepest interior point (the centre for a
cylinder, so this is ``sigma * ((r_in - r) / r_in) ** alpha``) and
``sigma_s = 0`` outside. Mass and energy are not relaxed:
once the interior velocity is damped no acoustic mode can persist and the
interior pressure equilibrates with the exterior surface pressure through the
IB band. This is the volume-penalisation relaxation of thesis (A38) (source-term
form ``S2 = S2 - (0 - Q2) / mu`` on the interior scan lines; the
``"penalization"`` body-force model of ``ib.py`` applies it per forcing call)
with a smooth ramp instead of a hard switch; it is NOT part of the
influence-matrix (prediction-correction) forcing and is therefore opt-in
(``solid_damping_flag``).

Geometry
--------
The interior and the inward distance are computed from the IB point polygon(s)
(``ib.points`` / ``ib.points_per_body``) with an even-odd inside test and the
exact distance to the polygon segments, so the built-in cylinder and arbitrary
closed bodies read from a shape file are handled by the same code. Everything is
host NumPy work done once (and again after every body motion).
"""

from __future__ import annotations

import numpy as np

from .state import State2D
from .workspace import ensure_workspace


def _inside_distance_polygon(xx: np.ndarray, yy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance to the closed polygon ``poly`` (L, 2) for points inside it, 0 outside."""

    px = poly[:, 0]
    py = poly[:, 1]
    qx = np.roll(px, -1)
    qy = np.roll(py, -1)
    # bounding box pre-selection
    pad = 1.0e-12
    sel = (xx >= px.min() - pad) & (xx <= px.max() + pad) & (yy >= py.min() - pad) & (yy <= py.max() + pad)
    out = np.zeros(xx.shape, dtype=float)
    if not np.any(sel):
        return out
    X = xx[sel]
    Y = yy[sel]
    # even-odd rule inside test (vectorized over points, loop over edges)
    inside = np.zeros(X.shape, dtype=bool)
    dist2 = np.full(X.shape, np.inf)
    for i in range(poly.shape[0]):
        x1, y1, x2, y2 = px[i], py[i], qx[i], qy[i]
        cond = (y1 > Y) != (y2 > Y)
        if np.any(cond):
            xcross = (x2 - x1) * (Y[cond] - y1) / (y2 - y1) + x1
            flip = X[cond] < xcross
            idx = np.where(cond)[0][flip]
            inside[idx] = ~inside[idx]
        # point-segment distance
        ex, ey = x2 - x1, y2 - y1
        ee = ex * ex + ey * ey
        if ee == 0.0:
            d2 = (X - x1) ** 2 + (Y - y1) ** 2
        else:
            t = np.clip(((X - x1) * ex + (Y - y1) * ey) / ee, 0.0, 1.0)
            d2 = (X - (x1 + t * ex)) ** 2 + (Y - (y1 + t * ey)) ** 2
        dist2 = np.minimum(dist2, d2)
    vals = np.where(inside, np.sqrt(dist2), 0.0)
    out[sel] = vals
    return out


def interior_mask_field(state: State2D, points: np.ndarray, points_per_body: np.ndarray) -> np.ndarray:
    """Host boolean (ny, nx) mask of the mesh nodes strictly INSIDE the closed
    body polygon(s): the mask function chi of thesis (A39) (the scan-line
    cells between two polygon crossings).

    Used by the volume-penalisation body-force model of ``ib.py``
    (``body_force_model="penalization"``): the same even-odd inside test and
    exact segment distance as ``solid_sigma_field`` (a node is inside when its
    inward distance is > 0, so nodes exactly on an edge count as outside),
    without the margin ramp. ``interior_mask_field(...) ==
    (solid_sigma_field(...) > 0)`` holds only at ``solid_damping_margin=0``.
    Bodies with fewer than three points contribute nothing.
    """

    b = state.backend
    x = np.asarray(b.to_numpy(state.mesh_x), dtype=float)
    y = np.asarray(b.to_numpy(state.mesh_y), dtype=float)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    mask = np.zeros(xx.shape, dtype=bool)
    offset = 0
    for count in np.asarray(points_per_body, dtype=int):
        poly = np.asarray(points[offset : offset + int(count), :2], dtype=float)
        offset += int(count)
        if poly.shape[0] < 3:
            continue
        mask |= _inside_distance_polygon(xx, yy, poly) > 0.0
    return mask


def solid_sigma_field(state: State2D, points: np.ndarray, points_per_body: np.ndarray) -> np.ndarray:
    """Host (ny, nx) damping coefficient field for the current body polygon(s)."""

    cfg = state.config
    b = state.backend
    x = np.asarray(b.to_numpy(state.mesh_x), dtype=float)
    y = np.asarray(b.to_numpy(state.mesh_y), dtype=float)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    d_in = cfg.solid_damping_margin * cfg.delta
    sigma = np.zeros(xx.shape, dtype=float)
    offset = 0
    for count in np.asarray(points_per_body, dtype=int):
        poly = np.asarray(points[offset : offset + int(count), :2], dtype=float)
        offset += int(count)
        if poly.shape[0] < 3:
            continue
        d = _inside_distance_polygon(xx, yy, poly)
        d_max = float(d.max())
        if d_max <= d_in:
            # body thinner than two margins: no interior cell is damped
            continue
        # ramp from 0 at depth d_in (margin cells inside the surface) to 1 at
        # the deepest interior point (the centre for a cylinder): the
        # generalisation of sigma*((r_in - r)/r_in)^alpha with r_in = R - margin*h.
        ramp = np.clip((d - d_in) / (d_max - d_in), 0.0, 1.0) ** cfg.solid_damping_alpha
        sigma = np.maximum(sigma, cfg.solid_damping_sigma * ramp)
    return sigma


def ensure_solid_damping(state: State2D, ib) -> None:
    """Build (or rebuild after body motion) the device-side sigma_s and target buffers."""

    cfg = state.config
    ws = ensure_workspace(state)
    if cfg.solid_damping_flag != 1 or ib is None:
        ws.solid_sigma = None
        ws.solid_target = None
        ws.solid_weight = None
        return
    b = state.backend
    sigma = solid_sigma_field(state, ib.points, ib.points_per_body)
    if ws.solid_sigma is None or tuple(ws.solid_sigma.shape) != sigma.shape:
        ws.solid_sigma = b.asarray(sigma)
    else:
        ws.solid_sigma[...] = b.asarray(sigma)
    # Quadrature weight of the momentum sink: sigma_s * dx_i * dy_j
    # on the physical mesh (``Mesh2D.delta_x/delta_y`` are the local spacings).
    dxs = np.asarray(b.to_numpy(state.mesh.delta_x), dtype=float)
    dys = np.asarray(b.to_numpy(state.mesh.delta_y), dtype=float)
    weight = sigma * np.outer(dys, dxs)
    if ws.solid_weight is None or tuple(ws.solid_weight.shape) != weight.shape:
        ws.solid_weight = b.asarray(weight)
    else:
        ws.solid_weight[...] = b.asarray(weight)
    # Rigid-body velocity target: mean of the IB surface velocities (all equal
    # for translation; the motions of ``body_moving`` are translations).
    uvw = np.asarray(ib.surf_uvw, dtype=float)
    target = np.array([uvw[:, 0].mean(), uvw[:, 1].mean()]) if uvw.size else np.zeros(2)
    if ws.solid_target is None:
        ws.solid_target = b.asarray(target)
    else:
        ws.solid_target[...] = b.asarray(target)


def solid_damping_force(state: State2D) -> tuple:
    """Momentum sink rate of the interior damping as backend scalars ``(fx, fy)``.

    ``fx = int sigma_s rho (u - u_body) dA``, ``fy`` likewise: the momentum the
    exterior flow hands to the body through the smeared IB band and the
    interior fluid (the damping is the body's interior). The solver adds
    ``+f * 2/Ma^2`` to ``cd``/``cl`` — the same convention as the Lagrangian
    force, whose force on the fluid is ``-f`` — when
    ``config.force_includes_damping`` is set, and always exposes it as
    ``cd_damp``/``cl_damp``. ``(0.0, 0.0)`` when the damping is disabled or
    not built yet. No host synchronisation (CUDA-graph safe).
    """

    ws = state.workspace
    if ws is None or ws.solid_weight is None:
        return 0.0, 0.0
    w = ws.solid_weight
    tgt = ws.solid_target
    rho = state.rho
    fx = (w * rho * (state.u - tgt[0])).sum()
    fy = (w * rho * (state.v - tgt[1])).sum()
    return fx, fy


def apply_solid_damping(state: State2D) -> None:
    """Add the interior momentum relaxation to S2/S3 (no-op when disabled/unbuilt)."""

    ws = state.workspace
    if ws is None or ws.solid_sigma is None:
        return
    sig = ws.solid_sigma
    tgt = ws.solid_target
    q1 = state.q_stack[0]
    state.s_stack[1] += sig * (state.q_stack[1] - q1 * tgt[0])
    state.s_stack[2] += sig * (state.q_stack[2] - q1 * tgt[1])
