"""Geometry-tagged Cartesian h refinement with smooth wall-normal transitions.

Fine intervals retain uniform marker stencils. Across a transition the inverse
cell width is a smooth function of physical position. The resulting tensor grid
uses the existing dense GPU kernels and one physical time step on all cells.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
import math

import numpy as np


def request(value, dimensions):
    """Normalize the user option; None/False uses the existing mesh unchanged."""
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    elif isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("wall_refinement must be a boolean or a configuration object")
    value = dict(value)
    allowed = {
        "ratio",
        "max_ratio",
        "target_y_plus",
        "u_tau",
        "nu",
        "axes",
        "padding",
        "transition",
        "regions",
        "regrid_every",
    }
    if set(value) - allowed:
        raise ValueError(f"unknown wall_refinement options: {sorted(set(value)-allowed)}")
    ratio = value.get("ratio", 2)
    maximum = value.get("max_ratio", 8)
    for n in (ratio, maximum):
        if isinstance(n, bool) or n not in (1, 2, 4, 8):
            raise ValueError("wall refinement ratios must be 1, 2, 4 or 8")
    if ratio > maximum:
        raise ValueError("ratio exceeds max_ratio")
    axes = value.get("axes", dimensions)
    if (
        not isinstance(axes, str)
        or not axes
        or len(set(axes)) != len(axes)
        or any(a not in dimensions for a in axes)
    ):
        raise ValueError(f"refinement axes must be selected from {dimensions}")
    for k, default in (("padding", 3), ("transition", 6)):
        n = value.setdefault(k, default)
        if type(n) is not int or n < (1 if k == "padding" else 0):
            raise ValueError(f"{k} must be a valid number of coarse cells")
    if any(k in value for k in ("target_y_plus", "u_tau", "nu")):
        if not all(
            math.isfinite(value.get(k, 0)) and value.get(k, 0) > 0
            for k in ("target_y_plus", "u_tau", "nu")
        ):
            raise ValueError("target_y_plus needs positive finite target_y_plus, u_tau and nu")
    interval = value.get("regrid_every", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("regrid_every must be a nonnegative integer step interval")
    regions = value.get("regions", {})
    if not isinstance(regions, dict) or any(a not in dimensions for a in regions):
        raise ValueError("regions maps coordinate names to lists of physical [lo,hi] intervals")
    for a, bands in regions.items():
        if not isinstance(bands, (tuple, list)) or any(
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in pair)
            or pair[0] > pair[1]
            for pair in bands
        ):
            raise ValueError(f"invalid physical refinement intervals on {a}")
    value.update(ratio=int(ratio), max_ratio=int(maximum), axes=axes)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def plan_axes(option, dimensions, counts, origins, spacings, guards, periodic, points=None):
    opts = json.loads(request(option, dimensions))
    geometry = np.asarray(points if points is not None else np.empty((0, len(dimensions))), float)
    if geometry.ndim != 2 or geometry.shape[1] < len(dimensions) or not np.isfinite(geometry).all():
        raise ValueError("wall coordinates must be finite points in physical space")
    active = [j for j, a in enumerate(dimensions) if a in opts["axes"]]
    ratio = opts["ratio"]
    if "target_y_plus" in opts:
        target = 2 * opts["target_y_plus"] * opts["nu"] / opts["u_tau"]
        while (
            max(spacings[j] for j in active) / ratio > target * (1 + 16 * np.finfo(float).eps)
            and ratio < opts["max_ratio"]
        ):
            ratio *= 2
    # An isotropic fine stencil is needed for the strict 2-D immersed-boundary kernel.
    common_h = min(spacings[j] for j in active) / ratio
    plan = {}
    for j, a in enumerate(dimensions):
        n, h, origin, guard = int(counts[j]), float(spacings[j]), float(origins[j]), int(guards[j])
        mask = np.zeros(n, dtype=bool)
        hf = (common_h if dimensions == "xy" else h / ratio) if j in active else h
        if j in active and ratio > 1:
            bands = opts.get("regions", {}).get(a)
            if bands is None:
                if not len(geometry):
                    raise ValueError(f"provide wall points or physical refinement regions on {a}")
                tags = np.floor((geometry[:, j] - origin) / h + 1e-12).astype(int)
                if a in periodic:
                    tags %= n
                if np.any((tags < guard) | (tags >= n - guard)):
                    raise ValueError(f"wall markers on {a} extend outside the physical domain")
                for offset in range(-opts["padding"], opts["padding"] + 1):
                    ids = tags + offset
                    ids = ids % n if a in periodic else np.clip(ids, guard, n - guard - 1)
                    mask[ids] = True
            else:
                for left, right in bands:
                    if (
                        left < origin + guard * h - 1e-10 * h
                        or right > origin + (n - guard) * h + 1e-10 * h
                    ):
                        raise ValueError(
                            f"refinement interval on {a} extends outside the physical domain"
                        )
                    lo = math.floor((left - origin) / h + 1e-12) - opts["padding"]
                    hi = math.ceil((right - origin) / h - 1e-12) + opts["padding"]
                    ids = np.arange(lo, max(hi, lo + 1))
                    ids = ids % n if a in periodic else np.clip(ids, guard, n - guard - 1)
                    mask[ids] = True
        transition = opts["transition"]
        if a in periodic and mask.any() and transition:
            # Do not put a spacing jump at the periodic seam.
            if mask[:transition].any() or mask[-transition:].any():
                mask[:transition] = True
                mask[-transition:] = True
        for lo, hi in _runs(~mask):
            if lo > guard and hi < n - guard and hi - lo < 2 * transition:
                mask[lo:hi] = True
        runs = _runs(mask)
        if runs and guard and (runs[0][0] <= guard or runs[-1][1] >= n - guard):
            raise ValueError(f"the refined wall support on {a} reaches the absorbing layer")
        plan[a] = dict(
            n=n,
            origin=origin,
            coarse_h=h,
            fine_h=hf,
            guard=guard,
            periodic=a in periodic,
            transition=transition,
            bands=[list(pair) for pair in runs],
        )
    ref_h = min(p["fine_h"] if p["bands"] else p["coarse_h"] for p in plan.values())
    return dict(kind="wall_bands", h=ref_h, ratio=ratio, **plan)


@dataclass(frozen=True)
class Axis:
    faces: np.ndarray
    centers: np.ndarray
    widths: np.ndarray  # quadrature widths for the mapped DRP operators
    fine: tuple


def _transition(start, stop, h_left, h_right):
    length = stop - start
    count = max(1, int(round(0.5 * length * (1 / h_left + 1 / h_right))))
    d0, d1 = 1 / h_left, 1 / h_right
    correction = count / length - (d0 + d1) / 2

    def density(t):
        switch = t**3 * (10 + t * (-15 + 6 * t))
        return d0 + (d1 - d0) * switch + correction * 140 * (t * (1 - t)) ** 3

    def integral(t):
        return length * (
            d0 * t
            + (d1 - d0) * t**4 * (2.5 + t * (-3 + t))
            + correction * t**4 * (35 + t * (-84 + t * (70 - 20 * t)))
        )

    if density(np.linspace(0, 1, 65)).min() <= 0:
        raise ValueError("refinement transition is too short for the requested spacings")
    target = np.arange(2 * count + 1) * 0.5
    low = np.zeros_like(target)
    high = np.ones_like(target)
    for _ in range(48):
        mid = (low + high) / 2
        below = integral(mid) < target
        low = np.where(below, mid, low)
        high = np.where(below, high, mid)
    t = (low + high) / 2
    faces = start + length * t[::2]
    faces[0], faces[-1] = start, stop
    widths = 1 / density(t[1::2])
    # Match the exact transition length in the discrete conservation norm.
    widths *= length / widths.sum()
    return faces, start + length * t[1::2], widths


def build_axis(plan):
    n, h, hf = plan["n"], plan["coarse_h"], plan["fine_h"]
    origin, guard, transition = plan["origin"], plan["guard"], plan["transition"]
    parts = []
    fine = []

    def uniform(start, stop, spacing, tag):
        if stop - start < 1e-10 * h:
            return
        count = int(round((stop - start) / spacing))
        if count < 1 or not np.isclose(count * spacing, stop - start, rtol=0, atol=1e-8 * h):
            raise ValueError("uniform refinement interval does not fit its physical grid")
        faces = start + np.arange(count + 1) * spacing
        faces[-1] = stop
        if tag:
            first = sum(len(p[1]) for p in parts)
            fine.append((first, first + count))
        parts.append((faces, (faces[:-1] + faces[1:]) / 2, np.full(count, spacing)))

    pos = origin
    for lo, hi in plan["bands"]:
        pre = origin + max(guard, lo - transition) * h
        post = origin + min(n - guard, hi + transition) * h
        reference = origin + guard * h
        left = reference + math.floor(((origin + lo * h) - reference) / hf + 1e-10) * hf
        right = reference + math.ceil(((origin + hi * h) - reference) / hf - 1e-10) * hf
        if left < pre - 1e-9 * h or right > post + 1e-9 * h:
            raise ValueError("a noncommensurate fine interval needs a transition on both ends")
        uniform(pos, pre, h, False)
        if left - pre > 1e-9 * h:
            parts.append(_transition(pre, left, h, hf))
        uniform(left, right, hf, True)
        if post - right > 1e-9 * h:
            parts.append(_transition(right, post, hf, h))
        pos = post
    uniform(pos, origin + n * h, h, False)
    faces = np.concatenate([np.array([origin]), *(p[0][1:] for p in parts)])
    centers = np.concatenate([p[1] for p in parts])
    widths = np.concatenate([p[2] for p in parts])
    if not (np.all(np.diff(faces) > 0) and np.all(widths > 0) and np.isclose(widths.sum(), n * h)):
        raise ArithmeticError("invalid wall-refined axis")
    for arr in (faces, centers, widths):
        arr.setflags(write=False)
    return Axis(faces, centers, widths, tuple(fine))


def should_regrid(option, iteration):
    if option is None or iteration == 0:
        return False
    return _regrid_interval(option) > 0 and iteration % _regrid_interval(option) == 0


@lru_cache(maxsize=128)
def _regrid_interval(option):
    return json.loads(option).get("regrid_every", 0)
