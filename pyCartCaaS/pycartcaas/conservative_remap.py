"""Conservative transfer between Cartesian product grids at a complete time step."""

import numpy as np


def _overlaps(old, new):
    """Overlap lengths and first moments about old volume centroids in the solver's quadrature norm."""
    old = np.asarray(old, dtype=float)
    new = np.asarray(new, dtype=float)
    if not (
        np.all(old > 0) and np.all(new > 0) and np.isclose(old.sum(), new.sum(), rtol=1e-12, atol=1e-14)
    ):
        raise ValueError("regridding requires positive widths and equal physical extents")
    a, b = [np.r_[0.0, np.cumsum(w, dtype=np.longdouble)].astype(float) for w in (old, new)]
    # Faces common to two physical grids must not leak tiny overlap weights across a PML interface.
    nearest = np.clip(np.searchsorted(a, b), 1, len(a) - 1)
    nearest = np.where(abs(b - a[nearest - 1]) < abs(b - a[nearest]), nearest - 1, nearest)
    same = abs(b - a[nearest]) <= 128 * np.finfo(float).eps * a[-1]
    b[same] = a[nearest[same]]
    b[-1] = a[-1]
    centers = 0.5 * (a[1:] + a[:-1])
    overlaps = []
    for j, (left, right) in enumerate(zip(b[:-1], b[1:])):
        lo = min(np.searchsorted(a[1:], left, side="right"), len(old) - 1)
        hi = min(np.searchsorted(a[:-1], right, side="left"), len(old))
        ids = np.arange(lo, hi)
        start, stop = np.maximum(left, a[ids]), np.minimum(right, a[ids + 1])
        weight = (stop - start) / (right - left)
        overlaps.append((ids, weight, weight * (0.5 * (start + stop) - centers[ids])))
    entries = max(len(row[0]) for row in overlaps)
    index = np.zeros((entries, len(new)), dtype=int)
    mass, moment = np.zeros_like(index, dtype=float), np.zeros_like(index, dtype=float)
    for j, (ids, weights, first) in enumerate(overlaps):
        index[: len(ids), j], mass[: len(ids), j], moment[: len(ids), j] = ids, weights, first
    return index, mass, moment


def transfer(field, old_widths, new_widths, periodic=(), *, linear=True):
    """Transfer physical conservative averages, with coordinate lists in x, y, z order.

    The optional limited linear reconstruction integrates exactly on each overlap.
    A constant reconstruction is a convex combination for positive density/internal energy.
    """
    gpu = type(field).__module__.startswith("torch")
    if gpu:
        import torch
    for j, (before, after) in enumerate(zip(old_widths, new_widths)):
        if np.array_equal(before, after):
            continue
        axis = -1 - j
        v = field.movedim(axis, -1) if gpu else np.moveaxis(field, axis, -1)
        if v.shape[-1] != len(before):
            raise ValueError("source shape disagrees with the transfer grid")
        ids, weight, moment = _overlaps(before, after)
        width = np.asarray(before)
        if gpu:
            ids = torch.as_tensor(ids, device=v.device)
            weight, moment = [
                torch.as_tensor(a, dtype=v.dtype, device=v.device) for a in (weight, moment)
            ]
        if linear:
            gap = 0.5 * (width + np.roll(width, 1))
            if gpu:
                backward = (v - v.roll(1, -1)) / torch.as_tensor(gap, dtype=v.dtype, device=v.device)
                forward = backward.roll(-1, -1)
                slope = torch.where(
                    backward * forward > 0,
                    backward.sign() * torch.minimum(backward.abs(), forward.abs()),
                    0.0,
                )
            else:
                backward = (v - np.roll(v, 1, -1)) / gap
                forward = np.roll(backward, -1, -1)
                slope = np.where(
                    backward * forward > 0,
                    np.sign(backward) * np.minimum(abs(backward), abs(forward)),
                    0.0,
                )
            if "xyz"[j] not in periodic:
                slope[..., 0] = 0.0
                slope[..., -1] = 0.0
        result = 0.0
        for k in range(len(ids)):
            values = v.index_select(-1, ids[k]) if gpu else v[..., ids[k]]
            result = result + weight[k] * values
            if linear:
                gradients = slope.index_select(-1, ids[k]) if gpu else slope[..., ids[k]]
                result = result + moment[k] * gradients
        field = (
            result.movedim(-1, axis).contiguous()
            if gpu
            else np.ascontiguousarray(np.moveaxis(result, -1, axis))
        )
    return field
