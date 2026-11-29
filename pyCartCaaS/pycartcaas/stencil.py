"""Spatial DRP7 stencils.

The coefficients below are the optimized seven-point DRP scheme: the
antisymmetric central stencil ``AA33`` and the one-sided boundary stencils
``AA06``/``AA15``/``AA24`` and ``AA42``/``AA51``/``AA60``. This module
deliberately provides only the stable central/one-sided DRP path needed for
baseline verification.
"""

from __future__ import annotations

from typing import Any

from .backend import Backend, get_backend

AA06 = (-2.192280339, 4.748611401, -5.108851915, 4.461567104, -2.833498741, 1.128328861, -0.203876371)
AA15 = (-0.209337622, -1.084875676, 2.147776050, -1.388928322, 0.768949766, -0.281814650, 0.048230454)
AA24 = (0.049041958, -0.468840357, -0.474760914, 1.273274737, -0.518484526, 0.166138533, -0.026369431)
AA33 = (
    -0.02084314277031176,
    0.166705904414580469,
    -0.770882380518225552,
    0.0,
    0.770882380518225552,
    -0.166705904414580469,
    0.02084314277031176,
)
AA42 = (0.026369431, -0.166138533, 0.518484526, -1.273274737, 0.474760914, 0.468840357, -0.049041958)
AA51 = (-0.048230454, 0.281814650, -0.768949766, 1.388928322, -2.147776050, 1.084875676, 0.209337622)
AA60 = (0.203876371, -1.128328861, 2.833498741, -4.461567104, 5.108851915, -4.748611401, 2.192280339)


def _slc(axis: int, start: int | None, stop: int | None, ndim: int) -> tuple[slice, ...]:
    items = [slice(None)] * ndim
    items[axis] = slice(start, stop)
    return tuple(items)


def _idx(axis: int, index: int, ndim: int) -> tuple[slice | int, ...]:
    items: list[slice | int] = [slice(None)] * ndim
    items[axis] = index
    return tuple(items)


def drp7(field: Any, dx: float, *, axis: int = -1, backend: Backend | None = None, out: Any = None) -> Any:
    """Return the DRP7 derivative along ``axis``.

    The first/last three points use optimized one-sided coefficients; the
    interior uses the antisymmetric seven-point DRP stencil. Arrays may be
    NumPy arrays or torch tensors.

    ``out`` may supply a preallocated result buffer (same shape/dtype as
    ``field``, not aliasing it); every element is overwritten, so a reused
    buffer is bit-identical to a fresh allocation.
    """

    if dx <= 0.0:
        raise ValueError("dx must be positive")

    backend = backend or get_backend("torch" if field.__class__.__module__.startswith("torch") else "numpy")
    ndim = field.ndim
    axis = axis % ndim
    n = field.shape[axis]
    if n < 7:
        raise ValueError("DRP7 requires at least seven points on the selected axis")

    if out is None:
        out = backend.zeros_like(field)

    one_sided = (AA06, AA15, AA24)
    for row, coeffs in enumerate(one_sided):
        value = 0
        for offset, coeff in enumerate(coeffs):
            value = value + coeff * field[_idx(axis, offset, ndim)]
        out[_idx(axis, row, ndim)] = value / dx

    for row, coeffs in zip((n - 3, n - 2, n - 1), (AA42, AA51, AA60), strict=True):
        start = row - 4 if row == n - 3 else row - 5 if row == n - 2 else row - 6
        value = 0
        for offset, coeff in enumerate(coeffs):
            value = value + coeff * field[_idx(axis, start + offset, ndim)]
        out[_idx(axis, row, ndim)] = value / dx

    # Accumulate in place (0 + a == a and += preserves the addition order, so
    # this is bit-identical to a zeros-then-add chain).
    center = AA33[0] * field[_slc(axis, 0, n - 6, ndim)]
    for rel, coeff in zip(range(-2, 4), AA33[1:], strict=True):
        center += coeff * field[_slc(axis, 3 + rel, n - 3 + rel, ndim)]
    out[_slc(axis, 3, n - 3, ndim)] = center / dx
    return out
