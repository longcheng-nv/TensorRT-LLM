"""Small PML helpers for CPU baseline experiments."""

from __future__ import annotations

from typing import Any

from .backend import Backend, get_backend


def polynomial_sigma(
    n: int,
    npml: int,
    *,
    sigma0: float = 20.0,
    order: int = 2,
    backend: Backend | None = None,
) -> Any:
    """Return a one-dimensional damping profile with PML on both ends."""

    if n <= 0:
        raise ValueError("n must be positive")
    if npml < 0:
        raise ValueError("npml must be non-negative")
    if 2 * npml > n:
        raise ValueError("npml is too large for the selected dimension")

    backend = backend or get_backend()
    sigma = [0.0] * n
    if npml == 0:
        return backend.asarray(sigma)

    for i in range(npml):
        value = sigma0 * ((npml - i) / npml) ** order
        sigma[i] = value
        sigma[n - 1 - i] = value
    return backend.asarray(sigma)


def apply_axis_damping(field: Any, sigma: Any, *, axis: int = -1) -> Any:
    """Return ``-sigma * field`` broadcast along an axis."""

    shape = [1] * field.ndim
    shape[axis % field.ndim] = sigma.shape[0]
    return -sigma.reshape(tuple(shape)) * field
