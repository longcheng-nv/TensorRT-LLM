"""Primitive/conservative variable transforms for validation cases."""

from __future__ import annotations

from typing import Any


def primitive_to_conservative(
    rho: Any,
    u: Any,
    v: Any,
    w: Any,
    p: Any,
    *,
    gamma: float = 1.4,
) -> dict[str, Any]:
    """Convert primitive variables to Euler conservative variables.

    This is the plain validation subset; the strict 2D path
    (``core2d.fluxes``) also applies the Jacobian and carries the PML
    auxiliary variables.
    """

    if gamma <= 1.0:
        raise ValueError("gamma must be greater than one")

    energy = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v + w * w)
    return {
        "q1": rho,
        "q2": rho * u,
        "q3": rho * v,
        "q4": rho * w,
        "q5": energy,
    }


def conservative_to_primitive(
    q1: Any,
    q2: Any,
    q3: Any,
    q4: Any,
    q5: Any,
    *,
    gamma: float = 1.4,
) -> dict[str, Any]:
    """Convert Euler conservative variables back to primitive variables."""

    if gamma <= 1.0:
        raise ValueError("gamma must be greater than one")

    rho = q1
    u = q2 / rho
    v = q3 / rho
    w = q4 / rho
    kinetic = 0.5 * rho * (u * u + v * v + w * w)
    p = (gamma - 1.0) * (q5 - kinetic)
    return {"rho": rho, "u": u, "v": v, "w": w, "p": p}
