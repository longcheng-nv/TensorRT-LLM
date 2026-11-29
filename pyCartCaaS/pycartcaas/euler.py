"""Euler/acoustic RHS subset for the CartCaaS-Py MVP."""

from __future__ import annotations

from typing import Any

from .config import CaseConfig
from .conservative import conservative_to_primitive
from .operators import OperatorRegistry
from .state import AXIS_TO_INDEX, Q_NAMES


def euler_rhs(
    q: dict[str, Any],
    config: CaseConfig,
    operators: OperatorRegistry,
    backend: Any,
) -> dict[str, Any]:
    """Compute the MVP conservative Euler RHS on a uniform structured grid.

    This MVP path intentionally covers only the regular-grid part of the
    solver: DRP derivatives, conservative fluxes, periodic halo fill, and
    optional damping. Viscous terms, full PML auxiliary equations, and IB
    forcing are separate extension points.
    """

    if config.physics.equation != "euler":
        raise NotImplementedError(
            "CartCaaS-Py solver currently advances the MVP conservative Euler subset only; "
            "linear_acoustic is available only in the standalone visualization demo."
        )
    if config.runtime.enable_pml:
        raise NotImplementedError(
            "The PML is not implemented in the MVP euler_rhs; use the strict "
            "core2d path (pycartcaas.core2d) for PML cases."
        )

    axes = tuple(AXIS_TO_INDEX[axis] for axis in config.grid.periodic_axes)
    for field in q.values():
        operators.fill_halo(field, config.grid.na, axes=axes)

    primitive = conservative_to_primitive(q["q1"], q["q2"], q["q3"], q["q4"], q["q5"], gamma=config.physics.gamma)
    rho = primitive["rho"]
    u = primitive["u"]
    v = primitive["v"]
    w = primitive["w"]
    p = primitive["p"]
    energy = q["q5"]

    flux_x = {
        "q1": q["q2"],
        "q2": q["q2"] * u + p,
        "q3": q["q2"] * v,
        "q4": q["q2"] * w,
        "q5": (energy + p) * u,
    }
    rhs = {name: -operators.derivative(flux_x[name], config.spatial_steps[0], axis=-1) for name in Q_NAMES}

    if config.grid.ny > 1:
        flux_y = {
            "q1": q["q3"],
            "q2": q["q3"] * u,
            "q3": q["q3"] * v + p,
            "q4": q["q3"] * w,
            "q5": (energy + p) * v,
        }
        for name in Q_NAMES:
            rhs[name] = rhs[name] - operators.derivative(flux_y[name], config.spatial_steps[1], axis=-2)

    if config.grid.nz > 1:
        flux_z = {
            "q1": q["q4"],
            "q2": q["q4"] * u,
            "q3": q["q4"] * v,
            "q4": q["q4"] * w + p,
            "q5": (energy + p) * w,
        }
        for name in Q_NAMES:
            rhs[name] = rhs[name] - operators.derivative(flux_z[name], config.spatial_steps[2], axis=-3)

    for name in Q_NAMES:
        rhs[name] = rhs[name] + operators.pml_damping(q[name], backend=backend)

    # Keep inactive momentum components exactly quiet in lower-dimensional MVPs.
    if config.grid.ny == 1:
        rhs["q3"] = backend.zeros_like(rhs["q3"])
    if config.grid.nz == 1:
        rhs["q4"] = backend.zeros_like(rhs["q4"])
    return rhs
