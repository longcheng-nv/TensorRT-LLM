"""Low-dissipation/low-dispersion Runge-Kutta stepping."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .backend import Backend, get_backend

AFA5 = (0.0, -0.6051226, -2.0437564, -0.7406999, -4.4231765)
BETA5 = (0.2687454, 0.8014706, 0.5051570, 0.5623568, 0.0590065)
C5 = (0.0, 0.2687454, 0.5852280, 0.6827066, 1.1646854)

AFA6 = (0.0, -0.4412737, -1.0739820, -1.7063570, -2.7979293, -4.0913537)
BETA6 = (0.1158488, 0.3728769, 0.7379536, 0.5798110, 1.0312849, 0.15)
C6 = (0.0, 0.1158485, 0.3241850, 0.6193208, 0.8034472, 0.9184166)

State = Mapping[str, Any]
RhsFn = Callable[[dict[str, Any], float], dict[str, Any]]


def coefficients(stages: int) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    if stages == 5:
        return AFA5, BETA5, C5
    if stages == 6:
        return AFA6, BETA6, C6
    raise ValueError("only the 5- and 6-stage LDDRK schemes are supported")


def lddrk_step(
    state: State,
    rhs: RhsFn,
    dt: float,
    *,
    stages: int = 5,
    backend: Backend | None = None,
) -> dict[str, Any]:
    """Advance ``state`` by one LDDRK step.

    ``rhs`` receives the current stage state and the stage time fraction ``c``;
    it returns derivatives for the same keys. The recurrence follows the
    low-storage form:

    ``residual = alpha_i * residual + rhs(state)``
    ``state = state + beta_i * dt * residual``
    """

    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if not state:
        raise ValueError("state must contain at least one field")

    first = next(iter(state.values()))
    backend = backend or get_backend("torch" if first.__class__.__module__.startswith("torch") else "numpy")
    alpha, beta, c = coefficients(stages)
    current = {name: value for name, value in state.items()}
    residual = {name: backend.zeros_like(value) for name, value in state.items()}

    for a_i, b_i, c_i in zip(alpha, beta, c, strict=True):
        deriv = rhs(current, c_i)
        missing = set(current) - set(deriv)
        if missing:
            raise KeyError(f"rhs did not return derivatives for: {sorted(missing)}")
        for name in current:
            residual[name] = a_i * residual[name] + deriv[name]
            current[name] = current[name] + b_i * dt * residual[name]

    return current
