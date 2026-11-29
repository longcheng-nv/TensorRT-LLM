"""Conservative variables, Euler fluxes and primitive recovery of the strict 2D path."""

from __future__ import annotations

from .state import State2D


def update_conservative_variables(state: State2D) -> None:
    """Build ``Q = J*(rho, rho*u, rho*v, 0, E)`` from the primitives, then the fluxes (2D Euler)."""

    cfg = state.config
    jacobian = state.mesh.jacobian
    energy = state.p / (cfg.gamma - 1.0) + 0.5 * state.rho * (
        state.u * state.u + state.v * state.v + state.w * state.w
    )
    state.q["q1"][:] = jacobian * state.rho
    state.q["q2"][:] = jacobian * state.rho * state.u
    state.q["q3"][:] = jacobian * state.rho * state.v
    state.q["q4"][:] = 0.0
    state.q["q5"][:] = jacobian * energy
    update_fluxes(state)


def update_fluxes(state: State2D) -> None:
    """Rebuild the fluxes ``F``/``G`` and the primitives from ``Q`` (2D, metrics ``xi_x``/``eta_y``)."""

    q1 = state.q["q1"]
    q2 = state.q["q2"]
    q3 = state.q["q3"]
    q4 = state.q["q4"]
    q5 = state.q["q5"]
    jacobian = state.mesh.jacobian
    xi_x = state.mesh.xi_x.reshape(1, -1)
    eta_y = state.mesh.eta_y.reshape(-1, 1)
    u = q2 / q1
    v = q3 / q1
    w = state.backend.zeros_like(u)
    p = (state.config.gamma - 1.0) * (q5 - (q2 * q2 + q3 * q3 + q4 * q4) / (2.0 * q1)) / jacobian

    state.f["q1"][:] = xi_x * q2
    state.f["q2"][:] = xi_x * (q2 * u + jacobian * p)
    state.f["q3"][:] = xi_x * q2 * v
    state.f["q4"][:] = 0.0
    state.f["q5"][:] = xi_x * (q5 + jacobian * p) * u

    state.g["q1"][:] = eta_y * q3
    state.g["q2"][:] = eta_y * q3 * u
    state.g["q3"][:] = eta_y * (q3 * v + jacobian * p)
    state.g["q4"][:] = 0.0
    state.g["q5"][:] = eta_y * (q5 + jacobian * p) * v

    state.u[:] = u
    state.v[:] = v
    state.w[:] = w
    state.p[:] = p
    state.rho[:] = q1 / jacobian


def update_primitive_variables(state: State2D) -> None:
    """Recover the primitives ``rho, u, v, p`` (``w = 0``) from ``Q`` (2D)."""

    q1 = state.q["q1"]
    q2 = state.q["q2"]
    q3 = state.q["q3"]
    q4 = state.q["q4"]
    q5 = state.q["q5"]
    jacobian = state.mesh.jacobian
    state.rho[:] = q1 / jacobian
    state.u[:] = q2 / q1
    state.v[:] = q3 / q1
    state.w[:] = 0.0
    state.p[:] = (state.config.gamma - 1.0) * (
        q5 - (q2 * q2 + q3 * q3 + q4 * q4) / (2.0 * q1)
    ) / jacobian


def zero_sources(state: State2D) -> None:
    state.s_stack[...] = 0.0
    state.sau_stack[...] = 0.0
