"""Initial-field helpers shared by the example cases.

``potential_flow_start`` is backend-safe: the field is computed with NumPy on
the host copy of the mesh and written to the state's backend. It sets the
potential flow around a cylinder of radius R0:

    r >= R0:  U = Ma*(1 - R0^2*cos(2 theta)/r^2),  V = -Ma*R0^2*sin(2 theta)/r^2
    r <  R0:  mirrored polynomial fill that stays bounded inside the body
    rho = (1 - (gamma-1)*(U^2+V^2 - Ma^2)/2)^(1/(gamma-1))

A uniform pressure ``p = p_inlet`` is thermodynamically inconsistent with the
isentropic density (17.7% pressure mismatch at the shoulders for Ma=0.3, a
10x larger initial Euler momentum residual than the consistent field), so the
default sets the isentropic pressure ``p = p_inlet * rho**gamma``
(``isentropic_pressure=False`` keeps the uniform ``p = p_inlet``).
"""

from __future__ import annotations

import numpy as np

from .fluxes import update_conservative_variables


def potential_flow_start(solver, mach: float | None = None, *, isentropic_pressure: bool = True) -> None:
    state = solver.state
    cfg = solver.config
    b = state.backend
    mach = cfg.mach if mach is None else mach
    gamma = cfg.gamma
    r0 = cfg.cylinder_radius
    cx, cy = cfg.centre[0], cfg.centre[1]
    xi = 1.0e-6
    xx, yy = np.meshgrid(np.asarray(b.to_numpy(state.mesh_x)), np.asarray(b.to_numpy(state.mesh_y)), indexing="xy")
    xx = xx - cx
    yy = yy - cy
    r1 = np.sqrt(xx**2 + yy**2) + xi
    cos2t = 2.0 * (xx / r1) ** 2 - 1.0
    sin2t_r = 2.0 * xx * yy  # sin(2 theta) * r^2
    outer = r1 >= r0
    u = np.where(outer, mach * (1.0 - r0**2 * cos2t / r1**2), mach * (1.0 - r1**2 * cos2t / r0**2))
    v = np.where(outer, -mach * r0**2 * sin2t_r / r1**4, -mach * r1**2 * sin2t_r / r0**4)
    rho = (1.0 - (gamma - 1.0) * (u**2 + v**2 - mach**2) / 2.0) ** (1.0 / (gamma - 1.0))
    state.u[:] = b.asarray(u)
    state.v[:] = b.asarray(v)
    state.rho[:] = b.asarray(rho)
    if isentropic_pressure:
        state.p[:] = b.asarray(cfg.p_inlet * rho**gamma)
    else:
        state.p[:] = cfg.p_inlet
    update_conservative_variables(state)


def seed_wake_blob(solver, *, centre: tuple[float, float], width: float, amplitude: float, sign: float = 1.0) -> None:
    """Add a Gaussian v-velocity blob (vortex-shedding trigger) and rebuild Q."""

    state = solver.state
    b = state.backend
    xx, yy = np.meshgrid(np.asarray(b.to_numpy(state.mesh_x)), np.asarray(b.to_numpy(state.mesh_y)), indexing="xy")
    blob = amplitude * sign * np.exp(-((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2) / (2.0 * width**2))
    state.v += b.asarray(blob)
    update_conservative_variables(state)
