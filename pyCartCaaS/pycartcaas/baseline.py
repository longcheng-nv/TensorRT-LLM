"""Minimal CPU baseline case: periodic scalar advection with DRP7 + LDDRK."""

from __future__ import annotations

from dataclasses import dataclass

from .backend import Backend, get_backend
from .halo import fill_periodic_halo
from .lddrk import lddrk_step
from .mesh import FieldLayout
from .pml import apply_axis_damping, polynomial_sigma
from .stencil import drp7


@dataclass(frozen=True)
class BaselineConfig:
    """Small periodic scalar-advection case exercising the DRP7/LDDRK building blocks."""

    nx: int = 64
    ny: int = 1
    nz: int = 1
    na: int = 4
    cfl: float = 0.2
    steps: int = 10
    velocity: float = 1.0
    length: float = 1.0
    npml: int = 0
    stages: int = 5
    backend: str = "numpy"
    device: str = "cpu"


def _sinusoid(layout: FieldLayout, backend: Backend, length: float):
    xp = backend.xp
    q = backend.zeros(layout.shape)
    interior = layout.interior
    x = backend.asarray([(i + 0.5) * length / layout.nx for i in range(layout.nx)])
    values = xp.sin(2.0 * xp.pi * x / length)
    q[interior] = values.reshape((1, 1, layout.nx))
    fill_periodic_halo(q, layout.na, axes=(-1,))
    return q


def run_baseline(config: BaselineConfig = BaselineConfig()) -> dict[str, float]:
    """Run a CPU scalar-advection baseline and return simple diagnostics."""

    backend = get_backend(config.backend, config.device)
    layout = FieldLayout(config.nx, config.ny, config.nz, config.na)
    dx = config.length / config.nx
    dt = config.cfl * dx / abs(config.velocity)
    sigma = polynomial_sigma(layout.shape[-1], config.npml, backend=backend)
    q0 = _sinusoid(layout, backend, config.length)

    def rhs(state, _stage_fraction):
        q = state["q"]
        fill_periodic_halo(q, layout.na, axes=(-1,))
        dqdx = drp7(q, dx, axis=-1, backend=backend)
        return {"q": -config.velocity * dqdx + apply_axis_damping(q, sigma, axis=-1)}

    state = {"q": q0}
    for _ in range(config.steps):
        state = lddrk_step(state, rhs, dt, stages=config.stages, backend=backend)
        fill_periodic_halo(state["q"], layout.na, axes=(-1,))

    qn = backend.to_numpy(state["q"][layout.interior])
    q_initial = backend.to_numpy(q0[layout.interior])
    mass_initial = float(q_initial.sum())
    mass_final = float(qn.sum())
    return {
        "nx": float(config.nx),
        "steps": float(config.steps),
        "dt": float(dt),
        "mass_initial": mass_initial,
        "mass_final": mass_final,
        "mass_error": abs(mass_final - mass_initial),
        "linf": float(abs(qn).max()),
    }
