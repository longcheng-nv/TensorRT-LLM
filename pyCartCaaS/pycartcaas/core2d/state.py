"""Explicit array state of the strict single-rank 2D path (primitives, Q/F/G, PML Au/S/SAu)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..backend import Backend, get_backend
from .config import CaseConfig2D
from .mesh import Mesh2D


Q_NAMES = ("q1", "q2", "q3", "q4", "q5")
AU_NAMES = (
    "au11",
    "au12",
    "au13",
    "au14",
    "au15",
    "au21",
    "au22",
    "au23",
    "au24",
    "au25",
)
SAU_NAMES = tuple(name.replace("au", "sau", 1) for name in AU_NAMES)


@dataclass
class State2D:
    config: CaseConfig2D
    mesh: Mesh2D
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    p: np.ndarray
    rho: np.ndarray
    backend: Backend = field(default_factory=lambda: get_backend("numpy"))
    q: dict[str, np.ndarray] = field(default_factory=dict)
    f: dict[str, np.ndarray] = field(default_factory=dict)
    g: dict[str, np.ndarray] = field(default_factory=dict)
    au: dict[str, np.ndarray] = field(default_factory=dict)
    s: dict[str, np.ndarray] = field(default_factory=dict)
    sau: dict[str, np.ndarray] = field(default_factory=dict)
    # The dicts above are per-variable views into these
    # stacked base tensors (q/f/g/s: (5, ny, nx); au/sau: (10, ny, nx)).
    # In-place writes through either alias hit the same memory; hot-path code
    # (LDDRK, PML source, filter) operates on the stacks so one kernel covers
    # all variables of a direction. Never rebind a dict entry — write through
    # ``[...]``/``[:]``/augmented assignment only.
    q_stack: Any = field(default=None, repr=False)
    f_stack: Any = field(default=None, repr=False)
    g_stack: Any = field(default=None, repr=False)
    au_stack: Any = field(default=None, repr=False)
    s_stack: Any = field(default=None, repr=False)
    sau_stack: Any = field(default=None, repr=False)
    # Lazily built hot-path buffer arena (see core2d/workspace.py). Caches
    # the static PML sigma fields and preallocated LDDRK scratch; must be
    # invalidated if the mesh geometry ever changes.
    workspace: Any = field(default=None, repr=False)

    @classmethod
    def allocate(cls, config: CaseConfig2D, mesh: Mesh2D | None = None) -> "State2D":
        backend = get_backend(config.backend, config.device)
        if mesh is None:
            if config.mesh_mode == "stretched":
                mesh = Mesh2D.from_stretched(config)
            else:
                mesh = Mesh2D.uniform_cartesian(config)
        elif mesh.shape != (config.ny, config.nx):
            raise ValueError(
                f"custom mesh shape {mesh.shape} does not match config (ny, nx)="
                f"{(config.ny, config.nx)}"
            )
        mesh = mesh.to_backend(backend)
        shape = mesh.shape
        state = cls(
            config=config,
            mesh=mesh,
            backend=backend,
            # The whole field, including the frozen na-cell rim, starts at the
            # uniform background flow U=Ma. Without this the x-PML beta
            # reference-flux term is unbalanced at t=0 and the frozen rim pins
            # a wrong far-field state for mach > 0.
            u=backend.full(shape, config.mach),
            v=backend.zeros(shape),
            w=backend.zeros(shape),
            p=backend.full(shape, config.p_inlet),
            rho=backend.full(shape, config.rho_inlet),
        )
        state.q_stack = backend.zeros((len(Q_NAMES), *shape))
        state.f_stack = backend.zeros((len(Q_NAMES), *shape))
        state.g_stack = backend.zeros((len(Q_NAMES), *shape))
        state.au_stack = backend.zeros((len(AU_NAMES), *shape))
        state.s_stack = backend.zeros((len(Q_NAMES), *shape))
        state.sau_stack = backend.zeros((len(SAU_NAMES), *shape))
        state.q = {name: state.q_stack[i] for i, name in enumerate(Q_NAMES)}
        state.f = {name: state.f_stack[i] for i, name in enumerate(Q_NAMES)}
        state.g = {name: state.g_stack[i] for i, name in enumerate(Q_NAMES)}
        state.au = {name: state.au_stack[i] for i, name in enumerate(AU_NAMES)}
        state.s = {name: state.s_stack[i] for i, name in enumerate(Q_NAMES)}
        state.sau = {name: state.sau_stack[i] for i, name in enumerate(SAU_NAMES)}
        return state

    def invalidate_workspace(self) -> None:
        """Drop cached sigma fields/masks/scratch after any mesh change."""

        self.workspace = None

    def copy_conservative(self) -> dict[str, np.ndarray]:
        return {name: self.q[name].copy() for name in Q_NAMES}

    def copy_auxiliary(self) -> dict[str, np.ndarray]:
        return {name: self.au[name].copy() for name in AU_NAMES}

    @property
    def shape(self) -> tuple[int, int]:
        return self.u.shape

    @property
    def physical_pressure(self) -> np.ndarray:
        return self.p[self.config.physical_slice]

    @property
    def mesh_x(self) -> np.ndarray:
        return self.mesh.x

    @property
    def mesh_y(self) -> np.ndarray:
        return self.mesh.y


def make_cylinder_geometry(config: CaseConfig2D) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * np.pi, config.cylinder_points, endpoint=False)
    points = np.zeros((config.cylinder_points, 3))
    normals = np.zeros_like(points)
    # The built-in cylinder is centred at config.centre.
    points[:, 0] = config.centre[0] + config.cylinder_radius * np.cos(theta)
    points[:, 1] = config.centre[1] + config.cylinder_radius * np.sin(theta)
    normals[:, 0] = np.cos(theta)
    normals[:, 1] = np.sin(theta)
    cell_s = np.full(config.cylinder_points, 2.0 * np.pi * config.cylinder_radius / config.cylinder_points)
    return points, normals, cell_s
