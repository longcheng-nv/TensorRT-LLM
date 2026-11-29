"""Flow-state containers for CartCaaS-Py."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .backend import Backend, get_backend
from .config import CaseConfig
from .conservative import conservative_to_primitive, primitive_to_conservative
from .halo import fill_periodic_halo
from .mesh import FieldLayout


Q_NAMES = ("q1", "q2", "q3", "q4", "q5")
AXIS_TO_INDEX = {"z": -3, "y": -2, "x": -1}


@dataclass
class FlowState:
    """Conservative flow fields plus layout/backend metadata."""

    config: CaseConfig
    backend: Backend
    layout: FieldLayout
    q: dict[str, Any]
    pml: dict[str, Any]

    @classmethod
    def allocate(cls, config: CaseConfig) -> "FlowState":
        backend_name = "torch" if config.runtime.backend in {"torch", "triton", "cute_dsl"} else "numpy"
        backend = get_backend(backend_name, config.runtime.device)
        layout = FieldLayout(config.grid.nx, config.grid.ny, config.grid.nz, config.grid.na)
        q = {name: backend.zeros(layout.shape) for name in Q_NAMES}
        pml = {name: backend.zeros(layout.shape) for name in Q_NAMES}
        return cls(config=config, backend=backend, layout=layout, q=q, pml=pml)

    @classmethod
    def uniform_with_pressure_pulse(cls, config: CaseConfig) -> "FlowState":
        state = cls.allocate(config)
        primitive = state._uniform_primitive()
        state._add_pressure_pulse(primitive)
        state.q = primitive_to_conservative(**primitive, gamma=config.physics.gamma)
        state.fill_periodic_halos()
        return state

    def copy_with_q(self, q: dict[str, Any]) -> "FlowState":
        return FlowState(config=self.config, backend=self.backend, layout=self.layout, q=q, pml=self.pml)

    def conservative_dict(self) -> dict[str, Any]:
        return {name: self.q[name] for name in Q_NAMES}

    def primitive_dict(self) -> dict[str, Any]:
        return conservative_to_primitive(
            self.q["q1"],
            self.q["q2"],
            self.q["q3"],
            self.q["q4"],
            self.q["q5"],
            gamma=self.config.physics.gamma,
        )

    def fill_periodic_halos(self) -> None:
        axes = tuple(AXIS_TO_INDEX[axis] for axis in self.config.grid.periodic_axes)
        for field in self.q.values():
            fill_periodic_halo(field, self.layout.na, axes=axes)

    def _uniform_primitive(self) -> dict[str, Any]:
        physics = self.config.physics
        primitive = {
            "rho": self.backend.zeros(self.layout.shape) + physics.rho0,
            "u": self.backend.zeros(self.layout.shape) + physics.u0,
            "v": self.backend.zeros(self.layout.shape) + physics.v0,
            "w": self.backend.zeros(self.layout.shape) + physics.w0,
            "p": self.backend.zeros(self.layout.shape) + physics.p0,
        }
        return primitive

    def _add_pressure_pulse(self, primitive: dict[str, Any]) -> None:
        amplitude = self.config.physics.perturbation_amplitude
        if amplitude == 0.0:
            return

        xp = self.backend.xp
        grid = self.config.grid
        interior = self.layout.interior
        dx, dy, dz = self.config.spatial_steps
        x = self.backend.asarray([(i + 0.5) * dx - 0.5 * grid.length[0] for i in range(grid.nx)])
        y = self.backend.asarray([(j + 0.5) * dy - 0.5 * grid.length[1] for j in range(grid.ny)])
        z = self.backend.asarray([(k + 0.5) * dz - 0.5 * grid.length[2] for k in range(grid.nz)])
        zz = z.reshape((grid.nz, 1, 1))
        yy = y.reshape((1, grid.ny, 1))
        xx = x.reshape((1, 1, grid.nx))
        width = self.config.physics.perturbation_width * min(grid.length)
        pulse = amplitude * xp.exp(-(xx * xx + yy * yy + zz * zz) / (2.0 * width * width))
        primitive["p"][interior] = primitive["p"][interior] + pulse
