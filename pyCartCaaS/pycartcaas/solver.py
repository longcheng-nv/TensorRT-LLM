"""CartCaaS-Py MVP solver runtime."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import CaseConfig
from .euler import euler_rhs
from .ibm import BodyForceHook
from .lddrk import lddrk_step
from .operators import OperatorRegistry, make_operator_registry
from .state import FlowState


@dataclass
class CartCaaSSolver:
    """Pythonic MVP solver for the regular-grid time-marching path."""

    config: CaseConfig = field(default_factory=CaseConfig)
    state: FlowState | None = None
    operators: OperatorRegistry | None = None
    body_force: BodyForceHook = field(default_factory=BodyForceHook)
    time: float = 0.0
    iteration: int = 0

    @classmethod
    def initialize(cls, config: CaseConfig = CaseConfig()) -> "CartCaaSSolver":
        solver = cls(config=config)
        solver.state = FlowState.uniform_with_pressure_pulse(config)
        solver.operators = make_operator_registry(config)
        return solver

    def step(self) -> None:
        state = self._require_state()
        operators = self._require_operators()
        dt = self.config.dt

        def rhs(q_fields, stage_fraction):
            rhs_fields = euler_rhs(q_fields, self.config, operators, state.backend)
            stage_state = state.copy_with_q(q_fields)
            return self.body_force.apply(rhs_fields, stage_state, self.time + stage_fraction * dt)

        state.q = lddrk_step(
            state.conservative_dict(),
            rhs,
            dt,
            stages=self.config.runtime.stages,
            backend=state.backend,
        )
        state.fill_periodic_halos()
        self.time += dt
        self.iteration += 1

    def run(self, steps: int | None = None) -> dict[str, float]:
        total_steps = self.config.runtime.steps if steps is None else steps
        for _ in range(total_steps):
            self.step()
        return self.diagnostics()

    def diagnostics(self) -> dict[str, float]:
        state = self._require_state()
        primitive = state.primitive_dict()
        interior = state.layout.interior
        rho = state.backend.to_numpy(primitive["rho"][interior])
        pressure = state.backend.to_numpy(primitive["p"][interior])
        energy = state.backend.to_numpy(state.q["q5"][interior])
        pressure_delta = pressure - self.config.physics.p0
        return {
            "time": float(self.time),
            "iteration": float(self.iteration),
            "mass": float(np.sum(rho)),
            "energy": float(np.sum(energy)),
            "rho_min": float(np.min(rho)),
            "p_min": float(np.min(pressure)),
            "pressure_linf": float(np.max(np.abs(pressure_delta))),
            "has_nan": float(
                np.isnan(rho).any() or np.isnan(pressure).any() or np.isnan(energy).any()
            ),
        }

    def _require_state(self) -> FlowState:
        if self.state is None:
            raise RuntimeError("solver is not initialized")
        return self.state

    def _require_operators(self) -> OperatorRegistry:
        if self.operators is None:
            raise RuntimeError("operator registry is not initialized")
        return self.operators
