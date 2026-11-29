"""Immersed-boundary hooks for the CartCaaS-Py MVP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .state import Q_NAMES


@dataclass(frozen=True)
class ImmersedBoundaryGeometry:
    """Minimal geometry container for the IB extension point."""

    points: Any | None = None
    normals: Any | None = None
    cell_area: Any | None = None

    @property
    def enabled(self) -> bool:
        return self.points is not None


class ForcingModel(Protocol):
    def apply(self, rhs: dict[str, Any], state: Any, time: float) -> dict[str, Any]:
        """Return RHS after applying immersed-boundary forcing."""


@dataclass
class NoOpForcing:
    """Default IB hook: returns the RHS unchanged (no interpolation/spreading on the MVP path)."""

    geometry: ImmersedBoundaryGeometry = field(default_factory=ImmersedBoundaryGeometry)

    def apply(self, rhs: dict[str, Any], _state: Any, _time: float) -> dict[str, Any]:
        return {name: rhs[name] for name in Q_NAMES}


@dataclass
class BodyForceHook:
    """Extension point for IB forcing implementations on the MVP path."""

    forcing_model: ForcingModel = field(default_factory=NoOpForcing)

    def apply(self, rhs: dict[str, Any], state: Any, time: float) -> dict[str, Any]:
        return self.forcing_model.apply(rhs, state, time)
