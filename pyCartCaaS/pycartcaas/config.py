"""Configuration objects for the CartCaaS-Py MVP solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


AxisName = Literal["x", "y", "z"]
EquationMode = Literal["euler", "linear_acoustic"]
KernelBackend = Literal["numpy", "torch", "triton", "cute_dsl"]


@dataclass(frozen=True)
class GridConfig:
    nx: int = 64
    ny: int = 1
    nz: int = 1
    length: tuple[float, float, float] = (1.0, 1.0, 1.0)
    na: int = 4
    npml: int = 0
    periodic_axes: tuple[AxisName, ...] = ("x",)

    def __post_init__(self) -> None:
        if self.nx <= 0 or self.ny <= 0 or self.nz <= 0:
            raise ValueError("grid dimensions must be positive")
        if self.na < 3:
            raise ValueError("DRP7 requires at least three ghost cells")
        if self.npml < 0:
            raise ValueError("npml must be non-negative")
        if any(value <= 0.0 for value in self.length):
            raise ValueError("domain lengths must be positive")
        unknown = set(self.periodic_axes) - {"x", "y", "z"}
        if unknown:
            raise ValueError(f"unknown periodic axes: {sorted(unknown)}")


@dataclass(frozen=True)
class PhysicsConfig:
    gamma: float = 1.4
    rho0: float = 1.0
    p0: float = 1.0
    u0: float = 0.0
    v0: float = 0.0
    w0: float = 0.0
    equation: EquationMode = "euler"
    perturbation_amplitude: float = 1.0e-3
    perturbation_width: float = 0.08

    def __post_init__(self) -> None:
        if self.gamma <= 1.0:
            raise ValueError("gamma must be greater than one")
        if self.rho0 <= 0.0 or self.p0 <= 0.0:
            raise ValueError("rho0 and p0 must be positive")
        if self.perturbation_width <= 0.0:
            raise ValueError("perturbation_width must be positive")


@dataclass(frozen=True)
class RuntimeConfig:
    cfl: float = 0.2
    steps: int = 1
    stages: int = 5
    backend: KernelBackend = "torch"
    device: str = "cpu"
    kernel_backend: KernelBackend = "torch"
    enable_pml: bool = False
    pml_sigma0: float = 20.0

    def __post_init__(self) -> None:
        if self.cfl <= 0.0:
            raise ValueError("cfl must be positive")
        if self.steps < 0:
            raise ValueError("steps must be non-negative")
        if self.stages not in {5, 6}:
            raise ValueError("stages must be 5 or 6")
        if self.backend not in {"numpy", "torch", "triton", "cute_dsl"}:
            raise ValueError(f"unsupported backend: {self.backend}")
        if self.kernel_backend not in {"numpy", "torch", "triton", "cute_dsl"}:
            raise ValueError(f"unsupported kernel backend: {self.kernel_backend}")


@dataclass(frozen=True)
class CaseConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @property
    def spatial_steps(self) -> tuple[float, float, float]:
        return (
            self.grid.length[0] / self.grid.nx,
            self.grid.length[1] / self.grid.ny,
            self.grid.length[2] / self.grid.nz,
        )

    @property
    def dt(self) -> float:
        dx, dy, dz = self.spatial_steps
        sound_speed = (self.physics.gamma * self.physics.p0 / self.physics.rho0) ** 0.5
        advective = max(abs(self.physics.u0), abs(self.physics.v0), abs(self.physics.w0))
        wave_speed = max(sound_speed + advective, 1.0e-12)
        active_steps = [dx]
        if self.grid.ny > 1:
            active_steps.append(dy)
        if self.grid.nz > 1:
            active_steps.append(dz)
        return self.runtime.cfl * min(active_steps) / wave_speed

