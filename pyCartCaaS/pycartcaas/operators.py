"""Operator registry for backend-specialized CartCaaS-Py kernels.

A teaching example: this registry belongs to the MVP path and demonstrates
the dispatch pattern only; the GPU kernels do not go through it. The strict
path has its own kernel seam: ``core2d/stage_kernels.py`` (fused
DRP7+residual, Triton + CuTe DSL) and ``core2d/viscous_kernels.py`` (fused
viscous term, Triton + CuTe DSL), selected by ``CaseConfig2D.stage_kernel``
and gated by the operator-golden / parity tests. New kernel work goes there —
do not extend this registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .config import CaseConfig, KernelBackend
from .halo import fill_periodic_halo
from .pml import apply_axis_damping, polynomial_sigma
from .stencil import drp7


DerivativeFn = Callable[[Any, float, int], Any]
HaloFn = Callable[[Any, int, tuple[int, ...]], Any]


class KernelBackendUnavailable(RuntimeError):
    """Raised when a requested generated-kernel backend is only a placeholder."""


@dataclass
class OperatorRegistry:
    """Dispatch numerical kernels while keeping generated backends pluggable."""

    config: CaseConfig
    target: KernelBackend
    derivative_fn: DerivativeFn | None = None
    halo_fn: HaloFn | None = None
    backend_slots: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.backend_slots.update(
            {
                "numpy": "reference slice kernels",
                "torch": "torch tensor slice kernels",
                "triton": "placeholder for fused stencil/RK kernels",
                "cute_dsl": "placeholder for NVIDIA CuTe DSL kernels",
            }
        )
        if self.target in {"triton", "cute_dsl"}:
            # The state can still live in PyTorch; generated kernels are enabled
            # incrementally by registering concrete functions.
            self.derivative_fn = self.derivative_fn or _missing_generated_backend(self.target, "derivative")
            self.halo_fn = self.halo_fn or _missing_generated_backend(self.target, "halo")
        else:
            self.derivative_fn = self.derivative_fn or _default_derivative
            self.halo_fn = self.halo_fn or _default_halo

    def derivative(self, field: Any, dx: float, *, axis: int) -> Any:
        return self.derivative_fn(field, dx, axis)

    def fill_halo(self, field: Any, na: int, *, axes: tuple[int, ...]) -> Any:
        return self.halo_fn(field, na, axes)

    def pml_damping(self, field: Any, *, backend: Any) -> Any:
        if not self.config.runtime.enable_pml or self.config.grid.npml == 0:
            return backend.zeros_like(field)

        damping = backend.zeros_like(field)
        sigmas = self.pml_sigmas(backend)
        for axis, sigma in sigmas:
            damping = damping + apply_axis_damping(field, sigma, axis=axis)
        return damping

    def pml_sigmas(self, backend: Any) -> tuple[tuple[int, Any], ...]:
        layout_shape = (
            self.config.grid.nz + 2 * self.config.grid.na,
            self.config.grid.ny + 2 * self.config.grid.na,
            self.config.grid.nx + 2 * self.config.grid.na,
        )
        npml = self.config.grid.npml
        sigma0 = self.config.runtime.pml_sigma0
        sigmas: list[tuple[int, Any]] = []
        for axis, n in ((-1, layout_shape[-1]), (-2, layout_shape[-2]), (-3, layout_shape[-3])):
            if n > 2 * npml:
                sigmas.append((axis, polynomial_sigma(n, npml, sigma0=sigma0, backend=backend)))
        return tuple(sigmas)

    def register_derivative(self, derivative_fn: DerivativeFn) -> None:
        self.derivative_fn = derivative_fn

    def register_halo(self, halo_fn: HaloFn) -> None:
        self.halo_fn = halo_fn


def _default_derivative(field: Any, dx: float, axis: int) -> Any:
    return drp7(field, dx, axis=axis)


def _default_halo(field: Any, na: int, axes: tuple[int, ...]) -> Any:
    return fill_periodic_halo(field, na, axes=axes)


def _missing_generated_backend(target: str, kernel: str):
    def _missing(*_args, **_kwargs):
        raise KernelBackendUnavailable(
            f"{target!r} {kernel} kernel is not registered yet; use target='torch' "
            "or register a generated kernel implementation."
        )

    return _missing


def make_operator_registry(config: CaseConfig) -> OperatorRegistry:
    return OperatorRegistry(config=config, target=config.runtime.kernel_backend)
