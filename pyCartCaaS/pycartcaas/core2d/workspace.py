"""Preallocated hot-path buffers for the strict 2D solver.

Rebuilding the static PML ``sigma`` fields (a ~2*npml Python loop of
row/column writes) and reallocating every residual/derivative buffer on each
step would cost ~100+ extra kernel launches and allocations per step on the
torch/CUDA backend. Everything cached here is either constant for a
stationary mesh (``sigma``/region masks/reference fluxes) or an owned scratch
buffer whose contents are fully rewritten before use each step, so reusing it
is bit-identical to allocating it per step.

The workspace hangs off ``State2D.workspace`` and is built lazily on
the state's backend/device. If the mesh geometry ever changes, call
``State2D.invalidate_workspace()`` so the sigma fields and masks are
rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .pml import absorbing_coefficients
from .state import AU_NAMES, Q_NAMES, State2D


@dataclass
class Core2DWorkspace:
    """Owned by one ``State2D``; never shared between states."""

    # Static PML absorbing coefficients and derived region masks.
    sigma_x: Any
    sigma_y: Any
    core_mask: Any
    x_region: Any
    y_region: Any
    # Constant inlet reference x-fluxes as a (5, 1, 1) backend tensor for the
    # stacked PML beta correction (device-resident so the stage path
    # performs no H2D transfer).
    f_ref_stack: Any
    # Stacked LDDRK residual buffers and flux-derivative scratch
    # (k/dfx/dfy: (5, ny, nx); kau: (10, ny, nx)), zeroed or fully overwritten
    # at each use site.
    k: Any
    kau: Any
    dfx: Any
    dfy: Any
    # Viscous DRP scratch (lazily filled on the first ns_flag=1 evaluation).
    visc: dict[str, Any] = field(default_factory=dict)
    # Resolved fused-stage-kernel implementation, cached per
    # workspace so the dispatch cost is one attribute read per call. Rebuilt
    # with the workspace (invalidate_workspace also resets the choice).
    stage_kernel_impl: Any = None
    # Resolved fused-viscous implementation; same lifecycle.
    viscous_kernel_impl: Any = None
    # Per-state device data for the generated stage kernels (e.g. the fp64
    # [dt, 1/delta] scalar buffer). MUST live here, not in a per-device module
    # cache: dt/delta are config properties, and two solvers on one GPU would
    # otherwise silently share the first solver's values.
    stage_kernel_data: dict[str, Any] = field(default_factory=dict)
    # Float (ny, nx) mask that is 1 in the physical zone (incl. the frozen
    # na-rim rows that lie inside it) and 0 over the whole PML frame
    # (x < npml or x >= nx-npml, y < npml or y >= ny-npml). Multiplies the
    # viscous stresses/heat fluxes when ``config.viscous_pml_mask`` is set
    # (zero viscous band over the PML); always built, cheap.
    visc_mask: Any = None
    # Interior (solid) damping coefficient field sigma_s (ny, nx) and
    # the (2,) body-velocity target buffer; built by
    # ``solid_damping.ensure_solid_damping(state, ib)`` and refreshed whenever
    # the body moves. None until built / when solid_damping_flag == 0.
    solid_sigma: Any = None
    solid_target: Any = None
    # sigma_s * cell area (ny, nx), the quadrature weight of the
    # interior momentum sink reported as cl_damp/cd_damp (solid_damping_force).
    solid_weight: Any = None
    # Lazily evaluated ``jacobian == 1`` flag (filter form selection).
    unit_metrics: Any = None
    # Thesis 3.2.3: last adaptive discontinuity-capturing filter strengths
    # sigma^DC (ny, nx) of the x and y passes (``dc_filter.py``), written in
    # place every application for diagnostics/plots. Allocated here when
    # ``dc_filter_flag=1`` (so the CUDA-graph warm-up never allocates),
    # lazily otherwise.
    dc_sigma_x: Any = None
    dc_sigma_y: Any = None


def _core_mask(state: State2D) -> Any:
    """Float interior mask (1.0 inside the ``na`` halo, else 0.0)."""

    na = state.config.na
    mask = state.backend.zeros(state.shape)
    mask[na : state.shape[0] - na, na : state.shape[1] - na] = 1.0
    return mask


def reference_flux_stack(state: State2D) -> Any:
    """Inlet reference x-fluxes as a (5, 1, 1) backend tensor (Hu/Li beta)."""

    cfg = state.config
    rho = cfg.rho_inlet
    mach = cfg.mach
    p = cfg.p_inlet
    energy = p / (cfg.gamma - 1.0) + 0.5 * rho * mach * mach
    values = np.array(
        [rho * mach, rho * mach * mach + p, 0.0, 0.0, mach * (energy + p)]
    ).reshape(len(Q_NAMES), 1, 1)
    return state.backend.asarray(values)


def _viscous_pml_mask(state: State2D) -> Any:
    """Float mask: 1 inside the physical zone, 0 over the PML frame (symmetric band)."""

    npml = state.config.npml
    mask = state.backend.zeros(state.shape)
    mask[npml : state.shape[0] - npml, npml : state.shape[1] - npml] = 1.0
    return mask


def ensure_workspace(state: State2D) -> Core2DWorkspace:
    ws = state.workspace
    if ws is not None:
        return ws
    backend = state.backend
    sigma_x, sigma_y = absorbing_coefficients(state)
    core_mask = _core_mask(state)
    ws = Core2DWorkspace(
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        core_mask=core_mask,
        x_region=(sigma_x > 0.0) * core_mask,
        y_region=(sigma_y > 0.0) * core_mask,
        f_ref_stack=reference_flux_stack(state),
        k=backend.zeros((len(Q_NAMES), *state.shape)),
        kau=backend.zeros((len(AU_NAMES), *state.shape)),
        dfx=backend.zeros((len(Q_NAMES), *state.shape)),
        dfy=backend.zeros((len(Q_NAMES), *state.shape)),
        visc_mask=_viscous_pml_mask(state),
    )
    if state.config.dc_filter_flag == 1:
        ws.dc_sigma_x = backend.zeros(state.shape)
        ws.dc_sigma_y = backend.zeros(state.shape)
    state.workspace = ws
    return ws
