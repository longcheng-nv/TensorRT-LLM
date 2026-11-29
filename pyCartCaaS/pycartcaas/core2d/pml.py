"""PML absorbing coefficients and source terms of the strict 2D path."""

from __future__ import annotations

import numpy as np

from .fluxes import zero_sources
from .state import State2D


def absorbing_coefficients(state: State2D) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial PML profiles ``sigma0 * (d/D)**pml_alpha`` (d: depth into the layer, D: its width)."""

    cfg = state.config
    sigma_x = state.backend.zeros(state.shape)
    sigma_y = state.backend.zeros(state.shape)
    d_left = state.mesh_x[cfg.npml] - state.mesh_x[0]
    d_right = state.mesh_x[-1] - state.mesh_x[-cfg.npml - 1]
    d_bottom = state.mesh_y[cfg.npml] - state.mesh_y[0]
    d_top = state.mesh_y[-1] - state.mesh_y[-cfg.npml - 1]

    for ix in range(cfg.npml):
        sigma_x[:, ix] = cfg.sigma0 * (abs(state.mesh_x[ix] - state.mesh_x[cfg.npml]) / d_left) ** cfg.pml_alpha
        rx = cfg.nx - cfg.npml + ix
        sigma_x[:, rx] = cfg.sigma0 * (
            abs(state.mesh_x[rx] - state.mesh_x[cfg.nx - cfg.npml - 1]) / d_right
        ) ** cfg.pml_alpha

    for iy in range(cfg.npml):
        sigma_y[iy, :] = cfg.sigma0 * (abs(state.mesh_y[iy] - state.mesh_y[cfg.npml]) / d_bottom) ** cfg.pml_alpha
        ty = cfg.ny - cfg.npml + iy
        sigma_y[ty, :] = cfg.sigma0 * (
            abs(state.mesh_y[ty] - state.mesh_y[cfg.ny - cfg.npml - 1]) / d_top
        ) ** cfg.pml_alpha
    return sigma_x, sigma_y


def pml_source(
    state: State2D,
    sigma_x: np.ndarray,
    sigma_y: np.ndarray,
    f_ref_stack: np.ndarray | None = None,
) -> None:
    """PML source terms ``S``/``SAu`` of the 2D single-rank path.

    With ``source_flag == 2`` the Gaussian source term is added to the
    continuity component of ``S`` first. Operates on the stacked tensors: one
    fused expression per PML face covers all five variables. Per-variable
    arithmetic is that of a per-variable loop, so the result is bit-identical
    to it. ``f_ref_stack`` optionally supplies the constant (5, 1, 1) inlet
    reference fluxes (cached in the solver workspace so the stage path
    performs no H2D transfer); when omitted it is rebuilt here.
    """

    cfg = state.config
    zero_sources(state)

    if cfg.source_flag == 2:
        xp = state.backend.xp
        xx, yy = xp.meshgrid(state.mesh_x, state.mesh_y, indexing="xy")
        radius2 = (xx - cfg.source_x) ** 2 + (yy - cfg.source_y) ** 2
        state.s["q1"] += state.mesh.jacobian * cfg.source_amplitude * xp.exp(cfg.source_gaussian_b * radius2)

    # Y faces: only sigma * Au is added for the Y auxiliary split (no beta term).
    # ``term`` is exactly zero outside the PML band (``sigma_y == 0`` there), so
    # the dense writes below are bit-identical to ``sigma_y > 0`` boolean
    # indexing while staying vectorized for GPU execution.
    term_y = sigma_y * state.au_stack[5:]
    state.s_stack += term_y
    state.sau_stack[5:] = term_y

    # X faces: include Hu/Li beta correction against inlet reference fluxes.
    if f_ref_stack is None:
        from .workspace import reference_flux_stack

        f_ref_stack = reference_flux_stack(state)
    correction = cfg.pml_beta * (
        state.f_stack / state.mesh.xi_x.reshape(1, 1, -1) - state.mesh.jacobian * f_ref_stack
    )
    term_x = sigma_x * (state.au_stack[:5] + correction)
    state.s_stack += term_x
    state.sau_stack[:5] = term_x
