"""LDDRK time step (stage loop) of the strict 2D path."""

from __future__ import annotations

import numpy as np

from ..lddrk import coefficients
from ..stencil import drp7
from .filter import maybe_filter_inside_stage
from .fluxes import update_fluxes, update_primitive_variables
from .pml import pml_source
from .solid_damping import apply_solid_damping
from .stage_kernels import fused_drp_residual
from .state import State2D
from .timing import phase
from .viscous import viscosity_stress_term
from .vsad import artificial_viscosity
from .workspace import ensure_workspace


def flux_derivative_with_virtual_boundary(
    field: np.ndarray,
    delta: float,
    *,
    axis: int,
    reference_value: float,
    na: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """DRP7 flux derivative of the single-rank path.

    On a single rank the derivative spans the whole local block and ``drp7``
    applies its one-sided boundary stencils at the outer edges; no virtual
    far-field flux layer is used. ``reference_value`` and ``na`` are unused
    and kept for call-site compatibility. ``out`` optionally supplies a
    reused result buffer (fully overwritten).
    """

    _ = reference_value, na
    return drp7(field, delta, axis=axis, out=out)


def lddrk_stage_count(config, iteration: int) -> int:
    """Stage count of a step: the alternating 6/5-stage LDDRK pair.

    With ``lddrk_alternate`` the one-based step number ``n = iteration + 1``
    selects 6 stages for odd ``n`` and 5 stages for even ``n``; otherwise every
    step uses ``config.lddrk_stages``. ``iteration`` is the zero-based index of
    the step being taken.
    """

    if not getattr(config, "lddrk_alternate", False):
        return config.lddrk_stages
    return 6 if (iteration + 1) % 2 == 1 else 5


def evaluate_stage_sources(state: State2D, ws=None) -> None:
    """Rebuild the source arrays ``S``/``SAu`` for the current ``F``/``Au``.

    Order: PML source (``pml_source``) -> interior solid damping (optional,
    ``solid_damping_flag``) -> artificial damping (VSAD, optional,
    ``vsad_flag``). Called once per step before the viscous term and at the
    end of every LDDRK stage but the last, after ``update_fluxes`` rebuilt the
    fluxes and BEFORE the viscous term, so the Hu/Li beta correction always
    sees the inviscid flux.
    """

    ws = ws or ensure_workspace(state)
    pml_source(state, ws.sigma_x, ws.sigma_y, f_ref_stack=ws.f_ref_stack)
    apply_solid_damping(state)
    artificial_viscosity(state)


def lddrk_step_2d(
    state: State2D,
    time: float = 0.0,
    stages: int | None = None,
    ib=None,
    filter_sigma=None,
):
    """Advance one LDDRK time step of the 2D equations.

    Contract: on entry ``F``/``G`` hold the fluxes of the current ``Q`` and
    ``S``/``SAu`` hold the sources evaluated from them (the solver calls
    :func:`evaluate_stage_sources` right after ``update_conservative_variables``).
    Per stage ``i`` with the low-storage coefficients ``(alpha_i, beta_i)``:

    1. ``K *= alpha_i``, ``KAu *= alpha_i``
    2. ``K -= dt*dF/dxi`` / ``K -= dt*dG/deta`` with the PML auxiliary residuals
       in the sigma bands
    3. ``K -= S*dt``, ``Q += beta_i*K``; ``KAu -= SAu*dt``, ``Au += beta_i*KAu``
    4. every stage but the last: [``coupled_flag=1``] primitives from ``Q``
       (``update_primitive_variables``), then the IB forcing
       (``forcing_solver``), which rebuilds ``Q`` from the forced primitives
       -> [``coupled_filter_enabled``] background filter in x and y at the
       end-of-step time ``t + dt`` -> primitives and fluxes from ``Q``
       (``update_fluxes``) -> PML source (+ solid damping, VSAD) ->
       [``ns_flag=1``] viscous fluxes (``viscosity_stress_term``).

    Nothing happens after the last stage; the solver's post-step primitive
    update and forcing call follow. The in-stage forcing reads primitives
    refreshed from the stage's ``Q`` (stale primitives would discard the
    stage update when ``Q`` is rebuilt from them), and the in-stage filter
    runs after the forcing. Returns ``(cl_acc, cd_acc)``: the sum of the
    in-stage forcing-solver forces (backend scalars; ``0.0`` when ``ib`` is
    None), which the caller adds to the post-step forcing (``cl``/``cd``
    accumulate over every forcing call of the step).

    The PML auxiliary updates use dense ``sigma``-band float masks instead of
    boolean fancy-indexing (bit-identical because ``kau``/``sigma`` are exactly
    zero outside the bands). The loop operates on the stacked tensors so each
    DRP7 call differentiates all five flux variables of a direction.
    """

    cfg = state.config
    alpha, beta, _c = coefficients(cfg.lddrk_stages if stages is None else stages)
    ws = ensure_workspace(state)
    x_region, y_region = ws.x_region, ws.y_region
    k, kau = ws.k, ws.kau
    k[:] = 0.0
    kau[:] = 0.0
    q_stack = state.q_stack
    au_stack, sau_stack = state.au_stack, state.sau_stack
    s_stack = state.s_stack
    # Leading slice(None): all variables; the frozen na-cell rim is excluded.
    core = (slice(None), slice(cfg.na, cfg.ny - cfg.na), slice(cfg.na, cfg.nx - cfg.na))
    # The in-stage filter is evaluated at the END of the step being computed
    # (t + dt); the CUDA-graph stepper fills ``filter_sigma`` from the same
    # time, so eager and graphed paths agree.
    filter_time = time + cfg.dt

    cl_acc = 0.0
    cd_acc = 0.0
    n_stages = len(alpha)
    for stage_index, (a_i, b_i) in enumerate(zip(alpha, beta, strict=True)):
        with phase("residual_scale"):
            k[core] *= a_i
            kau *= a_i

        # x/y flux derivatives + residual accumulation, one fused pass per
        # direction (dispatched to reference/Triton/CuTe DSL by
        # config.stage_kernel via stage_kernels.fused_drp_residual).
        with phase("drp_x"):
            fused_drp_residual(state, ws, "x")
        with phase("drp_y"):
            fused_drp_residual(state, ws, "y")

        with phase("stage_update"):
            k[core] -= cfg.dt * s_stack[core]
            q_stack[core] += b_i * k[core]
            kau[:5] -= cfg.dt * sau_stack[:5] * x_region
            au_stack[:5] += b_i * kau[:5]
            kau[5:] -= cfg.dt * sau_stack[5:] * y_region
            au_stack[5:] += b_i * kau[5:]

        if stage_index == n_stages - 1:
            # Everything below runs for every stage but the last.
            break

        # Fully coupled IB forcing (coupled_flag=1): primitives from Q FIRST,
        # then forcing_solver, which rebuilds Q from the forced primitives.
        if ib is not None:
            from .ib import forcing_solver

            with phase("ib_forcing"):
                update_primitive_variables(state)
                cl_i, cd_i = forcing_solver(ib, state)
                cl_acc = cl_acc + cl_i
                cd_acc = cd_acc + cd_i

        # coupled_filter_enabled: background filter in x, then in y (no-op
        # otherwise). filter_conservative refreshes the primitives and fluxes
        # itself.
        with phase("filter_stage"):
            maybe_filter_inside_stage(state, filter_time, sigma=filter_sigma)

        # Primitives and fluxes from Q, then the PML source (+ solid damping,
        # VSAD), then the viscous fluxes.
        with phase("fluxes"):
            update_fluxes(state)
        with phase("pml_source"):
            evaluate_stage_sources(state, ws)
        with phase("viscous"):
            viscosity_stress_term(state)
    return cl_acc, cd_acc
