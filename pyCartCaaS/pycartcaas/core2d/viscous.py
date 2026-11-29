"""Viscous stress/heat fluxes of the 2D Navier-Stokes branch (``ns_flag=1``).

Applied once per step and inside every LDDRK stage but the last, after the
primitives and fluxes have been rebuilt from ``Q`` and after the source terms
(PML source, solid damping, VSAD), so the PML beta correction sees the
inviscid flux.

2D formulation (metric factors ``xi_x``/``eta_y``, DRP7 derivatives with
one-sided closures at the single-rank outer boundaries):

    T   = gamma * p / rho                       (nondimensional, T_inf = 1)
    mu  = Sutherland(T)/mu_ref
        = T**1.5 * (t_ref0 + 124) / (t_ref0*T + 124)   with t_ref0 = 288 K
    Sxx = mu * (2*u_x - (2/3)*(u_x + v_y))
    Syy = mu * (2*v_y - (2/3)*(u_x + v_y))
    Sxy = mu * (v_x + u_y)
    qx  = -mu * T_x ;  qy = -mu * T_y

    scaling:  S *= Ma/Re ;  q *= Ma / ((gamma-1) * Pr * Re)

    F2 -= J*xi*Sxx ;  F3 -= J*xi*Sxy ;  F5 -= J*xi*(u*Sxx + v*Sxy - qx)
    G2 -= J*eta*Sxy ;  G3 -= J*eta*Syy ;  G5 -= J*eta*(u*Sxy + v*Syy - qy)

With ``config.viscous_pml_mask`` (default True) the stresses are zeroed over
the whole PML frame (symmetric band x < npml / x >= nx-npml, y likewise), so
the PML stays the inviscid Hu/Li layer and the beta correction never sees
viscous F; False applies them everywhere. The generated Triton/CuTe kernels
apply the same predicate.
"""

from __future__ import annotations

from ..stencil import drp7
from .state import State2D
from .workspace import ensure_workspace


def sutherland_mu(t, t_ref0: float):
    """mu(T)/mu_ref (Sutherland law in ratio form) with T nondimensionalized by ``t_ref0``."""

    return t**1.5 * (t_ref0 + 124.0) / (t_ref0 * t + 124.0)


def viscosity_stress_term(state: State2D) -> None:
    """Subtract viscous stress/heat fluxes from F2,F3,F5 / G2,G3,G5 in place.

    Dispatches through the kernel seam: numpy/torch-CPU (and explicit
    ``stage_kernel="reference"``) run the bit-identical reference below; on
    CUDA with ``stage_kernel`` auto/triton/cute_dsl the whole term runs as
    ONE fused kernel (``viscous_kernels.py``, Triton or CuTe DSL matching
    the stage-kernel selection).
    """

    cfg = state.config
    if cfg.ns_flag != 1:
        return
    ws = ensure_workspace(state)
    impl = ws.viscous_kernel_impl
    if impl is None:
        from .stage_kernels import select_stage_kernel

        choice = select_stage_kernel(state)
        if choice == "triton":
            from .viscous_kernels import viscous_triton as impl
        elif choice == "cute_dsl":
            from .viscous_kernels import viscous_cute as impl
        else:
            impl = _viscous_reference
        ws.viscous_kernel_impl = impl
    impl(state, ws)


def _viscous_reference(state: State2D, ws) -> None:
    cfg = state.config
    xp = state.backend.xp
    delta = cfg.delta
    gamma = cfg.gamma

    u, v, p, rho = state.u, state.v, state.p, state.rho
    t = gamma * p / rho
    mu = sutherland_mu(t, cfg.t_ref0)

    # Directional DRP7 derivatives with the metric factors, one DRP7 call
    # per variable and direction (axis=-1 is x, axis=-2 is y). The raw
    # derivative buffers are reused from the workspace (fully overwritten by
    # every drp7 call, so reuse is bit-identical to fresh allocation).
    visc = ws.visc
    if not visc:
        for name in ("u_x", "v_x", "t_x", "u_y", "v_y", "t_y"):
            visc[name] = state.backend.zeros(state.shape)
    xi = state.mesh.xi_x[None, :]
    eta = state.mesh.eta_y[:, None]
    u_x = drp7(u, delta, axis=-1, out=visc["u_x"]) * xi
    v_x = drp7(v, delta, axis=-1, out=visc["v_x"]) * xi
    t_x = drp7(t, delta, axis=-1, out=visc["t_x"]) * xi
    u_y = drp7(u, delta, axis=-2, out=visc["u_y"]) * eta
    v_y = drp7(v, delta, axis=-2, out=visc["v_y"]) * eta
    t_y = drp7(t, delta, axis=-2, out=visc["t_y"]) * eta

    div23 = (2.0 / 3.0) * (u_x + v_y)
    sxx = mu * (2.0 * u_x - div23)
    syy = mu * (2.0 * v_y - div23)
    sxy = mu * (v_x + u_y)
    qx = -mu * t_x
    qy = -mu * t_y

    visc_scale = cfg.mach / cfg.reynolds
    heat_scale = cfg.mach / ((gamma - 1.0) * cfg.prandtl * cfg.reynolds)
    sxx = sxx * visc_scale
    syy = syy * visc_scale
    sxy = sxy * visc_scale
    qx = qx * heat_scale
    qy = qy * heat_scale
    if cfg.viscous_pml_mask:
        # The PML frame is strictly inviscid: the stresses are zeroed after
        # scaling and before the F/G subtraction. Symmetric band (see config.py).
        mask = ws.visc_mask
        sxx = sxx * mask
        syy = syy * mask
        sxy = sxy * mask
        qx = qx * mask
        qy = qy * mask

    jac = state.mesh.jacobian
    jk = jac * xi
    je = jac * eta
    state.f["q2"] -= jk * sxx
    state.f["q3"] -= jk * sxy
    state.f["q5"] -= jk * (u * sxx + v * sxy - qx)
    state.g["q2"] -= je * sxy
    state.g["q3"] -= je * syy
    state.g["q5"] -= je * (u * sxy + v * syy - qy)
