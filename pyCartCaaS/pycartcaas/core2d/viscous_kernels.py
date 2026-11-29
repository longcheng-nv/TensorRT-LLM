"""Fused viscous stress/heat-flux kernels, Triton + CuTe DSL.

Unfused, ``viscosity_stress_term`` dominates the eager N-S step: each of its
6-7 calls per step (once per step + once per LDDRK stage) issues 6 DRP7
derivatives plus ~30 elementwise kernels. This module fuses the entire term
into ONE kernel launch per call:

    per element (y, x):
        T taps  = gamma * p / rho              (computed at the 13 tap sites)
        u_x,v_x,T_x = DRP7_x(u,v,T) * inv_dx * xi[x]
        u_y,v_y,T_y = DRP7_y(u,v,T) * inv_dx * eta[y]
        mu   = Sutherland(T_center)
        Sxx/Syy/Sxy/qx/qy, Ma/Re + heat scaling
        F2,F3,F5 -= J*xi * (...) ;  G2,G3,G5 -= J*eta * (...)

Index algebra and coefficient-table layout are shared with
``stage_kernels.py`` (clamped base + position-class row); both generated
kernels may differ from the reference stacked-ops path by FMA/pow round-off
only and are gated by the same rtol=1e-12 parity/golden tests. numpy and
torch-CPU stay on the bit-identical reference implementation in
``viscous.py``. Both implementations compute mu as ``T * sqrt(T) * ...``
(same bits modulo 1-ulp vs the reference ``T**1.5``) and are CUDA-graph
capturable. CuTe DSL caveats apply (see ``stage_kernels.py``): no
``from __future__ import annotations`` in this module, and Constexpr args
are dropped from the compiled runtime call.

Config-dependent runtime scalars (``VISC_SCAL_LAYOUT``: 1/delta, visc_scale,
heat_scale, gamma, t_ref0, 2/3, the Sutherland constant 124) live in the
per-state workspace (``stage_kernel_data["visc_scal"]``), never in the
per-device module cache — two solvers on one GPU must not share them. Every
fp64 constant that is not exactly representable in fp32 goes through that
buffer, so neither kernel depends on the DSLs' Python-literal promotion rules
(Triton re-materializes a Python float at the tensor dtype, CuTe DSL converts
it to the Numeric operand type; both happen to be exact, the buffer makes it
explicit). ``2.0`` stays a literal: exact in every binary float format.

PML viscous mask (zero viscous band over the PML frame): with
``config.viscous_pml_mask`` both kernels leave F/G untouched for ``x < npml``,
``x >= nx-npml``, ``y < npml`` or ``y >= ny-npml`` — exactly what
``_viscous_reference`` gets from multiplying the scaled stresses by
``ws.visc_mask`` — and skip the whole stencil evaluation there. The host
passes ``npml`` (Triton runtime int / CuTe Constexpr, part of its compile
key) and ``0`` when the mask is off, which turns the four band tests into
tautologies for in-range cells.
"""

from typing import Any

from .stage_kernels import DRP7_COEFF_TABLE, cute_wrap_all

# Layout of the per-state fp64 scalar buffer ``ws.stage_kernel_data["visc_scal"]``
# (index = position in this tuple; both kernels read it by these offsets).
VISC_SCAL_LAYOUT = (
    "inv_dx",        # 1/delta
    "visc_scale",    # Ma/Re
    "heat_scale",    # Ma/((gamma-1) Pr Re)
    "gamma",
    "t_ref0",        # Sutherland reference temperature (288 K)
    "two_thirds",    # 2/3, Stokes-hypothesis bulk term
    "sutherland_c",  # 124.0 K, Sutherland constant
)


def _visc_npml(cfg) -> int:
    """Effective PML half-width for the kernels' band predicate (0 = mask off)."""

    return int(cfg.npml) if cfg.viscous_pml_mask else 0


_device_cache: dict[str, dict[str, Any]] = {}
_cute_device_cache: dict[str, dict[str, Any]] = {}


def _build_triton():
    import triton
    import triton.language as tl

    @triton.jit
    def fused_viscous_kernel(
        u_ptr, v_ptr, p_ptr, rho_ptr, f_ptr, g_ptr,
        kexi_ptr, eita_ptr, jac_ptr, coef_ptr, scal_ptr,
        total, ny, nx, npml,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = offs % nx
        y = offs // nx
        # Active lanes: in range AND outside the PML frame. The PML mask
        # zeroes every viscous stress/heat flux for x < npml, x >= nx-npml,
        # y < npml, y >= ny-npml, so those cells' F/G stay untouched (the
        # reference subtracts J*metric*0 there). With the mask disabled the
        # host passes npml = 0 and the band tests are tautologies for
        # in-range lanes. Inactive lanes issue no loads or stores at all.
        mask = (offs < total) & (x >= npml) & (x < nx - npml) & (y >= npml) & (y < ny - npml)
        # fp64 runtime scalars via buffer (fp32 truncation must not sneak in);
        # offsets follow VISC_SCAL_LAYOUT.
        inv_dx = tl.load(scal_ptr)
        visc_scale = tl.load(scal_ptr + 1)
        heat_scale = tl.load(scal_ptr + 2)
        gamma = tl.load(scal_ptr + 3)
        t_ref0 = tl.load(scal_ptr + 4)
        two_thirds = tl.load(scal_ptr + 5)
        suth_c = tl.load(scal_ptr + 6)

        # ---- x-direction DRP7 taps (stride 1, same row) -------------------
        base_x = tl.minimum(tl.maximum(x - 3, 0), nx - 7)
        cls_x = tl.where(x < 3, x, tl.where(x >= nx - 3, x - nx + 7, 3))
        tap0x = offs + (base_x - x)
        ux = tl.zeros([BLOCK], dtype=tl.float64)
        vx = tl.zeros([BLOCK], dtype=tl.float64)
        tx = tl.zeros([BLOCK], dtype=tl.float64)
        for t in tl.static_range(7):
            c = tl.load(coef_ptr + cls_x * 7 + t, mask=mask, other=0.0)
            uu = tl.load(u_ptr + tap0x + t, mask=mask, other=0.0)
            vv = tl.load(v_ptr + tap0x + t, mask=mask, other=0.0)
            pp = tl.load(p_ptr + tap0x + t, mask=mask, other=0.0)
            rr = tl.load(rho_ptr + tap0x + t, mask=mask, other=1.0)
            tt = gamma * pp / rr
            ux += c * uu
            vx += c * vv
            tx += c * tt
        xi = tl.load(kexi_ptr + x, mask=mask, other=0.0)
        u_x = ux * inv_dx * xi
        v_x = vx * inv_dx * xi
        t_x = tx * inv_dx * xi

        # ---- y-direction DRP7 taps (stride nx, same column) ----------------
        base_y = tl.minimum(tl.maximum(y - 3, 0), ny - 7)
        cls_y = tl.where(y < 3, y, tl.where(y >= ny - 3, y - ny + 7, 3))
        tap0y = offs + (base_y - y) * nx
        uy = tl.zeros([BLOCK], dtype=tl.float64)
        vy = tl.zeros([BLOCK], dtype=tl.float64)
        ty = tl.zeros([BLOCK], dtype=tl.float64)
        for t in tl.static_range(7):
            c = tl.load(coef_ptr + cls_y * 7 + t, mask=mask, other=0.0)
            uu = tl.load(u_ptr + tap0y + t * nx, mask=mask, other=0.0)
            vv = tl.load(v_ptr + tap0y + t * nx, mask=mask, other=0.0)
            pp = tl.load(p_ptr + tap0y + t * nx, mask=mask, other=0.0)
            rr = tl.load(rho_ptr + tap0y + t * nx, mask=mask, other=1.0)
            tt = gamma * pp / rr
            uy += c * uu
            vy += c * vv
            ty += c * tt
        eta = tl.load(eita_ptr + y, mask=mask, other=0.0)
        u_y = uy * inv_dx * eta
        v_y = vy * inv_dx * eta
        t_y = ty * inv_dx * eta

        # ---- Sutherland viscosity at the center ----------------------------
        pc = tl.load(p_ptr + offs, mask=mask, other=0.0)
        rc = tl.load(rho_ptr + offs, mask=mask, other=1.0)
        tc = gamma * pc / rc
        mu = tc * tl.sqrt(tc) * (t_ref0 + suth_c) / (t_ref0 * tc + suth_c)

        # ---- stresses / heat fluxes (reference assembly order) -------------
        # (2.0 is exact in every binary float format; 2/3 comes from the
        # fp64 buffer so no literal-promotion rule is involved.)
        div23 = two_thirds * (u_x + v_y)
        sxx = mu * (2.0 * u_x - div23) * visc_scale
        syy = mu * (2.0 * v_y - div23) * visc_scale
        sxy = mu * (v_x + u_y) * visc_scale
        qx = -mu * t_x * heat_scale
        qy = -mu * t_y * heat_scale

        uc = tl.load(u_ptr + offs, mask=mask, other=0.0)
        vc = tl.load(v_ptr + offs, mask=mask, other=0.0)
        jac = tl.load(jac_ptr + offs, mask=mask, other=0.0)
        jk = jac * xi
        je = jac * eta

        plane = ny * nx
        f2 = tl.load(f_ptr + plane + offs, mask=mask, other=0.0)
        tl.store(f_ptr + plane + offs, f2 - jk * sxx, mask=mask)
        f3 = tl.load(f_ptr + 2 * plane + offs, mask=mask, other=0.0)
        tl.store(f_ptr + 2 * plane + offs, f3 - jk * sxy, mask=mask)
        f5 = tl.load(f_ptr + 4 * plane + offs, mask=mask, other=0.0)
        tl.store(f_ptr + 4 * plane + offs, f5 - jk * (uc * sxx + vc * sxy - qx), mask=mask)
        g2 = tl.load(g_ptr + plane + offs, mask=mask, other=0.0)
        tl.store(g_ptr + plane + offs, g2 - je * sxy, mask=mask)
        g3 = tl.load(g_ptr + 2 * plane + offs, mask=mask, other=0.0)
        tl.store(g_ptr + 2 * plane + offs, g3 - je * syy, mask=mask)
        g5 = tl.load(g_ptr + 4 * plane + offs, mask=mask, other=0.0)
        tl.store(g_ptr + 4 * plane + offs, g5 - je * (uc * sxy + vc * syy - qy), mask=mask)

    return fused_viscous_kernel


def _cache(state) -> dict[str, Any]:
    device = str(state.u.device)
    entry = _device_cache.get(device)
    if entry is None:
        import torch

        entry = {
            "kernel": _build_triton(),
            "coef": torch.from_numpy(DRP7_COEFF_TABLE).to(state.u.device),
        }
        _device_cache[device] = entry
    return entry


def _scal_buffer(state, ws):
    """Per-state fp64 scalar buffer, ordered as ``VISC_SCAL_LAYOUT``."""

    scal = ws.stage_kernel_data.get("visc_scal")
    if scal is None:
        import torch

        cfg = state.config
        values = {
            "inv_dx": 1.0 / cfg.delta,
            "visc_scale": cfg.mach / cfg.reynolds,
            "heat_scale": cfg.mach / ((cfg.gamma - 1.0) * cfg.prandtl * cfg.reynolds),
            "gamma": cfg.gamma,
            "t_ref0": cfg.t_ref0,
            "two_thirds": 2.0 / 3.0,
            "sutherland_c": 124.0,
        }
        scal = torch.tensor(
            [values[name] for name in VISC_SCAL_LAYOUT],
            dtype=torch.float64,
            device=state.u.device,
        )
        ws.stage_kernel_data["visc_scal"] = scal
    return scal


def viscous_triton(state, ws) -> None:
    """One fused kernel launch replacing the reference's ~40 per call."""

    cfg = state.config
    cache = _cache(state)
    scal = _scal_buffer(state, ws)
    total = state.u.numel()
    block = 256
    grid = ((total + block - 1) // block,)
    cache["kernel"][grid](
        state.u, state.v, state.p, state.rho,
        state.f_stack, state.g_stack,
        state.mesh.xi_x, state.mesh.eta_y, state.mesh.jacobian,
        cache["coef"], scal,
        total, cfg.ny, cfg.nx, _visc_npml(cfg),
        BLOCK=block, num_warps=4,
    )


# --------------------------------------------------------------------------
# CuTe DSL implementation
# --------------------------------------------------------------------------

def _build_cute():
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute import math as cute_math
    from cuda.bindings import driver as cuda_driver

    @cute.kernel
    def fused_viscous_kernel(
        gU: cute.Tensor, gV: cute.Tensor, gP: cute.Tensor, gRho: cute.Tensor,
        gF: cute.Tensor, gG: cute.Tensor,
        gKexi: cute.Tensor, gEita: cute.Tensor, gJac: cute.Tensor,
        gCoef: cute.Tensor, gScal: cute.Tensor,
        total: cutlass.Constexpr[int], ny: cutlass.Constexpr[int],
        nx: cutlass.Constexpr[int], npml: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx
        x = idx % nx
        y = idx // nx
        # In range AND outside the PML frame (same predicate as the Triton
        # kernel); npml is a Constexpr, 0 when the mask is disabled, which
        # makes the four band tests tautologies for in-range cells.
        if idx < total and x >= npml and x < nx - npml and y >= npml and y < ny - npml:
            inv_dx = gScal[0]
            visc_scale = gScal[1]
            heat_scale = gScal[2]
            gamma = gScal[3]
            t_ref0 = gScal[4]
            two_thirds = gScal[5]
            suth_c = gScal[6]

            # x-direction DRP7 taps (stride 1). Dynamic clamps: variables
            # pre-initialized before the branches (dynamic-flow rules).
            base_x = x - 3
            if base_x < 0:
                base_x = 0
            if base_x > nx - 7:
                base_x = nx - 7
            cls_x = 3
            if x < 3:
                cls_x = x
            if x >= nx - 3:
                cls_x = x - nx + 7
            tap0x = idx + (base_x - x)
            ux = cutlass.Float64(0.0)
            vx = cutlass.Float64(0.0)
            tx = cutlass.Float64(0.0)
            for t in cutlass.range_constexpr(7):
                c = gCoef[cls_x * 7 + t]
                ux += c * gU[tap0x + t]
                vx += c * gV[tap0x + t]
                tx += c * (gamma * gP[tap0x + t] / gRho[tap0x + t])
            xi = gKexi[x]
            u_x = ux * inv_dx * xi
            v_x = vx * inv_dx * xi
            t_x = tx * inv_dx * xi

            # y-direction DRP7 taps (stride nx).
            base_y = y - 3
            if base_y < 0:
                base_y = 0
            if base_y > ny - 7:
                base_y = ny - 7
            cls_y = 3
            if y < 3:
                cls_y = y
            if y >= ny - 3:
                cls_y = y - ny + 7
            tap0y = idx + (base_y - y) * nx
            uy = cutlass.Float64(0.0)
            vy = cutlass.Float64(0.0)
            ty = cutlass.Float64(0.0)
            for t in cutlass.range_constexpr(7):
                c = gCoef[cls_y * 7 + t]
                uy += c * gU[tap0y + t * nx]
                vy += c * gV[tap0y + t * nx]
                ty += c * (gamma * gP[tap0y + t * nx] / gRho[tap0y + t * nx])
            eta = gEita[y]
            u_y = uy * inv_dx * eta
            v_y = vy * inv_dx * eta
            t_y = ty * inv_dx * eta

            pc = gP[idx]
            rc = gRho[idx]
            tc = gamma * pc / rc
            mu = tc * cute_math.sqrt(tc) * (t_ref0 + suth_c) / (t_ref0 * tc + suth_c)

            # 2.0 is exact in every binary float format; 2/3 comes from the
            # fp64 buffer so no literal-promotion rule is involved.
            div23 = two_thirds * (u_x + v_y)
            sxx = mu * (2.0 * u_x - div23) * visc_scale
            syy = mu * (2.0 * v_y - div23) * visc_scale
            sxy = mu * (v_x + u_y) * visc_scale
            qx = -mu * t_x * heat_scale
            qy = -mu * t_y * heat_scale

            uc = gU[idx]
            vc = gV[idx]
            jac = gJac[idx]
            jk = jac * xi
            je = jac * eta

            plane = ny * nx
            gF[plane + idx] = gF[plane + idx] - jk * sxx
            gF[2 * plane + idx] = gF[2 * plane + idx] - jk * sxy
            gF[4 * plane + idx] = gF[4 * plane + idx] - jk * (uc * sxx + vc * sxy - qx)
            gG[plane + idx] = gG[plane + idx] - je * sxy
            gG[2 * plane + idx] = gG[2 * plane + idx] - je * syy
            gG[4 * plane + idx] = gG[4 * plane + idx] - je * (uc * sxy + vc * syy - qy)

    @cute.jit
    def launcher(
        gU: cute.Tensor, gV: cute.Tensor, gP: cute.Tensor, gRho: cute.Tensor,
        gF: cute.Tensor, gG: cute.Tensor,
        gKexi: cute.Tensor, gEita: cute.Tensor, gJac: cute.Tensor,
        gCoef: cute.Tensor, gScal: cute.Tensor,
        total: cutlass.Constexpr[int], ny: cutlass.Constexpr[int],
        nx: cutlass.Constexpr[int], npml: cutlass.Constexpr[int],
        stream: cuda_driver.CUstream,
    ):
        block = 256
        grid = (total + block - 1) // block
        fused_viscous_kernel(
            gU, gV, gP, gRho, gF, gG, gKexi, gEita, gJac, gCoef, gScal,
            total, ny, nx, npml,
        ).launch(grid=[grid, 1, 1], block=[block, 1, 1], stream=stream)

    return launcher


def _cute_cache(state) -> dict[str, Any]:
    device = str(state.u.device)
    entry = _cute_device_cache.get(device)
    if entry is None:
        import torch

        entry = {
            "launcher": _build_cute(),
            "coef": torch.from_numpy(DRP7_COEFF_TABLE.reshape(-1).copy()).to(state.u.device),
            "compiled": {},
        }
        _cute_device_cache[device] = entry
    return entry


def viscous_cute(state, ws) -> None:
    """CuTe DSL variant of the fused viscous kernel (same algorithm)."""

    import torch
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver

    cfg = state.config
    cache = _cute_cache(state)
    scal = _scal_buffer(state, ws)
    total = state.u.numel()
    npml = _visc_npml(cfg)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)

    # Alignment-aware wrapping (see stage_kernels.cute_flat_tensor): the
    # alignment is baked into the tensor types, so it is part of the key.
    tensor_args, aligns = cute_wrap_all((
        state.u, state.v, state.p, state.rho,
        state.f_stack, state.g_stack,
        state.mesh.xi_x, state.mesh.eta_y, state.mesh.jacobian,
        cache["coef"], scal,
    ))
    # Cache key carries every Constexpr the compile bakes in, the mask
    # switch, and the per-argument alignments.
    key = (total, cfg.ny, cfg.nx, npml, bool(cfg.viscous_pml_mask), aligns)
    compiled = cache["compiled"].get(key)
    if compiled is None:
        compiled = cute.compile(
            cache["launcher"], *tensor_args, total, cfg.ny, cfg.nx, npml, stream
        )
        cache["compiled"][key] = compiled
    # Constexpr args (total/ny/nx/npml) are baked in and dropped from the call.
    compiled(*tensor_args, stream)
