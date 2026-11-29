"""Fused Triton kernel: one direction of the energy-stable RHS plus PML stage.

This is an execution schedule of the unchanged operators in
:mod:`energy_viscosity`, :mod:`energy_streaming` and :mod:`pml`.  For one
Cartesian direction ``j`` and every owned cell it evaluates, on the fly,

    directional = (-DRP7_j(E_j) + D6_j(V_j)) + H_j

where E_j/V_j are :func:`energy_streaming.streamed_energy_flux` (inviscid and
positive viscous flux, including the nested D6_j(T) heat flux) and H_j is
:func:`energy_viscosity.finish_energy_hyper` applied to
:func:`energy_viscosity.prepare_energy_hyper`.  Neither the directional fluxes,
the B4/B5/B6 high differences nor the directional result are materialized: the
only full-volume inputs are the shared fields already exported by
:func:`energy_streaming.prepare_streamed_energy_fields` (u, v, w, K, T, p, mu,
the 3x3 D6 velocity gradient, its divergence and kappa).

The kernel then accumulates ``out += contribution`` (caller zero-initializes
``out`` and calls x, y, z in that order, the left-associated sum of the
reference) and optionally applies the Euler-form nonlinear-PML coupling of
:func:`pml._couple_energy_direction` on auxiliary *boxes* (slabs of the
directional layer), consuming the auxiliary RHS in the SSPRK3 stage update of
:mod:`low_memory_rk` without storing it.

Every floating constant (DRP7/D6 coefficients, spacings, hyper weights and
binomials, 2/3, (gamma-1)*Pr, beta, reference flux) is read from an FP64
buffer: Triton materializes Python float literals as FP32.  Only exactly
representable dyadic literals (0.5, 0.75, 0.25, 1.0, 0.0) and integers appear
in the kernel.  Operation order follows the reference expressions; results
differ from the Torch operators only by FMA contraction (GPU) and the sign of
exact zeros (masks use ``where`` instead of multiplication by a boolean).
"""
from __future__ import annotations

from math import comb

import torch
import triton
import triton.language as tl

from .energy_viscosity import D6, HYPER_ORDERS, HYPER_WEIGHTS
from .numerics import DRP
from .state import primitive

# FP64 constant-buffer layout (see _constants). Kernel code may only read
# globals declared constexpr; N_CONSTANTS is the host-side length.
C_DRP = tl.constexpr(0)      # DRP7 c1..c3
C_D6 = tl.constexpr(3)       # D6 c1..c3
C_H = tl.constexpr(6)        # spacing of the direction
C_H2 = tl.constexpr(7)       # spacing**2 (Python power, as the reference)
C_W = tl.constexpr(8)        # hyper weights of orders 4, 5, 6
C_DEN = tl.constexpr(11)     # (gamma-1)*prandtl
C_TT = tl.constexpr(12)      # 2/3
C_BETA = tl.constexpr(13)    # PML beta of the direction
C_EREF = tl.constexpr(14)    # reference Euler flux (5)
C_COEF = tl.constexpr(19)    # (-1)**(K-1-n)*C(K-1,n), K = 4, 5, 6 (15 values)
N_CONSTANTS = 19 + sum(HYPER_ORDERS)
assert HYPER_ORDERS == (4, 5, 6)


# --------------------------------------------------------------------------
# device helpers (all inlined)
# --------------------------------------------------------------------------

@triton.jit
def _offset(xv, y, zp, X, Y, Z, m: tl.constexpr, D: tl.constexpr):
    """Flat padded index and axis position of the cell shifted by m along D (torch.roll wrap)."""
    if D == 0:
        s = (xv + m + X) % X
        idx = (zp * Y + y) * X + s
    elif D == 1:
        s = (y + m + Y) % Y
        idx = (zp * Y + s) * X + xv
    else:
        s = (zp + m + Z) % Z
        idx = (s * Y + y) * X + xv
    return idx, s


@triton.jit
def _ld(ptr, xv, y, zp, X, Y, Z, xmask, m: tl.constexpr, D: tl.constexpr):
    idx, s = _offset(xv, y, zp, X, Y, Z, m, D)
    return tl.load(ptr + idx, mask=xmask, other=0.0)


@triton.jit
def _ld_axis(hm_ptr, xv, y, zp, X, Y, Z, xmask, m: tl.constexpr, D: tl.constexpr):
    """h*dx/dxi (stretched mesh) of the cell shifted by m along D, from the 1D axis buffer."""
    idx, s = _offset(xv, y, zp, X, Y, Z, m, D)
    if D == 0:
        return tl.load(hm_ptr + s, mask=xmask, other=1.0)
    return tl.load(hm_ptr + s)


@triton.jit
def _deriv_ok(s, n_axis, gz_first, gnz, RIM_LOCAL: tl.constexpr, GLOBAL_Z: tl.constexpr):
    """numerics.spatial_derivative: frozen local rim and the global slab-z mask."""
    ok = s >= 0
    if RIM_LOCAL:
        ok = ok & (s >= 3) & (s < n_axis - 3)
    if GLOBAL_Z:
        g = s + gz_first
        ok = ok & (g >= 3) & (g < gnz - 3)
    return ok


@triton.jit
def _euler_at(q_ptr, f_ptr, p_ptr, xv, y, zp, X, Y, Z, vol, xmask, m: tl.constexpr, D: tl.constexpr):
    """streamed_energy_flux inviscid part at the shifted cell (q, u_j and p are inputs)."""
    idx, s = _offset(xv, y, zp, X, Y, Z, m, D)
    q1 = tl.load(q_ptr + vol + idx, mask=xmask, other=0.0)
    q2 = tl.load(q_ptr + 2 * vol + idx, mask=xmask, other=0.0)
    q3 = tl.load(q_ptr + 3 * vol + idx, mask=xmask, other=0.0)
    q4 = tl.load(q_ptr + 4 * vol + idx, mask=xmask, other=0.0)
    u = tl.load(f_ptr + D * vol + idx, mask=xmask, other=0.0)
    p = tl.load(p_ptr + idx, mask=xmask, other=0.0)
    e1 = q1 * u
    e2 = q2 * u
    e3 = q3 * u
    if D == 0:
        e0 = q1
        e1 = e1 + p
    elif D == 1:
        e0 = q2
        e2 = e2 + p
    else:
        e0 = q3
        e3 = e3 + p
    e4 = (q4 + p) * u
    return e0, e1, e2, e3, e4


@triton.jit
def _d6_at(t_ptr, cst, hm_ptr, xv, y, zp, X, Y, Z, n_axis, gz_first, gnz, xmask,
           m: tl.constexpr, D: tl.constexpr, RIM_LOCAL: tl.constexpr, GLOBAL_Z: tl.constexpr,
           MESH: tl.constexpr):
    """spatial_derivative(T, D6) evaluated at the cell shifted by m (its own masks)."""
    acc = tl.load(cst + C_D6) * (_ld(t_ptr, xv, y, zp, X, Y, Z, xmask, m + 1, D)
                                 - _ld(t_ptr, xv, y, zp, X, Y, Z, xmask, m - 1, D))
    acc = acc + tl.load(cst + C_D6 + 1) * (_ld(t_ptr, xv, y, zp, X, Y, Z, xmask, m + 2, D)
                                           - _ld(t_ptr, xv, y, zp, X, Y, Z, xmask, m - 2, D))
    acc = acc + tl.load(cst + C_D6 + 2) * (_ld(t_ptr, xv, y, zp, X, Y, Z, xmask, m + 3, D)
                                           - _ld(t_ptr, xv, y, zp, X, Y, Z, xmask, m - 3, D))
    if MESH:
        value = acc / _ld_axis(hm_ptr, xv, y, zp, X, Y, Z, xmask, m, D)
    else:
        value = acc / tl.load(cst + C_H)
    idx, s = _offset(xv, y, zp, X, Y, Z, m, D)
    return tl.where(_deriv_ok(s, n_axis, gz_first, gnz, RIM_LOCAL, GLOBAL_Z), value, 0.0)


@triton.jit
def _viscous_at(f_ptr, mu_ptr, g_ptr, dv_ptr, kp_ptr, cst, hm_ptr, xv, y, zp, X, Y, Z, vol, n_axis,
                gz_first, gnz, xmask, m: tl.constexpr, D: tl.constexpr,
                RIM_LOCAL: tl.constexpr, GLOBAL_Z: tl.constexpr, MESH: tl.constexpr):
    """streamed_energy_flux viscous components 1..4 at the shifted cell."""
    idx, s = _offset(xv, y, zp, X, Y, Z, m, D)
    mu = tl.load(mu_ptr + idx, mask=xmask, other=0.0)
    dd = tl.load(cst + C_TT) * tl.load(dv_ptr + idx, mask=xmask, other=0.0)
    # gradient[i, D] + gradient[D, i]; packed gradient is (3, 3, Z, Y, X) = [i][j] -> D6_j(u_i)
    s0 = (tl.load(g_ptr + (0 * 3 + D) * vol + idx, mask=xmask, other=0.0)
          + tl.load(g_ptr + (D * 3 + 0) * vol + idx, mask=xmask, other=0.0))
    s1 = (tl.load(g_ptr + (1 * 3 + D) * vol + idx, mask=xmask, other=0.0)
          + tl.load(g_ptr + (D * 3 + 1) * vol + idx, mask=xmask, other=0.0))
    s2 = (tl.load(g_ptr + (2 * 3 + D) * vol + idx, mask=xmask, other=0.0)
          + tl.load(g_ptr + (D * 3 + 2) * vol + idx, mask=xmask, other=0.0))
    # mu * (g_iD + g_Di - (2/3)*div*(i==D)); the boolean factor is reproduced as 1.0/0.0.
    if D == 0:
        t0 = mu * (s0 - dd)
        t1 = mu * (s1 - dd * 0.0)
        t2 = mu * (s2 - dd * 0.0)
    elif D == 1:
        t0 = mu * (s0 - dd * 0.0)
        t1 = mu * (s1 - dd)
        t2 = mu * (s2 - dd * 0.0)
    else:
        t0 = mu * (s0 - dd * 0.0)
        t1 = mu * (s1 - dd * 0.0)
        t2 = mu * (s2 - dd)
    work = tl.load(f_ptr + idx, mask=xmask, other=0.0) * t0
    work = work + tl.load(f_ptr + vol + idx, mask=xmask, other=0.0) * t1
    work = work + tl.load(f_ptr + 2 * vol + idx, mask=xmask, other=0.0) * t2
    dt_ = _d6_at(f_ptr + 4 * vol, cst, hm_ptr, xv, y, zp, X, Y, Z, n_axis, gz_first, gnz, xmask,
                 m, D, RIM_LOCAL, GLOBAL_Z, MESH)
    t3 = work + tl.load(kp_ptr + idx, mask=xmask, other=0.0) * dt_
    return t0, t1, t2, t3


@triton.jit
def _mid(mu_ptr, xv, y, zp, X, Y, Z, xmask, o: tl.constexpr, K: tl.constexpr, D: tl.constexpr):
    """finish_energy_hyper midpoint viscosity of order K at the cell shifted by o."""
    mid = _ld(mu_ptr, xv, y, zp, X, Y, Z, xmask, o + K // 2, D)
    if K % 2 == 1:
        mid = 0.5 * (mid + _ld(mu_ptr, xv, y, zp, X, Y, Z, xmask, o + K // 2 + 1, D))
    return mid


@triton.jit
def _mid_axis(hm_ptr, xv, y, zp, X, Y, Z, xmask, o: tl.constexpr, K: tl.constexpr, D: tl.constexpr):
    """finish_energy_hyper midpoint h*dx/dxi of order K at the cell shifted by o (as _mid)."""
    mid = _ld_axis(hm_ptr, xv, y, zp, X, Y, Z, xmask, o + K // 2, D)
    if K % 2 == 1:
        mid = 0.5 * (mid + _ld_axis(hm_ptr, xv, y, zp, X, Y, Z, xmask, o + K // 2 + 1, D))
    return mid


@triton.jit
def _gk(d0, d1, d2, d3, d4, d5, c0, c1, c2, c3, c4, c5, K: tl.constexpr):
    """_difference(fields, K, axis, -1) from its first differences, reference order."""
    g = c0 * d0
    g = g + c1 * d1
    g = g + c2 * d2
    g = g + c3 * d3
    if K >= 5:
        g = g + c4 * d4
    if K >= 6:
        g = g + c5 * d5
    return g


@triton.jit
def _hyper_order(fc_ptr, mu_ptr, cst, hm_ptr, xv, y, zp, X, Y, Z, xmask,
                 K: tl.constexpr, IS_T: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
                 MESH: tl.constexpr):
    """Adjoint difference B_K^T(mu_mid * B_K f) of one field at the centre cell.

    A sliding window of K forward differences is shifted towards lower
    offsets, so every f and every weighted value is formed exactly once; the
    adjoint terms are accumulated in ascending offset order as in the reference.
    """
    CB: tl.constexpr = C_COEF + (K - 4) * (K + 3) // 2
    c0 = tl.load(cst + CB)
    c1 = tl.load(cst + CB + 1)
    c2 = tl.load(cst + CB + 2)
    c3 = tl.load(cst + CB + 3)
    c4 = c0
    c5 = c0
    if K >= 5:
        c4 = tl.load(cst + CB + 4)
    if K >= 6:
        c5 = tl.load(cst + CB + 5)
    f0 = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, 0, D)
    f1 = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, 1, D)
    f2 = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, 2, D)
    f3 = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, 3, D)
    f4 = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, 4, D)
    d0 = f1 - f0
    d1 = f2 - f1
    d2 = f3 - f2
    d3 = f4 - f3
    d4 = d3
    d5 = d3
    if K >= 5:
        f5 = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, 5, D)
        d4 = f5 - f4
        if K >= 6:
            f6 = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, 6, D)
            d5 = f6 - f5
    mid = _mid(mu_ptr, xv, y, zp, X, Y, Z, xmask, 0, K, D)
    if MESH:
        mid = mid / _mid_axis(hm_ptr, xv, y, zp, X, Y, Z, xmask, 0, K, D)
    w_hi = _gk(d0, d1, d2, d3, d4, d5, c0, c1, c2, c3, c4, c5, K) * mid
    if IS_T:
        w_hi = w_hi / tl.load(cst + C_DEN)
    low = f0
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for mm in tl.static_range(K):
        fn = _ld(fc_ptr, xv, y, zp, X, Y, Z, xmask, -mm - 1, D)
        dn = low - fn
        low = fn
        d5 = d4
        d4 = d3
        d3 = d2
        d2 = d1
        d1 = d0
        d0 = dn
        mid = _mid(mu_ptr, xv, y, zp, X, Y, Z, xmask, -mm - 1, K, D)
        if MESH:
            mid = mid / _mid_axis(hm_ptr, xv, y, zp, X, Y, Z, xmask, -mm - 1, K, D)
        w_lo = _gk(d0, d1, d2, d3, d4, d5, c0, c1, c2, c3, c4, c5, K) * mid
        if IS_T:
            w_lo = w_lo / tl.load(cst + C_DEN)
        acc = acc + tl.load(cst + CB + mm) * (w_lo - w_hi)
        w_hi = w_lo
    return acc


@triton.jit
def _hyper_response(fc_ptr, mu_ptr, cst, hm_ptr, h_out, xv, y, zp, X, Y, Z, xmask,
                    IS_T: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, MESH: tl.constexpr):
    if MESH:
        h2 = h_out
    else:
        h2 = tl.load(cst + C_H2)
    response = tl.zeros([BLOCK], dtype=tl.float64)
    for K in tl.static_range(4, 7):
        acc = _hyper_order(fc_ptr, mu_ptr, cst, hm_ptr, xv, y, zp, X, Y, Z, xmask, K, IS_T, D, BLOCK, MESH)
        response = response - (tl.load(cst + C_W + K - 4) * acc) / h2
    return response


@triton.jit
def _box_offsets(xv, y, zo, Y, X, Zo, lo, hi, D: tl.constexpr):
    """Offset in a contiguous (5, ...) auxiliary box spanning [lo, hi) along D."""
    w = hi - lo
    if D == 0:
        off = (zo * Y + y) * w + (xv - lo)
        stride = Zo * Y * w
    elif D == 1:
        off = (zo * w + (y - lo)) * X + xv
        stride = Zo * w * X
    else:
        off = ((zo - lo) * Y + y) * X + xv
        stride = w * Y * X
    return off, stride


@triton.jit
def _box_load(p0, p1, c: tl.constexpr, off0, s0, off1, s1, m0, m1, NBOX: tl.constexpr):
    value = tl.load(p0 + c * s0 + off0, mask=m0, other=0.0)
    if NBOX == 2:
        value = tl.where(m1, tl.load(p1 + c * s1 + off1, mask=m1, other=0.0), value)
    return value


@triton.jit
def _box_store(p0, p1, c: tl.constexpr, off0, s0, off1, s1, m0, m1, value, NBOX: tl.constexpr):
    tl.store(p0 + c * s0 + off0, value, mask=m0)
    if NBOX == 2:
        tl.store(p1 + c * s1 + off1, value, mask=m1)


@triton.jit
def _couple(direction_value, ec, sig, inbox, inside, a0p, a1p, b0p, b1p, cst, dt,
            off0, st0, off1, st1, m0, m1,
            c: tl.constexpr, BETA: tl.constexpr, STAGE: tl.constexpr, MEMORY: tl.constexpr,
            NBOX: tl.constexpr):
    """pml._couple_energy_direction plus the fused low_memory_rk auxiliary stage."""
    a = _box_load(a0p, a1p, c, off0, st0, off1, st1, m0, m1, NBOX)
    if BETA:
        corr = tl.load(cst + C_BETA) * (ec - tl.load(cst + C_EREF + c))
    else:
        corr = 0.0
    contribution = tl.where(inbox, direction_value - sig * (a + corr), direction_value)
    value = contribution * inside
    if STAGE == 0:
        if MEMORY:
            _box_store(b0p, b1p, c, off0, st0, off1, st1, m0, m1, value, NBOX)
    elif STAGE == 1:
        _box_store(b0p, b1p, c, off0, st0, off1, st1, m0, m1, a + dt * value, NBOX)
    elif STAGE == 2:
        a0 = _box_load(b0p, b1p, c, off0, st0, off1, st1, m0, m1, NBOX)
        _box_store(a0p, a1p, c, off0, st0, off1, st1, m0, m1, 0.75 * a0 + 0.25 * (a + dt * value), NBOX)
    else:
        a0 = _box_load(b0p, b1p, c, off0, st0, off1, st1, m0, m1, NBOX)
        _box_store(a0p, a1p, c, off0, st0, off1, st1, m0, m1,
                   a0 / 3 + tl.load(cst + C_TT) * (a + dt * value), NBOX)
    return contribution


@triton.jit
def _accumulate(out_ptr, c: tl.constexpr, ovol, oidx, xmask, contribution):
    pointer = out_ptr + c * ovol + oidx
    tl.store(pointer, tl.load(pointer, mask=xmask, other=0.0) + contribution, mask=xmask)


@triton.jit
def _energy_direction_kernel(
        q_ptr, f_ptr, p_ptr, mu_ptr, g_ptr, dv_ptr, kp_ptr, out_ptr, sig_ptr,
        a0p, a1p, b0p, b1p, cst, dt_ptr, hm_ptr,
        Z, Y, X, Zo, z_off, gz_first, gnz, f_first, f_total, lo0, hi0, lo1, hi1,
        D: tl.constexpr, RIM_LOCAL: tl.constexpr, GLOBAL_Z: tl.constexpr, FREEZE: tl.constexpr,
        PML: tl.constexpr, NBOX: tl.constexpr, BETA: tl.constexpr, STAGE: tl.constexpr,
        MEMORY: tl.constexpr, BLOCK: tl.constexpr, MESH: tl.constexpr):
    # Grid (x blocks, Y, Zo): gridDim.y/z are each <= 65535, while Zo*Y rows of
    # a production slab (96*768) exceed that limit in a single dimension.
    y = tl.program_id(1).to(tl.int64)
    zo = tl.program_id(2).to(tl.int64)
    row = zo * Y + y
    zp = zo + z_off
    xv = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    xmask = xv < X
    vol = (row * 0 + Z) * Y * X
    if D == 0:
        pc = xv
        n_axis = X
    elif D == 1:
        pc = y
        n_axis = Y
    else:
        pc = zp
        n_axis = Z

    # -DRP7_j(E_j) and D6_j(V_j): pairwise stencil sums c1..c3, then / h.
    zero = tl.zeros([BLOCK], dtype=tl.float64)
    e0 = zero
    e1 = zero
    e2 = zero
    e3 = zero
    e4 = zero
    v1 = zero
    v2 = zero
    v3 = zero
    v4 = zero
    for m in tl.static_range(1, 4):
        cE = tl.load(cst + C_DRP + m - 1)
        cV = tl.load(cst + C_D6 + m - 1)
        p0, p1, p2, p3, p4 = _euler_at(q_ptr, f_ptr, p_ptr, xv, y, zp, X, Y, Z, vol, xmask, m, D)
        n0, n1, n2, n3, n4 = _euler_at(q_ptr, f_ptr, p_ptr, xv, y, zp, X, Y, Z, vol, xmask, -m, D)
        e0 = e0 + cE * (p0 - n0)
        e1 = e1 + cE * (p1 - n1)
        e2 = e2 + cE * (p2 - n2)
        e3 = e3 + cE * (p3 - n3)
        e4 = e4 + cE * (p4 - n4)
        s1, s2, s3, s4 = _viscous_at(f_ptr, mu_ptr, g_ptr, dv_ptr, kp_ptr, cst, hm_ptr, xv, y, zp, X, Y, Z,
                                     vol, n_axis, gz_first, gnz, xmask, m, D, RIM_LOCAL, GLOBAL_Z, MESH)
        t1, t2, t3, t4 = _viscous_at(f_ptr, mu_ptr, g_ptr, dv_ptr, kp_ptr, cst, hm_ptr, xv, y, zp, X, Y, Z,
                                     vol, n_axis, gz_first, gnz, xmask, -m, D, RIM_LOCAL, GLOBAL_Z, MESH)
        v1 = v1 + cV * (s1 - t1)
        v2 = v2 + cV * (s2 - t2)
        v3 = v3 + cV * (s3 - t3)
        v4 = v4 + cV * (s4 - t4)
    if MESH:
        # Stretched mesh: d/dx = (1/(h dx/dxi)) at the output cell.
        if D == 0:
            h = tl.load(hm_ptr + pc, mask=xmask, other=1.0)
        else:
            h = tl.load(hm_ptr + pc)
    else:
        h = tl.load(cst + C_H)
    ok = _deriv_ok(pc, n_axis, gz_first, gnz, RIM_LOCAL, GLOBAL_Z)
    e0 = tl.where(ok, e0 / h, 0.0)
    e1 = tl.where(ok, e1 / h, 0.0)
    e2 = tl.where(ok, e2 / h, 0.0)
    e3 = tl.where(ok, e3 / h, 0.0)
    e4 = tl.where(ok, e4 / h, 0.0)
    v1 = tl.where(ok, v1 / h, 0.0)
    v2 = tl.where(ok, v2 / h, 0.0)
    v3 = tl.where(ok, v3 / h, 0.0)
    v4 = tl.where(ok, v4 / h, 0.0)

    # finish_energy_hyper: response u, v, w, K, T -> result 1, 2, 3 and 4 = K + T.
    r0 = _hyper_response(f_ptr, mu_ptr, cst, hm_ptr, h, xv, y, zp, X, Y, Z, xmask, False, D, BLOCK, MESH)
    r1 = _hyper_response(f_ptr + vol, mu_ptr, cst, hm_ptr, h, xv, y, zp, X, Y, Z, xmask, False, D, BLOCK, MESH)
    r2 = _hyper_response(f_ptr + 2 * vol, mu_ptr, cst, hm_ptr, h, xv, y, zp, X, Y, Z, xmask, False, D, BLOCK, MESH)
    r3 = _hyper_response(f_ptr + 3 * vol, mu_ptr, cst, hm_ptr, h, xv, y, zp, X, Y, Z, xmask, False, D, BLOCK, MESH)
    r4 = _hyper_response(f_ptr + 4 * vol, mu_ptr, cst, hm_ptr, h, xv, y, zp, X, Y, Z, xmask, True, D, BLOCK, MESH)
    r3 = r3 + r4
    if FREEZE:
        gfr = pc + f_first
        frozen = (gfr >= 3) & (gfr < f_total - 3)
        r0 = tl.where(frozen, r0, 0.0)
        r1 = tl.where(frozen, r1, 0.0)
        r2 = tl.where(frozen, r2, 0.0)
        r3 = tl.where(frozen, r3, 0.0)

    # energy_direction: (-DRP7(E) + D6(V)) + H, component 0 has no viscous/hyper part.
    d0 = -e0
    d1 = (-e1 + v1) + r0
    d2 = (-e2 + v2) + r1
    d3 = (-e3 + v3) + r2
    d4 = (-e4 + v4) + r3

    ovol = (row * 0 + Zo) * Y * X
    oidx = (zo * Y + y) * X + xv
    if PML:
        if D == 0:
            sig = tl.load(sig_ptr + xv, mask=xmask, other=0.0)
            coord = xv
        elif D == 1:
            sig = tl.load(sig_ptr + y)
            coord = y
        else:
            sig = tl.load(sig_ptr + zp)
            coord = zo
        inside = tl.where(sig > 0, 1.0, 0.0)
        in0 = (coord >= lo0) & (coord < hi0)
        off0, st0 = _box_offsets(xv, y, zo, Y, X, Zo, lo0, hi0, D)
        if NBOX == 2:
            in1 = (coord >= lo1) & (coord < hi1)
            off1, st1 = _box_offsets(xv, y, zo, Y, X, Zo, lo1, hi1, D)
        else:
            in1 = coord < 0
            off1 = off0
            st1 = st0
        inbox = in0 | in1
        m0 = xmask & in0
        m1 = xmask & in1
        if STAGE == 0:
            dt = 0.0
        else:
            dt = tl.load(dt_ptr)
        ce0 = zero
        ce1 = zero
        ce2 = zero
        ce3 = zero
        ce4 = zero
        if BETA:
            ce0, ce1, ce2, ce3, ce4 = _euler_at(q_ptr, f_ptr, p_ptr, xv, y, zp, X, Y, Z, vol, xmask, 0, D)
        d0 = _couple(d0, ce0, sig, inbox, inside, a0p, a1p, b0p, b1p, cst, dt, off0, st0, off1, st1,
                     m0, m1, 0, BETA, STAGE, MEMORY, NBOX)
        d1 = _couple(d1, ce1, sig, inbox, inside, a0p, a1p, b0p, b1p, cst, dt, off0, st0, off1, st1,
                     m0, m1, 1, BETA, STAGE, MEMORY, NBOX)
        d2 = _couple(d2, ce2, sig, inbox, inside, a0p, a1p, b0p, b1p, cst, dt, off0, st0, off1, st1,
                     m0, m1, 2, BETA, STAGE, MEMORY, NBOX)
        d3 = _couple(d3, ce3, sig, inbox, inside, a0p, a1p, b0p, b1p, cst, dt, off0, st0, off1, st1,
                     m0, m1, 3, BETA, STAGE, MEMORY, NBOX)
        d4 = _couple(d4, ce4, sig, inbox, inside, a0p, a1p, b0p, b1p, cst, dt, off0, st0, off1, st1,
                     m0, m1, 4, BETA, STAGE, MEMORY, NBOX)
    _accumulate(out_ptr, 0, ovol, oidx, xmask, d0)
    _accumulate(out_ptr, 1, ovol, oidx, xmask, d1)
    _accumulate(out_ptr, 2, ovol, oidx, xmask, d2)
    _accumulate(out_ptr, 3, ovol, oidx, xmask, d3)
    _accumulate(out_ptr, 4, ovol, oidx, xmask, d4)


# --------------------------------------------------------------------------
# host wrapper
# --------------------------------------------------------------------------

_CONSTANT_CACHE = {}


def hyper_coefficients():
    """(-1)**(K-1-n) * C(K-1, n): _difference's delta-combination factors."""
    return [float((-1) ** (order - 1 - n) * comb(order - 1, n)) for order in HYPER_ORDERS for n in range(order)]


def reference_flux(reference, config, direction):
    """pml._couple_energy_direction's reference flux, same Torch operations."""
    j = direction
    _, uref, pref = primitive(reference, config.gamma)
    ref = reference * 0
    ref[0] = reference[1 + j]
    ref[1:4] = reference[1:4] * uref[j][None, ...]
    ref[1 + j] += pref
    ref[4] = (reference[4] + pref) * uref[j]
    return [float(v) for v in ref.reshape(-1).tolist()]


def _constants(config, direction, beta, eref, device):
    h = config.spacing[direction]
    values = (*DRP, *D6, h, h ** 2, *HYPER_WEIGHTS, (config.gamma - 1) * config.prandtl, 2 / 3,
              float(beta), *eref, *hyper_coefficients())
    assert len(values) == N_CONSTANTS
    key = (str(device), values)
    buffer = _CONSTANT_CACHE.get(key)
    if buffer is None:
        if len(_CONSTANT_CACHE) > 64:
            _CONSTANT_CACHE.clear()
        buffer = _CONSTANT_CACHE[key] = torch.tensor(values, dtype=torch.float64, device=device)
    return buffer


def _storage_range(tensor):
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def _overlap(a, b):
    a0, a1 = _storage_range(a)
    b0, b1 = _storage_range(b)
    return a0 < b1 and b0 < a1


def _owned_bounds(owned_slice, nz):
    if owned_slice is None:
        return 0, nz
    if not isinstance(owned_slice, slice) or owned_slice.step not in (None, 1):
        raise ValueError('owned_slice must be a unit-step slice along z')
    start, stop, _ = owned_slice.indices(nz)
    if not 0 <= start < stop <= nz:
        raise ValueError('owned_slice must select a nonempty z range')
    return start, stop


def _box_shape(direction, width, zo, ny, nx):
    return ((5, zo, ny, width), (5, zo, width, nx), (5, width, ny, nx))[direction]


def _check_boxes(boxes, direction, n_owned, zo, ny, nx, like, label):
    if not isinstance(boxes, (list, tuple)) or not 1 <= len(boxes) <= 2:
        raise ValueError(f'{label} must be one or two (lo, hi, tensor) boxes')
    cursor = 0
    normalized = []
    for lo, hi, tensor in boxes:
        if type(lo) is not int or type(hi) is not int or not cursor <= lo < hi <= n_owned:
            raise ValueError(f'{label} boxes must be sorted, disjoint and inside the owned axis')
        cursor = hi
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != _box_shape(direction, hi - lo, zo, ny, nx):
            raise ValueError(f'{label} box tensor shape must be {_box_shape(direction, hi - lo, zo, ny, nx)}')
        if tensor.dtype != torch.float64 or tensor.device != like.device or not tensor.is_contiguous():
            raise ValueError(f'{label} boxes must be contiguous FP64 tensors on the state device')
        normalized.append((lo, hi, tensor))
    return normalized


def _same_layout(boxes, reference, label):
    if [(lo, hi) for lo, hi, _ in boxes] != [(lo, hi) for lo, hi, _ in reference]:
        raise ValueError(f'{label} boxes must use the auxiliary box layout')


def _without_layer_cells(pml, direction, z_off, z_stop, check_layout):
    """Validate a request whose auxiliary box list is empty; return None (no coupling).

    An empty list means this rank owns no layer cell of the direction (an
    interior z-slab of a distributed run): sigma_j=0 and a_j=0 on every owned
    cell, so the A20 coupling is the directional RHS itself, exactly the
    kernel's outside-box branch, and there is no auxiliary value to store or
    stage.  The memory/stage boxes must then be empty as well.
    """
    request = pml.get('stage')
    if request is None:
        others = [pml.get('memory')]
    else:
        if request[0] not in (1, 2, 3):
            raise ValueError('SSPRK3 stage index must be 1, 2 or 3')
        others = [request[1], request[2]]
    for boxes in others:
        if boxes is not None and (not isinstance(boxes, (list, tuple)) or len(boxes)):
            raise ValueError('memory/stage boxes must use the auxiliary box layout (empty)')
    if check_layout:
        profile = pml['sigma'].reshape(-1)
        if direction == 2:
            profile = profile[z_off:z_stop]
        if bool((profile > 0).any()):
            raise ValueError('auxiliary boxes must cover every owned cell with sigma>0')
    return None


def fused_energy_direction(q, common, config, direction, *, owned_slice=None, out, pml=None,
                           block=None, num_warps=4, check_layout=True):
    """``out += contribution_j`` for one direction; see the module docstring.

    q: padded conservative (5, Z, Y, X) FP64 contiguous; ``owned_slice`` selects
    the owned z planes (None = all).  common: the six tensors returned by
    :func:`energy_streaming.prepare_streamed_energy_fields` for this q (all
    contiguous).  out: owned (5, Zo, Y, X) contiguous, read-modify-written.
    pml: None, or a dict with ``sigma`` (PMLCoefficients.sigma[direction]; for
    z it spans the padded slab), ``beta`` (float), ``reference`` (5,1,1,1),
    ``aux`` (zero, one or two (lo, hi, tensor) boxes along the direction in owned
    coordinates, covering every cell with sigma>0; zero boxes = this rank owns no
    layer cell of the direction, the coupling vanishes), optional ``memory`` boxes
    receiving the auxiliary RHS (stage k=None) and optional
    ``stage=(k, aux0_boxes, target_boxes, dt)``: k=1 writes ``aux + dt*value``
    into distinct target boxes; k=2/3 update ``aux`` in place from the
    read-only aux0 boxes; dt is a 0-d FP64 tensor.  Returns ``out``.
    """
    if direction not in (0, 1, 2):
        raise ValueError('direction must be 0, 1 or 2')
    if not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[0] != 5:
        raise ValueError('q must be a (5, Z, Y, X) tensor')
    if q.dtype != torch.float64 or not q.is_contiguous():
        raise ValueError('q must be a contiguous FP64 tensor')
    fields, pressure, mu, gradient, divergence, kappa = common
    nz, ny, nx = q.shape[1:]
    expected = {'fields': (fields, (5, nz, ny, nx)), 'pressure': (pressure, (nz, ny, nx)),
                'mu': (mu, (nz, ny, nx)), 'gradient': (gradient, (3, 3, nz, ny, nx)),
                'divergence': (divergence, (nz, ny, nx)), 'kappa': (kappa, (nz, ny, nx))}
    for name, (tensor, shape) in expected.items():
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f'{name} must have shape {shape}')
        if tensor.dtype != torch.float64 or tensor.device != q.device or not tensor.is_contiguous():
            raise ValueError(f'{name} must be a contiguous FP64 tensor on the q device')
    z_off, z_stop = _owned_bounds(owned_slice, nz)
    zo = z_stop - z_off
    if (not isinstance(out, torch.Tensor) or tuple(out.shape) != (5, zo, ny, nx) or out.dtype != torch.float64
            or out.device != q.device or not out.is_contiguous()):
        raise ValueError('out must be a contiguous FP64 (5, Zo, Y, X) tensor on the q device')
    inputs = (q, fields, pressure, mu, gradient, divergence, kappa)
    if any(_overlap(out, tensor) for tensor in inputs):
        raise ValueError('out must not alias the RHS inputs')

    name = 'xyz'[direction]
    slab = direction == 2 and hasattr(config, 'global_z_first')
    local_periodic = name in config.periodic_axes
    rim_local = not local_periodic
    global_z = slab and not config.global_z_periodic
    gz_first = int(config.global_z_first) if slab else 0
    gnz = int(config.global_nz) if slab else nz
    if slab:
        freeze, f_first, f_total = not config.global_z_periodic, int(config.global_z_first), int(config.global_nz)
    else:
        freeze, f_first, f_total = not local_periodic, 0, (config.nx, config.ny, config.nz)[direction]

    dummy = out
    sig = a0 = a1 = b0 = b1 = dt = dummy
    lo0 = hi0 = lo1 = hi1 = 0
    nbox, beta, stage, memory = 1, 0., 0, False
    eref = (0.,) * 5
    if pml is not None and isinstance(pml.get('aux'), (list, tuple)) and not pml['aux']:
        pml = _without_layer_cells(pml, direction, z_off, z_stop, check_layout)
    if pml is not None:
        n_owned = (nx, ny, zo)[direction]
        boxes = _check_boxes(pml['aux'], direction, n_owned, zo, ny, nx, q, 'aux')
        nbox = len(boxes)
        (lo0, hi0, a0), (lo1, hi1, a1) = boxes[0], boxes[-1]
        if nbox == 1:
            lo1 = hi1 = 0
        sigma = pml['sigma']
        sig = sigma.reshape(-1)
        if sig.numel() != (nx, ny, nz)[direction] or sig.dtype != torch.float64 or sig.device != q.device:
            raise ValueError('sigma must be the FP64 directional profile (z: spans the padded slab)')
        sig = sig.contiguous()
        beta = float(pml.get('beta', 0.))
        if beta:
            eref = reference_flux(pml['reference'], config, direction)
        if check_layout:
            positive = (sig > 0).nonzero().reshape(-1).tolist()
            if direction == 2:
                positive = [p - z_off for p in positive if z_off <= p < z_stop]
            if any(not any(lo <= p < hi for lo, hi, _ in boxes) for p in positive):
                raise ValueError('auxiliary boxes must cover every owned cell with sigma>0')
        request = pml.get('stage')
        k = None if request is None else request[0]
        if k is None:
            if pml.get('memory') is not None:
                memo = _check_boxes(pml['memory'], direction, n_owned, zo, ny, nx, q, 'memory')
                _same_layout(memo, boxes, 'memory')
                memory = True
                b0, b1 = memo[0][2], memo[-1][2]
                second = memo
            else:
                second = []
        else:
            if k not in (1, 2, 3):
                raise ValueError('SSPRK3 stage index must be 1, 2 or 3')
            _, aux0, target, dt = request
            if not isinstance(dt, torch.Tensor) or dt.dim() != 0 or dt.dtype != torch.float64 or dt.device != q.device:
                raise ValueError('stage dt must be a 0-d FP64 tensor on the state device')
            if k == 1:
                second = _check_boxes(target, direction, n_owned, zo, ny, nx, q, 'target')
            else:
                if target is not None and (len(target) != len(boxes)
                                           or any(t[2] is not b[2] for t, b in zip(target, boxes))):
                    raise ValueError('stages 2/3 update the auxiliary boxes in place')
                second = _check_boxes(aux0, direction, n_owned, zo, ny, nx, q, 'aux0')
            _same_layout(second, boxes, 'stage')
            b0, b1 = second[0][2], second[-1][2]
            stage = k
        for tensor in [box[2] for box in boxes] + [box[2] for box in second]:
            if any(_overlap(tensor, other) for other in inputs + (out,)):
                raise ValueError('auxiliary boxes must not alias q, the shared fields or out')
        for tensor in [box[2] for box in second]:
            if any(_overlap(tensor, box[2]) for box in boxes):
                raise ValueError('memory/target/aux0 boxes must not alias the current auxiliary boxes')
    constants = _constants(config, direction, beta, eref, q.device)
    mesh = getattr(config, 'mesh', None) is not None
    hm = dummy
    if mesh:
        from .mesh import metric_spacing
        hm = metric_spacing(config, direction, q).reshape(-1)
        if hm.numel() != (nx, ny, nz)[direction] or hm.dtype != torch.float64 or hm.device != q.device:
            raise ValueError('stretched-mesh metric must be FP64 on the device, one value per axis cell')
        hm = hm.contiguous()
    if block is None:
        block = min(128, triton.next_power_of_2(nx))
    if ny > 65535 or zo > 65535:
        raise ValueError('fused energy kernel grid supports Y and owned Z up to 65535')
    grid = (triton.cdiv(nx, block), ny, zo)
    _energy_direction_kernel[grid](
        q, fields, pressure, mu, gradient, divergence, kappa, out, sig,
        a0, a1, b0, b1, constants, dt, hm,
        nz, ny, nx, zo, z_off, gz_first, gnz, f_first, f_total, lo0, hi0, lo1, hi1,
        D=direction, RIM_LOCAL=rim_local, GLOBAL_Z=global_z, FREEZE=freeze,
        PML=pml is not None, NBOX=nbox, BETA=bool(beta), STAGE=stage, MEMORY=memory,
        BLOCK=block, MESH=mesh, num_warps=num_warps)
    return out


def layer_boxes(n, width, periodic=False):
    """Owned-axis ranges of a directional PML layer: [0,w) and [n-w,n), merged if they meet."""
    if periodic or width <= 0:
        return []
    if 2 * width >= n:
        return [(0, n)]
    return [(0, width), (n - width, n)]


__all__ = ['fused_energy_direction', 'layer_boxes', 'reference_flux', 'hyper_coefficients',
           'N_CONSTANTS']
