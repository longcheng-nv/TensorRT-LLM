"""CuTe DSL in-place, sensor-gated adaptive discontinuity-capturing filter passes.

Same operator as :func:`adaptive_filter.adaptive_filter_axis` (thesis 3.2.3,
optimized four-point flux, pressure sensor refreshed from the current state,
nonperiodic coefficient/flux masks with global index offsets), but each pass
updates its input IN PLACE and stores only the cells whose filter flux
difference is nonzero.  On the production state the sensor is zero on all but
a few 1e-4 of the cells, so a pass costs one read of the state instead of a
dense recomputation plus a full new array.  Unchanged cells keep their bits
(the reference returns q - (0 - 0) = q there); changed cells are computed with
the reference expressions, so results differ only by FMA contraction.

* x pass: one CTA per (z, y) row; the row is staged in shared memory, so the
  roll wrap of the reference is reproduced exactly.
* y / z passes: one thread per line, x across threads (coalesced); the thread
  marches along the line with a register window of ORIGINAL values, so in-place
  stores never feed later fluxes.  Exact for nonperiodic lines (production);
  periodic y/z lines are rejected (use the reference passes).

The pressure of every pass is computed from the state left by the previous
pass, as in the reference x -> y -> z sequence.

PCC_DC_PRECHECK=1 (with the prefetched marches, or precheck=True): the coefficient skips its two divisions when
a division-free comparison proves that the full expression clamps to +0 (see K_LIM); bitwise the same pass.

PCC_DC_PREFETCH=1 (or prefetch=True): the y / z line marches load the state two steps ahead (position
i + 5 at step i, used at step i + 2: _build_line_prefetch / _build_line_halo_prefetch), so a warp has
three steps of loads in flight instead of one. Every loaded value, expression and store is the same and
each cell is still read after its own step's store, so the passes are bitwise identical to the plain march.

PCC_DC_SPARSE=1 (or sparse=True; =2 adds the pressure scratch below): every pass first runs a read-only,
fully parallel detection kernel that
evaluates the PRECHECK test on every coefficient position able to reach a stored cell and flags the lines
(y / z) or rows (x) holding a failing position; the march (y / z: the prefetched precheck march) then runs
on flagged lines / rows only.  A line without a failing position has every coefficient +0 and is left
untouched by the full march as well, so the pass is bitwise the full march (see _build_row_detect).
With PCC_DC_SPARSE=2 the distributed x -> y -> z sequence passes a (Z, Y, X) pressure scratch: the x detection
writes p of every cell, the x / y marches update the cells they store, and the y / z detections read p from it
(8 bytes per position instead of 40 and no division).
"""
# NOTE: no `from __future__ import annotations` (CuTe DSL evaluates annotations).
import os

import torch


def _prefetch_default():
    return os.environ.get('PCC_DC_PREFETCH', '0') not in ('', '0')


def _precheck_default():
    return os.environ.get('PCC_DC_PRECHECK', '0') not in ('', '0')

ROW_THREADS = 128
LINE_THREADS = 128
(K_GM1, K_HALF, K_THR, K_EPS, K_SCALE, K_CM, K_C0, K_CP, K_S0, K_S1, K_S2, K_S3, K_ZERO, K_ONE, K_LIM,
 K_LIMD) = range(16)
# K_LIM = (threshold - epsilon) * (1 - 1e-12): the division-free gate of the PCC_DC_PRECHECK marches. A coefficient
# whose numerator half*(plus^2 + minus^2) is below K_LIM * p^2 has ratio = num / p^2 + eps < threshold after rounding,
# so 1 - threshold / ratio <= 0 and the clamp gives +0: exactly the value the full expression gives. NaN / inf and
# p = 0 fail the comparison and take the full expression.
# K_LIMD = (threshold - epsilon) * (1 - 1e-6): the same test in the PCC_DC_SPARSE detection kernels, whose p
# differs from the march's in the last bits (one division); the margin only adds flags, never drops one.

_KERNELS = {}
_CONSTANTS = {}


def _constants(gamma, threshold, scale, epsilon, device):
    from ..core2d.dc_filter import DC_DETECTOR, DC_STENCILS
    values = (float(gamma - 1), 0.5, float(threshold), float(epsilon), float(scale), *map(float, DC_DETECTOR),
              *map(float, DC_STENCILS[2]), 0.0, 1.0, (float(threshold) - float(epsilon)) * (1. - 1e-12),
              (float(threshold) - float(epsilon)) * (1. - 1e-6))
    key = (str(device), values)
    buffer = _CONSTANTS.get(key)
    if buffer is None:
        if len(_CONSTANTS) > 32:
            _CONSTANTS.clear()
        buffer = _CONSTANTS[key] = torch.tensor(values, dtype=torch.float64, device=device)
    return buffer


def _build_row(NXMAX, FLAG=False, PUPD=False):
    """x pass: CTA per row, full row (<= NXMAX cells) in shared memory.  FLAG (PCC_DC_SPARSE): a row whose
    detection flag gF[z * Y + y] is 0 loads, computes and stores nothing (gF is unused otherwise).  PUPD: a stored
    cell also stores its new detection pressure (one division, as _build_row_detect) into gP (unused otherwise)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver
    T = ROW_THREADS
    NIT = (NXMAX + T - 1) // T

    @cute.kernel
    def kernel(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32,
               X: cutlass.Int32, lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        y, z, _ = cute.arch.block_idx()
        XL = X
        if cutlass.const_expr(FLAG):
            if gF[z * Y + y] == 0:
                XL = X * 0
        smem = SmemAllocator()
        sQ = smem.allocate_tensor(cutlass.Float64, cute.make_layout(5 * NXMAX), byte_alignment=16)
        sP = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NXMAX), byte_alignment=16)
        sCo = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NXMAX), byte_alignment=16)
        sSt = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NXMAX), byte_alignment=16)
        sFlag = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), byte_alignment=16)
        vol = Z * Y * X
        row = (z * Y + y) * X
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        thr = gC[K_THR]
        eps = gC[K_EPS]
        scale = gC[K_SCALE]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        s0 = gC[K_S0]
        s1 = gC[K_S1]
        s2 = gC[K_S2]
        s3 = gC[K_S3]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        if tid == 0:
            sFlag[0] = 0
        for k in cutlass.range_constexpr(NIT):
            i = tid + k * T
            if i < XL:
                rho = gQ[row + i]
                m1 = gQ[vol + row + i]
                m2 = gQ[2 * vol + row + i]
                m3 = gQ[3 * vol + row + i]
                e = gQ[4 * vol + row + i]
                sQ[i] = rho
                sQ[NXMAX + i] = m1
                sQ[2 * NXMAX + i] = m2
                sQ[3 * NXMAX + i] = m3
                sQ[4 * NXMAX + i] = e
                sP[i] = gm1 * (e - half * ((m1 * (m1 / rho) + m2 * (m2 / rho)) + m3 * (m3 / rho)))
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(NIT):
            i = tid + k * T
            if i < XL:
                im1 = (i - 1 + X) % X
                im2 = (i - 2 + X) % X
                ip1 = (i + 1) % X
                ip2 = (i + 2) % X
                p = sP[i]
                dpm = cm * sP[im2] + c0 * sP[im1] + cp * p
                dp0 = cm * sP[im1] + c0 * p + cp * sP[ip1]
                dpp = cm * p + c0 * sP[ip1] + cp * sP[ip2]
                plus = dp0 - dpp
                minus = dp0 - dpm
                magnitude = half * (plus * plus + minus * minus)
                ratio = magnitude / (p * p) + eps
                coef = one - thr / ratio
                if coef < zero:
                    coef = zero
                if coef > one:
                    coef = one
                if i < lo_c or i >= hi_c:
                    coef = coef * zero
                sCo[i] = coef
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(NIT):
            i = tid + k * T
            if i < XL:
                st = (half * (sCo[i] + sCo[(i + 1) % X])) * scale
                if i < lo_f or i >= hi_f:
                    st = zero
                sSt[i] = st
                if st != zero:
                    sFlag[0] = 1
        cute.arch.sync_threads()
        if sFlag[0] != 0:
            for k in cutlass.range_constexpr(NIT):
                i = tid + k * T
                if i < XL:
                    im1 = (i - 1 + X) % X
                    st = sSt[i]
                    stm = sSt[im1]
                    if st != zero or stm != zero:
                        im2 = (i - 2 + X) % X
                        ip1 = (i + 1) % X
                        ip2 = (i + 2) % X
                        nv = []
                        for c in cutlass.range_constexpr(5):
                            off = c * NXMAX
                            fw = s0 * sQ[off + im1] + s1 * sQ[off + i]
                            fw = fw + s2 * sQ[off + ip1]
                            fw = fw + s3 * sQ[off + ip2]
                            fwm = s0 * sQ[off + im2] + s1 * sQ[off + im1]
                            fwm = fwm + s2 * sQ[off + i]
                            fwm = fwm + s3 * sQ[off + ip1]
                            flux = st * fw
                            fluxm = stm * fwm
                            if cutlass.const_expr(PUPD):
                                nv.append(sQ[off + i] - (flux - fluxm))
                                gQ[c * vol + row + i] = nv[c]
                            else:
                                gQ[c * vol + row + i] = sQ[off + i] - (flux - fluxm)
                        if cutlass.const_expr(PUPD):
                            r = one / nv[0]
                            gP[row + i] = gm1 * (nv[4] - half * ((nv[1] * (nv[1] * r) + nv[2] * (nv[2] * r))
                                                                 + nv[3] * (nv[3] * r)))

    @cute.jit
    def launcher(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32,
                 Y: cutlass.Int32, X: cutlass.Int32, lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32,
                 hi_f: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gQ, gC, gF, gP, Z, Y, X, lo_c, hi_c, lo_f, hi_f).launch(grid=[Y, Z, 1], block=[T, 1, 1], stream=stream)

    return launcher


ROW_BATCH_ENV = 'PCC_DC_ROW_BATCH'


def _row_batch():
    """Rows per CTA of the sparse x march (PCC_DC_ROW_BATCH, default 16; 1 = one CTA per row; at most
    ROW_THREADS: one thread loads each row's flag)."""
    value = int(os.environ.get(ROW_BATCH_ENV, '16') or 16)
    if not 1 <= value <= ROW_THREADS:
        raise ValueError(f'{ROW_BATCH_ENV} must be 1..{ROW_THREADS}')
    return value


def _build_row_multi(NXMAX, PUPD=False, RPB=16):
    """The FLAG x march of PCC_DC_SPARSE with RPB consecutive rows per CTA (grid [ceil(Z * Y / RPB)]): the CTA
    loads the rows' detection flags once and marches only the flagged rows with _build_row's per-row code
    (one CTA per row launches ~1e5 CTAs on a production slab that nearly all exit at once)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver
    T = ROW_THREADS
    NIT = (NXMAX + T - 1) // T
    assert RPB <= T

    @cute.kernel
    def kernel(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32,
               X: cutlass.Int32, lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        smem = SmemAllocator()
        sQ = smem.allocate_tensor(cutlass.Float64, cute.make_layout(5 * NXMAX), byte_alignment=16)
        sP = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NXMAX), byte_alignment=16)
        sCo = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NXMAX), byte_alignment=16)
        sSt = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NXMAX), byte_alignment=16)
        sFlag = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), byte_alignment=16)
        sRows = smem.allocate_tensor(cutlass.Int32, cute.make_layout(RPB), byte_alignment=16)
        vol = Z * Y * X
        nrows = Z * Y
        r0 = bx * RPB
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        thr = gC[K_THR]
        eps = gC[K_EPS]
        scale = gC[K_SCALE]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        s0 = gC[K_S0]
        s1 = gC[K_S1]
        s2 = gC[K_S2]
        s3 = gC[K_S3]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        if tid < RPB:
            fl = gF[0] * 0
            if r0 + tid < nrows:
                fl = gF[r0 + tid]
            sRows[tid] = fl
        cute.arch.sync_threads()
        for rr in range(RPB):
            if sRows[rr] != 0:
                row = (r0 + rr) * X
                if tid == 0:
                    sFlag[0] = 0
                for k in cutlass.range_constexpr(NIT):
                    i = tid + k * T
                    if i < X:
                        rho = gQ[row + i]
                        m1 = gQ[vol + row + i]
                        m2 = gQ[2 * vol + row + i]
                        m3 = gQ[3 * vol + row + i]
                        e = gQ[4 * vol + row + i]
                        sQ[i] = rho
                        sQ[NXMAX + i] = m1
                        sQ[2 * NXMAX + i] = m2
                        sQ[3 * NXMAX + i] = m3
                        sQ[4 * NXMAX + i] = e
                        sP[i] = gm1 * (e - half * ((m1 * (m1 / rho) + m2 * (m2 / rho)) + m3 * (m3 / rho)))
                cute.arch.sync_threads()
                for k in cutlass.range_constexpr(NIT):
                    i = tid + k * T
                    if i < X:
                        im1 = (i - 1 + X) % X
                        im2 = (i - 2 + X) % X
                        ip1 = (i + 1) % X
                        ip2 = (i + 2) % X
                        p = sP[i]
                        dpm = cm * sP[im2] + c0 * sP[im1] + cp * p
                        dp0 = cm * sP[im1] + c0 * p + cp * sP[ip1]
                        dpp = cm * p + c0 * sP[ip1] + cp * sP[ip2]
                        plus = dp0 - dpp
                        minus = dp0 - dpm
                        magnitude = half * (plus * plus + minus * minus)
                        ratio = magnitude / (p * p) + eps
                        coef = one - thr / ratio
                        if coef < zero:
                            coef = zero
                        if coef > one:
                            coef = one
                        if i < lo_c or i >= hi_c:
                            coef = coef * zero
                        sCo[i] = coef
                cute.arch.sync_threads()
                for k in cutlass.range_constexpr(NIT):
                    i = tid + k * T
                    if i < X:
                        st = (half * (sCo[i] + sCo[(i + 1) % X])) * scale
                        if i < lo_f or i >= hi_f:
                            st = zero
                        sSt[i] = st
                        if st != zero:
                            sFlag[0] = 1
                cute.arch.sync_threads()
                if sFlag[0] != 0:
                    for k in cutlass.range_constexpr(NIT):
                        i = tid + k * T
                        if i < X:
                            im1 = (i - 1 + X) % X
                            st = sSt[i]
                            stm = sSt[im1]
                            if st != zero or stm != zero:
                                im2 = (i - 2 + X) % X
                                ip1 = (i + 1) % X
                                ip2 = (i + 2) % X
                                nv = []
                                for c in cutlass.range_constexpr(5):
                                    off = c * NXMAX
                                    fw = s0 * sQ[off + im1] + s1 * sQ[off + i]
                                    fw = fw + s2 * sQ[off + ip1]
                                    fw = fw + s3 * sQ[off + ip2]
                                    fwm = s0 * sQ[off + im2] + s1 * sQ[off + im1]
                                    fwm = fwm + s2 * sQ[off + i]
                                    fwm = fwm + s3 * sQ[off + ip1]
                                    flux = st * fw
                                    fluxm = stm * fwm
                                    if cutlass.const_expr(PUPD):
                                        nv.append(sQ[off + i] - (flux - fluxm))
                                        gQ[c * vol + row + i] = nv[c]
                                    else:
                                        gQ[c * vol + row + i] = sQ[off + i] - (flux - fluxm)
                                if cutlass.const_expr(PUPD):
                                    r = one / nv[0]
                                    gP[row + i] = gm1 * (nv[4] - half * ((nv[1] * (nv[1] * r) + nv[2] * (nv[2] * r))
                                                                         + nv[3] * (nv[3] * r)))
                # the next flagged row reuses sQ / sP / sCo / sSt / sFlag
                cute.arch.sync_threads()

    @cute.jit
    def launcher(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32,
                 Y: cutlass.Int32, X: cutlass.Int32, lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32,
                 hi_f: cutlass.Int32, g0: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gQ, gC, gF, gP, Z, Y, X, lo_c, hi_c, lo_f, hi_f).launch(grid=[g0, 1, 1], block=[T, 1, 1], stream=stream)

    return launcher


def _build_line(AX):
    """y (AX=1) or z (AX=2) pass: one thread per line, marching with a window of original values."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    T = LINE_THREADS

    @cute.kernel
    def kernel(gQ: cute.Tensor, gC: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
               lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        x = bx * T + tid
        vol = Z * Y * X
        if cutlass.const_expr(AX == 1):
            base = by * Y * X + x
            stride = X
            n = Y
        else:
            base = by * X + x
            stride = Y * X
            n = Z
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        thr = gC[K_THR]
        eps = gC[K_EPS]
        scale = gC[K_SCALE]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        s0 = gC[K_S0]
        s1 = gC[K_S1]
        s2 = gC[K_S2]
        s3 = gC[K_S3]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        if x < X:
            # Window of original values. Position offsets relative to the step index i:
            #   q at i-1, i, i+1, i+2 ; p at i-2 .. i+2 (p3 = p(i+3) loaded per step);
            #   coef(i) carried; flux(i-1) carried per component.
            pos = (n - 2) % n
            a = base + pos * stride
            r_ = gQ[a]
            pm2 = gm1 * (gQ[4 * vol + a] - half * ((gQ[vol + a] * (gQ[vol + a] / r_) + gQ[2 * vol + a] * (gQ[2 * vol + a] / r_)) + gQ[3 * vol + a] * (gQ[3 * vol + a] / r_)))
            pos = n - 1
            a = base + pos * stride
            qm1_0 = gQ[a]
            qm1_1 = gQ[vol + a]
            qm1_2 = gQ[2 * vol + a]
            qm1_3 = gQ[3 * vol + a]
            qm1_4 = gQ[4 * vol + a]
            pm1 = gm1 * (qm1_4 - half * ((qm1_1 * (qm1_1 / qm1_0) + qm1_2 * (qm1_2 / qm1_0)) + qm1_3 * (qm1_3 / qm1_0)))
            a = base
            q0_0 = gQ[a]
            q0_1 = gQ[vol + a]
            q0_2 = gQ[2 * vol + a]
            q0_3 = gQ[3 * vol + a]
            q0_4 = gQ[4 * vol + a]
            p0 = gm1 * (q0_4 - half * ((q0_1 * (q0_1 / q0_0) + q0_2 * (q0_2 / q0_0)) + q0_3 * (q0_3 / q0_0)))
            a = base + (1 % n) * stride
            q1_0 = gQ[a]
            q1_1 = gQ[vol + a]
            q1_2 = gQ[2 * vol + a]
            q1_3 = gQ[3 * vol + a]
            q1_4 = gQ[4 * vol + a]
            p1 = gm1 * (q1_4 - half * ((q1_1 * (q1_1 / q1_0) + q1_2 * (q1_2 / q1_0)) + q1_3 * (q1_3 / q1_0)))
            a = base + (2 % n) * stride
            q2_0 = gQ[a]
            q2_1 = gQ[vol + a]
            q2_2 = gQ[2 * vol + a]
            q2_3 = gQ[3 * vol + a]
            q2_4 = gQ[4 * vol + a]
            p2 = gm1 * (q2_4 - half * ((q2_1 * (q2_1 / q2_0) + q2_2 * (q2_2 / q2_0)) + q2_3 * (q2_3 / q2_0)))
            # dp(i-1), dp(i), dp(i+1) at i = 0, and coef(0).
            dpm1 = cm * pm2 + c0 * pm1 + cp * p0
            dp0 = cm * pm1 + c0 * p0 + cp * p1
            dp1 = cm * p0 + c0 * p1 + cp * p2
            plus = dp0 - dp1
            minus = dp0 - dpm1
            ratio = half * (plus * plus + minus * minus) / (p0 * p0) + eps
            co0 = one - thr / ratio
            if co0 < zero:
                co0 = zero
            if co0 > one:
                co0 = one
            if 0 < lo_c or 0 >= hi_c:
                co0 = co0 * zero
            f0 = zero
            f1 = zero
            f2 = zero
            f3 = zero
            f4 = zero
            stm = zero
            for i in range(n):
                # Load position i+3 (wrapped) -> p(i+3); dp(i+2); coef(i+1).
                a = base + ((i + 3) % n) * stride
                q3_0 = gQ[a]
                q3_1 = gQ[vol + a]
                q3_2 = gQ[2 * vol + a]
                q3_3 = gQ[3 * vol + a]
                q3_4 = gQ[4 * vol + a]
                p3 = gm1 * (q3_4 - half * ((q3_1 * (q3_1 / q3_0) + q3_2 * (q3_2 / q3_0)) + q3_3 * (q3_3 / q3_0)))
                dp2 = cm * p1 + c0 * p2 + cp * p3
                plus = dp1 - dp2
                minus = dp1 - dp0
                ratio = half * (plus * plus + minus * minus) / (p1 * p1) + eps
                co1 = one - thr / ratio
                if co1 < zero:
                    co1 = zero
                if co1 > one:
                    co1 = one
                if i + 1 < lo_c or i + 1 >= hi_c:
                    co1 = co1 * zero
                st = (half * (co0 + co1)) * scale
                if i < lo_f or i >= hi_f:
                    st = zero
                n0 = zero
                n1 = zero
                n2 = zero
                n3 = zero
                n4 = zero
                if st != zero or stm != zero:
                    fw = s0 * qm1_0 + s1 * q0_0
                    fw = fw + s2 * q1_0
                    fw = fw + s3 * q2_0
                    n0 = st * fw
                    fw = s0 * qm1_1 + s1 * q0_1
                    fw = fw + s2 * q1_1
                    fw = fw + s3 * q2_1
                    n1 = st * fw
                    fw = s0 * qm1_2 + s1 * q0_2
                    fw = fw + s2 * q1_2
                    fw = fw + s3 * q2_2
                    n2 = st * fw
                    fw = s0 * qm1_3 + s1 * q0_3
                    fw = fw + s2 * q1_3
                    fw = fw + s3 * q2_3
                    n3 = st * fw
                    fw = s0 * qm1_4 + s1 * q0_4
                    fw = fw + s2 * q1_4
                    fw = fw + s3 * q2_4
                    n4 = st * fw
                    a = base + i * stride
                    gQ[a] = q0_0 - (n0 - f0)
                    gQ[vol + a] = q0_1 - (n1 - f1)
                    gQ[2 * vol + a] = q0_2 - (n2 - f2)
                    gQ[3 * vol + a] = q0_3 - (n3 - f3)
                    gQ[4 * vol + a] = q0_4 - (n4 - f4)
                # Shift the windows.
                f0 = n0
                f1 = n1
                f2 = n2
                f3 = n3
                f4 = n4
                stm = st
                co0 = co1
                dp0 = dp1
                dp1 = dp2
                p1 = p2
                p2 = p3
                qm1_0 = q0_0
                qm1_1 = q0_1
                qm1_2 = q0_2
                qm1_3 = q0_3
                qm1_4 = q0_4
                q0_0 = q1_0
                q0_1 = q1_1
                q0_2 = q1_2
                q0_3 = q1_3
                q0_4 = q1_4
                q1_0 = q2_0
                q1_1 = q2_1
                q1_2 = q2_2
                q1_3 = q2_3
                q1_4 = q2_4
                q2_0 = q3_0
                q2_1 = q3_1
                q2_2 = q3_2
                q2_3 = q3_3
                q2_4 = q3_4

    @cute.jit
    def launcher(gQ: cute.Tensor, gC: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
                 lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32,
                 g0: cutlass.Int32, g1: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gQ, gC, Z, Y, X, lo_c, hi_c, lo_f, hi_f).launch(grid=[g0, g1, 1], block=[T, 1, 1], stream=stream)

    return launcher


def _build_line_halo():
    """z pass over [lower halo | owned q | upper halo] (G planes each side), owned planes updated in
    place: the same marching recurrence as _build_line(2), plane sources selected per step."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    T = LINE_THREADS

    @cute.kernel
    def kernel(gL: cute.Tensor, gQ: cute.Tensor, gU: cute.Tensor, gC: cute.Tensor,
               Zo: cutlass.Int32, G: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
               lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        x = bx * T + tid
        plane = Y * X
        col = by * X + x
        ovol = Zo * plane
        hvol = G * plane
        n = Zo + 2 * G
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        thr = gC[K_THR]
        eps = gC[K_EPS]
        scale = gC[K_SCALE]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        s0 = gC[K_S0]
        s1 = gC[K_S1]
        s2 = gC[K_S2]
        s3 = gC[K_S3]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        if x < X:
            # Plane loads: (rho, m1, m2, m3, E) of padded plane `pl` (already wrapped into [0, n)).
            l0 = zero
            l1 = zero
            l2 = zero
            l3 = zero
            l4 = zero
            pl = (n - 2) % n
            if pl < G:
                a = pl * plane + col
                l0 = gL[a]
                l1 = gL[hvol + a]
                l2 = gL[2 * hvol + a]
                l3 = gL[3 * hvol + a]
                l4 = gL[4 * hvol + a]
            elif pl < G + Zo:
                a = (pl - G) * plane + col
                l0 = gQ[a]
                l1 = gQ[ovol + a]
                l2 = gQ[2 * ovol + a]
                l3 = gQ[3 * ovol + a]
                l4 = gQ[4 * ovol + a]
            else:
                a = (pl - G - Zo) * plane + col
                l0 = gU[a]
                l1 = gU[hvol + a]
                l2 = gU[2 * hvol + a]
                l3 = gU[3 * hvol + a]
                l4 = gU[4 * hvol + a]
            pm2 = gm1 * (l4 - half * ((l1 * (l1 / l0) + l2 * (l2 / l0)) + l3 * (l3 / l0)))
            win = []
            for k in cutlass.range_constexpr(4):
                # positions -1, 0, 1, 2 (wrapped)
                pk = (k - 1 + n) % n
                w0 = zero
                w1 = zero
                w2 = zero
                w3 = zero
                w4 = zero
                if pk < G:
                    a = pk * plane + col
                    w0 = gL[a]
                    w1 = gL[hvol + a]
                    w2 = gL[2 * hvol + a]
                    w3 = gL[3 * hvol + a]
                    w4 = gL[4 * hvol + a]
                elif pk < G + Zo:
                    a = (pk - G) * plane + col
                    w0 = gQ[a]
                    w1 = gQ[ovol + a]
                    w2 = gQ[2 * ovol + a]
                    w3 = gQ[3 * ovol + a]
                    w4 = gQ[4 * ovol + a]
                else:
                    a = (pk - G - Zo) * plane + col
                    w0 = gU[a]
                    w1 = gU[hvol + a]
                    w2 = gU[2 * hvol + a]
                    w3 = gU[3 * hvol + a]
                    w4 = gU[4 * hvol + a]
                win.append((w0, w1, w2, w3, w4))
            qm1_0, qm1_1, qm1_2, qm1_3, qm1_4 = win[0]
            q0_0, q0_1, q0_2, q0_3, q0_4 = win[1]
            q1_0, q1_1, q1_2, q1_3, q1_4 = win[2]
            q2_0, q2_1, q2_2, q2_3, q2_4 = win[3]
            pm1 = gm1 * (qm1_4 - half * ((qm1_1 * (qm1_1 / qm1_0) + qm1_2 * (qm1_2 / qm1_0)) + qm1_3 * (qm1_3 / qm1_0)))
            p0 = gm1 * (q0_4 - half * ((q0_1 * (q0_1 / q0_0) + q0_2 * (q0_2 / q0_0)) + q0_3 * (q0_3 / q0_0)))
            p1 = gm1 * (q1_4 - half * ((q1_1 * (q1_1 / q1_0) + q1_2 * (q1_2 / q1_0)) + q1_3 * (q1_3 / q1_0)))
            p2 = gm1 * (q2_4 - half * ((q2_1 * (q2_1 / q2_0) + q2_2 * (q2_2 / q2_0)) + q2_3 * (q2_3 / q2_0)))
            dpm1 = cm * pm2 + c0 * pm1 + cp * p0
            dp0 = cm * pm1 + c0 * p0 + cp * p1
            dp1 = cm * p0 + c0 * p1 + cp * p2
            plus = dp0 - dp1
            minus = dp0 - dpm1
            ratio = half * (plus * plus + minus * minus) / (p0 * p0) + eps
            co0 = one - thr / ratio
            if co0 < zero:
                co0 = zero
            if co0 > one:
                co0 = one
            if 0 < lo_c or 0 >= hi_c:
                co0 = co0 * zero
            f0 = zero
            f1 = zero
            f2 = zero
            f3 = zero
            f4 = zero
            stm = zero
            for i in range(n):
                pl = (i + 3) % n
                q3_0 = zero
                q3_1 = zero
                q3_2 = zero
                q3_3 = zero
                q3_4 = zero
                if pl < G:
                    a = pl * plane + col
                    q3_0 = gL[a]
                    q3_1 = gL[hvol + a]
                    q3_2 = gL[2 * hvol + a]
                    q3_3 = gL[3 * hvol + a]
                    q3_4 = gL[4 * hvol + a]
                elif pl < G + Zo:
                    a = (pl - G) * plane + col
                    q3_0 = gQ[a]
                    q3_1 = gQ[ovol + a]
                    q3_2 = gQ[2 * ovol + a]
                    q3_3 = gQ[3 * ovol + a]
                    q3_4 = gQ[4 * ovol + a]
                else:
                    a = (pl - G - Zo) * plane + col
                    q3_0 = gU[a]
                    q3_1 = gU[hvol + a]
                    q3_2 = gU[2 * hvol + a]
                    q3_3 = gU[3 * hvol + a]
                    q3_4 = gU[4 * hvol + a]
                p3 = gm1 * (q3_4 - half * ((q3_1 * (q3_1 / q3_0) + q3_2 * (q3_2 / q3_0)) + q3_3 * (q3_3 / q3_0)))
                dp2 = cm * p1 + c0 * p2 + cp * p3
                plus = dp1 - dp2
                minus = dp1 - dp0
                ratio = half * (plus * plus + minus * minus) / (p1 * p1) + eps
                co1 = one - thr / ratio
                if co1 < zero:
                    co1 = zero
                if co1 > one:
                    co1 = one
                if i + 1 < lo_c or i + 1 >= hi_c:
                    co1 = co1 * zero
                st = (half * (co0 + co1)) * scale
                if i < lo_f or i >= hi_f:
                    st = zero
                n0 = zero
                n1 = zero
                n2 = zero
                n3 = zero
                n4 = zero
                if st != zero or stm != zero:
                    fw = s0 * qm1_0 + s1 * q0_0
                    fw = fw + s2 * q1_0
                    fw = fw + s3 * q2_0
                    n0 = st * fw
                    fw = s0 * qm1_1 + s1 * q0_1
                    fw = fw + s2 * q1_1
                    fw = fw + s3 * q2_1
                    n1 = st * fw
                    fw = s0 * qm1_2 + s1 * q0_2
                    fw = fw + s2 * q1_2
                    fw = fw + s3 * q2_2
                    n2 = st * fw
                    fw = s0 * qm1_3 + s1 * q0_3
                    fw = fw + s2 * q1_3
                    fw = fw + s3 * q2_3
                    n3 = st * fw
                    fw = s0 * qm1_4 + s1 * q0_4
                    fw = fw + s2 * q1_4
                    fw = fw + s3 * q2_4
                    n4 = st * fw
                    if i >= G and i < G + Zo:
                        a = (i - G) * plane + col
                        gQ[a] = q0_0 - (n0 - f0)
                        gQ[ovol + a] = q0_1 - (n1 - f1)
                        gQ[2 * ovol + a] = q0_2 - (n2 - f2)
                        gQ[3 * ovol + a] = q0_3 - (n3 - f3)
                        gQ[4 * ovol + a] = q0_4 - (n4 - f4)
                f0 = n0
                f1 = n1
                f2 = n2
                f3 = n3
                f4 = n4
                stm = st
                co0 = co1
                dp0 = dp1
                dp1 = dp2
                p1 = p2
                p2 = p3
                qm1_0 = q0_0
                qm1_1 = q0_1
                qm1_2 = q0_2
                qm1_3 = q0_3
                qm1_4 = q0_4
                q0_0 = q1_0
                q0_1 = q1_1
                q0_2 = q1_2
                q0_3 = q1_3
                q0_4 = q1_4
                q1_0 = q2_0
                q1_1 = q2_1
                q1_2 = q2_2
                q1_3 = q2_3
                q1_4 = q2_4
                q2_0 = q3_0
                q2_1 = q3_1
                q2_2 = q3_2
                q2_3 = q3_3
                q2_4 = q3_4

    @cute.jit
    def launcher(gL: cute.Tensor, gQ: cute.Tensor, gU: cute.Tensor, gC: cute.Tensor,
                 Zo: cutlass.Int32, G: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
                 lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32,
                 g0: cutlass.Int32, g1: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gL, gQ, gU, gC, Zo, G, Y, X, lo_c, hi_c, lo_f, hi_f).launch(
            grid=[g0, g1, 1], block=[T, 1, 1], stream=stream)

    return launcher


def _build_line_prefetch(AX, PRECHECK=False, FLAG=False, PUPD=False):
    """_build_line with the state loaded two steps ahead (bitwise the same pass, see the module docstring).
    FLAG (PCC_DC_SPARSE): a line whose detection flag gF[by * X + x] is 0 does nothing (gF unused otherwise).
    PUPD: a stored cell also stores its new detection pressure into gP (unused otherwise)."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    T = LINE_THREADS

    @cute.kernel
    def kernel(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32,
               X: cutlass.Int32, lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        XL = X
        if cutlass.const_expr(FLAG):
            if bx * T + tid < X:
                if gF[by * X + bx * T + tid] == 0:
                    XL = X * 0
        x = bx * T + tid
        vol = Z * Y * X
        if cutlass.const_expr(AX == 1):
            base = by * Y * X + x
            stride = X
            n = Y
        else:
            base = by * X + x
            stride = Y * X
            n = Z
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        thr = gC[K_THR]
        eps = gC[K_EPS]
        scale = gC[K_SCALE]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        s0 = gC[K_S0]
        s1 = gC[K_S1]
        s2 = gC[K_S2]
        s3 = gC[K_S3]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        lim = gC[K_LIM]
        if x < XL:
            # Window of original values. Position offsets relative to the step index i:
            #   q at i-1, i, i+1, i+2 ; p at i-2 .. i+2 (p3 = p(i+3) loaded per step);
            #   coef(i) carried; flux(i-1) carried per component.
            pos = (n - 2) % n
            a = base + pos * stride
            r_ = gQ[a]
            pm2 = gm1 * (gQ[4 * vol + a] - half * ((gQ[vol + a] * (gQ[vol + a] / r_) + gQ[2 * vol + a] * (gQ[2 * vol + a] / r_)) + gQ[3 * vol + a] * (gQ[3 * vol + a] / r_)))
            pos = n - 1
            a = base + pos * stride
            qm1_0 = gQ[a]
            qm1_1 = gQ[vol + a]
            qm1_2 = gQ[2 * vol + a]
            qm1_3 = gQ[3 * vol + a]
            qm1_4 = gQ[4 * vol + a]
            pm1 = gm1 * (qm1_4 - half * ((qm1_1 * (qm1_1 / qm1_0) + qm1_2 * (qm1_2 / qm1_0)) + qm1_3 * (qm1_3 / qm1_0)))
            a = base
            q0_0 = gQ[a]
            q0_1 = gQ[vol + a]
            q0_2 = gQ[2 * vol + a]
            q0_3 = gQ[3 * vol + a]
            q0_4 = gQ[4 * vol + a]
            p0 = gm1 * (q0_4 - half * ((q0_1 * (q0_1 / q0_0) + q0_2 * (q0_2 / q0_0)) + q0_3 * (q0_3 / q0_0)))
            a = base + (1 % n) * stride
            q1_0 = gQ[a]
            q1_1 = gQ[vol + a]
            q1_2 = gQ[2 * vol + a]
            q1_3 = gQ[3 * vol + a]
            q1_4 = gQ[4 * vol + a]
            p1 = gm1 * (q1_4 - half * ((q1_1 * (q1_1 / q1_0) + q1_2 * (q1_2 / q1_0)) + q1_3 * (q1_3 / q1_0)))
            a = base + (2 % n) * stride
            q2_0 = gQ[a]
            q2_1 = gQ[vol + a]
            q2_2 = gQ[2 * vol + a]
            q2_3 = gQ[3 * vol + a]
            q2_4 = gQ[4 * vol + a]
            p2 = gm1 * (q2_4 - half * ((q2_1 * (q2_1 / q2_0) + q2_2 * (q2_2 / q2_0)) + q2_3 * (q2_3 / q2_0)))
            # dp(i-1), dp(i), dp(i+1) at i = 0, and coef(0).
            dpm1 = cm * pm2 + c0 * pm1 + cp * p0
            dp0 = cm * pm1 + c0 * p0 + cp * p1
            dp1 = cm * p0 + c0 * p1 + cp * p2
            plus = dp0 - dp1
            minus = dp0 - dpm1
            ratio = half * (plus * plus + minus * minus) / (p0 * p0) + eps
            co0 = one - thr / ratio
            if co0 < zero:
                co0 = zero
            if co0 > one:
                co0 = one
            if 0 < lo_c or 0 >= hi_c:
                co0 = co0 * zero
            f0 = zero
            f1 = zero
            f2 = zero
            f3 = zero
            f4 = zero
            stm = zero
            a = base + (3 % n) * stride
            q3_0 = gQ[a]
            q3_1 = gQ[vol + a]
            q3_2 = gQ[2 * vol + a]
            q3_3 = gQ[3 * vol + a]
            q3_4 = gQ[4 * vol + a]
            a = base + (4 % n) * stride
            q4_0 = gQ[a]
            q4_1 = gQ[vol + a]
            q4_2 = gQ[2 * vol + a]
            q4_3 = gQ[3 * vol + a]
            q4_4 = gQ[4 * vol + a]
            for i in range(n):
                # Issue position i+5 (used two steps later); position i+3 is already in q3.
                a = base + ((i + 5) % n) * stride
                q5_0 = gQ[a]
                q5_1 = gQ[vol + a]
                q5_2 = gQ[2 * vol + a]
                q5_3 = gQ[3 * vol + a]
                q5_4 = gQ[4 * vol + a]
                p3 = gm1 * (q3_4 - half * ((q3_1 * (q3_1 / q3_0) + q3_2 * (q3_2 / q3_0)) + q3_3 * (q3_3 / q3_0)))
                dp2 = cm * p1 + c0 * p2 + cp * p3
                plus = dp1 - dp2
                minus = dp1 - dp0
                if cutlass.const_expr(PRECHECK):
                    num = half * (plus * plus + minus * minus)
                    den = p1 * p1
                    co1 = zero
                    if not (num < lim * den):
                        ratio = num / den + eps
                        co1 = one - thr / ratio
                        if co1 < zero:
                            co1 = zero
                        if co1 > one:
                            co1 = one
                else:
                    ratio = half * (plus * plus + minus * minus) / (p1 * p1) + eps
                    co1 = one - thr / ratio
                    if co1 < zero:
                        co1 = zero
                    if co1 > one:
                        co1 = one
                if i + 1 < lo_c or i + 1 >= hi_c:
                    co1 = co1 * zero
                st = (half * (co0 + co1)) * scale
                if i < lo_f or i >= hi_f:
                    st = zero
                n0 = zero
                n1 = zero
                n2 = zero
                n3 = zero
                n4 = zero
                if st != zero or stm != zero:
                    fw = s0 * qm1_0 + s1 * q0_0
                    fw = fw + s2 * q1_0
                    fw = fw + s3 * q2_0
                    n0 = st * fw
                    fw = s0 * qm1_1 + s1 * q0_1
                    fw = fw + s2 * q1_1
                    fw = fw + s3 * q2_1
                    n1 = st * fw
                    fw = s0 * qm1_2 + s1 * q0_2
                    fw = fw + s2 * q1_2
                    fw = fw + s3 * q2_2
                    n2 = st * fw
                    fw = s0 * qm1_3 + s1 * q0_3
                    fw = fw + s2 * q1_3
                    fw = fw + s3 * q2_3
                    n3 = st * fw
                    fw = s0 * qm1_4 + s1 * q0_4
                    fw = fw + s2 * q1_4
                    fw = fw + s3 * q2_4
                    n4 = st * fw
                    a = base + i * stride
                    if cutlass.const_expr(PUPD):
                        v0 = q0_0 - (n0 - f0)
                        v1 = q0_1 - (n1 - f1)
                        v2 = q0_2 - (n2 - f2)
                        v3 = q0_3 - (n3 - f3)
                        v4 = q0_4 - (n4 - f4)
                        gQ[a] = v0
                        gQ[vol + a] = v1
                        gQ[2 * vol + a] = v2
                        gQ[3 * vol + a] = v3
                        gQ[4 * vol + a] = v4
                        rv = one / v0
                        gP[a] = gm1 * (v4 - half * ((v1 * (v1 * rv) + v2 * (v2 * rv)) + v3 * (v3 * rv)))
                    else:
                        gQ[a] = q0_0 - (n0 - f0)
                        gQ[vol + a] = q0_1 - (n1 - f1)
                        gQ[2 * vol + a] = q0_2 - (n2 - f2)
                        gQ[3 * vol + a] = q0_3 - (n3 - f3)
                        gQ[4 * vol + a] = q0_4 - (n4 - f4)
                # Shift the windows.
                f0 = n0
                f1 = n1
                f2 = n2
                f3 = n3
                f4 = n4
                stm = st
                co0 = co1
                dp0 = dp1
                dp1 = dp2
                p1 = p2
                p2 = p3
                qm1_0 = q0_0
                qm1_1 = q0_1
                qm1_2 = q0_2
                qm1_3 = q0_3
                qm1_4 = q0_4
                q0_0 = q1_0
                q0_1 = q1_1
                q0_2 = q1_2
                q0_3 = q1_3
                q0_4 = q1_4
                q1_0 = q2_0
                q1_1 = q2_1
                q1_2 = q2_2
                q1_3 = q2_3
                q1_4 = q2_4
                q2_0 = q3_0
                q2_1 = q3_1
                q2_2 = q3_2
                q2_3 = q3_3
                q2_4 = q3_4
                q3_0 = q4_0
                q3_1 = q4_1
                q3_2 = q4_2
                q3_3 = q4_3
                q3_4 = q4_4
                q4_0 = q5_0
                q4_1 = q5_1
                q4_2 = q5_2
                q4_3 = q5_3
                q4_4 = q5_4

    @cute.jit
    def launcher(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32,
                 Y: cutlass.Int32, X: cutlass.Int32, lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32,
                 hi_f: cutlass.Int32, g0: cutlass.Int32, g1: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gQ, gC, gF, gP, Z, Y, X, lo_c, hi_c, lo_f, hi_f).launch(grid=[g0, g1, 1], block=[T, 1, 1],
                                                                       stream=stream)

    return launcher


def _build_line_halo_prefetch(PRECHECK=False, FLAG=False):
    """_build_line_halo with the state loaded two steps ahead (bitwise the same pass, see the module docstring).
    FLAG (PCC_DC_SPARSE): a line whose detection flag gF[by * X + x] is 0 does nothing (gF unused otherwise)."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    T = LINE_THREADS

    @cute.kernel
    def kernel(gL: cute.Tensor, gQ: cute.Tensor, gU: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor,
               Zo: cutlass.Int32, G: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
               lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        XL = X
        if cutlass.const_expr(FLAG):
            if bx * T + tid < X:
                if gF[by * X + bx * T + tid] == 0:
                    XL = X * 0
        x = bx * T + tid
        plane = Y * X
        col = by * X + x
        ovol = Zo * plane
        hvol = G * plane
        n = Zo + 2 * G
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        thr = gC[K_THR]
        eps = gC[K_EPS]
        scale = gC[K_SCALE]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        s0 = gC[K_S0]
        s1 = gC[K_S1]
        s2 = gC[K_S2]
        s3 = gC[K_S3]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        lim = gC[K_LIM]
        if x < XL:
            # Plane loads: (rho, m1, m2, m3, E) of padded plane `pl` (already wrapped into [0, n)).
            l0 = zero
            l1 = zero
            l2 = zero
            l3 = zero
            l4 = zero
            pl = (n - 2) % n
            if pl < G:
                a = pl * plane + col
                l0 = gL[a]
                l1 = gL[hvol + a]
                l2 = gL[2 * hvol + a]
                l3 = gL[3 * hvol + a]
                l4 = gL[4 * hvol + a]
            elif pl < G + Zo:
                a = (pl - G) * plane + col
                l0 = gQ[a]
                l1 = gQ[ovol + a]
                l2 = gQ[2 * ovol + a]
                l3 = gQ[3 * ovol + a]
                l4 = gQ[4 * ovol + a]
            else:
                a = (pl - G - Zo) * plane + col
                l0 = gU[a]
                l1 = gU[hvol + a]
                l2 = gU[2 * hvol + a]
                l3 = gU[3 * hvol + a]
                l4 = gU[4 * hvol + a]
            pm2 = gm1 * (l4 - half * ((l1 * (l1 / l0) + l2 * (l2 / l0)) + l3 * (l3 / l0)))
            win = []
            for k in cutlass.range_constexpr(4):
                # positions -1, 0, 1, 2 (wrapped)
                pk = (k - 1 + n) % n
                w0 = zero
                w1 = zero
                w2 = zero
                w3 = zero
                w4 = zero
                if pk < G:
                    a = pk * plane + col
                    w0 = gL[a]
                    w1 = gL[hvol + a]
                    w2 = gL[2 * hvol + a]
                    w3 = gL[3 * hvol + a]
                    w4 = gL[4 * hvol + a]
                elif pk < G + Zo:
                    a = (pk - G) * plane + col
                    w0 = gQ[a]
                    w1 = gQ[ovol + a]
                    w2 = gQ[2 * ovol + a]
                    w3 = gQ[3 * ovol + a]
                    w4 = gQ[4 * ovol + a]
                else:
                    a = (pk - G - Zo) * plane + col
                    w0 = gU[a]
                    w1 = gU[hvol + a]
                    w2 = gU[2 * hvol + a]
                    w3 = gU[3 * hvol + a]
                    w4 = gU[4 * hvol + a]
                win.append((w0, w1, w2, w3, w4))
            qm1_0, qm1_1, qm1_2, qm1_3, qm1_4 = win[0]
            q0_0, q0_1, q0_2, q0_3, q0_4 = win[1]
            q1_0, q1_1, q1_2, q1_3, q1_4 = win[2]
            q2_0, q2_1, q2_2, q2_3, q2_4 = win[3]
            pm1 = gm1 * (qm1_4 - half * ((qm1_1 * (qm1_1 / qm1_0) + qm1_2 * (qm1_2 / qm1_0)) + qm1_3 * (qm1_3 / qm1_0)))
            p0 = gm1 * (q0_4 - half * ((q0_1 * (q0_1 / q0_0) + q0_2 * (q0_2 / q0_0)) + q0_3 * (q0_3 / q0_0)))
            p1 = gm1 * (q1_4 - half * ((q1_1 * (q1_1 / q1_0) + q1_2 * (q1_2 / q1_0)) + q1_3 * (q1_3 / q1_0)))
            p2 = gm1 * (q2_4 - half * ((q2_1 * (q2_1 / q2_0) + q2_2 * (q2_2 / q2_0)) + q2_3 * (q2_3 / q2_0)))
            dpm1 = cm * pm2 + c0 * pm1 + cp * p0
            dp0 = cm * pm1 + c0 * p0 + cp * p1
            dp1 = cm * p0 + c0 * p1 + cp * p2
            plus = dp0 - dp1
            minus = dp0 - dpm1
            ratio = half * (plus * plus + minus * minus) / (p0 * p0) + eps
            co0 = one - thr / ratio
            if co0 < zero:
                co0 = zero
            if co0 > one:
                co0 = one
            if 0 < lo_c or 0 >= hi_c:
                co0 = co0 * zero
            f0 = zero
            f1 = zero
            f2 = zero
            f3 = zero
            f4 = zero
            stm = zero
            pl = 3 % n
            q3_0 = zero
            q3_1 = zero
            q3_2 = zero
            q3_3 = zero
            q3_4 = zero
            if pl < G:
                a = pl * plane + col
                q3_0 = gL[a]
                q3_1 = gL[hvol + a]
                q3_2 = gL[2 * hvol + a]
                q3_3 = gL[3 * hvol + a]
                q3_4 = gL[4 * hvol + a]
            elif pl < G + Zo:
                a = (pl - G) * plane + col
                q3_0 = gQ[a]
                q3_1 = gQ[ovol + a]
                q3_2 = gQ[2 * ovol + a]
                q3_3 = gQ[3 * ovol + a]
                q3_4 = gQ[4 * ovol + a]
            else:
                a = (pl - G - Zo) * plane + col
                q3_0 = gU[a]
                q3_1 = gU[hvol + a]
                q3_2 = gU[2 * hvol + a]
                q3_3 = gU[3 * hvol + a]
                q3_4 = gU[4 * hvol + a]
            pl = 4 % n
            q4_0 = zero
            q4_1 = zero
            q4_2 = zero
            q4_3 = zero
            q4_4 = zero
            if pl < G:
                a = pl * plane + col
                q4_0 = gL[a]
                q4_1 = gL[hvol + a]
                q4_2 = gL[2 * hvol + a]
                q4_3 = gL[3 * hvol + a]
                q4_4 = gL[4 * hvol + a]
            elif pl < G + Zo:
                a = (pl - G) * plane + col
                q4_0 = gQ[a]
                q4_1 = gQ[ovol + a]
                q4_2 = gQ[2 * ovol + a]
                q4_3 = gQ[3 * ovol + a]
                q4_4 = gQ[4 * ovol + a]
            else:
                a = (pl - G - Zo) * plane + col
                q4_0 = gU[a]
                q4_1 = gU[hvol + a]
                q4_2 = gU[2 * hvol + a]
                q4_3 = gU[3 * hvol + a]
                q4_4 = gU[4 * hvol + a]
            for i in range(n):
                # Issue position i+5 (used two steps later); position i+3 is already in q3.
                pl = (i + 5) % n
                q5_0 = zero
                q5_1 = zero
                q5_2 = zero
                q5_3 = zero
                q5_4 = zero
                if pl < G:
                    a = pl * plane + col
                    q5_0 = gL[a]
                    q5_1 = gL[hvol + a]
                    q5_2 = gL[2 * hvol + a]
                    q5_3 = gL[3 * hvol + a]
                    q5_4 = gL[4 * hvol + a]
                elif pl < G + Zo:
                    a = (pl - G) * plane + col
                    q5_0 = gQ[a]
                    q5_1 = gQ[ovol + a]
                    q5_2 = gQ[2 * ovol + a]
                    q5_3 = gQ[3 * ovol + a]
                    q5_4 = gQ[4 * ovol + a]
                else:
                    a = (pl - G - Zo) * plane + col
                    q5_0 = gU[a]
                    q5_1 = gU[hvol + a]
                    q5_2 = gU[2 * hvol + a]
                    q5_3 = gU[3 * hvol + a]
                    q5_4 = gU[4 * hvol + a]
                p3 = gm1 * (q3_4 - half * ((q3_1 * (q3_1 / q3_0) + q3_2 * (q3_2 / q3_0)) + q3_3 * (q3_3 / q3_0)))
                dp2 = cm * p1 + c0 * p2 + cp * p3
                plus = dp1 - dp2
                minus = dp1 - dp0
                if cutlass.const_expr(PRECHECK):
                    num = half * (plus * plus + minus * minus)
                    den = p1 * p1
                    co1 = zero
                    if not (num < lim * den):
                        ratio = num / den + eps
                        co1 = one - thr / ratio
                        if co1 < zero:
                            co1 = zero
                        if co1 > one:
                            co1 = one
                else:
                    ratio = half * (plus * plus + minus * minus) / (p1 * p1) + eps
                    co1 = one - thr / ratio
                    if co1 < zero:
                        co1 = zero
                    if co1 > one:
                        co1 = one
                if i + 1 < lo_c or i + 1 >= hi_c:
                    co1 = co1 * zero
                st = (half * (co0 + co1)) * scale
                if i < lo_f or i >= hi_f:
                    st = zero
                n0 = zero
                n1 = zero
                n2 = zero
                n3 = zero
                n4 = zero
                if st != zero or stm != zero:
                    fw = s0 * qm1_0 + s1 * q0_0
                    fw = fw + s2 * q1_0
                    fw = fw + s3 * q2_0
                    n0 = st * fw
                    fw = s0 * qm1_1 + s1 * q0_1
                    fw = fw + s2 * q1_1
                    fw = fw + s3 * q2_1
                    n1 = st * fw
                    fw = s0 * qm1_2 + s1 * q0_2
                    fw = fw + s2 * q1_2
                    fw = fw + s3 * q2_2
                    n2 = st * fw
                    fw = s0 * qm1_3 + s1 * q0_3
                    fw = fw + s2 * q1_3
                    fw = fw + s3 * q2_3
                    n3 = st * fw
                    fw = s0 * qm1_4 + s1 * q0_4
                    fw = fw + s2 * q1_4
                    fw = fw + s3 * q2_4
                    n4 = st * fw
                    if i >= G and i < G + Zo:
                        a = (i - G) * plane + col
                        gQ[a] = q0_0 - (n0 - f0)
                        gQ[ovol + a] = q0_1 - (n1 - f1)
                        gQ[2 * ovol + a] = q0_2 - (n2 - f2)
                        gQ[3 * ovol + a] = q0_3 - (n3 - f3)
                        gQ[4 * ovol + a] = q0_4 - (n4 - f4)
                f0 = n0
                f1 = n1
                f2 = n2
                f3 = n3
                f4 = n4
                stm = st
                co0 = co1
                dp0 = dp1
                dp1 = dp2
                p1 = p2
                p2 = p3
                qm1_0 = q0_0
                qm1_1 = q0_1
                qm1_2 = q0_2
                qm1_3 = q0_3
                qm1_4 = q0_4
                q0_0 = q1_0
                q0_1 = q1_1
                q0_2 = q1_2
                q0_3 = q1_3
                q0_4 = q1_4
                q1_0 = q2_0
                q1_1 = q2_1
                q1_2 = q2_2
                q1_3 = q2_3
                q1_4 = q2_4
                q2_0 = q3_0
                q2_1 = q3_1
                q2_2 = q3_2
                q2_3 = q3_3
                q2_4 = q3_4
                q3_0 = q4_0
                q3_1 = q4_1
                q3_2 = q4_2
                q3_3 = q4_3
                q3_4 = q4_4
                q4_0 = q5_0
                q4_1 = q5_1
                q4_2 = q5_2
                q4_3 = q5_3
                q4_4 = q5_4

    @cute.jit
    def launcher(gL: cute.Tensor, gQ: cute.Tensor, gU: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor,
                 Zo: cutlass.Int32, G: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
                 lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32,
                 g0: cutlass.Int32, g1: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gL, gQ, gU, gC, gF, Zo, G, Y, X, lo_c, hi_c, lo_f, hi_f).launch(
            grid=[g0, g1, 1], block=[T, 1, 1], stream=stream)

    return launcher


# ----------------------------------------------------------------------------------------------------------------
# PCC_DC_SPARSE: read-only detection kernels.  A pass stores a cell only where a face coefficient
# st = (half * (co(i) + co(i + 1))) * scale is nonzero, and co(i) is exactly +0 wherever num < lim * p^2 holds
# with the march's own p (see K_LIM).  The detection evaluates that test on every coefficient position that can
# reach a stored cell and sets the flag of the line (y / z) or row (x) that owns a failing position; the FLAG
# marches then skip unflagged lines / rows, which the full march leaves untouched anyway, so the pass is bitwise
# the full march.  The detection forms p with one division, r = 1 / rho, instead of the march's three
# (q_k * (q_k / rho)): that moves num / p^2 by ~1e-15 * (kinetic / internal energy) / (plus / p) relative, ~1e-12
# at the threshold for any subsonic state, far inside the 1e-6 margin of K_LIMD; and rho is never a +-0
# numerator (zero momentum components send div.rn to its slow path).  NaN / inf fail the test and flag.
# Positions read only ORIGINAL values in both kernels (the callers enforce it, see _sparse_line_range).
SEG = 32                      # coefficient positions per y / z detection tile (along the line)
DTX = 32                      # lines per y / z detection tile (x, one warp)
DTY = 8                       # warps per y / z detection tile
ROW_DETECT_THREADS = 256


def _build_row_detect(NXMAX, PWRITE=False):
    """x detection: CTA per row (grid [Y, Z], as the row march), p staged in shared memory; flags gF[z * Y + y]
    when a position in [plo, phi] fails the test (p neighbours wrapped mod X as in the march).  PWRITE: the p of
    every cell is also stored into gP (the pressure scratch the following y / z detections read)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver
    T = ROW_DETECT_THREADS
    NIT = (NXMAX + T - 1) // T

    @cute.kernel
    def kernel(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32,
               X: cutlass.Int32, plo: cutlass.Int32, phi: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        y, z, _ = cute.arch.block_idx()
        smem = SmemAllocator()
        sP = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NXMAX), byte_alignment=16)
        vol = Z * Y * X
        row = (z * Y + y) * X
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        one = gC[K_ONE]
        lim = gC[K_LIMD]
        # All loads of the thread first, unconditionally (positions past the row clamped to X - 1), so that
        # they are in flight together; then p.
        ws = []
        for k in cutlass.range_constexpr(NIT):
            i = tid + k * T
            ic = i
            if ic >= X:
                ic = X - 1
            ws.append((gQ[row + ic], gQ[vol + row + ic], gQ[2 * vol + row + ic], gQ[3 * vol + row + ic],
                       gQ[4 * vol + row + ic]))
        for k in cutlass.range_constexpr(NIT):
            i = tid + k * T
            if i < X:
                rho, m1, m2, m3, e = ws[k]
                r = one / rho
                pv = gm1 * (e - half * ((m1 * (m1 * r) + m2 * (m2 * r)) + m3 * (m3 * r)))
                sP[i] = pv
                if cutlass.const_expr(PWRITE):
                    gP[row + i] = pv
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(NIT):
            i = tid + k * T
            if i < X and i >= plo and i <= phi:
                im1 = i - 1
                if im1 < 0:
                    im1 = im1 + X
                im2 = i - 2
                if im2 < 0:
                    im2 = im2 + X
                ip1 = i + 1
                if ip1 >= X:
                    ip1 = ip1 - X
                ip2 = i + 2
                if ip2 >= X:
                    ip2 = ip2 - X
                p = sP[i]
                dpm = cm * sP[im2] + c0 * sP[im1] + cp * p
                dp0 = cm * sP[im1] + c0 * p + cp * sP[ip1]
                dpp = cm * p + c0 * sP[ip1] + cp * sP[ip2]
                plus = dp0 - dpp
                minus = dp0 - dpm
                magnitude = half * (plus * plus + minus * minus)
                if not (magnitude < lim * (p * p)):
                    gF[z * Y + y] = 1

    @cute.jit
    def launcher(gQ: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, Z: cutlass.Int32,
                 Y: cutlass.Int32, X: cutlass.Int32, plo: cutlass.Int32, phi: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gQ, gC, gF, gP, Z, Y, X, plo, phi).launch(grid=[Y, Z, 1], block=[T, 1, 1], stream=stream)

    return launcher


def _build_line_detect(AX, HALO=False, PIN=False):
    """y (AX=1) / z (AX=2) detection, tiles of DTX lines x SEG positions (block [DTX, DTY], grid
    [ceil(X / DTX), nseg, planes]): the p of the SEG + 4 positions lo - 2 .. lo + SEG + 1 (wrapped, as the march's
    original loads) go to shared memory, then each position in [plo, phi] is tested; a failing one sets
    gF[plane * X + x].  HALO (z only): the line is the virtual padded [lower (G) | q (Zo) | upper (G)] of the
    z-halo march, read from three tensors (gL, gQ, gU); positions are padded positions.  PIN: the p of owned
    positions is read from the pressure scratch gP (Z, Y, X) that the x detection wrote and the x / y marches kept
    current, instead of being formed from q (5 loads and a division per position); halo positions still use q."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver
    NP = SEG + 4
    NK = (NP + DTY - 1) // DTY
    NG = SEG // DTY
    assert SEG % DTY == 0

    @cute.kernel
    def kernel(gL: cute.Tensor, gQ: cute.Tensor, gU: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor,
               Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, G: cutlass.Int32,
               plo: cutlass.Int32, phi: cutlass.Int32):
        tx, ty, _ = cute.arch.thread_idx()
        bx, bs, bp = cute.arch.block_idx()
        smem = SmemAllocator()
        sP = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NP * DTX), byte_alignment=16)
        x = bx * DTX + tx
        if cutlass.const_expr(HALO):
            # Z is the owned plane count Zo; bp is the row y
            plane = Y * X
            ovol = Z * plane
            hvol = G * plane
            n = Z + 2 * G
        else:
            vol = Z * Y * X
            if cutlass.const_expr(AX == 1):
                stride = X
                n = Y
            else:
                stride = Y * X
                n = Z
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        cm = gC[K_CM]
        c0 = gC[K_C0]
        cp = gC[K_CP]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        lim = gC[K_LIMD]
        lo = plo + bs * SEG
        xc = x
        if xc >= X:
            xc = X - 1
        # Positions a test reads stay below n (phi <= n - 3); only lo - 2 and lo - 1 may wrap. Positions past
        # the line that no test reads (short lines, last tile) are clamped to a valid address.
        if cutlass.const_expr(HALO):
            col = bp * X + xc
            # Without PIN every tile takes the branchy per-position path (measured faster than issuing all loads
            # first, and no dead fast path inflates the register count); with PIN the tiles inside the owned
            # planes read only the scratch.  The scalars below are assigned in one branch only; defining them
            # first keeps both branches of the dynamic if type-consistent.
            w0 = zero
            w1 = zero
            w2 = zero
            w3 = zero
            w4 = zero
            r = zero
            pv = zero
            if cutlass.const_expr(PIN):
                # tiles inside the owned planes read only the scratch, the others take the branchy path
                if lo - 2 >= G and lo + (NP - 3) < G + Z:
                    ws = []
                    for k in cutlass.range_constexpr(NK):
                        j = ty + k * DTY
                        pos = lo - 2 + j
                        if pos >= G + Z:
                            pos = G + Z - 1
                        ws.append(gP[(pos - G) * plane + col])
                    for k in cutlass.range_constexpr(NK):
                        j = ty + k * DTY
                        if j < NP and x < X:
                            sP[j * DTX + tx] = ws[k]
                else:
                    for k in cutlass.range_constexpr(NK):
                        j = ty + k * DTY
                        if j < NP and x < X:
                            pos = lo - 2 + j
                            if pos < 0:
                                pos = pos + n
                            if pos >= n:
                                pos = n - 1
                            w0 = zero
                            w1 = zero
                            w2 = zero
                            w3 = zero
                            w4 = zero
                            if pos < G:
                                a = pos * plane + col
                                w0 = gL[a]
                                w1 = gL[hvol + a]
                                w2 = gL[2 * hvol + a]
                                w3 = gL[3 * hvol + a]
                                w4 = gL[4 * hvol + a]
                            elif pos < G + Z:
                                a = (pos - G) * plane + col
                                if cutlass.const_expr(PIN):
                                    w0 = one        # p of an owned position comes from gP below; keeps the division finite
                                else:
                                    w0 = gQ[a]
                                    w1 = gQ[ovol + a]
                                    w2 = gQ[2 * ovol + a]
                                    w3 = gQ[3 * ovol + a]
                                    w4 = gQ[4 * ovol + a]
                            else:
                                a = (pos - G - Z) * plane + col
                                w0 = gU[a]
                                w1 = gU[hvol + a]
                                w2 = gU[2 * hvol + a]
                                w3 = gU[3 * hvol + a]
                                w4 = gU[4 * hvol + a]
                            r = one / w0
                            pv = gm1 * (w4 - half * ((w1 * (w1 * r) + w2 * (w2 * r)) + w3 * (w3 * r)))
                            if cutlass.const_expr(PIN):
                                if pos >= G and pos < G + Z:
                                    pv = gP[(pos - G) * plane + col]
                            sP[j * DTX + tx] = pv
            else:
                for k in cutlass.range_constexpr(NK):
                    j = ty + k * DTY
                    if j < NP and x < X:
                        pos = lo - 2 + j
                        if pos < 0:
                            pos = pos + n
                        if pos >= n:
                            pos = n - 1
                        w0 = zero
                        w1 = zero
                        w2 = zero
                        w3 = zero
                        w4 = zero
                        if pos < G:
                            a = pos * plane + col
                            w0 = gL[a]
                            w1 = gL[hvol + a]
                            w2 = gL[2 * hvol + a]
                            w3 = gL[3 * hvol + a]
                            w4 = gL[4 * hvol + a]
                        elif pos < G + Z:
                            a = (pos - G) * plane + col
                            if cutlass.const_expr(PIN):
                                w0 = one        # p of an owned position comes from gP below; keeps the division finite
                            else:
                                w0 = gQ[a]
                                w1 = gQ[ovol + a]
                                w2 = gQ[2 * ovol + a]
                                w3 = gQ[3 * ovol + a]
                                w4 = gQ[4 * ovol + a]
                        else:
                            a = (pos - G - Z) * plane + col
                            w0 = gU[a]
                            w1 = gU[hvol + a]
                            w2 = gU[2 * hvol + a]
                            w3 = gU[3 * hvol + a]
                            w4 = gU[4 * hvol + a]
                        r = one / w0
                        pv = gm1 * (w4 - half * ((w1 * (w1 * r) + w2 * (w2 * r)) + w3 * (w3 * r)))
                        if cutlass.const_expr(PIN):
                            if pos >= G and pos < G + Z:
                                pv = gP[(pos - G) * plane + col]
                        sP[j * DTX + tx] = pv
        else:
            if cutlass.const_expr(AX == 1):
                base = bp * Y * X + xc
            else:
                base = bp * X + xc
            ws = []
            for k in cutlass.range_constexpr(NK):
                j = ty + k * DTY
                pos = lo - 2 + j
                if pos < 0:
                    pos = pos + n
                if pos >= n:
                    pos = n - 1
                a = base + pos * stride
                if cutlass.const_expr(PIN):
                    ws.append(gP[a])
                else:
                    ws.append((gQ[a], gQ[vol + a], gQ[2 * vol + a], gQ[3 * vol + a], gQ[4 * vol + a]))
            for k in cutlass.range_constexpr(NK):
                j = ty + k * DTY
                if j < NP and x < X:
                    if cutlass.const_expr(PIN):
                        sP[j * DTX + tx] = ws[k]
                    else:
                        w0, w1, w2, w3, w4 = ws[k]
                        r = one / w0
                        sP[j * DTX + tx] = gm1 * (w4 - half * ((w1 * (w1 * r) + w2 * (w2 * r)) + w3 * (w3 * r)))
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(NG):
            j = ty + k * DTY
            if lo + j <= phi and x < X:
                pm2 = sP[j * DTX + tx]
                pm1 = sP[(j + 1) * DTX + tx]
                p0 = sP[(j + 2) * DTX + tx]
                p1 = sP[(j + 3) * DTX + tx]
                p2 = sP[(j + 4) * DTX + tx]
                dpm = cm * pm2 + c0 * pm1 + cp * p0
                dp0 = cm * pm1 + c0 * p0 + cp * p1
                dp1 = cm * p0 + c0 * p1 + cp * p2
                plus = dp0 - dp1
                minus = dp0 - dpm
                num = half * (plus * plus + minus * minus)
                if not (num < lim * (p0 * p0)):
                    gF[bp * X + x] = 1

    @cute.jit
    def launcher(gL: cute.Tensor, gQ: cute.Tensor, gU: cute.Tensor, gC: cute.Tensor, gF: cute.Tensor,
                 gP: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, G: cutlass.Int32,
                 plo: cutlass.Int32, phi: cutlass.Int32, g0: cutlass.Int32, g1: cutlass.Int32, g2: cutlass.Int32,
                 stream: cuda_driver.CUstream):
        kernel(gL, gQ, gU, gC, gF, gP, Z, Y, X, G, plo, phi).launch(grid=[g0, g1, g2], block=[DTX, DTY, 1],
                                                                    stream=stream)

    return launcher


_FLAGS = {}


def _sparse_default():
    return os.environ.get('PCC_DC_SPARSE', '0') not in ('', '0')


def sparse_pressure_enabled():
    """PCC_DC_SPARSE=2: the distributed DC passes share a pressure scratch (see adaptive_filter_axis_inplace)."""
    return os.environ.get('PCC_DC_SPARSE', '0').strip() == '2'


def _flag_buffer(device, count):
    """Per (device, stream, tile count) int32 tile flags, zeroed on the current stream before every detection."""
    stream = torch.cuda.current_stream(device).cuda_stream
    key = (str(device), stream, int(count))
    buffer = _FLAGS.get(key)
    if buffer is None:
        if len(_FLAGS) > 32:
            _FLAGS.clear()
        buffer = _FLAGS[key] = torch.empty(max(int(count), 1), dtype=torch.int32, device=device)
    buffer.zero_()
    return buffer


def _sparse_line_range(n, lo_f, hi_f, first=0, last=None):
    """Coefficient positions [plo, phi] that can reach a stored cell: co(i) and co(i + 1) of every face i in
    [lo_f, hi_f) next to a cell the march may store (cells first..last of the line).  None when that range
    reaches the last three positions, whose march coefficients read wrapped values the march itself may have
    stored (the full march runs then)."""
    last = n - 1 if last is None else last
    phi = min(hi_f, last + 1)
    if phi > n - 3:
        return None
    return max(lo_f, first - 1, 0), phi


def _check_pressure(pressure, q):
    if pressure is None:
        return False
    if (not isinstance(pressure, torch.Tensor) or pressure.dtype != torch.float64 or not pressure.is_contiguous()
            or tuple(pressure.shape) != tuple(q.shape[1:]) or pressure.device != q.device):
        raise ValueError('pressure must be a contiguous FP64 (Z, Y, X) tensor on the device of q')
    return True


def _refresh_pressure_after(pressure, q, gamma):
    """A y / z pass that had to fall back to the full march does not keep the scratch current: re-form it from q
    (torch; the rounding differs from the kernels' in the last bits only, which the detection margin covers)."""
    r = 1. / q[0]
    torch.mul(q[4] - .5 * ((q[1] * (q[1] * r) + q[2] * (q[2] * r)) + q[3] * (q[3] * r)), gamma - 1., out=pressure)


def adaptive_filter_z_halo_inplace(q, lower, upper, gamma, threshold=1e-5, scale=1., *, epsilon=1e-16,
                                   index_offset=0, global_length=None, prefetch=None, precheck=None, sparse=None,
                                   pressure=None):
    """z pass of adaptive_filter_axis over the virtual padded array [lower | q | upper] (each halo
    (5, G, Y, X)), updating only the owned q in place.  index_offset is the global index of the
    first LOWER halo plane; owned planes are exact when G >= 3 (the pass reaches +-3 planes).
    sparse (default PCC_DC_SPARSE): read-only detection, then the prefetched precheck march on flagged tiles only.
    pressure (sparse only): the (Zo, Y, X) pressure scratch of the current q written by a sparse x pass with
    pressure= and kept current by the y pass; the detection then reads p of the owned planes from it."""
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    from ..core2d.stage_kernels import cute_wrap_all
    for name, t in (('q', q), ('lower', lower), ('upper', upper)):
        if not isinstance(t, torch.Tensor) or t.ndim != 4 or t.shape[0] != 5 or t.dtype != torch.float64:
            raise ValueError(f'{name} must be a (5, Z, Y, X) FP64 tensor')
        if not t.is_cuda or not t.is_contiguous() or tuple(t.shape[2:]) != tuple(q.shape[2:]):
            raise ValueError(f'{name} must be contiguous CUDA with the slab cross-section')
    zo, ny, nx = q.shape[1:]
    g = lower.shape[1]
    if upper.shape[1] != g or g < 3:
        raise ValueError('lower/upper halos need the same width >= 3')
    if 5 * zo * ny * nx >= 2 ** 31:
        raise ValueError('CuTe DC filter uses 32-bit indices; slab too large')
    n = zo + 2 * g
    length = n if global_length is None else int(global_length)
    lo_c, hi_c = 2 - index_offset, length - 2 - index_offset
    lo_f, hi_f = 3 - index_offset, length - 4 - index_offset
    constants = _constants(gamma, threshold, scale, epsilon, q.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    sparse = _sparse_default() if sparse is None else bool(sparse)
    nxb = (nx + LINE_THREADS - 1) // LINE_THREADS
    grid = (nxb, ny)
    scalars = (zo, g, ny, nx, lo_c, hi_c, lo_f, hi_f, *grid)
    span = _sparse_line_range(n, lo_f, hi_f, g, g + zo - 1) if sparse else None
    if span is not None:
        flags = _flag_buffer(q.device, ny * nx)
        pin = _check_pressure(pressure, q)
        (gl, gq, gu, gc, gf, gp), aligns = cute_wrap_all((lower, q, upper, constants, flags,
                                                          pressure if pin else constants))
        plo, phi = span
        if plo <= phi:
            dscalars = (zo, ny, nx, g, plo, phi, (nx + DTX - 1) // DTX, (phi - plo + SEG) // SEG, ny)
            dkey = ('zhalo-detect', str(q.device), aligns, pin)
            detect = _KERNELS.get(dkey)
            if detect is None:
                detect = _KERNELS[dkey] = cute.compile(_build_line_detect(2, True, pin), gl, gq, gu, gc, gf, gp,
                                                       *dscalars, stream)
            detect(gl, gq, gu, gc, gf, gp, *dscalars, stream)
        key = ('zhalo', str(q.device), aligns[:5], True, True, True)
        entry = _KERNELS.get(key)
        if entry is None:
            entry = _KERNELS[key] = cute.compile(_build_line_halo_prefetch(True, True), gl, gq, gu, gc, gf,
                                                 *scalars, stream)
        entry(gl, gq, gu, gc, gf, *scalars, stream)
        return q
    (gl, gq, gu, gc), aligns = cute_wrap_all((lower, q, upper, constants))
    prefetch = _prefetch_default() if prefetch is None else bool(prefetch)
    precheck = prefetch and (_precheck_default() if precheck is None else bool(precheck))
    key = ('zhalo', str(q.device), aligns, prefetch, precheck, False)
    entry = _KERNELS.get(key)
    if prefetch:
        # gF is unused without FLAG: the constants tensor stands in for it.
        if entry is None:
            entry = _KERNELS[key] = cute.compile(_build_line_halo_prefetch(precheck), gl, gq, gu, gc, gc,
                                                 *scalars, stream)
        entry(gl, gq, gu, gc, gc, *scalars, stream)
        return q
    if entry is None:
        entry = _KERNELS[key] = cute.compile(_build_line_halo(), gl, gq, gu, gc, *scalars, stream)
    entry(gl, gq, gu, gc, *scalars, stream)
    return q


def _row_sparse_span(nx, lo_f, hi_f):
    """Coefficient positions of the x pass that can reach a stored cell (faces [lo_f, hi_f) of the row; face
    nx - 1 reads co(0) across the row wrap, then the whole row is checked)."""
    f0, f1 = max(lo_f, 0), min(hi_f, nx)
    if f0 >= f1:
        return 1, 0
    if f1 == nx:
        return 0, nx - 1
    return f0, f1


def adaptive_filter_axis_inplace(q, gamma, axis, periodic, threshold=1e-5, scale=1., *, epsilon=1e-16,
                                 index_offset=0, global_length=None, prefetch=None, precheck=None, sparse=None,
                                 pressure=None):
    """In-place equivalent of adaptive_filter_axis(q, ...) for a contiguous CUDA FP64 q[5, Z, Y, X]; returns q.
    sparse (default PCC_DC_SPARSE): read-only detection, then the march on flagged rows / tiles only (y / z: the
    prefetched precheck march); bitwise the full pass.  pressure (sparse only; a contiguous (Z, Y, X) FP64
    scratch): the x pass writes the detection pressure of every cell into it and its march updates the cells it
    stores; the y / z passes read it instead of forming p from q, and the y march keeps it current.  The caller
    guarantees that q is not changed between the passes otherwise."""
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    from ..core2d.stage_kernels import cute_wrap_all
    axis = {'x': -1, 'y': -2, 'z': -3}.get(axis, axis)
    if axis not in (-1, -2, -3):
        raise ValueError('axis must be x, y, z or -1, -2, -3')
    if not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[0] != 5 or q.dtype != torch.float64:
        raise ValueError('q must be a (5, Z, Y, X) FP64 tensor')
    if not q.is_cuda or not q.is_contiguous():
        raise ValueError('q must be a contiguous CUDA tensor')
    if not 0 <= scale <= 1:
        raise ValueError('scale must lie in [0, 1]')
    nz, ny, nx = q.shape[1:]
    n = q.shape[axis]
    if n < 8:
        raise ValueError('Adaptive filter needs at least eight cells along its axis')
    if periodic and axis != -1:
        raise ValueError('periodic y/z lines are not supported by the in-place CuTe pass')
    if 5 * nz * ny * nx >= 2 ** 31:
        raise ValueError('CuTe DC filter uses 32-bit indices; slab too large')
    if periodic:
        lo_c, hi_c, lo_f, hi_f = -2 ** 30, 2 ** 30, -2 ** 30, 2 ** 30
    else:
        length = n if global_length is None else int(global_length)
        lo_c, hi_c = 2 - index_offset, length - 2 - index_offset
        lo_f, hi_f = 3 - index_offset, length - 4 - index_offset
    constants = _constants(gamma, threshold, scale, epsilon, q.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    sparse = _sparse_default() if sparse is None else bool(sparse)
    if axis == -1:
        nxmax = 1 << max(7, (nx - 1).bit_length())
        if nxmax > 2048:
            raise ValueError('x lines longer than 2048 cells are not supported')
        scalars = (nz, ny, nx, lo_c, hi_c, lo_f, hi_f)
        if sparse:
            flags = _flag_buffer(q.device, nz * ny)
            pin = _check_pressure(pressure, q)
            (gq, gc, gf, gp), aligns = cute_wrap_all((q, constants, flags, pressure if pin else constants))
            plo, phi = _row_sparse_span(nx, lo_f, hi_f)
            if plo <= phi or pin:
                # with a pressure scratch the detection always runs: it writes p of every cell
                dkey = ('row-detect', nxmax, str(q.device), aligns, pin)
                detect = _KERNELS.get(dkey)
                if detect is None:
                    detect = _KERNELS[dkey] = cute.compile(_build_row_detect(nxmax, pin), gq, gc, gf, gp, nz, ny, nx,
                                                           plo, phi, stream)
                detect(gq, gc, gf, gp, nz, ny, nx, plo, phi, stream)
            rpb = _row_batch()
            key = ('row', nxmax, str(q.device), aligns, True, pin, rpb)
            entry = _KERNELS.get(key)
            if rpb == 1:
                if entry is None:
                    entry = _KERNELS[key] = cute.compile(_build_row(nxmax, True, pin), gq, gc, gf, gp, *scalars,
                                                         stream)
                entry(gq, gc, gf, gp, *scalars, stream)
                return q
            g0 = (nz * ny + rpb - 1) // rpb
            if entry is None:
                entry = _KERNELS[key] = cute.compile(_build_row_multi(nxmax, pin, rpb), gq, gc, gf, gp, *scalars, g0,
                                                     stream)
            entry(gq, gc, gf, gp, *scalars, g0, stream)
            return q
        (gq, gc), aligns = cute_wrap_all((q, constants))
        key = ('row', nxmax, str(q.device), aligns, False)
        entry = _KERNELS.get(key)
        if entry is None:
            # gF / gP are unused without FLAG / PUPD: the constants tensor stands in for them.
            entry = _KERNELS[key] = cute.compile(_build_row(nxmax), gq, gc, gc, gc, *scalars, stream)
        entry(gq, gc, gc, gc, *scalars, stream)
        return q
    ax = 1 if axis == -2 else 2
    nxb = (nx + LINE_THREADS - 1) // LINE_THREADS
    planes = nz if ax == 1 else ny
    grid = (nxb, planes)
    scalars = (nz, ny, nx, lo_c, hi_c, lo_f, hi_f, *grid)
    span = _sparse_line_range(n, lo_f, hi_f) if sparse else None
    if span is not None:
        flags = _flag_buffer(q.device, planes * nx)
        pin = _check_pressure(pressure, q)
        (gq, gc, gf, gp), aligns = cute_wrap_all((q, constants, flags, pressure if pin else constants))
        plo, phi = span
        if plo <= phi:
            # gL / gU are unused without HALO: q stands in for them.
            dscalars = (nz, ny, nx, 0, plo, phi, (nx + DTX - 1) // DTX, (phi - plo + SEG) // SEG, planes)
            dkey = ('line-detect', ax, str(q.device), aligns, pin)
            detect = _KERNELS.get(dkey)
            if detect is None:
                detect = _KERNELS[dkey] = cute.compile(_build_line_detect(ax, False, pin), gq, gq, gq, gc, gf, gp,
                                                       *dscalars, stream)
            detect(gq, gq, gq, gc, gf, gp, *dscalars, stream)
        key = ('line', ax, str(q.device), aligns, True, True, True, pin)
        entry = _KERNELS.get(key)
        if entry is None:
            entry = _KERNELS[key] = cute.compile(_build_line_prefetch(ax, True, True, pin), gq, gc, gf, gp, *scalars,
                                                 stream)
        entry(gq, gc, gf, gp, *scalars, stream)
        return q
    (gq, gc), aligns = cute_wrap_all((q, constants))
    if sparse:
        prefetch, precheck = True, True     # face range too close to the line end: the full precheck march
    prefetch = _prefetch_default() if prefetch is None else bool(prefetch)
    precheck = prefetch and (_precheck_default() if precheck is None else bool(precheck))
    key = ('line', ax, str(q.device), aligns, prefetch, precheck, False)
    entry = _KERNELS.get(key)
    if prefetch:
        # gF / gP are unused without FLAG / PUPD: the constants tensor stands in for them.
        if entry is None:
            entry = _KERNELS[key] = cute.compile(_build_line_prefetch(ax, precheck), gq, gc, gc, gc, *scalars, stream)
        entry(gq, gc, gc, gc, *scalars, stream)
        if sparse and pressure is not None:
            _refresh_pressure_after(pressure, q, gamma)
        return q
    if entry is None:
        entry = _KERNELS[key] = cute.compile(_build_line(ax), gq, gc, *scalars, stream)
    entry(gq, gc, *scalars, stream)
    return q


__all__ = ['adaptive_filter_axis_inplace', 'adaptive_filter_z_halo_inplace']
