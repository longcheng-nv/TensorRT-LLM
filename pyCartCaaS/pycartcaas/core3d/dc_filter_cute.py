"""CuTe DSL in-place, sensor-gated adaptive discontinuity-capturing filter passes.

Same operator as :func:`adaptive_filter.adaptive_filter_axis` (thesis 3.2.3,
optimized four-point flux, pressure sensor refreshed from the current state,
nonperiodic coefficient/flux masks with global index offsets), but each pass
updates its input IN PLACE and stores only the cells whose filter flux
difference is nonzero.  Away from discontinuities the sensor is zero on almost
all cells, so a pass costs one read of the state instead of a dense
recomputation plus a full new array.  Unchanged cells keep their bits
(the reference returns q - (0 - 0) = q there); changed cells are computed with
the reference expressions, so results differ only by FMA contraction.

* x pass: one CTA per (z, y) row; the row is staged in shared memory, so the
  roll wrap of the reference is reproduced exactly.
* y / z passes: one thread per line, x across threads (coalesced); the thread
  marches along the line with a register window of ORIGINAL values, so in-place
  stores never feed later fluxes.  Exact for nonperiodic lines; periodic y/z
  lines are rejected (use the reference passes).

The pressure of every pass is computed from the state left by the previous
pass, as in the reference x -> y -> z sequence.
"""
# NOTE: no `from __future__ import annotations` (CuTe DSL evaluates annotations).
import torch

ROW_THREADS = 128
LINE_THREADS = 128
(K_GM1, K_HALF, K_THR, K_EPS, K_SCALE, K_CM, K_C0, K_CP, K_S0, K_S1, K_S2, K_S3, K_ZERO, K_ONE) = range(14)

_KERNELS = {}
_CONSTANTS = {}


def _constants(gamma, threshold, scale, epsilon, device):
    from ..core2d.dc_filter import DC_DETECTOR, DC_STENCILS
    values = (float(gamma - 1), 0.5, float(threshold), float(epsilon), float(scale), *map(float, DC_DETECTOR),
              *map(float, DC_STENCILS[2]), 0.0, 1.0)
    key = (str(device), values)
    buffer = _CONSTANTS.get(key)
    if buffer is None:
        if len(_CONSTANTS) > 32:
            _CONSTANTS.clear()
        buffer = _CONSTANTS[key] = torch.tensor(values, dtype=torch.float64, device=device)
    return buffer


def _build_row(NXMAX):
    """x pass: CTA per row, full row (<= NXMAX cells) in shared memory."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver
    T = ROW_THREADS
    NIT = (NXMAX + T - 1) // T

    @cute.kernel
    def kernel(gQ: cute.Tensor, gC: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
               lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        y, z, _ = cute.arch.block_idx()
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
                            gQ[c * vol + row + i] = sQ[off + i] - (flux - fluxm)

    @cute.jit
    def launcher(gQ: cute.Tensor, gC: cute.Tensor, Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32,
                 lo_c: cutlass.Int32, hi_c: cutlass.Int32, lo_f: cutlass.Int32, hi_f: cutlass.Int32,
                 stream: cuda_driver.CUstream):
        kernel(gQ, gC, Z, Y, X, lo_c, hi_c, lo_f, hi_f).launch(grid=[Y, Z, 1], block=[T, 1, 1], stream=stream)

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


def adaptive_filter_z_halo_inplace(q, lower, upper, gamma, threshold=1e-5, scale=1., *, epsilon=1e-16,
                                   index_offset=0, global_length=None):
    """z pass of adaptive_filter_axis over the virtual padded array [lower | q | upper] (each halo
    (5, G, Y, X)), updating only the owned q in place.  index_offset is the global index of the
    first LOWER halo plane; owned planes are exact when G >= 3 (the pass reaches +-3 planes)."""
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
    (gl, gq, gu, gc), aligns = cute_wrap_all((lower, q, upper, constants))
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    key = ('zhalo', str(q.device), aligns)
    grid = ((nx + LINE_THREADS - 1) // LINE_THREADS, ny)
    scalars = (zo, g, ny, nx, lo_c, hi_c, lo_f, hi_f, *grid)
    entry = _KERNELS.get(key)
    if entry is None:
        entry = _KERNELS[key] = cute.compile(_build_line_halo(), gl, gq, gu, gc, *scalars, stream)
    entry(gl, gq, gu, gc, *scalars, stream)
    return q


def adaptive_filter_axis_inplace(q, gamma, axis, periodic, threshold=1e-5, scale=1., *, epsilon=1e-16,
                                 index_offset=0, global_length=None):
    """In-place equivalent of adaptive_filter_axis(q, ...) for a contiguous CUDA FP64 q[5, Z, Y, X]; returns q."""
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
    (gq, gc), aligns = cute_wrap_all((q, constants))
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    if axis == -1:
        nxmax = 1 << max(7, (nx - 1).bit_length())
        if nxmax > 2048:
            raise ValueError('x lines longer than 2048 cells are not supported')
        key = ('row', nxmax, str(q.device), aligns)
        entry = _KERNELS.get(key)
        scalars = (nz, ny, nx, lo_c, hi_c, lo_f, hi_f)
        if entry is None:
            entry = _KERNELS[key] = cute.compile(_build_row(nxmax), gq, gc, *scalars, stream)
        entry(gq, gc, *scalars, stream)
    else:
        ax = 1 if axis == -2 else 2
        key = ('line', ax, str(q.device), aligns)
        entry = _KERNELS.get(key)
        grid = ((nx + LINE_THREADS - 1) // LINE_THREADS, nz if ax == 1 else ny)
        scalars = (nz, ny, nx, lo_c, hi_c, lo_f, hi_f, *grid)
        if entry is None:
            entry = _KERNELS[key] = cute.compile(_build_line(ax), gq, gc, *scalars, stream)
        entry(gq, gc, *scalars, stream)
    return q


__all__ = ['adaptive_filter_axis_inplace', 'adaptive_filter_z_halo_inplace']
