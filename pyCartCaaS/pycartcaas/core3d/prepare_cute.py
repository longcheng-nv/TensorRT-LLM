"""CuTe DSL fused preparation of the streamed energy-stable shared fields.

Drop-in for :func:`energy_streaming.prepare_streamed_energy_fields` on CUDA: one
kernel reads the padded conservative state once and writes all 18 shared planes

    fields (u, v, w, K, T), pressure, mu (masked), the 3x3 D6 velocity gradient
    [i][j] = D6_j(u_i), its divergence and kappa,

with the reference operation order (primitive, temperature, viscosity law,
viscous mask, roll-wrapped D6 differences with their frozen rims / global z
mask, metric division).  Results differ from the Torch operators only by FMA
contraction.

Schedule: a CTA owns a TX x TY column tile and marches over ZC planes.  The
velocity of the current plane, with a 3-cell x/y halo, is staged in a double
buffered shared tile (one barrier per plane); each column keeps a 7-plane
register queue of its own velocity for the z derivative.  Pointwise outputs are
written when a plane enters the queue.

The environment variable PCC_CUTE_PREPARE=split selects the bit-identical two-kernel implementation
(pointwise kernel A, then gradient kernel B reading the stored velocity; see _build_pointwise /
_build_gradient), which avoids the fused kernel's repeated q_i / rho divisions (see the split section
below).  Default: fused.  In split mode, strain=True writes the symmetric strain, lean=True skips the K and
kappa planes (formed in-kernel by the CuTe energy kernels with the U / A letters), and kernel B stages its
planes by cp.async over 48-plane columns (SPLIT_*).
"""
# NOTE: no `from __future__ import annotations` (CuTe DSL evaluates annotations).
import os

import torch

TX, TY, ZC = 32, 8, 16
THREADS = TX * TY
R = 3
RX, RY = TX + 2 * R, TY + 2 * R
NREG = RX * RY
# FP64 constant buffer layout
(K_GAMMA, K_GM1, K_HALF, K_MUREF, K_SNUM, K_TREF, K_S, K_EXP, K_DEN,
 K_C1, K_C2, K_C3, K_HX, K_HY, K_HZ, K_ZERO, K_ONE) = range(17)

_KERNELS = {}
_CONSTANTS = {}


def _constants(config, device):
    from .energy_viscosity import D6
    s = float(getattr(config, 'sutherland_temperature', 0.0))
    tref = float(getattr(config, 'temperature_ref', 1.0))
    values = (float(config.gamma), float(config.gamma - 1), 0.5, float(config.viscosity), tref + s, tref, s, 1.5,
              float((config.gamma - 1) * config.prandtl), *map(float, D6), *map(float, config.spacing), 0.0, 1.0)
    key = (str(device), values)
    buffer = _CONSTANTS.get(key)
    if buffer is None:
        if len(_CONSTANTS) > 32:
            _CONSTANTS.clear()
        buffer = _CONSTANTS[key] = torch.tensor(values, dtype=torch.float64, device=device)
    return buffer


def _constants_values(config):
    """The FP64 constant values of _constants (same order, no device buffer)."""
    from .energy_viscosity import D6
    s = float(getattr(config, 'sutherland_temperature', 0.0))
    tref = float(getattr(config, 'temperature_ref', 1.0))
    return (float(config.gamma), float(config.gamma - 1), 0.5, float(config.viscosity), tref + s, tref, s, 1.5,
            float((config.gamma - 1) * config.prandtl), *map(float, D6), *map(float, config.spacing), 0.0, 1.0)


def _build(PX, PY, PZ, GLOBAL_Z, SUTH, MASK, MESH):
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver

    T = THREADS
    NSTAGE = (NREG + T - 1) // T

    @cute.kernel
    def kernel(gQ: cute.Tensor, gMask: cute.Tensor, gHx: cute.Tensor, gHy: cute.Tensor, gHz: cute.Tensor,
               gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor, gG: cute.Tensor,
               gDv: cute.Tensor, gKp: cute.Tensor,
               Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        smem = SmemAllocator()
        sV = smem.allocate_tensor(cutlass.Float64, cute.make_layout(2 * 3 * NREG), byte_alignment=16)

        plane = Y * X
        vol = Z * plane
        x0 = bx * TX
        y0 = by * TY
        z0 = bz * ZC
        z1 = z0 + ZC
        if z1 > Z:
            z1 = Z
        tx = tid % TX
        ty = tid // TX
        x = x0 + tx
        y = y0 + ty
        xc = x
        if xc >= X:
            xc = X - 1
        yc = y
        if yc >= Y:
            yc = Y - 1
        col = yc * X + xc

        gamma = gC[K_GAMMA]
        gm1 = gC[K_GM1]
        half = gC[K_HALF]
        muref = gC[K_MUREF]
        snum = gC[K_SNUM]
        tref = gC[K_TREF]
        sconst = gC[K_S]
        expo = gC[K_EXP]
        den = gC[K_DEN]
        c1 = gC[K_C1]
        c2 = gC[K_C2]
        c3 = gC[K_C3]
        zero = gC[K_ZERO]
        one = gC[K_ONE]
        if cutlass.const_expr(MESH):
            hx = gHx[xc]
            hy = gHy[yc]
        else:
            hx = gC[K_HX]
            hy = gC[K_HY]
        # x / y rim masks (frozen outer three cells unless periodic).
        okx = x >= 0
        if cutlass.const_expr(not PX):
            okx = (x >= 3) & (x < X - 3)
        oky = y >= 0
        if cutlass.const_expr(not PY):
            oky = (y >= 3) & (y < Y - 3)
        own = (x < X) & (y < Y)

        # Staging map of the x/y halo tile (wrapped like torch.roll).
        sidx = []
        for k in cutlass.range_constexpr(NSTAGE):
            r = tid + k * T
            rx = r % RX
            ry = r // RX
            gx = (x0 + rx - R + 8 * X) % X
            gy = (y0 + ry - R + 8 * Y) % Y
            sidx.append(gy * X + gx)

        # Register queue of this column's velocity, planes z-3 .. z+2 (slot 6 loaded per step).
        u0 = zero
        u1 = zero
        u2 = zero
        u3 = zero
        u4 = zero
        u5 = zero
        v0 = zero
        v1 = zero
        v2 = zero
        v3 = zero
        v4 = zero
        v5 = zero
        w0 = zero
        w1 = zero
        w2 = zero
        w3 = zero
        w4 = zero
        w5 = zero
        # Preload planes z0-3 .. z0+2; planes inside [z0, z1) also emit pointwise outputs.
        pre_u = []
        pre_v = []
        pre_w = []
        for m in cutlass.range_constexpr(6):
            pl = z0 + m - 3
            pw = (pl + 8 * Z) % Z
            base = pw * plane + col
            rho = gQ[base]
            q1 = gQ[vol + base]
            q2 = gQ[2 * vol + base]
            q3 = gQ[3 * vol + base]
            uu = q1 / rho
            vv = q2 / rho
            ww = q3 / rho
            pre_u.append(uu)
            pre_v.append(vv)
            pre_w.append(ww)
            if cutlass.const_expr(m >= 3):
                if own and pl < z1:
                    q4 = gQ[4 * vol + base]
                    p = gm1 * (q4 - half * ((q1 * uu + q2 * vv) + q3 * ww))
                    temp = gamma * p / rho
                    if cutlass.const_expr(SUTH):
                        mu = muref * cute.math.pow(temp, expo) * snum / (tref * temp + sconst)
                    else:
                        mu = temp * zero + muref
                    if cutlass.const_expr(MASK):
                        mval = zero
                        if gMask[base] != 0:
                            mval = one
                        mu = mu * mval
                    gF[base] = uu
                    gF[vol + base] = vv
                    gF[2 * vol + base] = ww
                    gF[3 * vol + base] = half * ((uu * uu + vv * vv) + ww * ww)
                    gF[4 * vol + base] = temp
                    gP[base] = p
                    gMu[base] = mu
                    gKp[base] = mu / den
        u0 = pre_u[0]
        u1 = pre_u[1]
        u2 = pre_u[2]
        u3 = pre_u[3]
        u4 = pre_u[4]
        u5 = pre_u[5]
        v0 = pre_v[0]
        v1 = pre_v[1]
        v2 = pre_v[2]
        v3 = pre_v[3]
        v4 = pre_v[4]
        v5 = pre_v[5]
        w0 = pre_w[0]
        w1 = pre_w[1]
        w2 = pre_w[2]
        w3 = pre_w[3]
        w4 = pre_w[4]
        w5 = pre_w[5]

        for z in range(z0, z1):
            # Leading plane z+3 enters the queue (pointwise outputs if it is one of ours).
            pl = z + 3
            pw = pl % Z
            base = pw * plane + col
            rho = gQ[base]
            q1 = gQ[vol + base]
            q2 = gQ[2 * vol + base]
            q3 = gQ[3 * vol + base]
            u6 = q1 / rho
            v6 = q2 / rho
            w6 = q3 / rho
            if own and pl < z1:
                q4 = gQ[4 * vol + base]
                p = gm1 * (q4 - half * ((q1 * u6 + q2 * v6) + q3 * w6))
                temp = gamma * p / rho
                if cutlass.const_expr(SUTH):
                    mu = muref * cute.math.pow(temp, expo) * snum / (tref * temp + sconst)
                else:
                    mu = temp * zero + muref
                if cutlass.const_expr(MASK):
                    mval = zero
                    if gMask[base] != 0:
                        mval = one
                    mu = mu * mval
                gF[base] = u6
                gF[vol + base] = v6
                gF[2 * vol + base] = w6
                gF[3 * vol + base] = half * ((u6 * u6 + v6 * v6) + w6 * w6)
                gF[4 * vol + base] = temp
                gP[base] = p
                gMu[base] = mu
                gKp[base] = mu / den
            # Stage the velocity of plane z with its x/y halo.
            buf = ((z - z0) % 2) * (3 * NREG)
            zb = z * plane
            for k in cutlass.range_constexpr(NSTAGE):
                r = tid + k * T
                if r < NREG:
                    sb = zb + sidx[k]
                    srho = gQ[sb]
                    sV[buf + r] = gQ[vol + sb] / srho
                    sV[buf + NREG + r] = gQ[2 * vol + sb] / srho
                    sV[buf + 2 * NREG + r] = gQ[3 * vol + sb] / srho
            cute.arch.sync_threads()
            if own:
                ce = (ty + R) * RX + tx + R
                if cutlass.const_expr(MESH):
                    hz = gHz[z]
                else:
                    hz = gC[K_HZ]
                zmask = one
                if cutlass.const_expr(GLOBAL_Z):
                    g = z + gz_first
                    if g < 3 or g >= gnz - 3:
                        zmask = zero
                zok = z >= 0
                if cutlass.const_expr(not PZ):
                    zok = (z >= 3) & (z < Z - 3)
                grads = []
                for i in cutlass.range_constexpr(3):
                    off = buf + i * NREG + ce
                    ax = c1 * (sV[off + 1] - sV[off - 1])
                    ax = ax + c2 * (sV[off + 2] - sV[off - 2])
                    ax = ax + c3 * (sV[off + 3] - sV[off - 3])
                    ax = ax / hx
                    gxv = zero
                    if okx:
                        gxv = ax
                    ay = c1 * (sV[off + RX] - sV[off - RX])
                    ay = ay + c2 * (sV[off + 2 * RX] - sV[off - 2 * RX])
                    ay = ay + c3 * (sV[off + 3 * RX] - sV[off - 3 * RX])
                    ay = ay / hy
                    gyv = zero
                    if oky:
                        gyv = ay
                    if cutlass.const_expr(i == 0):
                        az = c1 * (u4 - u2)
                        az = az + c2 * (u5 - u1)
                        az = az + c3 * (u6 - u0)
                    elif cutlass.const_expr(i == 1):
                        az = c1 * (v4 - v2)
                        az = az + c2 * (v5 - v1)
                        az = az + c3 * (v6 - v0)
                    else:
                        az = c1 * (w4 - w2)
                        az = az + c2 * (w5 - w1)
                        az = az + c3 * (w6 - w0)
                    az = az / hz
                    gzv = zero
                    if zok:
                        gzv = az * zmask
                    grads.append((gxv, gyv, gzv))
                cb = z * plane + y * X + x
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        gG[(i * 3 + j) * vol + cb] = grads[i][j]
                gDv[cb] = (grads[0][0] + grads[1][1]) + grads[2][2]
            u0 = u1
            u1 = u2
            u2 = u3
            u3 = u4
            u4 = u5
            u5 = u6
            v0 = v1
            v1 = v2
            v2 = v3
            v3 = v4
            v4 = v5
            v5 = v6
            w0 = w1
            w1 = w2
            w2 = w3
            w3 = w4
            w4 = w5
            w5 = w6

    @cute.jit
    def launcher(gQ: cute.Tensor, gMask: cute.Tensor, gHx: cute.Tensor, gHy: cute.Tensor, gHz: cute.Tensor,
                 gC: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor, gG: cute.Tensor,
                 gDv: cute.Tensor, gKp: cute.Tensor,
                 Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32,
                 g0: cutlass.Int32, g1: cutlass.Int32, g2: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gQ, gMask, gHx, gHy, gHz, gC, gF, gP, gMu, gG, gDv, gKp, Z, Y, X, gz_first, gnz).launch(
            grid=[g0, g1, g2], block=[T, 1, 1], stream=stream)

    return launcher


# --------------------------------------------------------------------------------------------------
# Split implementation (PCC_CUTE_PREPARE=split): kernel A writes the pointwise fields, kernel B the
# D6 velocity gradient from the stored velocity.  Every expression is the fused kernel's and q_i / rho
# is correctly rounded, so the velocity B reads back from `fields` equals the one the fused kernel
# recomputes from q: the outputs are bit-identical.  The fused kernel redoes q_i / rho for the
# staged x/y halo tile and the z queue of every plane (~21 FP64 divisions per cell, 128 registers,
# 25 % occupancy); the split does 6 + 9.  FP64 constants are kernel scalar parameters (constant
# bank); kappa = mu / den and the 9 metric divisions return the numerator itself for a zero
# numerator (den > 0, h > 0), keyed on two separately passed zeros so LLVM cannot fold the guard
# back into the division (a zero quotient takes the FP64 division slow path).
SPLIT_TA = 256          # kernel A threads per CTA
SPLIT_TX, SPLIT_TY, SPLIT_ZC = 32, 4, 48   # kernel B column tile and planes per CTA
SPLIT_PIPE = True       # kernel B: prefetch the next plane's halo tile into registers (when SPLIT_ASYNC is off)
# Kernel B settings (module attributes, read at call time; keyword overrides of prepare_streamed_energy_fields_cute):
#   asyncb  the next plane's halo tile goes global -> shared by cp.async (issued at the start of a plane step, waited
#           at its end) instead of through 3 x NSTAGE prefetch registers (SPLIT_ASYNC)
#   inc     each strain component is stored as soon as both of its gradient terms exist (SPLIT_INC)
#   tile    (TX, TY, ZC) of kernel B (SPLIT_TX / SPLIT_TY / SPLIT_ZC)
#   zq      (with asyncb) the column's 7-plane z queue lives in a per-thread shared ring of 8 slots instead of 42
#           registers; plane z + 4 is copied by cp.async one step ahead into the slot of plane z - 4 (SPLIT_ZQ)
# Every setting gives bitwise-identical outputs. Defaults: asyncb on, the 32 x 4 x 48 tile, inc and zq off (the
# z ring adds 18 shared loads per step; the incremental strain stores free no registers).
SPLIT_ASYNC = True
SPLIT_INC = False
SPLIT_ZQ = False
_SPLIT_KERNELS = {}


def _cp8(atom, lay, gsrc, goff, sdst, soff):
    # One FP64 cp.async gsrc[goff] -> sdst[soff]. Module level: captures nothing (callable in staged regions).
    import cutlass.cute as cute
    cute.copy(atom, cute.make_tensor(gsrc.iterator + goff, lay), cute.make_tensor(sdst.iterator + soff, lay))


def prepare_mode():
    """'split' or 'fused' (environment PCC_CUTE_PREPARE)."""
    mode = os.environ.get('PCC_CUTE_PREPARE', 'fused').strip().lower() or 'fused'
    if mode not in ('split', 'fused'):
        raise ValueError(f'PCC_CUTE_PREPARE must be split or fused, got {mode!r}')
    return mode


# lean=True: kernel A does not write K (fields[3]) and kappa: the CuTe energy kernels with the U / A schedule letters
# form both in-kernel (bit-identical to these), so the two planes are dead stores for them (-2 of 8 output planes).
LEAN_SKIPS = ('K', 'kappa')


def _build_pointwise(SUTH, MASK, LEAN=False):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver

    TA = SPLIT_TA

    @cute.kernel
    def kernel_a(gQ: cute.Tensor, gMask: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor,
                 gKp: cute.Tensor, vol: cutlass.Int32,
                 gamma: cutlass.Float64, gm1: cutlass.Float64, half: cutlass.Float64, muref: cutlass.Float64,
                 snum: cutlass.Float64, tref: cutlass.Float64, sconst: cutlass.Float64, expo: cutlass.Float64,
                 den: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64, zero2: cutlass.Float64):
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        n = bx * TA + tid
        if n < vol:
            rho = gQ[n]
            q1 = gQ[vol + n]
            q2 = gQ[2 * vol + n]
            q3 = gQ[3 * vol + n]
            u6 = q1 / rho
            v6 = q2 / rho
            w6 = q3 / rho
            q4 = gQ[4 * vol + n]
            p = gm1 * (q4 - half * ((q1 * u6 + q2 * v6) + q3 * w6))
            temp = gamma * p / rho
            if cutlass.const_expr(SUTH):
                mu = muref * cute.math.pow(temp, expo) * snum / (tref * temp + sconst)
            else:
                mu = temp * zero + muref
            if cutlass.const_expr(MASK):
                mval = zero
                if gMask[n] != 0:
                    mval = one
                mu = mu * mval
            gF[n] = u6
            gF[vol + n] = v6
            gF[2 * vol + n] = w6
            if cutlass.const_expr(not LEAN):
                gF[3 * vol + n] = half * ((u6 * u6 + v6 * v6) + w6 * w6)
            gF[4 * vol + n] = temp
            gP[n] = p
            gMu[n] = mu
            if cutlass.const_expr(not LEAN):
                kq = (one if mu == zero else mu) / den
                gKp[n] = mu if mu == zero2 else kq

    @cute.jit
    def launcher_a(gQ: cute.Tensor, gMask: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor,
                   gKp: cute.Tensor, vol: cutlass.Int32, g0: cutlass.Int32,
                   gamma: cutlass.Float64, gm1: cutlass.Float64, half: cutlass.Float64, muref: cutlass.Float64,
                   snum: cutlass.Float64, tref: cutlass.Float64, sconst: cutlass.Float64, expo: cutlass.Float64,
                   den: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64, zero2: cutlass.Float64,
                   stream: cuda_driver.CUstream):
        kernel_a(gQ, gMask, gF, gP, gMu, gKp, vol, gamma, gm1, half, muref, snum, tref, sconst, expo, den, zero,
                 one, zero2).launch(grid=[g0, 1, 1], block=[TA, 1, 1], stream=stream)

    return launcher_a


# Symmetric strain layout of strain=True: S_ij = G_ij + G_ji (i <= j); IEEE addition is commutative, so S_iD is
# bit-identical to the G_iD + G_Di the energy kernels form, and S_ii = G_ii + G_ii.
STRAIN_INDEX = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}
STRAIN_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _build_gradient(PX, PY, PZ, GLOBAL_Z, MESH, STRAIN=False, ASYNCB=False, INC=False, TILE=None, ZQ=False):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver

    TX, TY, ZC = TILE if TILE else (SPLIT_TX, SPLIT_TY, SPLIT_ZC)
    INC = INC and STRAIN
    ZQ = ZQ and ASYNCB
    T = TX * TY
    RX = TX + 2 * R
    NREG = RX * (TY + 2 * R)
    NSTAGE = (NREG + T - 1) // T
    PIPE = SPLIT_PIPE

    @cute.kernel
    def kernel_b(gF: cute.Tensor, gHx: cute.Tensor, gHy: cute.Tensor, gHz: cute.Tensor, gG: cute.Tensor,
                 gDv: cute.Tensor,
                 Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32,
                 c1: cutlass.Float64, c2: cutlass.Float64, c3: cutlass.Float64, p_hx: cutlass.Float64,
                 p_hy: cutlass.Float64, p_hz: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64,
                 zero2: cutlass.Float64):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        smem = SmemAllocator()
        sV = smem.allocate_tensor(cutlass.Float64, cute.make_layout(2 * 3 * NREG), byte_alignment=16)
        if cutlass.const_expr(ASYNCB):
            cpa = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float64, num_bits_per_copy=64)
            cpl = cute.make_layout(1)
        if cutlass.const_expr(ZQ):
            # Ring [slot][field][thread]: plane z + d of step k = z - z0 sits in slot (k + 3 + d) & 7.
            sQ = smem.allocate_tensor(cutlass.Float64, cute.make_layout(8 * 3 * T), byte_alignment=16)

        plane = Y * X
        vol = Z * plane
        x0 = bx * TX
        y0 = by * TY
        z0 = bz * ZC
        z1 = z0 + ZC
        if z1 > Z:
            z1 = Z
        tx = tid % TX
        ty = tid // TX
        x = x0 + tx
        y = y0 + ty
        xc = x
        if xc >= X:
            xc = X - 1
        yc = y
        if yc >= Y:
            yc = Y - 1
        col = yc * X + xc
        if cutlass.const_expr(MESH):
            hx = gHx[xc]
            hy = gHy[yc]
        else:
            hx = p_hx
            hy = p_hy
        # x / y rim masks (frozen outer three cells unless periodic).
        okx = x >= 0
        if cutlass.const_expr(not PX):
            okx = (x >= 3) & (x < X - 3)
        oky = y >= 0
        if cutlass.const_expr(not PY):
            oky = (y >= 3) & (y < Y - 3)
        own = (x < X) & (y < Y)

        # Staging map of the x/y halo tile (wrapped like torch.roll).
        sidx = []
        for k in cutlass.range_constexpr(NSTAGE):
            r = tid + k * T
            rx = r % RX
            ry = r // RX
            gx = (x0 + rx - R + 8 * X) % X
            gy = (y0 + ry - R + 8 * Y) % Y
            sidx.append(gy * X + gx)

        if cutlass.const_expr(ZQ):
            # Planes z0 - 3 .. z0 + 3 into ring slots 0..6 (joins the first cp.async group below).
            for m in cutlass.range_constexpr(7):
                pwq = (z0 + m - 3 + 8 * Z) % Z
                bq = pwq * plane + col
                for f in cutlass.range_constexpr(3):
                    _cp8(cpa, cpl, gF, f * vol + bq, sQ, (m * 3 + f) * T + tid)
        # Register queue of this column's velocity, planes z-3 .. z+2 (slot 6 loaded per step).
        pre_u = []
        pre_v = []
        pre_w = []
        for m in cutlass.range_constexpr(6):
            if cutlass.const_expr(ZQ):
                # (the queue names stay bound: the plane loop below carries them, unused under ZQ)
                pre_u.append(zero)
                pre_v.append(zero)
                pre_w.append(zero)
            else:
                pw = (z0 + m - 3 + 8 * Z) % Z
                base = pw * plane + col
                pre_u.append(gF[base])
                pre_v.append(gF[vol + base])
                pre_w.append(gF[2 * vol + base])
        u0 = pre_u[0]
        u1 = pre_u[1]
        u2 = pre_u[2]
        u3 = pre_u[3]
        u4 = pre_u[4]
        u5 = pre_u[5]
        v0 = pre_v[0]
        v1 = pre_v[1]
        v2 = pre_v[2]
        v3 = pre_v[3]
        v4 = pre_v[4]
        v5 = pre_v[5]
        w0 = pre_w[0]
        w1 = pre_w[1]
        w2 = pre_w[2]
        w3 = pre_w[3]
        w4 = pre_w[4]
        w5 = pre_w[5]
        if cutlass.const_expr(ASYNCB):
            # Plane z0 by cp.async into buffer 0 (the first step's barrier publishes it).
            za0 = z0 * plane
            for k in cutlass.range_constexpr(NSTAGE):
                ra0 = tid + k * T
                if ra0 < NREG:
                    sa0 = za0 + sidx[k]
                    _cp8(cpa, cpl, gF, sa0, sV, ra0)
                    _cp8(cpa, cpl, gF, vol + sa0, sV, NREG + ra0)
                    _cp8(cpa, cpl, gF, 2 * vol + sa0, sV, 2 * NREG + ra0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        elif cutlass.const_expr(PIPE):
            # Prefetch registers of the next plane's halo tile; plane z0 is staged up front.
            pf = cute.make_rmem_tensor(cute.make_layout(3 * NSTAGE), cutlass.Float64)
            zp0 = z0 * plane
            for k in cutlass.range_constexpr(NSTAGE):
                rp0 = tid + k * T
                if rp0 < NREG:
                    sp0 = zp0 + sidx[k]
                    sV[rp0] = gF[sp0]
                    sV[NREG + rp0] = gF[vol + sp0]
                    sV[2 * NREG + rp0] = gF[2 * vol + sp0]

        for z in range(z0, z1):
            buf = ((z - z0) % 2) * (3 * NREG)
            if cutlass.const_expr(ASYNCB):
                # Everyone is done with the other buffer (plane z - 1): refill it with plane z + 1.
                cute.arch.sync_threads()
                if z + 1 < z1:
                    zan = (z + 1) * plane
                    nbuf_a = 3 * NREG - buf
                    for k in cutlass.range_constexpr(NSTAGE):
                        ran = tid + k * T
                        if ran < NREG:
                            san = zan + sidx[k]
                            _cp8(cpa, cpl, gF, san, sV, nbuf_a + ran)
                            _cp8(cpa, cpl, gF, vol + san, sV, nbuf_a + NREG + ran)
                            _cp8(cpa, cpl, gF, 2 * vol + san, sV, nbuf_a + 2 * NREG + ran)
                    if cutlass.const_expr(ZQ):
                        # Next step's new plane z + 4 into the slot of plane z - 4 (no longer read).
                        bq4 = ((z + 4) % Z) * plane + col
                        sq4 = (z - z0 + 7) & 7
                        for f in cutlass.range_constexpr(3):
                            _cp8(cpa, cpl, gF, f * vol + bq4, sQ, (sq4 * 3 + f) * T + tid)
                    cute.arch.cp_async_commit_group()
            elif cutlass.const_expr(PIPE):
                cute.arch.sync_threads()
                if z + 1 < z1:
                    zpn = (z + 1) * plane
                    for k in cutlass.range_constexpr(NSTAGE):
                        rpn = tid + k * T
                        if rpn < NREG:
                            spn = zpn + sidx[k]
                            pf[3 * k] = gF[spn]
                            pf[3 * k + 1] = gF[vol + spn]
                            pf[3 * k + 2] = gF[2 * vol + spn]
            if cutlass.const_expr(not ZQ):
                pw = (z + 3) % Z
                base = pw * plane + col
                u6 = gF[base]
                v6 = gF[vol + base]
                w6 = gF[2 * vol + base]
            if cutlass.const_expr(not PIPE and not ASYNCB):
                # Stage the velocity of plane z with its x/y halo.
                zb = z * plane
                for k in cutlass.range_constexpr(NSTAGE):
                    r = tid + k * T
                    if r < NREG:
                        sb = zb + sidx[k]
                        sV[buf + r] = gF[sb]
                        sV[buf + NREG + r] = gF[vol + sb]
                        sV[buf + 2 * NREG + r] = gF[2 * vol + sb]
                cute.arch.sync_threads()
            if own:
                ce = (ty + R) * RX + tx + R
                if cutlass.const_expr(MESH):
                    hz = gHz[z]
                else:
                    hz = p_hz
                zmask = one
                if cutlass.const_expr(GLOBAL_Z):
                    g = z + gz_first
                    if g < 3 or g >= gnz - 3:
                        zmask = zero
                zok = z >= 0
                if cutlass.const_expr(not PZ):
                    zok = (z >= 3) & (z < Z - 3)
                cb = z * plane + y * X + x
                diag = []
                gfull = []
                if cutlass.const_expr(ZQ):
                    # This column's planes z-3, z-2, z-1, z+1, z+2, z+3 of u, v, w from the ring.
                    kq = z - z0
                    zqv = [[sQ[(((kq + 3 + d) & 7) * 3 + f) * T + tid] for d in (-3, -2, -1, 1, 2, 3)] for f in range(3)]
                for i in cutlass.range_constexpr(3):
                    off = buf + i * NREG + ce
                    ax = c1 * (sV[off + 1] - sV[off - 1])
                    ax = ax + c2 * (sV[off + 2] - sV[off - 2])
                    ax = ax + c3 * (sV[off + 3] - sV[off - 3])
                    qx = (one if ax == zero else ax) / hx
                    ax = ax if ax == zero2 else qx
                    gxv = zero
                    if okx:
                        gxv = ax
                    ay = c1 * (sV[off + RX] - sV[off - RX])
                    ay = ay + c2 * (sV[off + 2 * RX] - sV[off - 2 * RX])
                    ay = ay + c3 * (sV[off + 3 * RX] - sV[off - 3 * RX])
                    qy = (one if ay == zero else ay) / hy
                    ay = ay if ay == zero2 else qy
                    gyv = zero
                    if oky:
                        gyv = ay
                    if cutlass.const_expr(ZQ):
                        az = c1 * (zqv[i][3] - zqv[i][2])
                        az = az + c2 * (zqv[i][4] - zqv[i][1])
                        az = az + c3 * (zqv[i][5] - zqv[i][0])
                    elif cutlass.const_expr(i == 0):
                        az = c1 * (u4 - u2)
                        az = az + c2 * (u5 - u1)
                        az = az + c3 * (u6 - u0)
                    elif cutlass.const_expr(i == 1):
                        az = c1 * (v4 - v2)
                        az = az + c2 * (v5 - v1)
                        az = az + c3 * (v6 - v0)
                    else:
                        az = c1 * (w4 - w2)
                        az = az + c2 * (w5 - w1)
                        az = az + c3 * (w6 - w0)
                    qz = (one if az == zero else az) / hz
                    az = az if az == zero2 else qz
                    gzv = zero
                    if zok:
                        gzv = az * zmask
                    if cutlass.const_expr(INC):
                        # S_ij = G_ij + G_ji stored as soon as both terms exist (same operands, same order).
                        gfull.append((gxv, gyv, gzv))
                        for k_ in cutlass.range_constexpr(6):
                            si_, sj_ = STRAIN_PAIRS[k_]
                            if cutlass.const_expr(max(si_, sj_) == i):
                                gG[k_ * vol + cb] = gfull[si_][sj_] + gfull[sj_][si_]
                    elif cutlass.const_expr(STRAIN):
                        gfull.append((gxv, gyv, gzv))
                    else:
                        gG[(i * 3) * vol + cb] = gxv
                        gG[(i * 3 + 1) * vol + cb] = gyv
                        gG[(i * 3 + 2) * vol + cb] = gzv
                    if cutlass.const_expr(i == 0):
                        diag.append(gxv)
                    elif cutlass.const_expr(i == 1):
                        diag.append(gyv)
                    else:
                        diag.append(gzv)
                gDv[cb] = (diag[0] + diag[1]) + diag[2]
                if cutlass.const_expr(STRAIN and not INC):
                    for k_ in cutlass.range_constexpr(6):
                        si_, sj_ = STRAIN_PAIRS[k_]
                        gG[k_ * vol + cb] = gfull[si_][sj_] + gfull[sj_][si_]
            if cutlass.const_expr(ASYNCB):
                if z + 1 < z1:
                    cute.arch.cp_async_wait_group(0)
            elif cutlass.const_expr(PIPE):
                if z + 1 < z1:
                    nbuf = 3 * NREG - buf
                    for k in cutlass.range_constexpr(NSTAGE):
                        rpc = tid + k * T
                        if rpc < NREG:
                            sV[nbuf + rpc] = pf[3 * k]
                            sV[nbuf + NREG + rpc] = pf[3 * k + 1]
                            sV[nbuf + 2 * NREG + rpc] = pf[3 * k + 2]
            if cutlass.const_expr(not ZQ):
                u0 = u1
                u1 = u2
                u2 = u3
                u3 = u4
                u4 = u5
                u5 = u6
                v0 = v1
                v1 = v2
                v2 = v3
                v3 = v4
                v4 = v5
                v5 = v6
                w0 = w1
                w1 = w2
                w2 = w3
                w3 = w4
                w4 = w5
                w5 = w6

    @cute.jit
    def launcher_b(gF: cute.Tensor, gHx: cute.Tensor, gHy: cute.Tensor, gHz: cute.Tensor, gG: cute.Tensor,
                   gDv: cute.Tensor,
                   Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, gz_first: cutlass.Int32,
                   gnz: cutlass.Int32, g0: cutlass.Int32, g1: cutlass.Int32, g2: cutlass.Int32,
                   c1: cutlass.Float64, c2: cutlass.Float64, c3: cutlass.Float64, p_hx: cutlass.Float64,
                   p_hy: cutlass.Float64, p_hz: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64,
                   zero2: cutlass.Float64, stream: cuda_driver.CUstream):
        kernel_b(gF, gHx, gHy, gHz, gG, gDv, Z, Y, X, gz_first, gnz, c1, c2, c3, p_hx, p_hy, p_hz, zero, one,
                 zero2).launch(grid=[g0, g1, g2], block=[T, 1, 1], stream=stream)

    return launcher_b


def _launch_split(q, mask, hs, outputs, flags, nz, ny, nx, gz_first, gnz, config, stream, strain=False, lean=False,
                  bopts=None):
    """Kernel A then kernel B on the current stream (flags as the fused kernel's)."""
    import cutlass.cute as cute
    from ..core2d.stage_kernels import cute_wrap_all

    fields, pressure, mu, gradient, divergence, kappa = outputs
    px, py, pz, global_z, suth, has_mask, mesh = flags
    values = _constants_values(config)
    vol = nz * ny * nx
    device = str(q.device)
    args, aligns = cute_wrap_all((q, mask, fields, pressure, mu, kappa))
    key = ('A', device, (suth, has_mask, SPLIT_TA, bool(lean)), aligns)
    entry = _SPLIT_KERNELS.get(key)
    scalars = (vol, (vol + SPLIT_TA - 1) // SPLIT_TA,
               *(values[k] for k in (K_GAMMA, K_GM1, K_HALF, K_MUREF, K_SNUM, K_TREF, K_S, K_EXP, K_DEN)),
               0.0, 1.0, 0.0)
    if entry is None:
        entry = _SPLIT_KERNELS[key] = cute.compile(_build_pointwise(suth, has_mask, bool(lean)), *args, *scalars,
                                                   stream)
    entry(*args, *scalars, stream)
    bo = {'asyncb': SPLIT_ASYNC, 'inc': SPLIT_INC, 'tile': (SPLIT_TX, SPLIT_TY, SPLIT_ZC), 'zq': SPLIT_ZQ}
    bo.update({k: v for k, v in (bopts or {}).items() if v is not None})
    tx, ty, zc = bo['tile']
    args, aligns = cute_wrap_all((fields, hs[0], hs[1], hs[2], gradient, divergence))
    key = ('B', device, (px, py, pz, global_z, mesh, SPLIT_PIPE, tx, ty, zc, bool(strain), bool(bo['asyncb']),
                         bool(bo['inc']), bool(bo['zq'])), aligns)
    entry = _SPLIT_KERNELS.get(key)
    grid = ((nx + tx - 1) // tx, (ny + ty - 1) // ty, (nz + zc - 1) // zc)
    scalars = (nz, ny, nx, gz_first, gnz, *grid,
               *(values[k] for k in (K_C1, K_C2, K_C3, K_HX, K_HY, K_HZ)), 0.0, 1.0, 0.0)
    if entry is None:
        entry = _SPLIT_KERNELS[key] = cute.compile(
            _build_gradient(px, py, pz, global_z, mesh, bool(strain), bool(bo['asyncb']), bool(bo['inc']), (tx, ty, zc),
                            bool(bo['zq'])),
            *args, *scalars, stream)
    entry(*args, *scalars, stream)


def prepare_streamed_energy_fields_cute(q, config, viscous_mask=None, strain=False, lean=False, asyncb=None, inc=None,
                                        tile=None, zq=None):
    """Same outputs as energy_streaming.prepare_streamed_energy_fields (CUDA, FP64, contiguous q).

    ``strain=True`` returns the symmetric strain S (6, Z, Y, X) in place of the gradient (3, 3, Z, Y, X):
    S_ij = G_ij + G_ji in the order 00, 11, 22, 01, 02, 12 (STRAIN_INDEX), bit-identical to the sums the CuTe
    energy kernels form from G; they read S directly when given it."""
    if lean and (not strain or prepare_mode() != 'split'):
        raise ValueError('lean=True needs the split prepare with strain=True')
    if strain and prepare_mode() != 'split':
        # Fused kernel: the gradient first, then the same IEEE sums.
        fields, pressure, mu, full, divergence, kappa = prepare_streamed_energy_fields_cute(q, config, viscous_mask)
        gradient = full.new_empty((6,) + tuple(full.shape[2:]))
        for k, (i, j) in enumerate(STRAIN_PAIRS):
            torch.add(full[i, j], full[j, i], out=gradient[k])
        return fields, pressure, mu, gradient, divergence, kappa
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    from ..core2d.stage_kernels import cute_wrap_all

    if not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[0] != 5 or q.dtype != torch.float64:
        raise ValueError('q must be a (5, Z, Y, X) FP64 tensor')
    if not q.is_cuda or not q.is_contiguous():
        raise ValueError('q must be a contiguous CUDA tensor')
    nz, ny, nx = q.shape[1:]
    if 9 * nz * ny * nx >= 2 ** 31:
        raise ValueError('CuTe prepare kernel uses 32-bit indices; slab too large')
    if min(nx, ny) < 2 * R + 1 or nz < 1:
        raise ValueError('grid too small for the CuTe prepare kernel')
    shape = (nz, ny, nx)
    fields = q.new_empty((5,) + shape)
    pressure = q.new_empty(shape)
    mu = q.new_empty(shape)
    gradient = q.new_empty(((6,) if strain else (3, 3)) + shape)
    divergence = q.new_empty(shape)
    kappa = q.new_empty(shape)
    if viscous_mask is not None:
        mask = viscous_mask
        if mask.dtype != torch.bool:
            raise ValueError('viscous_mask must be boolean')
        mask = mask.expand(shape).contiguous().view(torch.uint8)
    else:
        mask = torch.zeros(1, dtype=torch.uint8, device=q.device)
    mesh = getattr(config, 'mesh', None) is not None
    constants = _constants(config, q.device)
    if mesh:
        from .mesh import metric_spacing
        hs = [metric_spacing(config, d, q).reshape(-1).contiguous() for d in range(3)]
        if tuple(h.numel() for h in hs) != (nx, ny, nz):
            raise ValueError('metric spacing does not match the slab shape')
    else:
        hs = [constants, constants, constants]
    slab = hasattr(config, 'global_z_first')
    global_z = slab and not getattr(config, 'global_z_periodic', False)
    gz_first = int(config.global_z_first) if slab else 0
    gnz = int(config.global_nz) if slab else nz
    flags = ('x' in config.periodic_axes, 'y' in config.periodic_axes, 'z' in config.periodic_axes,
             global_z, config.viscosity_law == 'sutherland', viscous_mask is not None, mesh)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    if prepare_mode() == 'split':
        outputs = (fields, pressure, mu, gradient, divergence, kappa)
        if isinstance(tile, str):
            tile = tuple(int(v) for v in tile.split('x'))
        _launch_split(q, mask, hs, outputs, flags, nz, ny, nx, gz_first, gnz, config, stream, strain, lean,
                      {'asyncb': asyncb, 'inc': inc, 'tile': tile, 'zq': zq})
        return outputs
    tensors = (q, mask, hs[0], hs[1], hs[2], constants, fields, pressure, mu, gradient, divergence, kappa)
    args, aligns = cute_wrap_all(tensors)
    key = (str(q.device), flags, aligns)
    grid = ((nx + TX - 1) // TX, (ny + TY - 1) // TY, (nz + ZC - 1) // ZC)
    scalars = (nz, ny, nx, gz_first, gnz, *grid)
    entry = _KERNELS.get(key)
    if entry is None:
        entry = _KERNELS[key] = cute.compile(_build(*flags), *args, *scalars, stream)
    entry(*args, *scalars, stream)
    return fields, pressure, mu, gradient, divergence, kappa


__all__ = ['STRAIN_INDEX', 'prepare_mode', 'prepare_streamed_energy_fields_cute']
