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

PCC_CUTE_PREPARE=split selects the bit-identical two-kernel implementation (pointwise kernel A,
then gradient kernel B reading the stored velocity; see _build_pointwise / _build_gradient):
25.4 -> 14.2 ms on an interior production slab (139 x 860 x 860) on an H100 PCIe, both kernels
within 15 % of the DRAM roofline.  Default: fused.  In split mode, strain=True writes the symmetric strain,
lean=True skips the K and kappa planes (formed in-kernel by the CuTe energy kernels with the U / A letters), and
kernel B stages its planes by cp.async over 48-plane columns (SPLIT_*): -12.5 % on an interior slab.
PCC_PREPARE_DIV_GUARD=1 (split mode): kernel A forms u, v, w = q / rho without the FP64 division slow path
for +-0 momentum components (an axial free stream has q1 = q2 = 0 exactly); bit-identical for rho > 0.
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
SPLIT_TX, SPLIT_TY, SPLIT_ZC = 32, 4, 48   # kernel B column tile and planes per CTA (48: 2026-11-06, was 16)
SPLIT_PIPE = True       # kernel B: prefetch the next plane's halo tile into registers (when SPLIT_ASYNC is off)
# Kernel B settings (module attributes, read at call time; keyword overrides of prepare_streamed_energy_fields_cute):
#   asyncb  the next plane's halo tile goes global -> shared by cp.async (issued at the start of a plane step, waited
#           at its end) instead of through 3 x NSTAGE prefetch registers (SPLIT_ASYNC)
#   inc     each strain component is stored as soon as both of its gradient terms exist (SPLIT_INC)
#   tile    (TX, TY, ZC) of kernel B (SPLIT_TX / SPLIT_TY / SPLIT_ZC)
#   zq      (with asyncb) the column's 7-plane z queue lives in a per-thread shared ring of 8 slots instead of 42
#           registers; plane z + 4 is copied by cp.async one step ahead into the slot of plane z - 4 (SPLIT_ZQ)
# Measured 2026-11-06 (tools/prep2_bench.py, H100 94 GB dev node, split + strain, interior slab 139 x 860 x 860):
# 10.53 -> 9.42 ms with lean + asyncb, 9.22 ms with the 48-plane tile (edge slab 9.90 -> 8.66); zq and inc are slower
# (z-ring: +18 shared loads per step; inc: no register gain), wider / flatter tiles too. Every setting is bitwise.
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


def _warp_ballot(predicate):
    import cutlass
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    i32 = ir.IntegerType.get_signless(32)
    bits = llvm.inline_asm(i32, [cutlass.Int32(predicate).ir_value()],
        "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return cutlass.Int32(bits)


def _build_pointwise(SUTH, MASK, LEAN=False, GUARD=False, OMIT_PRESSURE=False, PRIMITIVE_DIV=0,
                     SOURCE_PITCH=(), ROW_TILES=False, REFERENCE=(), REF_SCOUT=False, SUTH_POWER=0, UNIT_VELOCITY=False, PRECHECKED=False, PRIMITIVE_CENTER=(), FIELD_HISTORY=0, TRANSVERSE=(), TRANSVERSE_COMPACT=False, MOLECULAR_WARP=0.0, AXIAL_GRAD=()):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver

    from .energy_cute import _exit_uniform_cta
    cached_unit=isinstance(SUTH_POWER,tuple)
    unit_mu=SUTH_POWER[1] if cached_unit else 0.0
    TA = SPLIT_TA
    RN = cute.math.RoundingMode.NEAREST_EVEN
    SOURCE_X, SOURCE_Y, SOURCE_FIELD, SOURCE_PLANE, SOURCE_ROW = SOURCE_PITCH or (1, 1, 1, 1, 1)

    @cute.jit
    def ordinary(x):
        ax = cute.math.abs(x)
        return (ax == cutlass.Float64(0.0)) | ((ax >= cutlass.Float64(2.0 ** -300)) & (ax <= cutlass.Float64(2.0 ** 300)))

    @cute.jit
    def corrected(x, rho, reciprocal):
        # Compensated quotient with rho in [0.5,2] and bounded normal x.
        q = cute.math.mul(x, reciprocal, rounding=RN)
        q = cute.math.fma(cute.math.fma(-q, rho, x), reciprocal, q)
        q = cute.math.fma(cute.math.fma(-q, rho, x), reciprocal, q)
        return cute.math.copysign(q, x)

    @cute.jit
    def encode_primitive(value, component: cutlass.Constexpr):
        if cutlass.const_expr(bool(PRIMITIVE_CENTER)):
            return cutlass.Float32(value-cutlass.Float64(PRIMITIVE_CENTER[component]))
        return value

    @cute.kernel
    def kernel_a(gQ: cute.Tensor, gMask: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor,
                 gKp: cute.Tensor, vol: cutlass.Int32,
                 gamma: cutlass.Float64, gm1: cutlass.Float64, half: cutlass.Float64, muref: cutlass.Float64,
                 snum: cutlass.Float64, tref: cutlass.Float64, sconst: cutlass.Float64, expo: cutlass.Float64,
                 den: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64, zero2: cutlass.Float64):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        if cutlass.const_expr(PRECHECKED):
            if gP[(vol+31)//32+2]==one:
                _exit_uniform_cta()
        n = bx * TA + tid
        active = n < vol
        published_mu=zero
        reference_cell = False
        omit_velocity = False
        matched_transverse = False
        u6,v6,w6=zero,zero,zero
        use_reference = True
        if cutlass.const_expr(REF_SCOUT):
            # The same three probes across all CTAs only decide whether to
            # build a certificate. They can never authorize a shortcut.
            use_reference = False
            for pick in cutlass.range_constexpr(3):
                if cutlass.const_expr(pick == 0):
                    probe = 0 * vol
                elif cutlass.const_expr(pick == 1):
                    probe = vol // 2
                else:
                    probe = vol - 1
                pitch = vol
                if cutlass.const_expr(bool(SOURCE_PITCH)):
                    probe = (probe // (SOURCE_X*SOURCE_Y))*SOURCE_PLANE + ((probe//SOURCE_X)%SOURCE_Y)*SOURCE_ROW + probe%SOURCE_X
                    pitch = SOURCE_FIELD
                use_reference = use_reference | ((gQ[pitch+probe] == cutlass.Float64(REFERENCE[1]))
                                               & (gQ[2*pitch+probe] == cutlass.Float64(REFERENCE[2])))
        x, y = tid, bx
        if cutlass.const_expr(ROW_TILES):
            x = bx * 32 + tid % 32
            y = by * (TA // 32) + tid // 32
            n = (bz * SOURCE_Y + y) * SOURCE_X + x
            active = (x < SOURCE_X) & (y < SOURCE_Y)
        qi, field_pitch = n, vol
        rho,q1,q2,q3,q4=one,zero,zero,zero,zero
        if active:
            if cutlass.const_expr(bool(SOURCE_PITCH)):
                if cutlass.const_expr(ROW_TILES):
                    qi = bz * SOURCE_PLANE + y * SOURCE_ROW + x
                else:
                    qi = (n // (SOURCE_X * SOURCE_Y)) * SOURCE_PLANE + ((n // SOURCE_X) % SOURCE_Y) * SOURCE_ROW + n % SOURCE_X
                field_pitch = SOURCE_FIELD
            rho = gQ[qi]
            q1 = gQ[field_pitch + qi]
            q2 = gQ[2 * field_pitch + qi]
            q3 = gQ[3 * field_pitch + qi]
            q4 = gQ[4 * field_pitch + qi]
        hot=False
        all_reference=False
        if cutlass.const_expr(FIELD_HISTORY):
            same=active & use_reference
            history_components=(rho,q1,q2,q3,q4)
            for component in cutlass.range_constexpr(5):
                history_value=history_components[component]
                history_expected=cutlass.Float64(REFERENCE[component])
                same=same & (history_value==history_expected)
                if cutlass.const_expr(REFERENCE[component]==0.0):
                    same=same & (cute.math.copysign(one,history_value)==cute.math.copysign(one,history_expected))
            all_reference=_warp_ballot(same | (not active))==-1
            if active:
                head=5*vol+n//32
                if all_reference:
                    saved_mu=gF[head]
                    if saved_mu==saved_mu:
                        hot=True
                        reference_cell=True
                        if cutlass.const_expr(MASK):
                            mval=zero
                            if gMask[n]!=0:
                                mval=one
                            saved_mu=saved_mu*mval
                        gMu[n]=saved_mu
                        if cutlass.const_expr(FIELD_HISTORY==2):
                            if tid%32==0:
                                cute.arch.atomic_add(gF.iterator+5*vol+(vol+31)//32,one,sem="relaxed",scope="gpu")
                elif tid%32==0:
                    gF[head]=cutlass.Float64(float('nan'))
        if active and not hot:
            if cutlass.const_expr(PRIMITIVE_DIV):
                unit = rho == one
                reciprocal = one
                u6, v6, w6 = q1, q2, q3
                reusable = (rho >= cutlass.Float64(0.5)) & (rho <= cutlass.Float64(2.0))
                if cutlass.const_expr(PRIMITIVE_DIV >= 2):
                    reusable = reusable & ordinary(q1) & ordinary(q2) & ordinary(q3)
                if not unit:
                    if cutlass.const_expr(PRIMITIVE_DIV >= 2):
                        if reusable:
                            reciprocal = one / rho
                            u6 = corrected(q1, rho, reciprocal)
                            v6 = corrected(q2, rho, reciprocal)
                            w6 = corrected(q3, rho, reciprocal)
                        else:
                            u6 = q1 / rho
                            v6 = q2 / rho
                            w6 = q3 / rho
                    else:
                        u6 = q1 / rho
                        v6 = q2 / rho
                        w6 = q3 / rho
            elif cutlass.const_expr(GUARD):
                # A +-0 momentum component (an axial free stream) sends q / rho to the FP64 division slow path:
                # divide a substituted one and select the numerator back (+-0 / rho == +-0 for rho > 0), keyed
                # on the separately passed zero2 so that LLVM cannot fold the select into the division again.
                u6 = (one if q1 == zero else q1) / rho
                u6 = q1 if q1 == zero2 else u6
                v6 = (one if q2 == zero else q2) / rho
                v6 = q2 if q2 == zero2 else v6
                w6 = (one if q3 == zero else q3) / rho
                w6 = q3 if q3 == zero2 else w6
            else:
                u6 = q1 / rho
                v6 = q2 / rho
                w6 = q3 / rho
            if cutlass.const_expr(bool(SOURCE_PITCH)):
                # The lean kernel never writes kappa. Its output pointer now
                # receives the dense tile that the gradient and flux kernels read.
                gKp[n] = rho
                gKp[vol + n] = q1
                gKp[2 * vol + n] = q2
                gKp[3 * vol + n] = q3
                gKp[4 * vol + n] = q4
            p = gm1 * (q4 - half * ((q1 * u6 + q2 * v6) + q3 * w6))
            if cutlass.const_expr(PRIMITIVE_DIV):
                scaled = cute.math.mul(gamma, p, rounding=RN)
                temp = scaled
                if not unit:
                    if cutlass.const_expr(PRIMITIVE_DIV >= 2):
                        if reusable & ordinary(scaled):
                            temp = corrected(scaled, rho, reciprocal)
                        else:
                            temp = scaled / rho
                    else:
                        temp = scaled / rho
            else:
                temp = gamma * p / rho
            if cutlass.const_expr(bool(REFERENCE)):
                if use_reference:
                    reference_cell = cute.math.abs(temp) < cutlass.Float64(2.0 ** 100)
                    components = (rho,q1,q2,q3,q4)
                    for i in cutlass.range_constexpr(5):
                        value = components[i]
                        expected = cutlass.Float64(REFERENCE[i])
                        reference_cell = reference_cell & (value == expected)
                        if cutlass.const_expr(REFERENCE[i] == 0.0):
                            reference_cell = reference_cell & (cute.math.copysign(one, value) == cute.math.copysign(one, expected))
            if cutlass.const_expr(SUTH and cached_unit):
                mu=cutlass.Float64(unit_mu)
                if temp!=one:
                    mu=muref*cute.math.pow(temp,expo)*snum/(tref*temp+sconst)
            elif cutlass.const_expr(SUTH):
                if cutlass.const_expr(SUTH_POWER == 1):
                    power = one
                    if temp != one:
                        power = cute.math.pow(temp, expo)
                elif cutlass.const_expr(SUTH_POWER == 2):
                    # On this interval the root, product and their exact real
                    # value are positive normals. The power differs only by FP64
                    # rounding. Preserve libdevice for signed zero, exceptions
                    # and inputs near overflow/underflow.
                    power = zero
                    if (temp >= cutlass.Float64(2.0**-250)) & (temp <= cutlass.Float64(2.0**250)):
                        power = cute.math.mul(temp, cute.math.sqrt(temp), rounding=RN)
                    else:
                        power = cute.math.pow(temp, expo)
                else:
                    power = cute.math.pow(temp, expo)
                mu = muref * power * snum / (tref * temp + sconst)
            else:
                mu = temp * zero + muref
            if cutlass.const_expr(FIELD_HISTORY):
                if all_reference and tid%32==0:
                    gF[5*vol+n//32]=mu
            if cutlass.const_expr(MASK):
                mval = zero
                if gMask[n] != 0:
                    mval = one
                mu = mu * mval
            if cutlass.const_expr(bool(REFERENCE)):
                reference_cell = reference_cell & ((mu == zero) | ((mu>cutlass.Float64(2.0**-250))
                                                   & (mu<cutlass.Float64(2.0**100))))
            if cutlass.const_expr(bool(TRANSVERSE)):
                # Finite q1/q2 divided by +1 reproduce both signs of zero and all subnormals exactly.
                matched_transverse=((rho==one) & (q3==cutlass.Float64(TRANSVERSE[0]))
                    & (q4==cutlass.Float64(TRANSVERSE[1])) & (temp==one) & (u6==q1) & (v6==q2))
                if cutlass.const_expr(len(TRANSVERSE)>=3):
                    kinetic=half*((u6*u6+v6*v6)+w6*w6)
                    matched_transverse=matched_transverse & (kinetic==cutlass.Float64(TRANSVERSE[2]))
                if cutlass.const_expr(len(TRANSVERSE)==5):
                    limit=cutlass.Float64(TRANSVERSE[3])
                    matched_transverse=matched_transverse & (cute.math.abs(q1)<limit) & (cute.math.abs(q2)<limit)
            if cutlass.const_expr(UNIT_VELOCITY):
                limit=cutlass.Float64(2.0**100)
                omit_velocity=(rho==one) & (cute.math.abs(q1)<limit) & (cute.math.abs(q2)<limit) & (cute.math.abs(q3)<limit)
                if cutlass.const_expr(UNIT_VELOCITY==1):
                    if not omit_velocity:
                        gF[n]=u6
                        gF[vol+n]=v6
                        gF[2*vol+n]=w6
            elif cutlass.const_expr(not TRANSVERSE_COMPACT):
                gF[n] = encode_primitive(u6,0)
                gF[vol + n] = encode_primitive(v6,1)
                gF[2 * vol + n] = encode_primitive(w6,2)
            if cutlass.const_expr(not LEAN):
                gF[3 * vol + n] = half * ((u6 * u6 + v6 * v6) + w6 * w6)
            gF[4 * vol + n] = encode_primitive(temp,4)
            if cutlass.const_expr(not OMIT_PRESSURE):
                gP[n] = p
            if cutlass.const_expr(bool(MOLECULAR_WARP)):
                published_mu=mu
            else:
                gMu[n] = mu
            if cutlass.const_expr(not LEAN):
                kq = (one if mu == zero else mu) / den
                gKp[n] = mu if mu == zero2 else kq
        if cutlass.const_expr(bool(MOLECULAR_WARP)):
            all_unit_mu=_warp_ballot((published_mu==cutlass.Float64(MOLECULAR_WARP)) | (not active))==-1
            if active:
                if not all_unit_mu:
                    gMu[n]=published_mu
                if tid%32==0:
                    gF[3*vol+n//32]=cutlass.Float64(all_unit_mu)
        if cutlass.const_expr(bool(TRANSVERSE)):
            all_matched=_warp_ballot(matched_transverse | (not active))==-1
            if cutlass.const_expr(TRANSVERSE_COMPACT):
                if active and not all_matched:
                    gF[n],gF[vol+n],gF[2*vol+n]=u6,v6,w6
                if tid%32==0 and n<vol:
                    address=gF.iterator.toint()
                    if all_matched:
                        address=(gQ.iterator+vol).toint()
                    addresses=cute.recast_tensor(gKp,cutlass.Int64)
                    addresses[vol//2+n//32]=address
            if tid%32==0 and n<vol:
                gF[3*vol+n//32]=cutlass.Float64(all_matched)
        if cutlass.const_expr(bool(AXIAL_GRAD)):
            axial_bits=_warp_ballot((w6==cutlass.Float64(AXIAL_GRAD[0])) & active)
            if active and tid%32==0:
                cute.recast_tensor(gF,cutlass.Int32)[7*cutlass.Int64(vol)+n//32]=axial_bits
            if cutlass.const_expr(AXIAL_GRAD[1]):
                if bx==0 and tid==0:
                    gF[3*vol+vol//3]=zero
        if cutlass.const_expr(UNIT_VELOCITY==1):
            units=_warp_ballot(omit_velocity)
            if tid%32==0 and n<vol:
                gKp[vol//2+n//32]=cutlass.Float64(units)
        elif cutlass.const_expr(UNIT_VELOCITY==2):
            use_momenta=_warp_ballot(omit_velocity | (not active))==-1
            if active and not use_momenta:
                gF[n]=u6
                gF[vol+n]=v6
                gF[2*vol+n]=w6
            if tid%32==0 and n<vol:
                address=gF.iterator.toint()
                if use_momenta:
                    address=(gQ.iterator+vol).toint()
                # No integer address passes through floating-point arithmetic.
                addresses=cute.recast_tensor(gKp,cutlass.Int64)
                addresses[vol//2+n//32]=address
        if cutlass.const_expr(bool(REFERENCE)):
            word = _warp_ballot(reference_cell)
            if tid % 32 == 0 and n < vol:
                # The omitted pressure pointer carries the lean kappa scratch
                # to the gradient kernel, one exact signed word per warp.
                gP[n // 32] = cutlass.Float64(word)
            if bx == 0 and tid == 0:
                gP[(vol+31)//32] = zero
                if cutlass.const_expr(REF_SCOUT):
                    gP[(vol+31)//32+1] = one if use_reference else zero

    @cute.jit
    def launcher_a(gQ: cute.Tensor, gMask: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor,
                   gKp: cute.Tensor, vol: cutlass.Int32, g0: cutlass.Int32,
                   gamma: cutlass.Float64, gm1: cutlass.Float64, half: cutlass.Float64, muref: cutlass.Float64,
                   snum: cutlass.Float64, tref: cutlass.Float64, sconst: cutlass.Float64, expo: cutlass.Float64,
                   den: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64, zero2: cutlass.Float64,
                   stream: cuda_driver.CUstream):
        grid = [g0, 1, 1]
        if cutlass.const_expr(ROW_TILES):
            grid = [(SOURCE_X + 31) // 32, (SOURCE_Y + TA // 32 - 1) // (TA // 32), vol // (SOURCE_X * SOURCE_Y)]
        kernel_a(gQ, gMask, gF, gP, gMu, gKp, vol, gamma, gm1, half, muref, snum, tref, sconst, expo, den, zero,
                 one, zero2).launch(grid=grid, block=[TA, 1, 1], stream=stream)

    if PRECHECKED:
        launcher_a._pcc_reference_gate=('prepare_A',3)
    return launcher_a


# Symmetric strain layout of strain=True: S_ij = G_ij + G_ji (i <= j); IEEE addition is commutative, so S_iD is
# bit-identical to the G_iD + G_Di the energy kernels form, and S_ii = G_ii + G_ii.
STRAIN_INDEX = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}
STRAIN_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _build_gradient(PX, PY, PZ, GLOBAL_Z, MESH, STRAIN=False, ASYNCB=False, INC=False, TILE=None, ZQ=False,
                    LES=0, LEAN=False, DYADIC=(0, 0, 0), WALE_ZERO=False, STRESS=False, REF_PROOF=False,
                    PACKED_REF=False, SKIP_REF=0, REF_SCOUT=False, TILE_REF=False, UNIT_VELOCITY=False, COMPACT_FIELDS=False, BLOCK_CERT=False, STRESS_HISTORY=0, WALE_ROUNDOUT=False, WALE_MIXED=0, MOLECULAR_WARP=0.0, EFFECTIVE_MU=0.0, AXIAL_GRAD=(), TINY_WALE=0, STRESS_FOOTPRINT=()):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver

    if WALE_MIXED:
        from .wale_mixed import build as build_wale_mixed
        mixed_invariant=build_wale_mixed(WALE_MIXED in (2,4))
    if TINY_WALE:
        from .wale_tiny import build as build_tiny_wale
        tiny_invariant = build_tiny_wale()
    TX, TY, ZC = TILE if TILE else (SPLIT_TX, SPLIT_TY, SPLIT_ZC)
    INC = INC and STRAIN and not STRESS
    if COMPACT_FIELDS:
        assert STRESS and LEAN and not UNIT_VELOCITY and not REF_PROOF
    if AXIAL_GRAD:
        assert ASYNCB and not ZQ and not UNIT_VELOCITY and not COMPACT_FIELDS and not REF_PROOF
        from .axial_gradient import build as build_axial_support
        covers_axial=build_axial_support(TX,TY,ZC,len(AXIAL_GRAD)>2 and AXIAL_GRAD[2])
    ZQ = ZQ and ASYNCB
    T = TX * TY
    RX = TX + 2 * R
    NREG = RX * (TY + 2 * R)
    NSTAGE = (NREG + T - 1) // T
    PIPE = SPLIT_PIPE
    RN = cute.math.RoundingMode.NEAREST_EVEN
    from .energy_cute import _cta_all, _exit_uniform_cta
    CLIP_REF = SKIP_REF in (3,4)

    from .unit_density_velocity import build_lookup
    lookup_velocity=build_lookup(UNIT_VELOCITY)
    if UNIT_VELOCITY==1:
        from .unit_density_velocity import build_source
        velocity_source=build_source()

    @cute.jit
    def metric_quotient(a, h, zero, one, zero2, mode: cutlass.Constexpr):
        if cutlass.const_expr(mode == 1):
            return cute.math.mul(a, -h, rounding=RN)
        elif cutlass.const_expr(mode == 2):
            quotient = a
            if h < zero:
                quotient = cute.math.mul(a, -h, rounding=RN)
            else:
                divided = (one if a == zero else a) / h
                quotient = a if a == zero2 else divided
            return quotient
        else:
            divided = (one if a == zero else a) / h
            return a if a == zero2 else divided

    @cute.kernel
    def kernel_b(gF: cute.Tensor, gHx: cute.Tensor, gHy: cute.Tensor, gHz: cute.Tensor, gG: cute.Tensor,
                 gDv: cute.Tensor, gQ: cute.Tensor, gMu: cute.Tensor, gKap: cute.Tensor, gWx: cute.Tensor,
                 gWy: cute.Tensor, gWz: cute.Tensor,
                 Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32,
                 c1: cutlass.Float64, c2: cutlass.Float64, c3: cutlass.Float64, p_hx: cutlass.Float64,
                 p_hy: cutlass.Float64, p_hz: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64,
                 zero2: cutlass.Float64, c_les: cutlass.Float64, c_half: cutlass.Float64, c_two: cutlass.Float64,
                 c_three: cutlass.Float64, c_den: cutlass.Float64, p_wx: cutlass.Float64, p_wy: cutlass.Float64,
                 p_wz: cutlass.Float64):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        smem = SmemAllocator()
        sV = smem.allocate_tensor(gF.element_type, cute.make_layout(2 * 3 * NREG), byte_alignment=16)
        if cutlass.const_expr(ASYNCB):
            cpa = cute.make_copy_atom(cpasync.CopyG2SOp(), gF.element_type, num_bits_per_copy=32 if cutlass.const_expr(COMPACT_FIELDS) else 64)
            cpl = cute.make_layout(1)
        if cutlass.const_expr(ZQ):
            # Ring [slot][field][thread]: plane z + d of step k = z - z0 sits in slot (k + 3 + d) & 7.
            sQ = smem.allocate_tensor(gF.element_type, cute.make_layout(8 * 3 * T), byte_alignment=16)

        plane = Y * X
        vol = Z * plane
        if cutlass.const_expr(UNIT_VELOCITY==1):
            velocities=velocity_source(gQ,gF,gKap,vol,8)
        else:
            velocities=gF

        if cutlass.const_expr(BLOCK_CERT):
            map_x=(X+TX-1)//TX
            map_y=(Y+TY-1)//TY
            map_slot=vol-map_x*map_y*((Z+ZC-1)//ZC)+(bz*map_y+by)*map_x+bx
            block_good=tid>=0

        if cutlass.const_expr(TILE_REF):
            if gKap[(vol+31)//32+2] == cutlass.Float64(1.0):
                # All consumers are the private three-direction fused operator.
                # The PML still reads velocities written by A and the live Q.
                _exit_uniform_cta()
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
        if cutlass.const_expr(LES and MESH):
            # LES filter width Delta^2 = wx * wy * wz with w = h^(2/3) (sgs.width_factors, same device values).
            wx = gWx[xc]
            wy = gWy[yc]
        elif cutlass.const_expr(LES):
            wx = p_wx
            wy = p_wy
        # x / y rim masks (frozen outer three cells unless periodic).
        okx = x >= 0
        if cutlass.const_expr(not PX):
            okx = (x >= 3) & (x < X - 3)
        oky = y >= 0
        if cutlass.const_expr(not PY):
            oky = (y >= 3) & (y < Y - 3)
        own = (x < X) & (y < Y)
        use_reference = True
        if cutlass.const_expr(REF_SCOUT):
            use_reference = gKap[(vol+31)//32+1] == one

        if cutlass.const_expr(SKIP_REF):
            # The velocity gradient reads a radius-three stencil in each
            # axis. A fully internal box with ordinary metrics and identical
            # primitive states has zero gradients and zero WALE viscosity.
            # Include all neighboring Q words, even the unused word suffix.
            xlo, xhi = x0-3, x0+TX+3
            ylo, yhi = y0-3, y0+TY+3
            zlo, zhi = z0-3, z1+3
            if cutlass.const_expr(CLIP_REF and not PX):
                xlo, xhi = max(0,xlo), min(X,xhi)
            if cutlass.const_expr(CLIP_REF and not PY):
                ylo, yhi = max(0,ylo), min(Y,yhi)
            if cutlass.const_expr(CLIP_REF and not PZ):
                zlo, zhi = max(0,zlo), min(Z,zhi)
            # Frozen edge gradients never consume an off-grid value. Wrapped
            # periodic supports fall back to the ordinary operator at a seam.
            interior = (xlo>=0) & (xhi<=X) & (ylo>=0) & (yhi<=Y) & (zlo>=0) & (zhi<=Z)
            head = (z0*Y+y0)*X+x0
            head_word = cutlass.Int32(gKap[head//32])
            eligible = head_word == -1
            if cutlass.const_expr(CLIP_REF):
                eligible = ((head_word >> (head%32)) & 1) != 0
            if use_reference and interior and eligible:
                low = cutlass.Float64(2.0**-250)
                high = cutlass.Float64(2.0**100)
                good = (cute.math.abs(hx)>low) & (cute.math.abs(hx)<high) & (cute.math.abs(hy)>low) & (cute.math.abs(hy)<high)
                if cutlass.const_expr(MESH):
                    if tid < ZC and z0+tid < z1:
                        hz_ref = cute.math.abs(gHz[z0+tid])
                        good = good & (hz_ref>low) & (hz_ref<high)
                else:
                    good = good & (p_hz>low) & (p_hz<high)
                for j in cutlass.range_constexpr((((TX+68)//32)*(TY+6)*(ZC+6) + T-1)//T):
                    flat = tid + j*T
                    unit = flat % ((TX+68)//32)
                    ry = (flat // ((TX+68)//32)) % (TY+6)
                    rz = flat // (((TX+68)//32)*(TY+6))
                    if rz < zhi-zlo and ry < yhi-ylo:
                        first = ((zlo+rz)*Y + ylo+ry)*X + xlo
                        ward = first//32 + unit
                        last = first+xhi-xlo-1
                        if ward <= last//32:
                            qbits = cutlass.Int32(gKap[ward])
                            word_ok = qbits == -1
                            if cutlass.const_expr(CLIP_REF):
                                needed = cutlass.Int32(-1)
                                if ward == first//32:
                                    needed = needed & (cutlass.Int32(-1) << (first%32))
                                if ward == last//32:
                                    needed = needed & ~(cutlass.Int32(-2) << (last%32))
                                word_ok = (qbits & needed) == needed
                            good = good & word_ok
                if _cta_all(good):
                    if cutlass.const_expr(STRESS_HISTORY):
                        group=(bz*map_y+by)*map_x+bx
                        if gG[6*vol+group]==gG.element_type(1.):
                            # The previous writer proved and filled these exact +0
                            # stress words. Prepare A already published molecular mu.
                            if tid==0:
                                gKap[map_slot]=one
                                if cutlass.const_expr(STRESS_HISTORY==2):
                                    groups=map_x*map_y*((Z+ZC-1)//ZC)
                                    cute.arch.atomic_add(gG.iterator+6*vol+groups,gG.element_type(1.),sem='relaxed',scope='gpu')
                                if cutlass.const_expr(SKIP_REF in (2,4)):
                                    cute.arch.atomic_add(gKap.iterator+((vol+31)//32),
                                            cutlass.Float64(min(TX,X-x0)*min(TY,Y-y0)*(z1-z0)),sem='relaxed',scope='gpu')
                            _exit_uniform_cta()
                    if cutlass.const_expr(SKIP_REF in (2,4)):
                        if tid == 0:
                            cute.arch.atomic_add(gKap.iterator + ((vol+31)//32),
                                                 cutlass.Float64(min(TX,X-x0)*min(TY,Y-y0)*(z1-z0)),sem='relaxed',scope='gpu')
                    for rz in range(z0,z1):
                        site = (rz*Y + y)*X + x
                        exact_pass = False
                        if own:
                            exact_mu = cute.math.add(gMu[site],zero,rounding=RN)
                            gMu[site] = exact_mu
                            exact_stress = cute.math.mul(exact_mu,zero,rounding=RN)
                            for k in cutlass.range_constexpr(6):
                                gG[k*vol+site] = gG.element_type(exact_stress)
                            exact_pass = (exact_mu == zero) | ((exact_mu>low) & (exact_mu<high))
                        if cutlass.const_expr(BLOCK_CERT):
                            block_good=block_good & ((not own) | exact_pass)
                        elif cutlass.const_expr(PACKED_REF):
                            skip_bits = _warp_ballot(exact_pass)
                            if own and tx % 8 == 0:
                                skip_group = (rz*Y+y)*((X+7)//8) + x//8
                                gF[3*vol+skip_group] = cutlass.Float64((skip_bits >> (tid%32-tid%8))&255)
                        elif own:
                            gF[3*vol+site] = one if exact_pass else zero
                    if cutlass.const_expr(BLOCK_CERT):
                        full=_cta_all(block_good)
                        if tid==0:
                            gKap[map_slot]=one if full else zero
                            if cutlass.const_expr(STRESS_HISTORY):
                                group=(bz*map_y+by)*map_x+bx
                                gG[6*vol+group]=gG.element_type(1. if full else 0.)
                    _exit_uniform_cta()

        if cutlass.const_expr(STRESS_HISTORY):
            if tid==0:
                group=(bz*map_y+by)*map_x+bx
                gG[6*vol+group]=gG.element_type(0.)
        axial_fixed=False
        if cutlass.const_expr(bool(AXIAL_GRAD)):
            axial_fixed=covers_axial(gF,vol,X,Y,Z,x0,y0,z0,z1,tid)
            axial_fixed=axial_fixed & (c1>zero) & (c1<one) & (c2<zero) & (c2>-one) & (c3>zero) & (c3<one)
            if cutlass.const_expr(AXIAL_GRAD[1]):
                if axial_fixed & (tid==0):
                    cute.arch.atomic_add(gF.iterator+3*vol+vol//3,cutlass.Float64(1.),sem='relaxed',scope='gpu')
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
                    _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,bq,8), f * vol + bq, sQ, (m * 3 + f) * T + tid)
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
                pre_u.append(cutlass.Float64(lookup_velocity(gKap,velocities,vol,base,8)[base]))
                pre_v.append(cutlass.Float64(lookup_velocity(gKap,velocities,vol,base,8)[vol + base]))
                input_axial=zero
                if cutlass.const_expr(bool(AXIAL_GRAD)):
                    input_axial=cutlass.Float64(AXIAL_GRAD[0])
                if not axial_fixed:
                    input_axial=cutlass.Float64(lookup_velocity(gKap,velocities,vol,base,8)[2 * vol + base])
                pre_w.append(input_axial)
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
                    _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,sa0,8), sa0, sV, ra0)
                    _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,sa0,8), vol + sa0, sV, NREG + ra0)
                    if axial_fixed:
                        if cutlass.const_expr(bool(AXIAL_GRAD)):
                            sV[2 * NREG + ra0]=cutlass.Float64(AXIAL_GRAD[0])
                    else:
                        _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,sa0,8), 2 * vol + sa0, sV, 2 * NREG + ra0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        elif cutlass.const_expr(PIPE):
            # Prefetch registers of the next plane's halo tile; plane z0 is staged up front.
            pf = cute.make_rmem_tensor(cute.make_layout(3 * NSTAGE), gF.element_type)
            zp0 = z0 * plane
            for k in cutlass.range_constexpr(NSTAGE):
                rp0 = tid + k * T
                if rp0 < NREG:
                    sp0 = zp0 + sidx[k]
                    sV[rp0] = lookup_velocity(gKap,velocities,vol,sp0,8)[sp0]
                    sV[NREG + rp0] = lookup_velocity(gKap,velocities,vol,sp0,8)[vol + sp0]
                    sV[2 * NREG + rp0] = lookup_velocity(gKap,velocities,vol,sp0,8)[2 * vol + sp0]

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
                            _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,san,8), san, sV, nbuf_a + ran)
                            _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,san,8), vol + san, sV, nbuf_a + NREG + ran)
                            if axial_fixed:
                                if cutlass.const_expr(bool(AXIAL_GRAD)):
                                    sV[nbuf_a + 2 * NREG + ran]=cutlass.Float64(AXIAL_GRAD[0])
                            else:
                                _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,san,8), 2 * vol + san, sV, nbuf_a + 2 * NREG + ran)
                    if cutlass.const_expr(ZQ):
                        # Next step's new plane z + 4 into the slot of plane z - 4 (no longer read).
                        bq4 = ((z + 4) % Z) * plane + col
                        sq4 = (z - z0 + 7) & 7
                        for f in cutlass.range_constexpr(3):
                            _cp8(cpa, cpl, lookup_velocity(gKap,velocities,vol,bq4,8), f * vol + bq4, sQ, (sq4 * 3 + f) * T + tid)
                    cute.arch.cp_async_commit_group()
            elif cutlass.const_expr(PIPE):
                cute.arch.sync_threads()
                if z + 1 < z1:
                    zpn = (z + 1) * plane
                    for k in cutlass.range_constexpr(NSTAGE):
                        rpn = tid + k * T
                        if rpn < NREG:
                            spn = zpn + sidx[k]
                            pf[3 * k] = lookup_velocity(gKap,velocities,vol,spn,8)[spn]
                            pf[3 * k + 1] = lookup_velocity(gKap,velocities,vol,spn,8)[vol + spn]
                            pf[3 * k + 2] = lookup_velocity(gKap,velocities,vol,spn,8)[2 * vol + spn]
            if cutlass.const_expr(not ZQ):
                pw = (z + 3) % Z
                base = pw * plane + col
                u6 = cutlass.Float64(lookup_velocity(gKap,velocities,vol,base,8)[base])
                v6 = cutlass.Float64(lookup_velocity(gKap,velocities,vol,base,8)[vol + base])
                input_axial=zero
                if cutlass.const_expr(bool(AXIAL_GRAD)):
                    input_axial=cutlass.Float64(AXIAL_GRAD[0])
                if not axial_fixed:
                    input_axial=cutlass.Float64(lookup_velocity(gKap,velocities,vol,base,8)[2 * vol + base])
                w6 = input_axial
            if cutlass.const_expr(not PIPE and not ASYNCB):
                # Stage the velocity of plane z with its x/y halo.
                zb = z * plane
                for k in cutlass.range_constexpr(NSTAGE):
                    r = tid + k * T
                    if r < NREG:
                        sb = zb + sidx[k]
                        sV[buf + r] = lookup_velocity(gKap,velocities,vol,sb,8)[sb]
                        sV[buf + NREG + r] = lookup_velocity(gKap,velocities,vol,sb,8)[vol + sb]
                        sV[buf + 2 * NREG + r] = lookup_velocity(gKap,velocities,vol,sb,8)[2 * vol + sb]
                cute.arch.sync_threads()
            valid_ref = False
            need_x, need_y, need_z = True, True, True
            if cutlass.const_expr(bool(STRESS_FOOTPRINT)):
                in_z = (z >= STRESS_FOOTPRINT[3]) & (z < STRESS_FOOTPRINT[4])
                need_x = in_z & (y >= STRESS_FOOTPRINT[1])
                need_y = in_z & (x >= STRESS_FOOTPRINT[0])
                need_z = (y >= STRESS_FOOTPRINT[1]) & (y < STRESS_FOOTPRINT[2]) & (x >= STRESS_FOOTPRINT[0])
            if own and (need_x | need_y | need_z):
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
                    zqv = [[cutlass.Float64(sQ[(((kq + 3 + d) & 7) * 3 + f) * T + tid]) for d in (-3, -2, -1, 1, 2, 3)] for f in range(3)]
                for i in cutlass.range_constexpr(3):
                    off = buf + i * NREG + ce
                    gxv,gyv,gzv=zero,zero,zero
                    use_axial=False
                    if cutlass.const_expr(i==2 and bool(AXIAL_GRAD)):
                        use_axial=axial_fixed
                    if use_axial:
                        # All six before/after differences are +0, and the signs of
                        # c1,c2,c3 produce a native +0 sum. Keep metric and rim signs.
                        gxv=zero
                        gyv=zero
                        gzv=zero
                        if okx:
                            gxv=metric_quotient(zero,hx,zero,one,zero2,DYADIC[0])
                        if oky:
                            gyv=metric_quotient(zero,hy,zero,one,zero2,DYADIC[1])
                        if zok:
                            gzv=metric_quotient(zero,hz,zero,one,zero2,DYADIC[2])*zmask
                    else:
                        ax = c1 * (cutlass.Float64(sV[off + 1]) - cutlass.Float64(sV[off - 1]))
                        ax = ax + c2 * (cutlass.Float64(sV[off + 2]) - cutlass.Float64(sV[off - 2]))
                        ax = ax + c3 * (cutlass.Float64(sV[off + 3]) - cutlass.Float64(sV[off - 3]))
                        ax = metric_quotient(ax, hx, zero, one, zero2, DYADIC[0])
                        gxv = zero
                        if okx:
                            gxv = ax
                        ay = c1 * (cutlass.Float64(sV[off + RX]) - cutlass.Float64(sV[off - RX]))
                        ay = ay + c2 * (cutlass.Float64(sV[off + 2 * RX]) - cutlass.Float64(sV[off - 2 * RX]))
                        ay = ay + c3 * (cutlass.Float64(sV[off + 3 * RX]) - cutlass.Float64(sV[off - 3 * RX]))
                        ay = metric_quotient(ay, hy, zero, one, zero2, DYADIC[1])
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
                        az = metric_quotient(az, hz, zero, one, zero2, DYADIC[2])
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
                        if cutlass.const_expr(LES):
                            gfull.append((gxv, gyv, gzv))
                    if cutlass.const_expr(i == 0):
                        diag.append(gxv)
                    elif cutlass.const_expr(i == 1):
                        diag.append(gyv)
                    else:
                        diag.append(gzv)
                divergence = (diag[0] + diag[1]) + diag[2]
                if cutlass.const_expr(not STRESS):
                    gDv[cb] = divergence
                if cutlass.const_expr(STRAIN and not INC and not STRESS):
                    for k_ in cutlass.range_constexpr(6):
                        si_, sj_ = STRAIN_PAIRS[k_]
                        gG[k_ * vol + cb] = gfull[si_][sj_] + gfull[sj_][si_]
                if cutlass.const_expr(LES):
                    if cutlass.const_expr(bool(MOLECULAR_WARP)):
                        molecular_word=cutlass.Float64(MOLECULAR_WARP)
                        if gF[3*vol+cb//32]!=cutlass.Float64(1.):
                            molecular_word=gMu[cb]
                    # Explicit LES (core3d/sgs.py, same expressions and association): mu += rho nu_t where mu > 0
                    # (mu == +0 exactly in the absorbing layers: masked like the molecular viscosity), and
                    # kappa = mu_eff / den unless the lean prepare leaves kappa to the energy kernels (letter A).
                    g_ = gfull
                    if cutlass.const_expr(MESH):
                        wz = gWz[z]
                    else:
                        wz = p_wz
                    delta2 = (wx * wy) * wz
                    cc = c_les * c_les
                    nu_t = zero
                    if cutlass.const_expr(LES == 1):
                        q00 = g_[0][0] + g_[0][0]
                        q11 = g_[1][1] + g_[1][1]
                        q22 = g_[2][2] + g_[2][2]
                        q01 = g_[0][1] + g_[1][0]
                        q02 = g_[0][2] + g_[2][0]
                        q12 = g_[1][2] + g_[2][1]
                        two_ss = c_half * (((q00 * q00 + q11 * q11) + q22 * q22)
                                           + c_two * ((q01 * q01 + q02 * q02) + q12 * q12))
                        nu_t = (cc * delta2) * cute.math.sqrt(two_ss)
                    elif cutlass.const_expr(LES == 2):
                        evaluate_wale = True
                        if cutlass.const_expr(WALE_ZERO):
                            # Both certificates produce exactly +0 turbulent viscosity. A NaN
                            # gradient compares unequal to zero and retains the original path.
                            nonzero = g_[0][0] != zero
                            for component in cutlass.range_constexpr(1, 9):
                                nonzero = nonzero | (g_[component // 3][component % 3] != zero)
                            if cutlass.const_expr(bool(MOLECULAR_WARP)):
                                evaluate_wale=(molecular_word!=zero) & nonzero
                            else:
                                evaluate_wale = (gMu[cb] != zero) & nonzero
                        if cutlass.const_expr(WALE_ROUNDOUT):
                            # A bounded proof that rho*nu_t is below the rounding interval of positive mu.
                            # Limiting the operands also keeps the fallback WALE tensor products finite.
                            norm=cutlass.Float64(2.0**-100)
                            for component in cutlass.range_constexpr(9):
                                norm=norm+cute.math.abs(g_[component//3][component%3])
                            density=gQ[cb]
                            molecular=gMu[cb]
                            scale=cc*delta2
                            lo=cutlass.Float64(2.0**-100)
                            hi=cutlass.Float64(2.0**70)
                            ordinary=((norm<hi) & (molecular>lo) & (molecular<hi) &
                                      (density>lo) & (density<hi) & (scale>lo) & (scale<hi))
                            hidden=ordinary & ((density*scale)*norm < molecular*cutlass.Float64(2.0**-62))
                            if hidden | (molecular==zero):
                                evaluate_wale=False
                        if cutlass.const_expr(WALE_MIXED):
                            if evaluate_wale:
                                mixed_good,mixed_value=mixed_invariant(g_)
                                if mixed_good:
                                    nu_t=(cc*delta2)*mixed_value
                                    evaluate_wale=False
                                    if cutlass.const_expr(WALE_MIXED in (3,4)):
                                        cute.arch.atomic_add(gF.iterator+3*vol,cutlass.Float64(1.),sem='relaxed',scope='gpu')
                        if cutlass.const_expr(TINY_WALE):
                            if evaluate_wale:
                                if tiny_invariant(g_, cc * delta2):
                                    evaluate_wale = False
                                    if cutlass.const_expr(TINY_WALE == 2):
                                        cute.arch.atomic_add(gF.iterator+3*vol, cutlass.Float64(1.), sem='relaxed', scope='gpu')
                        if evaluate_wale:
                            a01 = c_half * (g_[0][1] + g_[1][0])
                            a02 = c_half * (g_[0][2] + g_[2][0])
                            a12 = c_half * (g_[1][2] + g_[2][1])
                            ss = ((g_[0][0] * g_[0][0] + g_[1][1] * g_[1][1]) + g_[2][2] * g_[2][2]) \
                                + c_two * ((a01 * a01 + a02 * a02) + a12 * a12)
                            g2 = [[(g_[i_][0] * g_[0][j_] + g_[i_][1] * g_[1][j_]) + g_[i_][2] * g_[2][j_]
                                   for j_ in range(3)] for i_ in range(3)]
                            tr = ((g2[0][0] + g2[1][1]) + g2[2][2]) / c_three
                            d00 = g2[0][0] - tr
                            d11 = g2[1][1] - tr
                            d22 = g2[2][2] - tr
                            d01 = c_half * (g2[0][1] + g2[1][0])
                            d02 = c_half * (g2[0][2] + g2[2][0])
                            d12 = c_half * (g2[1][2] + g2[2][1])
                            sdsd = ((d00 * d00 + d11 * d11) + d22 * d22) + c_two * ((d01 * d01 + d02 * d02) + d12 * d12)
                            rsd = cute.math.sqrt(sdsd)
                            numer = sdsd * rsd
                            denom = (ss * ss) * cute.math.sqrt(ss) + sdsd * cute.math.sqrt(rsd)
                            if denom > zero:
                                nu_t = (cc * delta2) * (numer / denom)
                    else:
                        hx2 = hx * hx
                        hy2 = hy * hy
                        hz2 = hz * hz
                        b_ = [[(hx2 * (g_[i_][0] * g_[j_][0]) + hy2 * (g_[i_][1] * g_[j_][1]))
                               + hz2 * (g_[i_][2] * g_[j_][2]) for j_ in range(3)] for i_ in range(3)]
                        bb = ((b_[0][0] * b_[1][1] - b_[0][1] * b_[0][1]) + (b_[0][0] * b_[2][2] - b_[0][2] * b_[0][2])) \
                            + (b_[1][1] * b_[2][2] - b_[1][2] * b_[1][2])
                        aa = (((g_[0][0] * g_[0][0] + g_[0][1] * g_[0][1]) + g_[0][2] * g_[0][2])
                              + ((g_[1][0] * g_[1][0] + g_[1][1] * g_[1][1]) + g_[1][2] * g_[1][2])) \
                            + ((g_[2][0] * g_[2][0] + g_[2][1] * g_[2][1]) + g_[2][2] * g_[2][2])
                        if (aa > zero) & (bb > zero):
                            nu_t = c_les * cute.math.sqrt(bb / aa)
                    if cutlass.const_expr(bool(MOLECULAR_WARP)):
                        mu_m=molecular_word
                    else:
                        mu_m = gMu[cb]
                    mu_t = gQ[cb] * nu_t
                    if mu_m == zero:
                        mu_t = zero
                    mu_e = mu_m + mu_t
                    gMu[cb] = mu_e
                    if cutlass.const_expr(bool(EFFECTIVE_MU)):
                        hint=cutlass.Uint8(0)
                        if mu_e==cutlass.Float64(EFFECTIVE_MU):
                            hint=cutlass.Uint8(1)
                        elif (mu_e==zero) & (cute.math.copysign(cutlass.Float64(1.),mu_e)>zero):
                            hint=cutlass.Uint8(2)
                        # The last vol bytes of the omitted K field are disjoint
                        # from every input molecular warp flag in its first words.
                        metadata=cute.recast_tensor(gF,cutlass.Uint8)
                        metadata[31*cutlass.Int64(vol)+cb]=hint
                    if cutlass.const_expr(not LEAN):
                        gKap[cb] = mu_e / c_den
                if cutlass.const_expr(STRESS):
                    if cutlass.const_expr(LES):
                        viscosity = mu_e
                    else:
                        viscosity = gMu[cb]
                    two_thirds = cutlass.Float64(2.0 / 3.0)
                    dd = cute.math.mul(two_thirds, divergence, rounding=RN)
                    if cutlass.const_expr(REF_PROOF):
                        # A constant state along one line can still have
                        # nonzero transverse stress. Test the six actual
                        # stresses after their ordinary FP64 evaluation.
                        matches = False
                        if use_reference:
                            mask = cutlass.Int32(gKap[cb // 32])
                            matches = ((mask >> (cb % 32)) & 1) != 0
                            matches = matches & ((viscosity == zero) | ((viscosity > cutlass.Float64(2.0 ** -250))
                                                     & (viscosity < cutlass.Float64(2.0 ** 100))))
                    for k_ in cutlass.range_constexpr(6):
                        i_, j_ = STRAIN_PAIRS[k_]
                        ss = cute.math.add(gfull[i_][j_], gfull[j_][i_], rounding=RN)
                        if cutlass.const_expr(i_ == j_):
                            corrected = ss - dd
                        else:
                            corrected = cute.math.fma(-dd, zero, ss)
                        value = cute.math.mul(viscosity, corrected, rounding=RN)
                        # A diagonal stress belongs to one ordered pencil. An
                        # off-diagonal entry is shared by the two corresponding pencils.
                        keep = (need_x, need_y, need_z)
                        if keep[i_] | keep[j_]:
                            gG[k_ * vol + cb] = gG.element_type(value)
                        if cutlass.const_expr(REF_PROOF):
                            if use_reference:
                                matches = matches & (value == zero)
                    if cutlass.const_expr(REF_PROOF):
                        if cutlass.const_expr(PACKED_REF):
                            valid_ref = matches
                        elif use_reference:
                            gF[3 * vol + cb] = one if matches else zero
            if cutlass.const_expr(BLOCK_CERT):
                block_good=block_good & ((not own) | (use_reference & valid_ref))
            elif cutlass.const_expr(PACKED_REF):
                if use_reference:
                    bits = _warp_ballot(valid_ref)
                    if own and tx % 8 == 0:
                        group = (z * Y + y) * ((X+7)//8) + x//8
                        gF[3 * vol + group] = cutlass.Float64((bits >> (tid%32 - tid%8)) & 255)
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

        if cutlass.const_expr(BLOCK_CERT):
            full=_cta_all(block_good)
            if tid==0:
                gKap[map_slot]=one if full else zero

    @cute.jit
    def launcher_b(gF: cute.Tensor, gHx: cute.Tensor, gHy: cute.Tensor, gHz: cute.Tensor, gG: cute.Tensor,
                   gDv: cute.Tensor, gQ: cute.Tensor, gMu: cute.Tensor, gKap: cute.Tensor, gWx: cute.Tensor,
                   gWy: cute.Tensor, gWz: cute.Tensor,
                   Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, gz_first: cutlass.Int32,
                   gnz: cutlass.Int32, g0: cutlass.Int32, g1: cutlass.Int32, g2: cutlass.Int32,
                   c1: cutlass.Float64, c2: cutlass.Float64, c3: cutlass.Float64, p_hx: cutlass.Float64,
                   p_hy: cutlass.Float64, p_hz: cutlass.Float64, zero: cutlass.Float64, one: cutlass.Float64,
                   zero2: cutlass.Float64, c_les: cutlass.Float64, c_half: cutlass.Float64, c_two: cutlass.Float64,
                   c_three: cutlass.Float64, c_den: cutlass.Float64, p_wx: cutlass.Float64, p_wy: cutlass.Float64,
                   p_wz: cutlass.Float64, stream: cuda_driver.CUstream):
        kernel_b(gF, gHx, gHy, gHz, gG, gDv, gQ, gMu, gKap, gWx, gWy, gWz, Z, Y, X, gz_first, gnz, c1, c2, c3,
                 p_hx, p_hy, p_hz, zero, one, zero2, c_les, c_half, c_two, c_three, c_den, p_wx, p_wy,
                 p_wz).launch(grid=[g0, g1, g2], block=[T, 1, 1], stream=stream)

    if TILE_REF:
        launcher_b._pcc_reference_gate=('prepare_B',8)
    return launcher_b


_DYADIC_METRICS = {}
_LES_WIDTHS = {}


def _mesh_width_factors(hs):
    """h^(2/3) for the fixed directional metrics, retaining rounding and stream dependencies."""
    if torch.cuda.is_current_stream_capturing():
        # A capture owns its new tensors. It must not publish them to other graphs
        # or wait on a cache event recorded on a noncaptured stream.
        return tuple(h ** (2.0 / 3.0) for h in hs)
    stream = torch.cuda.current_stream(hs[0].device)
    widths = []
    for h in hs:
        try:
            version = h._version
        except RuntimeError:
            # Inference tensors expose no version counter to detect an external in-place update.
            widths.append(h ** (2.0 / 3.0))
            continue
        key = (h.device, h.data_ptr(), h.numel())
        cached = _LES_WIDTHS.get(key)
        if cached is None or cached[1] != version:
            value = h ** (2.0 / 3.0)
            ready = torch.cuda.Event()
            ready.record(stream)
            if len(_LES_WIDTHS) >= 512:
                _LES_WIDTHS.clear()
            cached = _LES_WIDTHS[key] = (h, version, value, stream, ready)
        elif stream != cached[3]:
            stream.wait_event(cached[4])
        widths.append(cached[2])
    return tuple(widths)


def _tag_dyadic_metrics(values):
    """Store -1/h only for a positive, normal binary power whose reciprocal is also normal."""
    import numpy as np
    mantissa, exponent = np.frexp(values)
    dyadic = (mantissa == 0.5) & (exponent >= -1021) & (exponent <= 1023)
    if not dyadic.any():
        return 0, values
    tagged = values.copy()
    tagged[dyadic] = -1.0 / values[dyadic]
    return (1 if dyadic.all() else 2), tagged


def _dyadic_metrics(hs):
    """Mark dyadic entries from the actual metric, respecting mutations and stream order."""
    cuda = hs[0].is_cuda
    if cuda and torch.cuda.is_current_stream_capturing():
        return (0, 0, 0), hs
    stream = torch.cuda.current_stream(hs[0].device) if cuda else None
    modes, metrics = [], []
    for original in hs:
        try:
            version = original._version
        except RuntimeError:
            modes.append(0)
            metrics.append(original)
            continue
        key = (original.device, original.data_ptr(), original.numel())
        entry = _DYADIC_METRICS.get(key)
        if entry is None or entry[1] != version:
            mode, tagged = _tag_dyadic_metrics(original.detach().cpu().reshape(-1).numpy())
            tensor = original.new_tensor(tagged) if mode else original
            ready = None
            if mode and cuda:
                ready = torch.cuda.Event()
                ready.record(stream)
            if len(_DYADIC_METRICS) >= 512:
                _DYADIC_METRICS.clear()
            entry = _DYADIC_METRICS[key] = (original, version, mode, tensor, stream, ready)
        elif entry[5] is not None and stream != entry[4]:
            stream.wait_event(entry[5])
        modes.append(entry[2])
        metrics.append(entry[3])
    return tuple(modes), metrics

def _launch_split(q, mask, hs, outputs, flags, nz, ny, nx, gz_first, gnz, config, stream, strain=False, lean=False,
                  bopts=None, les=None, packed_input=None, reference=(), proof_mode=0, private_tile=False, private_unit=False, host_joint=False, private_mu_tag=False):
    """Kernel A then kernel B on the current stream (flags as the fused kernel's)."""
    from . import cute_launch
    direct = cute_launch.direct_launch()

    fields, pressure, mu, gradient, divergence, kappa = outputs
    px, py, pz, global_z, suth, has_mask, mesh = flags
    values = _constants_values(config)
    vol = nz * ny * nx
    device = str(q.device)
    omit_pressure = pressure is None
    centers = getattr(fields,'_pcc_primitive_centers',())
    source, pitches = (q, ()) if packed_input is None else packed_input
    scout = bool(reference and os.environ.get('PCC_CUTE_REFERENCE_SCOUT') == '1')
    last = kappa if packed_input is None else q
    pressure_or_proof = kappa if reference else (mu if omit_pressure else pressure)
    field_storage=getattr(fields,'_pcc_primitive_storage',None)
    history_a=(2 if os.getenv('PCC_CUTE_REFERENCE_PRIMITIVE_COUNT')=='1' else 1) if field_storage is not None else 0
    args, aligns = cute_launch.arguments((source, mask, field_storage if history_a else fields, pressure_or_proof, mu, last), direct)
    guard = os.environ.get('PCC_PREPARE_DIV_GUARD', '0') not in ('', '0')
    primitive_div = {'1': 1, '2': 2}.get(os.environ.get('PCC_CUTE_PRIMITIVE_DIV'), 0)
    unit_velocity = int(private_unit) if private_unit in (1,2) and lean and omit_pressure and divergence is None and not pitches and vol>=128 else 0
    packet=()
    if (private_unit in (3,4) and lean and omit_pressure and divergence is None and not pitches
            and not reference and not centers and not history_a):
        from .pml import reference_vector
        from weakref import ref
        axial,energy=map(float,reference_vector(config)[3:])
        # Nonzero constants make equality an exact FP64 word test.
        if 0<abs(axial)<2.**90 and 0<energy<2.**90:
            packet=(axial,energy)
            if os.getenv('PCC_CUTE_TRANSVERSE_EULER')=='1':
                from .transverse_reference import flux_constants
                packet=(*packet,*flux_constants(axial,energy,config.gamma-1.))
            elif os.getenv('PCC_CUTE_TRANSVERSE_PASSIVE')=='1':
                packet=(*packet,.5*(axial*axial))
            fields._pcc_transverse_q=ref(q)
    fields._pcc_transverse_packet=packet
    compact_packet=bool(packet and private_unit==4 and vol>=128)
    row_tiles = bool(pitches) and not reference and os.environ.get('PCC_CUTE_PACK_INPUT_ROWS') == '1'
    suth_power = {'1': 1, '2': 2}.get(os.getenv('PCC_CUTE_SUTHERLAND_POWER'), 0) if suth else 0
    if suth and os.getenv('PCC_CUTE_SUTHERLAND_POWER')=='3':
        from .sutherland_unit import specialize
        suth_power=specialize(values[K_MUREF],values[K_TREF],values[K_S],values[K_EXP])
    if suth_power == 2:
        # The bounded-temperature device path also keeps all following products
        # and the quotient normal under this material-constant bound.
        if (not all(2.0**-64 < values[k] < 2.0**64 for k in (K_MUREF,K_SNUM,K_TREF))
                or not 0.0 <= values[K_S] < 2.0**64):
            suth_power = 0
    precheck=False
    if (private_tile in (2,3) and reference and les is not None and les[0]==2 and lean and omit_pressure
            and divergence is None and (packed_input is None or private_tile==3) and not unit_velocity and (mesh or all(
                2.0**-80<values[k]<2.0**80 for k in (K_HX,K_HY,K_HZ)))):
        from . import reference_precheck as early
        if early.ordinary_material(values[K_GAMMA],values[K_GM1],values[K_MUREF],values[K_TREF],
                                   values[K_S],values[K_DEN],reference,suth):
            if packed_input is None:
                precheck=early.run(q,kappa,hs,(nx,ny,nz),mesh,stream,direct,reference)
            else:
                from .reference_strided_input import scan
                precheck=scan(source,q,pitches,kappa,hs,(nx,ny,nz),mesh,stream,direct,reference)
    fields._pcc_prechecked=precheck
    fields._pcc_host_joint_proven=False
    if host_joint and precheck and not torch.cuda.is_current_stream_capturing():
        # This verdict was just written on this stream. A changing input takes
        # the normal path including all preparation and every direction.
        fields._pcc_host_joint_proven=bool(kappa.view(-1)[(vol+31)//32+2].item()==1.0)
        if fields._pcc_host_joint_proven:
            return False, scout, True, 0
    if reference:
        from struct import pack
        reference_key=pack('5d',*reference)
    else:
        reference_key=b''
    molecular_word=0.0
    if (os.getenv('PCC_CUTE_MOLECULAR_WARP')=='1' and les is not None and les[0]==2 and lean and strain
            and pressure is None and divergence is None and gradient.shape[0]==6 and not pitches
            and not reference and not private_unit and not host_joint and not history_a and not centers
            and fields.dtype==torch.float64 and vol>=32 and SPLIT_TA%32==0
            and os.getenv('PCC_CUTE_WALE_ROUNDOUT','0') in ('','0')
            and os.getenv('PCC_CUTE_WALE_ARITHMETIC','0') in ('','0')):
        nominal=values[K_MUREF]
        if 2.**-64<nominal<2.**64 and (not suth or 2.**-64<values[K_SNUM]<2.**64):
            molecular_word=(nominal*values[K_SNUM])/values[K_SNUM] if suth else nominal
    fields._pcc_molecular_word=molecular_word
    axial_grad=()
    axial_setting=os.getenv('PCC_CUTE_AXIAL_GRADIENT','')
    opts=bopts or {}
    axial_async=opts.get('asyncb') if opts.get('asyncb') is not None else SPLIT_ASYNC
    axial_zq=opts.get('zq') if opts.get('zq') is not None else SPLIT_ZQ
    if (axial_setting in ('1','count','wrap','wrap-count') and axial_async and not axial_zq and lean and strain and omit_pressure
            and divergence is None and fields.dtype==torch.float64 and 128<=vol<2**29
            and not reference and not private_unit and not pitches and not centers and not history_a):
        from .pml import reference_vector
        reference_state=reference_vector(config)
        axial=float(reference_state[3])/float(reference_state[0])
        if 0<abs(axial)<2.**90:
            axial_grad=(axial,axial_setting in ('count','wrap-count'))
            if axial_setting.startswith('wrap'):
                axial_grad=(*axial_grad,True)
    fields._pcc_axial_gradient=axial_grad
    key = ('A', device, (history_a, centers, suth, has_mask, SPLIT_TA, bool(lean), guard, omit_pressure, primitive_div, pitches, row_tiles, reference_key, scout, suth_power, unit_velocity, precheck, packet, compact_packet), aligns, direct)
    if molecular_word:
        key=(*key[:2],(*key[2],('molecular-warp',molecular_word)),*key[3:])
    if axial_grad:
        key=(*key[:2],(*key[2],('axial-gradient',axial_grad)),*key[3:])
    entry = _SPLIT_KERNELS.get(key)
    scalars = (vol, (vol + SPLIT_TA - 1) // SPLIT_TA,
               *(values[k] for k in (K_GAMMA, K_GM1, K_HALF, K_MUREF, K_SNUM, K_TREF, K_S, K_EXP, K_DEN)),
               0.0, 1.0, 0.0)
    if entry is None:
        entry = _SPLIT_KERNELS[key] = cute_launch.compile_launcher(
            cute_launch.cache_rhs_launcher(_build_pointwise(suth, has_mask, bool(lean), guard, omit_pressure, primitive_div, pitches, row_tiles, reference, scout, suth_power, unit_velocity, precheck, AXIAL_GRAD=axial_grad, PRIMITIVE_CENTER=centers, FIELD_HISTORY=history_a, TRANSVERSE=packet, TRANSVERSE_COMPACT=compact_packet, MOLECULAR_WARP=molecular_word),'prepare_A',key[2]),
            args, aligns, scalars, stream, direct)
    cute_launch.invoke(entry, args, scalars, stream, direct)
    if unit_velocity==1:
        from .unit_density_velocity import finish
        finish(q,fields,kappa,(nx,ny,nz),stream,direct)
    if compact_packet:
        # B and every direction consume the same pointer table generated by A
        # for this Q. The temperature and all unmatched velocity lanes were written.
        unit_velocity=2
    bo = {'asyncb': SPLIT_ASYNC, 'inc': SPLIT_INC, 'tile': (SPLIT_TX, SPLIT_TY, SPLIT_ZC), 'zq': SPLIT_ZQ}
    bo.update({k: v for k, v in (bopts or {}).items() if v is not None})
    tx, ty, zc = bo['tile']
    packed_ref = bool(reference and proof_mode in (3,4) and tx % 8 == 0 and (tx*ty) % 32 == 0)
    # LES (sgs.py): model id, constant and the width factors w = h^(2/3) per axis (tensors on a mesh, else floats).
    les_id, les_c, wts = 0, 0.0, (0.0, 0.0, 0.0)
    if les is not None:
        les_id, les_c, wts = les
    stress = divergence is None
    skip_ref = 0
    skip_mode = os.environ.get('PCC_CUTE_REFERENCE_GRADIENT_SKIP')
    if reference and les_id == 2 and zc <= tx*ty and skip_mode in ('1','2'):
        skip_ref = 2 if proof_mode in (2,4) else 1
        if skip_mode == '2':
            skip_ref += 2
    tile_ref = precheck
    if (not precheck and private_tile and reference and les_id == 2 and lean and stress and omit_pressure
            and 2.0**-80 < values[K_DEN] < 2.0**80 and abs(values[K_GM1]) < 2.0**80
            and (mesh or all(2.0**-80 < values[j] < 2.0**80 for j in (K_HX,K_HY,K_HZ)))):
        from .reference_tile import certify
        tile_ref = certify(kappa,hs,(nx,ny,nz),mesh,stream,direct)
    dyadic = (0, 0, 0)
    wale_zero = les_id == 2 and os.getenv('PCC_CUTE_WALE_ZERO', '0') == '1'
    roundout=les_id==2 and os.getenv('PCC_CUTE_WALE_ROUNDOUT')=='1'
    fields._pcc_wale_roundout=roundout
    # Vreman uses physical h again for its SGS tensor. Its metrics stay unchanged.
    if mesh and les_id < 3 and os.getenv('PCC_CUTE_PREPARE_DYADIC', '0') == '1':
        dyadic, hs = _dyadic_metrics(hs)
    wtensors = [w if isinstance(w, torch.Tensor) else mu for w in wts]
    wscalars = [0.0 if isinstance(w, torch.Tensor) else float(w) for w in wts]
    block_cert=False
    if packed_ref and os.getenv('PCC_CUTE_REFERENCE_CTA_MAP')=='1':
        from .reference_block_map import fits
        block_cert=fits((nx,ny,nz),(tx,ty,zc))
    fields._pcc_reference_blocks=(tx,ty,zc) if block_cert else ()
    storage=getattr(gradient,'_pcc_stress_storage',None)
    history=0
    if storage is not None and block_cert and skip_ref and reference:
        from .reference_material import ordinary_material
        from math import copysign
        if copysign(1.,values[K_MUREF])>0 and ordinary_material(values[K_GAMMA],values[K_GM1],values[K_MUREF],
                              values[K_TREF],values[K_S],values[K_DEN],reference,suth):
            history=2 if os.getenv('PCC_CUTE_REFERENCE_STRESS_COUNT')=='1' else 1
    if storage is not None and not history:
        # The ordinary kernel may overwrite a block without updating the history.
        storage[6*vol:].zero_()
    args, aligns = cute_launch.arguments((fields, *hs, storage if history else gradient, mu if stress else divergence, q, mu, kappa, *wtensors), direct)
    mixed=0
    if les_id==2 and stress and lean and not reference and not unit_velocity and fields.dtype==torch.float64:
        mixed={'bounded':1,'normalized':2}.get(os.getenv('PCC_CUTE_WALE_ARITHMETIC'),0)
        if mixed and os.getenv('PCC_CUTE_WALE_ARITHMETIC_COUNT')=='1' and not getattr(fields,'_pcc_transverse_packet',()):
            fields[3].reshape(-1)[:1].zero_()
            mixed+=2
    fields._pcc_mixed_wale=mixed
    effective_tag=0.
    if (private_mu_tag and les_id==2 and lean and strain and stress and omit_pressure
            and not reference and not private_unit and not host_joint and not history_a and not centers
            and fields.dtype==torch.float64 and vol>=32 and os.getenv('PCC_CUTE_WALE_ARITHMETIC_COUNT')!='1'):
        ref_mu=values[K_MUREF]
        num=values[K_SNUM]
        if 2.**-64<ref_mu<2.**64 and (not suth or 2.**-64<num<2.**64):
            effective_tag=(ref_mu*num)/num if suth else ref_mu
    tiny_wale = 0
    requested_tiny = os.getenv("PCC_CUTE_TINY_WALE")
    if les_id == 2 and requested_tiny in ("1", "count") and fields.dtype == torch.float64:
        tiny_wale = 1
        if (requested_tiny == "count" and lean and not reference and not unit_velocity and packed_input is None
                and not getattr(fields, "_pcc_transverse_packet", ()) and not getattr(fields, "_pcc_molecular_word", 0)
                and not getattr(fields, "_pcc_mixed_wale", 0) and getattr(fields, "_pcc_primitive_storage", None) is None):
            fields[3].reshape(-1)[:1].zero_()
            tiny_wale = 2
    fields._pcc_tiny_wale = tiny_wale
    key = ('B', device, (mixed,history,block_cert,fields.dtype, gradient.dtype, px, py, pz, global_z, mesh, SPLIT_PIPE, tx, ty, zc, bool(strain), bool(bo['asyncb']),
                         bool(bo['inc']), bool(bo['zq']), les_id, bool(lean) if les_id else False, dyadic, wale_zero,
                         stress, bool(reference), packed_ref, skip_ref, scout, tile_ref, unit_velocity, roundout), aligns, direct)
    if molecular_word:
        key=(*key[:2],(*key[2],('molecular-warp',molecular_word)),*key[3:])
    if effective_tag:
        key=(*key[:2],(*key[2],('effective-mu-tag',effective_tag)),*key[3:])
    if axial_grad:
        key=(*key[:2],(*key[2],('axial-gradient',axial_grad)),*key[3:])
    if tiny_wale:
        key = (*key[:2], (*key[2], ("tiny-wale", tiny_wale)), *key[3:])
    stress_footprint = getattr(fields, '_pcc_stress_footprint', ())
    if stress_footprint:
        key = (*key[:2], (*key[2], ('stress-footprint', stress_footprint)), *key[3:])
    entry = _SPLIT_KERNELS.get(key)
    grid = ((nx + tx - 1) // tx, (ny + ty - 1) // ty, (nz + zc - 1) // zc)
    scalars = (nz, ny, nx, gz_first, gnz, *grid,
               *(values[k] for k in (K_C1, K_C2, K_C3, K_HX, K_HY, K_HZ)), 0.0, 1.0, 0.0,
               float(les_c), 0.5, 2.0, 3.0, values[K_DEN], *wscalars)
    if entry is None:
        entry = _SPLIT_KERNELS[key] = cute_launch.compile_launcher(
            cute_launch.cache_rhs_launcher(_build_gradient(px, py, pz, global_z, mesh, bool(strain), bool(bo['asyncb']), bool(bo['inc']), (tx, ty, zc),
                            bool(bo['zq']), les_id, bool(lean), dyadic, wale_zero, stress, bool(reference), packed_ref, skip_ref, scout, tile_ref, unit_velocity, AXIAL_GRAD=axial_grad, TINY_WALE=tiny_wale, STRESS_FOOTPRINT=stress_footprint, COMPACT_FIELDS=bool(centers), BLOCK_CERT=block_cert, STRESS_HISTORY=history, WALE_ROUNDOUT=roundout, WALE_MIXED=mixed, MOLECULAR_WARP=molecular_word, EFFECTIVE_MU=effective_tag),'prepare_B',key[2]),
            args, aligns, scalars, stream, direct)
    cute_launch.invoke(entry, args, scalars, stream, direct)
    if effective_tag:
        from .effective_mu_tag import publish
        publish(fields,q,mu,effective_tag)
    return packed_ref, scout, tile_ref, unit_velocity


def packed_input_view(source, q):
    """Return the bounded flat span for a native, independently allocated FP64 tile copy."""
    if (type(source) is not torch.Tensor or source.dtype != torch.float64 or source.ndim != 4
            or source.size(0) != 5 or source.shape != q.shape or source.device != q.device
            or source.is_conj() or source.is_neg() or source.is_contiguous() or not q.is_contiguous()):
        return None
    _, nz, ny, nx = source.shape
    field, plane, row, item = source.stride()
    slab = (nz - 1) * plane + (ny - 1) * row + nx
    span = 4 * field + slab
    if (min(nx, ny, nz) < 1 or item != 1 or row < nx or plane < (ny - 1) * row + nx
            or field < slab or span >= 2**31 or source.untyped_storage().data_ptr() == q.untyped_storage().data_ptr()):
        return None
    return source.as_strided((span,), (1,)), (nx, ny, field, plane, row)


class _PackedInput:
    """One checked source span and a fresh destination for the current tile evaluation."""
    __slots__ = ('dense', 'arguments')

    def __init__(self, source):
        self.dense = torch.empty_like(source, memory_format=torch.contiguous_format)
        self.arguments = packed_input_view(source, self.dense)


def prepare_streamed_energy_fields_cute(q, config, viscous_mask=None, strain=False, lean=False, asyncb=None, inc=None,
                                        tile=None, zq=None, *, omit_pressure=False, stress=False, input_source=None,
                                        reference_proof=False, _private_reference_tile=False, _private_unit_velocity=False,
                                        compact_stress=False, compact_fields=False, _stress_lease=None, _host_joint=False, _private_material_mode=None, _private_mu_tag=False, _private_stress_footprint=()):
    """Same outputs as energy_streaming.prepare_streamed_energy_fields (CUDA, FP64, contiguous q).

    ``strain=True`` returns the symmetric strain S (6, Z, Y, X) in place of the gradient (3, 3, Z, Y, X):
    S_ij = G_ij + G_ji in the order 00, 11, 22, 01, 02, 12 (STRAIN_INDEX), bit-identical to the sums the CuTe
    energy kernels form from G; they read S directly when given it. In split mode,
    ``omit_pressure=True`` returns None in the pressure slot for the CuTe direction kernels.
    When ``input_source`` is supplied, kernel A computes from that strided view and fills the
    independent dense ``q`` tile before the gradient and direction kernels consume it."""
    from .sgs import MODEL_ID, les_active, model_constant, width_factors
    les = les_active(config)
    split = les or prepare_mode() == 'split'      # LES is evaluated in the split gradient kernel B
    if stress and not (strain and split):
        raise ValueError('Stress output requires the split prepare with strain=True')
    if compact_fields and not (split and strain and stress and lean and omit_pressure and
                               not reference_proof and not _private_unit_velocity):
        raise ValueError('Centered primitive storage requires the private lean stored-stress operator')
    if compact_stress and not stress:
        raise ValueError('FP32 stress storage requires the completed six-component stress tensor')
    if omit_pressure and not split:
        raise ValueError('Pressure recomputation requires the split CuTe preparation')
    if lean and (not strain or not split):
        raise ValueError('lean=True needs the split prepare with strain=True')
    packed_input = None
    if input_source is not None:
        if type(input_source) is _PackedInput and input_source.dense is q:
            packed_input = input_source.arguments
        elif type(input_source) is torch.Tensor:
            packed_input = packed_input_view(input_source, q)
        if packed_input is None or not lean or not split:
            raise ValueError('Input packing needs a separate, strided source and a native lean split preparation')
    if strain and not split:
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
    if split:
        if tile is None and os.environ.get('PCC_CUTE_BRICK_TILES') == '1' and max(nx, ny) <= 208 and nz <= 272:
            # The original 48-plane column is tuned for large slabs. Shorter
            # columns put more CTAs in flight on decomposed H200 bricks.
            if nx <= 18:
                tile = (16, 8, 8)
            elif ny <= 18:
                tile = (32, 4, 16)
            elif nz <= 18:
                tile = (32, 2, 12)
            else:
                tile = (32, 4, 8)
        if isinstance(tile, str):
            tile = tuple(int(v) for v in tile.split('x'))
    history_allowed=(_stress_lease is not None and os.getenv('PCC_CUTE_REFERENCE_STRESS_REUSE')=='1' and reference_proof in (3,4) and lean and stress and
                     os.getenv('PCC_CUTE_REFERENCE_CTA_MAP')=='1' and os.getenv('PCC_CUTE_REFERENCE_GRADIENT_SKIP') in ('1','2'))
    field_signature=None
    if (_stress_lease is not None and reference_proof and split and lean and omit_pressure and stress
            and input_source is None and not _private_reference_tile and not _private_unit_velocity
            and os.getenv('PCC_CUTE_REFERENCE_PRIMITIVE_REUSE')=='1'):
        from .reference_material import ordinary_material
        from .pml import reference_vector
        from struct import pack
        ref=tuple(map(float,reference_vector(config)))
        cv=_constants_values(config)
        sutherland=config.viscosity_law=='sutherland'
        if ordinary_material(cv[K_GAMMA],cv[K_GM1],cv[K_MUREF],cv[K_TREF],cv[K_S],cv[K_DEN],ref,sutherland):
            field_signature=(pack('5d',*ref),pack('17d',*cv),sutherland,os.getenv('PCC_PREPARE_DIV_GUARD'),
                             os.getenv('PCC_CUTE_PRIMITIVE_DIV'),os.getenv('PCC_CUTE_SUTHERLAND_POWER'))
    from contextlib import nullcontext
    context=nullcontext()
    if _private_material_mode is not None:
        from .material_pool import material_pool
        context=material_pool(q,_private_material_mode)
    with context:
        shared=None
        if (split and strain and stress and omit_pressure and not history_allowed and field_signature is None and not compact_stress and not compact_fields and
                os.getenv('PCC_CARTESIAN_RHS_GRAPH_SHARED_PREPARE')=='1'):
            from .graph_prepare_scratch import private_views
            shared=private_views(q)
        if shared is not None:
            fields,mu,gradient,kappa=shared
            pressure,divergence=None,None
        else:
            fields = (_stress_lease.reserve_fields(q,field_signature,os.getenv('PCC_CUTE_REFERENCE_PRIMITIVE_COUNT')=='1')
                      if field_signature is not None else q.new_empty((5,) + shape, dtype=torch.float32 if compact_fields else q.dtype))
            pressure = None if omit_pressure else q.new_empty(shape)
            mu = q.new_empty(shape)
            gradient = (_stress_lease.reserve(q,tile or (SPLIT_TX,SPLIT_TY,SPLIT_ZC),
                                 torch.float32 if compact_stress else q.dtype,
                                 os.getenv('PCC_CUTE_REFERENCE_STRESS_COUNT')=='1') if history_allowed else q.new_empty(((6,) if strain else (3, 3)) + shape,
                                   dtype=torch.float32 if compact_stress else q.dtype))
            divergence = None if stress else q.new_empty(shape)
            kappa = q.new_empty(shape)
    if (_private_stress_footprint and split and strain and stress and lean and omit_pressure
            and not reference_proof and input_source is None and not compact_fields and not compact_stress
            and not history_allowed and field_signature is None and shared is None):
        fields._pcc_stress_footprint = _private_stress_footprint
    if compact_fields:
        fields._pcc_primitive_centers = (*map(float,config.velocity), 0.0, 1.0)
    if viscous_mask is not None:
        mask = viscous_mask
        if mask.dtype != torch.bool:
            raise ValueError('viscous_mask must be boolean')
        mask = mask.expand(shape).contiguous().view(torch.uint8)
    else:
        mask = torch.zeros(1, dtype=torch.uint8, device=q.device)
    mesh = getattr(config, 'mesh', None) is not None
    constants = None if split else _constants(config, q.device)
    if mesh:
        from .mesh import metric_spacing
        hs = [metric_spacing(config, d, q).reshape(-1).contiguous() for d in range(3)]
        if tuple(h.numel() for h in hs) != (nx, ny, nz):
            raise ValueError('metric spacing does not match the slab shape')
    else:
        # The split kernels take uniform spacings as scalar launch arguments.
        unused = mu if split else constants
        hs = [unused, unused, unused]
    slab = hasattr(config, 'global_z_first')
    global_z = slab and not getattr(config, 'global_z_periodic', False)
    gz_first = int(config.global_z_first) if slab else 0
    gnz = int(config.global_nz) if slab else nz
    flags = ('x' in config.periodic_axes, 'y' in config.periodic_axes, 'z' in config.periodic_axes,
             global_z, config.viscosity_law == 'sutherland', viscous_mask is not None, mesh)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    if split:
        outputs = (fields, pressure, mu, gradient, divergence, kappa)
        les_args = None
        if les:
            if mesh and os.getenv('PCC_CUTE_CACHE_WIDTH', '0') == '1':
                factors = _mesh_width_factors(hs)
            else:
                two_thirds, _ = width_factors(config, q[0])
                factors = tuple(w.reshape(-1).contiguous() if isinstance(w, torch.Tensor) else float(w)
                                for w in two_thirds)
            if mesh and tuple(f.numel() for f in factors) != (nx, ny, nz):
                raise ValueError('LES width factors do not match the slab shape')
            les_args = (MODEL_ID[config.les_model], model_constant(config), factors)
        reference = ()
        if reference_proof and lean and omit_pressure and stress:
            from .pml import reference_vector
            values = tuple(map(float, reference_vector(config)))
            if all(abs(word) < 2.0 ** 90 for word in values):
                reference = values
        grouped, scout, tile_ref, unit_velocity = _launch_split(q, mask, hs, outputs, flags, nz, ny, nx, gz_first, gnz, config, stream, strain, lean,
                                {'asyncb': asyncb, 'inc': inc, 'tile': tile, 'zq': zq}, les_args, packed_input,
                                reference, reference_proof, _private_reference_tile, _private_unit_velocity, _host_joint, private_mu_tag=_private_mu_tag)
        if unit_velocity:
            from weakref import ref
            fields._pcc_unit_velocity_q=ref(q)
            fields._pcc_unit_velocity_mode=unit_velocity
        if reference:
            # These newly prepared fields and their certificate belong to this evaluation.
            from weakref import ref
            fields._pcc_reference_q = ref(q)
            fields._pcc_reference_grouped = grouped
            fields._pcc_reference_scout = scout
            fields._pcc_reference_tile = tile_ref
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
