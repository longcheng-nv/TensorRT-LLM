"""CuTe DSL fused energy-direction kernel: drop-in for energy_triton.fused_energy_direction.

Same operators, coefficients, masks, wrap semantics and PML/SSPRK3 epilogue as the
Triton kernel (see that module's docstring), but scheduled for on-chip reuse:

* one CTA owns a tile of L cells along the direction j times B lines across it
  (x is always the fastest, coalesced index);
* the shared fields u, v, w, T (and K for its hyper pass), mu and the axis metric
  are staged once per tile in shared memory with a 6-cell halo along j;
* every shifted-cell quantity the Triton kernel recomputes for each of its up to
  13 consumers is computed once per cell into a shared staging buffer: the Euler
  flux E_c, the viscous flux V_c (with its nested D6(T)), and the hyper-viscous
  face weights W_K (o) = B_K f (o) * mu_mid(o) of every order K = 4, 5, 6.

Every staged value is formed by the same floating-point expression as in the
Triton kernel, and every consumer combines them in the reference order, so the
two kernels differ only by FMA contraction choices of the two compilers.
Constants (including 0, 0.25, 0.5, 0.75 and 3) are read from an FP64 buffer.
"""
# NOTE: no `from __future__ import annotations` - the CuTe DSL decorators evaluate
# annotations at build time (see core2d/stage_kernels.py).
import os

import torch

from . import energy_triton as _et

# FP64 constant-buffer layout: the Triton layout followed by exact helpers.
C_DRP, C_D6, C_H, C_H2, C_W, C_DEN, C_TT, C_BETA, C_EREF, C_COEF = 0, 3, 6, 7, 8, 11, 12, 13, 14, 19
C_EXTRA = _et.N_CONSTANTS
C_ZERO, C_ONE, C_HALF, C_QUARTER, C_THREE_QUARTERS, C_THREE, C_ZERO2 = (C_EXTRA + i for i in range(7))
# C_ZERO2 is a second +0.0 that the compiler cannot prove equal to C_ZERO (division guard H).
EXTRA_VALUES = (0.0, 1.0, 0.5, 0.25, 0.75, 3.0, 0.0)
R = 6                     # halo along the direction (hyper stencil radius)
THREADS = 256
# __launch_bounds__-style register cap (3 CTAs of 256 threads per SM), always applied to the register-heavy
# PML+beta variant (z on the edge ranks); the other variants take it only with the schedule letter K.
MIN_BLOCKS_PML_BETA = 3
TILES = {0: (128, 2), 1: (32, 16), 2: (32, 16)}   # direction -> (L along j, B across)
# Symmetric strain layout (prepare_cute STRAIN_INDEX): S_ij = G_ij + G_ji in the order 00, 11, 22, 01, 02, 12.
SIDX = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}

# Per-direction schedule letters (every choice gives bitwise-identical results; only the execution changes):
#   S  CTA-uniform viscous skip. In the absorbing layers mu == 0 (viscous mask), so every viscous and
#      hyper-viscous contribution is a signed zero; adding it leaves res unchanged unless res is
#      itself +-0. A CTA whose staged mu (rows that reach a stored cell) are all zero and whose
#      non-rim res components 1..4 are all nonzero skips phases 3-4. Rim cells (outer three cells)
#      leave phase 2 at -0 and the full phases 3-4 always add the constant +0 there, so a skipping
#      CTA writes that +0 directly. Edge slabs (meeting a z layer) skip a large share of their CTAs.
#   B  epilogue issues every global load of a cell (out, aux, rollback) before its stores.
#   K  register cap of 3 CTAs/SM for the variant (the PML+beta variant always has it).
#   L  batched staging loads: every global load of a staging phase is issued before its shared stores
#      (an entry past the tile loads a valid wrapped / clamped address and stores nothing).
#   M  hyper face viscosity mu_mid(o) (/ h_mid on a mesh) computed once per face and reused by the five field
#      passes, kept in place in buffers idle during phase 4 (S7, S8 and the mu tile after one barrier).
#   P  (y / z) a thread owns two consecutive cells along the direction, so the stencil reads of its two
#      cells overlap and the shared loads are shared.
#   U  K = 0.5 |u|^2 formed in place from the staged u, v, w (the CuTe prepare's expression, so bit-identical to
#      the K of prepare_cute; common from another prepare may differ in the last bit) instead of loaded.
#   A  kappa = mu / den formed from the staged mu (guarded division, = the prepare's value) instead of loaded.
#   C  asynchronous staging (cp.async): the phase-1 fields u, v, w, T, mu and the raw phase-2 inputs p, q1..q4
#      are copied global -> shared by cp.async at kernel start in one group (no registers hold loads in
#      flight, both phases' latencies overlap); the Euler fluxes are then formed in place, entry by entry
#      by the thread that copied it, before the one barrier of phase 2 (the phase-1 barrier is gone).
#   D  (symmetric strain input only) the raw phase-3 inputs (divergence and S_iD) are copied by cp.async into
#      the idle S5..S8 buffers right after the phase-2 barrier, so their latency overlaps the h division and
#      the viscous gate; with S the copy waits for the CTA's mu vote (no copy for CTAs that will skip).
#   E  (symmetric strain input only) as D but issued at kernel start into four extra buffers (more shared
#      memory; skipping CTAs fetch them for nothing).
#   W  (with C / D / E) 16-byte cp.async.cg copies of entry pairs (2e, 2e + 1), consecutive along x and 16-byte
#      aligned when X is even and every input base is 16-byte aligned (checked at launch, else 8-byte
#      copies): half the copy instructions and no L1 allocation. A pair of clamped lines past the slab
#      (x >= X) copies x = X - 2, X - 1 (such lines feed no stored cell). Pairs are not thread-private, so
#      each wait is followed by a barrier.
#   O  (x with init=True) the owned q of the thread's cells, read by the fused out initialisation q * 0 in the
#      epilogue, is copied by cp.async at kernel start into an extra 5 x L x B buffer (thread-private).
#   R  (with B, init=False; y / z tiles) the out values the epilogue reads back are copied by cp.async during
#      phase 4 into the field buffers as they fall idle: components 0..3 once the w pass has staged its
#      weights (u / K, v, w done), component 4 once the T pass has (the four field buffers are one block);
#      a CTA that skips phases 3-4 copies all five after the gate. Thread-private (own cells).
#   H  division guard for the viscous / hyper divisions: a +-0 numerator (common, e.g. wherever mu == 0)
#      sends the FP64 div.rn sequence to its slow-path call. Divide a substituted 1 instead and select the
#      numerator back (+-0 / h == +-0, every divisor here is positive). The final select is keyed on a
#      second, separately loaded zero: with one shared condition LLVM folds select(z, x, (z ? 1 : x) / h)
#      into x / h again.
#   G  (z) launch order: the z tiles of a column are neighbours in the launch order (grid (x tiles, z tiles, y),
#      OPTIONS['gord'] = 1: (z tiles, x tiles, y)) instead of a whole x-tiles-by-y plane of CTAs apart (grid
#      (x tiles, y, z tiles)), so the 2 R = 12 staged rows two consecutive z tiles share are read from DRAM
#      once and hit L2 the second time (x and y tiles already share their halos this way).
#   F  (PML epilogue) prefetch.global.L2 of the auxiliary entries the epilogue reads (aux, and the rollback for
#      stages 2 / 3) of the thread's in-box cells, issued at kernel start (OPTIONS['fat'] = 0) or after the viscous
#      gate (1); OPTIONS['fbeta'] = 1 also prefetches the cell's beta inputs (u_D, p, q1..q4). No register holds them.
#   N  no barrier after the u pass (the K formation is thread-private and the barrier before the K weights already
#      orders every u response before any overwrite) and none after the T pass (only thread-private shared data
#      is read after it) of phase 4.
#   J  staging rows wrapped by one compare / add (or subtract) instead of an integer modulo by the runtime axis
#      length (~20 instructions each, ahead of the first copy); exact while the axis is at least NA long (the rows
#      of a tile then wrap at most once), else the modulo (a CTA-uniform branch).
#   Q  a second set of hyper weight buffers (3 x (L + R) B FP64, ~15 KB for y / z): the passes alternate sets
#      (u, v, T in the first, K, w in the second), so the barrier after the K, v and w responses goes too (the
#      barrier after the next pass's weights orders the reads of a set before its next overwrite).
# Register count decides 3 vs 2 CTAs/SM (the cliff is 85 registers), so the best set can differ per
# direction and between edge slabs and interior slabs; SCHEDULE holds one set per (slab type, direction).
# Default table (the same for edge and interior slabs): x BSHLMUACDONQ, y BSKHMUACWR, z BSHMPUACDKWRGN.
# E, F and J (and Q on y / z) are implemented but not in the default table; the environment variable
# PCC_CUTE_ENERGY_SCHEDULE overrides its edge / interior entries and OPTIONS holds the G / F tuning knobs.
SCHEDULE = {'edge': ('BSHLMUACDONQ', 'BSKHMUACWR', 'BSHMPUACDKWRGN'), 'interior': ('BSHLMUACDONQ', 'BSKHMUACWR', 'BSHMPUACDKWRGN')}

SCHEDULE_ENV = 'PCC_CUTE_ENERGY_SCHEDULE'   # e.g. "edge=BS,BSK,BSH;interior=BS,BSK,BS"
LETTERS = 'SBKHLMPUACDEWORGFNQJ'
# Tuning knobs of G / F (part of the compile key): gord = z launch order under G (0: x tiles fastest, then z tiles;
# 1: z tiles fastest), fat = F issue point (0: kernel start, 1: after the viscous gate), fbeta = F also prefetches
# the beta inputs of the cell.
OPTIONS = {'gord': 1, 'fat': 0, 'fbeta': 0}


def _schedule_table():
    text = os.environ.get(SCHEDULE_ENV, '').strip()
    if not text:
        return SCHEDULE
    table = dict(SCHEDULE)
    for part in text.split(';'):
        name, _, value = part.partition('=')
        entries = tuple(v.strip().upper() for v in value.split(','))
        if (name.strip() not in table or len(entries) != 3 or any(set(v) - set(LETTERS) for v in entries)
                or any('D' in v and 'E' in v for v in entries)):
            raise ValueError(f'{SCHEDULE_ENV}: expected "edge=x,y,z;interior=x,y,z" with letters '
                             f'{"/".join(LETTERS)} (D and E exclusive)')
        table[name.strip()] = entries
    return table


def _meets_z_layer(config, z_off, zo):
    """The owned planes meet a z absorbing layer (mu == 0 there: an 'edge' slab)."""
    from .pml import pml_enabled
    if not pml_enabled(config):
        return False
    if hasattr(config, 'global_z_first'):
        if config.global_z_periodic:
            return False
        first, n = int(config.global_z_first) + z_off, int(config.global_nz)
    else:
        if 'z' in config.periodic_axes:
            return False
        first, n = z_off, int(config.nz)
    width = int(config.absorbing_cells)
    return first < width or first + zo > n - width


def _schedule(config, direction, z_off, zo):
    entry = _schedule_table()['edge' if _meets_z_layer(config, z_off, zo) else 'interior'][direction]
    return ('S' in entry, 'B' in entry, (3 if 'K' in entry else 0), 'H' in entry, 'L' in entry,
            (2 if 'M' in entry else 0), 'P' in entry, 'U' in entry, 'A' in entry, 'C' in entry,
            (1 if 'D' in entry else 2 if 'E' in entry else 0), 'W' in entry, 'O' in entry, 'R' in entry,
            'G' in entry and direction == 2, 'F' in entry, 'N' in entry, 'Q' in entry, 'J' in entry)


_KERNELS = {}
_CONSTANTS = {}


def _prefetch_l2(ptr):
    """prefetch.global.L2 of the line holding ptr (a global-memory pointer). Module level: captures nothing, so it
    may be called inside staged if / for regions. No result register; side effects keep it in place."""
    from cutlass._mlir.dialects import llvm
    llvm.inline_asm(
        None,
        [ptr.toint().ir_value()],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _constants(config, direction, beta, eref, device):
    """The Triton constant layout plus exact helpers; host-side key (no device readback)."""
    from math import comb  # noqa: F401  (layout documented in energy_triton)
    from .energy_viscosity import D6, HYPER_WEIGHTS
    from .numerics import DRP
    h = config.spacing[direction]
    values = (*DRP, *D6, h, h ** 2, *HYPER_WEIGHTS, (config.gamma - 1) * config.prandtl, 2 / 3,
              float(beta), *eref, *_et.hyper_coefficients(), *EXTRA_VALUES)
    key = (str(device), values)
    buffer = _CONSTANTS.get(key)
    if buffer is None:
        if len(_CONSTANTS) > 64:
            _CONSTANTS.clear()
        buffer = _CONSTANTS[key] = torch.tensor(values, dtype=torch.float64, device=device)
    return buffer


_REFERENCE_FLUX = {}


def _reference_flux(reference, config, direction):
    """energy_triton.reference_flux memoized per (reference tensor, version, direction): it reads
    the device reference back to the host, a synchronization on every z call of the edge ranks."""
    try:
        version = reference._version
    except RuntimeError:
        return _et.reference_flux(reference, config, direction)
    key = (id(reference), version, direction, float(config.gamma), str(reference.device))
    value = _REFERENCE_FLUX.get(key)
    if value is None:
        if len(_REFERENCE_FLUX) > 64:
            _REFERENCE_FLUX.clear()
        value = _REFERENCE_FLUX[key] = (reference, _et.reference_flux(reference, config, direction))
    return value[1]


def _build(D, RIM_LOCAL, GLOBAL_Z, FREEZE, PML, NBOX, BETA, MESH, SKIP=False, BATCH=False, CAPALL=0,
           GUARD=False, INIT=False, BATCHLD=False, MIDCACHE=0, PAIR=False, KIN=False, KAP=False, STRAIN=False,
           ASYNC=False, ASYNC3=0, WIDE=False, OPRE=False, ROUT=False, GRIDZ=False, PREF=False, NOFINAL=False,
           GORD=0, FAT=0, FBETA=False, DBUF=False, WRAPJ=False):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver

    L, B = TILES[D]
    T = THREADS
    NA = L + 2 * R                  # staged rows along j
    NS = NA * B                     # entries per shared buffer
    NC = (L * B) // T               # output cells per thread
    NLOAD = (NS + T - 1) // T       # staging entries per thread
    STEP = 1 if D == 0 else B       # shared-memory stride of one cell along j
    MIN_BLOCKS = CAPALL if CAPALL else (MIN_BLOCKS_PML_BETA if (PML and BETA) else 0)
    assert NC * T == L * B
    assert ASYNC3 in (0, 1, 2) and (STRAIN or not ASYNC3), 'D / E need the symmetric strain input'
    WIDE = WIDE and bool(ASYNC or ASYNC3)
    OPRE = OPRE and INIT
    # R needs the batched epilogue and room for out: components 0..3 in three field buffers, all five in four.
    ROUT = ROUT and not INIT and BATCH and 4 * L * B <= 3 * NS and 5 * L * B <= 4 * NS
    # Pairs (2e, 2e + 1) stay on one line and one row pair: even NS, NA (x) / B (y, z), L and R.
    assert not WIDE or (NS % 2 == 0 and (NA % 2 == 0 if D == 0 else B % 2 == 0) and L % 2 == 0 and R % 2 == 0)
    NPAIR = NS // 2
    NPL = (NPAIR + T - 1) // T          # pairs per thread (W)

    @cute.kernel
    def kernel(gQ: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor, gG: cute.Tensor,
               gDv: cute.Tensor, gKp: cute.Tensor, gOut: cute.Tensor, gSig: cute.Tensor,
               gA0: cute.Tensor, gA1: cute.Tensor, gB0: cute.Tensor, gB1: cute.Tensor,
               gC: cute.Tensor, gDt: cute.Tensor, gHm: cute.Tensor,
               Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, Zo: cutlass.Int32,
               z_off: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32,
               f_first: cutlass.Int32, f_total: cutlass.Int32,
               lo0: cutlass.Int32, hi0: cutlass.Int32, lo1: cutlass.Int32, hi1: cutlass.Int32,
               stage: cutlass.Int32, memory: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        smem = SmemAllocator()
        if cutlass.const_expr(ROUT):
            # One block for the four field buffers (R stages out across them; NS * 8 bytes keeps 16-byte bases).
            sF4 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(4 * NS), byte_alignment=16)
            sU = cute.make_tensor(sF4.iterator, cute.make_layout(NS))
            sV = cute.make_tensor(sF4.iterator + NS, cute.make_layout(NS))
            sW = cute.make_tensor(sF4.iterator + 2 * NS, cute.make_layout(NS))
            sT = cute.make_tensor(sF4.iterator + 3 * NS, cute.make_layout(NS))
        else:
            sU = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sV = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sW = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sT = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sMu = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sS = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sS5 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sS6 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sS7 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sS8 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sH = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NA), byte_alignment=16)
        if cutlass.const_expr(MIDCACHE == 1):
            sM4 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sM5 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sM6 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            mbufs = (sM4, sM5, sM6)
        elif cutlass.const_expr(MIDCACHE == 2):
            mbufs = (sS7, sS8, sMu)     # free in phase 4 (mu only feeds the faces cached here)
        if cutlass.const_expr(SKIP):
            sFlag = smem.allocate_tensor(cutlass.Float64, cute.make_layout(2), byte_alignment=16)
        if cutlass.const_expr(ASYNC3 == 2):
            sXd = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sX0 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sX1 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sX2 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            dbuf3 = sXd                     # raw phase-3 inputs: divergence, S_0D, S_1D, S_2D
            sbuf3 = (sX0, sX1, sX2)
        elif cutlass.const_expr(ASYNC3 == 1):
            dbuf3 = sS8                     # idle after phase 2; S5..S7 are overwritten in place by V_1..V_3
            sbuf3 = (sS5, sS6, sS7)
        # cp.async atom and its per-copy layout: one FP64 (cp.async.ca, 8 bytes) or, W, one entry pair
        # (cp.async.cg, 16 bytes).
        if cutlass.const_expr(ASYNC or ASYNC3 or OPRE or ROUT):
            cpa1 = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float64, num_bits_per_copy=64)
            cpl1 = cute.make_layout(1)
        if cutlass.const_expr(WIDE):
            cpa = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                                     cutlass.Float64, num_bits_per_copy=128)
            cpl = cute.make_layout(2)
        elif cutlass.const_expr(ASYNC or ASYNC3):
            cpa = cpa1
            cpl = cpl1
        if cutlass.const_expr(OPRE):
            sQc = smem.allocate_tensor(cutlass.Float64, cute.make_layout(5 * L * B), byte_alignment=16)
        sbufs = (sS, sS5, sS6, sS7, sS8)   # phase 2: E_0..E_4; phase 3: V_1..V_4 (first four)
        fields = (sU, sV, sW, sU, sT)   # K (index 3) is loaded into the u buffer after the u pass
        wbufs = (sS, sS5, sS6)          # hyper face weights of orders 4, 5, 6
        if cutlass.const_expr(DBUF):
            # Q: the second weight set (every face index a pass writes: (B - 1) NA + L + R for x, (L + R) B else).
            WSZ = (B - 1) * NA + L + R if D == 0 else (L + R) * B
            sQ4 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(WSZ), byte_alignment=16)
            sQ5 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(WSZ), byte_alignment=16)
            sQ6 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(WSZ), byte_alignment=16)
            wbufs2 = (sQ4, sQ5, sQ6)
        else:
            wbufs2 = wbufs

        vol = Z * Y * X
        ovol = Zo * Y * X
        # Tile origin: s0 = first owned axis position of the tile, across origin, fixed coords.
        if cutlass.const_expr(D == 0):
            x0 = bx * L
            y0 = by * B
            zo_t = bz
            s0 = x0
            n_axis = X
        elif cutlass.const_expr(D == 1):
            x0 = bx * B
            y0 = by * L
            zo_t = bz
            s0 = y0
            n_axis = Y
        else:
            if cutlass.const_expr(GRIDZ and GORD == 1):
                # G: grid (z tiles, x tiles, y).
                x0 = by * B
                y0 = bz
                zo_t = bx * L
            elif cutlass.const_expr(GRIDZ):
                # G: grid (x tiles, z tiles, y).
                x0 = bx * B
                y0 = bz
                zo_t = by * L
            else:
                x0 = bx * B
                y0 = by
                zo_t = bz * L
            s0 = zo_t + z_off
            n_axis = Z

        # FP64 constants (all from the buffer: no literal materialization).
        zero = gC[C_ZERO]
        one = gC[C_ONE]
        half = gC[C_HALF]
        if cutlass.const_expr(GUARD or KAP):
            zero2 = gC[C_ZERO2]
        cE = (gC[C_DRP], gC[C_DRP + 1], gC[C_DRP + 2])
        cV = (gC[C_D6], gC[C_D6 + 1], gC[C_D6 + 2])
        c_h = gC[C_H]
        c_h2 = gC[C_H2]
        c_tt = gC[C_TT]
        c_den = gC[C_DEN]

        # ---------------------------------------------------------------- staging map
        # Entry e of a shared buffer <-> (row a in [0, NA), line b in [0, B)); identity layout:
        #   D == 0: e = b * NA + a ;  D >= 1: e = a * B + b.
        # Global padded flat index of every staging entry this thread owns.
        def deriv_ok(s):
            ok = s >= 0
            if cutlass.const_expr(RIM_LOCAL):
                ok = ok & (s >= 3) & (s < n_axis - 3)
            if cutlass.const_expr(GLOBAL_Z):
                g = s + gz_first
                ok = ok & (g >= 3) & (g < gnz - 3)
            return ok

        def wrap_row(v):
            # Row index v = s0 + a - R (a in [0, NA)) wrapped into [0, n_axis): with J one conditional add / subtract
            # (v lies in [-R, n_axis + NA - R), exact when n_axis >= NA), the modulo otherwise.
            wv_ = v
            if cutlass.const_expr(WRAPJ):
                if wv_ < 0:
                    wv_ = wv_ + n_axis
                if wv_ >= n_axis:
                    wv_ = wv_ - n_axis
                if n_axis < NA:
                    wv_ = (v + 8 * n_axis) % n_axis
            else:
                wv_ = (v + 8 * n_axis) % n_axis
            return wv_

        gidx = []
        srow = []
        srow_ok = []
        for j in cutlass.range_constexpr(NLOAD):
            em = tid + j * T
            if cutlass.const_expr(D == 0):
                ra = em % NA
                rb = em // NA
            else:
                rb = em % B
                ra = em // B
            sm = wrap_row(s0 + ra - R)
            if cutlass.const_expr(D == 0):
                yy = y0 + rb
                if yy >= Y:
                    yy = Y - 1
                im = ((zo_t + z_off) * Y + yy) * X + sm
            elif cutlass.const_expr(D == 1):
                xx = x0 + rb
                if xx >= X:
                    xx = X - 1
                im = ((zo_t + z_off) * Y + sm) * X + xx
            else:
                xx = x0 + rb
                if xx >= X:
                    xx = X - 1
                im = (sm * Y + y0) * X + xx
            gidx.append(im)
            srow.append(sm)
            srow_ok.append(deriv_ok(sm))

        # cp.async helpers. A function called inside a staged (dynamic) if / for must not capture kernel
        # values (DSL closure check), so the atom and layout are arguments and only the cute module is captured.
        def acp(atom, lay, gsrc, goff, sdst, soff):
            # One FP64 (8 bytes): gsrc[goff] -> sdst[soff].
            cute.copy(atom, cute.make_tensor(gsrc.iterator + goff, lay), cute.make_tensor(sdst.iterator + soff, lay))

        def acp2(atom, lay, gsrc, goff, sdst, soff):
            # One entry pair (16 bytes): gsrc[goff:goff+2] -> sdst[soff:soff+2]; both offsets are even (launch
            # check: X even, 16-byte aligned bases).
            cute.copy(atom, cute.make_tensor(gsrc.iterator + cute.assume(goff, divby=2), lay),
                      cute.make_tensor(sdst.iterator + cute.assume(soff, divby=2), lay))

        if cutlass.const_expr(WIDE):
            # Copy units are entry pairs: global flat index of the first entry of each pair this thread copies.
            uidx = []
            for j in cutlass.range_constexpr(NPL):
                pw = tid + j * T
                pe0 = 2 * pw
                if cutlass.const_expr(D == 0):
                    pa = pe0 % NA
                    pb = pe0 // NA
                else:
                    pb = pe0 % B
                    pa = pe0 // B
                psm = wrap_row(s0 + pa - R)
                if cutlass.const_expr(D == 0):
                    pyy = y0 + pb
                    if pyy >= Y:
                        pyy = Y - 1
                    pim = ((zo_t + z_off) * Y + pyy) * X + psm
                elif cutlass.const_expr(D == 1):
                    pxx = x0 + pb
                    if pxx > X - 2:
                        pxx = X - 2
                    pim = ((zo_t + z_off) * Y + psm) * X + pxx
                else:
                    pxx = x0 + pb
                    if pxx > X - 2:
                        pxx = X - 2
                    pim = (psm * Y + y0) * X + pxx
                uidx.append(pim)
            acpu = acp2
            UN, UPT, UMUL = NPAIR, NPL, 2
        else:
            # Copy units are the staging entries themselves (thread-private: entry e = tid + j * T).
            uidx = gidx
            acpu = acp
            UN, UPT, UMUL = NS, NLOAD, 1

        # Output cells of this thread: shared index, axis position, global coordinates.
        cell_e = []
        cell_r = []
        cell_s = []
        cell_x = []
        cell_y = []
        cell_zo = []
        for j in cutlass.range_constexpr(NC):
            lin = tid + j * T
            if cutlass.const_expr(D == 0):
                ca = lin % L
                cb = lin // L
                cell_e.append(cb * NA + ca + R)
                cell_x.append(x0 + ca)
                cell_y.append(y0 + cb)
                cell_zo.append(zo_t)
            else:
                if cutlass.const_expr(PAIR and NC == 2 and 2 * (T // B) == L):
                    cb = tid % B
                    ca = 2 * (tid // B) + j
                else:
                    cb = lin % B
                    ca = lin // B
                cell_e.append((ca + R) * B + cb)
                cell_x.append(x0 + cb)
                if cutlass.const_expr(D == 1):
                    cell_y.append(y0 + ca)
                    cell_zo.append(zo_t)
                else:
                    cell_y.append(y0)
                    cell_zo.append(zo_t + ca)
            cell_r.append(ca + R)
            cell_s.append(s0 + ca)

        def prefetch_epilogue():
            # F: prefetch.global.L2 of every auxiliary entry the PML epilogue will read for the thread's in-box
            # cells (aux; the rollback boxes at stages 2 / 3; FBETA: the beta inputs), same addresses as there.
            for j in cutlass.range_constexpr(NC):
                xf = cell_x[j]
                yf = cell_y[j]
                zf = cell_zo[j]
                if xf < X and yf < Y and zf < Zo:
                    if cutlass.const_expr(D == 0):
                        cof = xf
                    elif cutlass.const_expr(D == 1):
                        cof = yf
                    else:
                        cof = zf
                    f0 = (cof >= lo0) & (cof < hi0)
                    f1 = cof < 0
                    if cutlass.const_expr(NBOX == 2):
                        f1 = (cof >= lo1) & (cof < hi1)
                    if f0 or f1:
                        fw0 = hi0 - lo0
                        fw1 = hi1 - lo1
                        if cutlass.const_expr(D == 0):
                            fo0 = (zf * Y + yf) * fw0 + (xf - lo0)
                            fs0 = Zo * Y * fw0
                            fo1 = (zf * Y + yf) * fw1 + (xf - lo1)
                            fs1 = Zo * Y * fw1
                        elif cutlass.const_expr(D == 1):
                            fo0 = (zf * fw0 + (yf - lo0)) * X + xf
                            fs0 = Zo * fw0 * X
                            fo1 = (zf * fw1 + (yf - lo1)) * X + xf
                            fs1 = Zo * fw1 * X
                        else:
                            fo0 = ((zf - lo0) * Y + yf) * X + xf
                            fs0 = fw0 * Y * X
                            fo1 = ((zf - lo1) * Y + yf) * X + xf
                            fs1 = fw1 * Y * X
                        for c in cutlass.range_constexpr(5):
                            if f0:
                                _prefetch_l2(gA0.iterator + (c * fs0 + fo0))
                                if stage >= 2:
                                    _prefetch_l2(gB0.iterator + (c * fs0 + fo0))
                            if cutlass.const_expr(NBOX == 2):
                                if f1:
                                    _prefetch_l2(gA1.iterator + (c * fs1 + fo1))
                                    if stage >= 2:
                                        _prefetch_l2(gB1.iterator + (c * fs1 + fo1))
                        if cutlass.const_expr(FBETA and BETA):
                            icf = ((zf + z_off) * Y + yf) * X + xf
                            _prefetch_l2(gF.iterator + (D * vol + icf))
                            _prefetch_l2(gP.iterator + icf)
                            for c in cutlass.range_constexpr(1, 5):
                                _prefetch_l2(gQ.iterator + (c * vol + icf))

        if cutlass.const_expr(OPRE):
            # O: owned q of this thread's cells for the epilogue's q * 0 (joins the phase-1 group under C).
            for j in cutlass.range_constexpr(NC):
                xo = cell_x[j]
                yo = cell_y[j]
                zoo = cell_zo[j]
                if xo < X and yo < Y and zoo < Zo:
                    iqo = ((zoo + z_off) * Y + yo) * X + xo
                    for c in cutlass.range_constexpr(5):
                        acp(cpa1, cpl1, gQ, c * vol + iqo, sQc, c * (L * B) + tid + j * T)
            if cutlass.const_expr(not ASYNC):
                cute.arch.cp_async_commit_group()

        # ---------------------------------------------------------------- phase 1: fields, mu, metric
        # `e` is assigned at top level by the plain staging below and reassigned inside the staged busy region
        # (phase 3); under C the plain staging is not traced, so bind it here (one type on every path).
        e = tid
        if cutlass.const_expr(ASYNC):
            # Phase 1 and the raw phase-2 inputs (p -> S, q1..q4 -> S5..S8) in one cp.async group.
            for j in cutlass.range_constexpr(UPT):
                un1 = tid + j * T
                if un1 < UN:
                    so1 = un1 * UMUL
                    go1 = uidx[j]
                    acpu(cpa, cpl, gF, go1, sU, so1)
                    acpu(cpa, cpl, gF, vol + go1, sV, so1)
                    acpu(cpa, cpl, gF, 2 * vol + go1, sW, so1)
                    acpu(cpa, cpl, gF, 4 * vol + go1, sT, so1)
                    acpu(cpa, cpl, gMu, go1, sMu, so1)
                    acpu(cpa, cpl, gP, go1, sS, so1)
                    acpu(cpa, cpl, gQ, vol + go1, sS5, so1)
                    acpu(cpa, cpl, gQ, 2 * vol + go1, sS6, so1)
                    acpu(cpa, cpl, gQ, 3 * vol + go1, sS7, so1)
                    acpu(cpa, cpl, gQ, 4 * vol + go1, sS8, so1)
            cute.arch.cp_async_commit_group()
        elif cutlass.const_expr(BATCHLD):
            # gidx of an entry >= NS is still in bounds (wrapped row, clamped line): load everything first.
            l1 = []
            for j in cutlass.range_constexpr(NLOAD):
                ib1 = gidx[j]
                l1.append((gF[ib1], gF[vol + ib1], gF[2 * vol + ib1], gF[4 * vol + ib1], gMu[ib1]))
            for j in cutlass.range_constexpr(NLOAD):
                e = tid + j * T
                if e < NS:
                    sU[e] = l1[j][0]
                    sV[e] = l1[j][1]
                    sW[e] = l1[j][2]
                    sT[e] = l1[j][3]
                    sMu[e] = l1[j][4]
        else:
            for j in cutlass.range_constexpr(NLOAD):
                e = tid + j * T
                if e < NS:
                    i1 = gidx[j]
                    sU[e] = gF[i1]
                    sV[e] = gF[vol + i1]
                    sW[e] = gF[2 * vol + i1]
                    sT[e] = gF[4 * vol + i1]
                    sMu[e] = gMu[i1]
        if cutlass.const_expr(ASYNC3 == 2):
            # E: raw phase-3 inputs (divergence, S_iD) into the extra buffers, a second group.
            for j in cutlass.range_constexpr(UPT):
                un3a = tid + j * T
                if un3a < UN:
                    so3a = un3a * UMUL
                    go3a = uidx[j]
                    acpu(cpa, cpl, gDv, go3a, dbuf3, so3a)
                    for i in cutlass.range_constexpr(3):
                        acpu(cpa, cpl, gG, SIDX[(i, D)] * vol + go3a, sbuf3[i], so3a)
            cute.arch.cp_async_commit_group()
        if cutlass.const_expr(PREF and PML and FAT == 0):
            prefetch_epilogue()
        if cutlass.const_expr(SKIP):
            if tid == 0:
                sFlag[0] = zero
                if cutlass.const_expr(ASYNC3 == 1):
                    sFlag[1] = zero
        if cutlass.const_expr(MESH):
            for j in cutlass.range_constexpr((NA + T - 1) // T):
                ah = tid + j * T
                # (wrapped outside the staged if: wrap_row captures kernel values; unused for ah >= NA)
                hrow = wrap_row(s0 + ah - R)
                if ah < NA:
                    sH[ah] = gHm[hrow]
        if cutlass.const_expr(not ASYNC):
            # (C: the barrier after the in-place flux formation covers sH and the flags.)
            cute.arch.sync_threads()

        # Velocity component along j as a shared buffer.
        uD = fields[D]

        # ---------------------------------------------------------------- phase 2: -DRP7(E)/h
        # All five Euler-flux components are staged in one pass (one barrier), then differenced.
        res = [[zero for _ in range(5)] for _ in range(NC)]
        if cutlass.const_expr(ASYNC):
            # The copies of an entry were issued by this thread: wait for its own group, then form the five
            # fluxes in place (p, q1..q4 in S, S5..S8 -> q_D, E_1..E_4), the same expressions as below.
            cute.arch.cp_async_wait_group(1 if ASYNC3 == 2 else 0)
            if cutlass.const_expr(WIDE):
                cute.arch.sync_threads()        # pairs were copied by other threads
            for j in cutlass.range_constexpr(NLOAD):
                ea2 = tid + j * T
                if ea2 < NS:
                    u2a = uD[ea2]
                    pva = sS[ea2]
                    q1a = sS5[ea2]
                    q2a = sS6[ea2]
                    q3a = sS7[ea2]
                    q4a = sS8[ea2]
                    f1a = q1a * u2a
                    f2a = q2a * u2a
                    f3a = q3a * u2a
                    if cutlass.const_expr(D == 0):
                        f1a = f1a + pva
                        sS[ea2] = q1a
                    elif cutlass.const_expr(D == 1):
                        f2a = f2a + pva
                        sS[ea2] = q2a
                    else:
                        f3a = f3a + pva
                        sS[ea2] = q3a
                    sS5[ea2] = f1a
                    sS6[ea2] = f2a
                    sS7[ea2] = f3a
                    sS8[ea2] = (q4a + pva) * u2a
        else:
            if cutlass.const_expr(BATCHLD):
                l2 = []
                for j in cutlass.range_constexpr(NLOAD):
                    ib2 = gidx[j]
                    l2.append((gP[ib2], gQ[vol + ib2], gQ[2 * vol + ib2], gQ[3 * vol + ib2], gQ[4 * vol + ib2]))
            for j in cutlass.range_constexpr(NLOAD):
                e = tid + j * T
                if e < NS:
                    i2 = gidx[j]
                    u2 = uD[e]
                    if cutlass.const_expr(BATCHLD):
                        pv = l2[j][0]
                        q1 = l2[j][1]
                        q2 = l2[j][2]
                        q3 = l2[j][3]
                        q4 = l2[j][4]
                    else:
                        pv = gP[i2]
                        q1 = gQ[vol + i2]
                        q2 = gQ[2 * vol + i2]
                        q3 = gQ[3 * vol + i2]
                        q4 = gQ[4 * vol + i2]
                    e1 = q1 * u2
                    e2 = q2 * u2
                    e3 = q3 * u2
                    if cutlass.const_expr(D == 0):
                        e1 = e1 + pv
                        sS[e] = q1
                    elif cutlass.const_expr(D == 1):
                        e2 = e2 + pv
                        sS[e] = q2
                    else:
                        e3 = e3 + pv
                        sS[e] = q3
                    sS5[e] = e1
                    sS6[e] = e2
                    sS7[e] = e3
                    sS8[e] = (q4 + pv) * u2
        cute.arch.sync_threads()
        if cutlass.const_expr(ASYNC3 == 1 and SKIP):
            # Early half of the viscous gate (S): the mu vote, so the phase-3 copies below are issued only
            # by CTAs that cannot skip (a mu violation makes the CTA busy whatever its res).
            if cutlass.const_expr(D == 2):
                reach_v = z_off + Zo - 1 + R
            else:
                reach_v = n_axis - 1 + R
            muv = zero
            for j in cutlass.range_constexpr(NLOAD):
                ev = tid + j * T
                if ev < NS:
                    if cutlass.const_expr(D == 0):
                        erow_v = ev % NA
                    else:
                        erow_v = ev // B
                    if (sMu[ev] != zero) & (s0 + erow_v - R <= reach_v):
                        muv = one
            if muv != zero:
                sFlag[0] = one
                sFlag[1] = one
        for c in cutlass.range_constexpr(5):
            sb = sbufs[c]
            for j in cutlass.range_constexpr(NC):
                ce = cell_e[j]
                acc = cE[0] * (sb[ce + STEP] - sb[ce - STEP])
                acc = acc + cE[1] * (sb[ce + 2 * STEP] - sb[ce - 2 * STEP])
                acc = acc + cE[2] * (sb[ce + 3 * STEP] - sb[ce - 3 * STEP])
                res[j][c] = acc
        cute.arch.sync_threads()
        if cutlass.const_expr(ASYNC3 == 1):
            # S5..S8 are idle now: the raw phase-3 inputs fly during the h division and the gate.
            if cutlass.const_expr(SKIP):
                issue_d = sFlag[1] != zero
            else:
                issue_d = tid >= 0
            if issue_d:
                for j in cutlass.range_constexpr(UPT):
                    un3b = tid + j * T
                    if un3b < UN:
                        so3b = un3b * UMUL
                        go3b = uidx[j]
                        acpu(cpa, cpl, gDv, go3b, dbuf3, so3b)
                        for i in cutlass.range_constexpr(3):
                            acpu(cpa, cpl, gG, SIDX[(i, D)] * vol + go3b, sbuf3[i], so3b)
                cute.arch.cp_async_commit_group()

        # Divide by h at the output cell and apply the rim mask; d_c = -e_c.
        hcell = []
        okcell = []
        for j in cutlass.range_constexpr(NC):
            if cutlass.const_expr(MESH):
                h = sH[cell_r[j]]
            else:
                h = c_h
            hcell.append(h)
            okcell.append(deriv_ok(cell_s[j]))
            for c in cutlass.range_constexpr(5):
                v = zero
                if okcell[j]:
                    v = res[j][c] / h
                res[j][c] = -v

        # ---------------------------------------------------------------- viscous gate (S)
        if cutlass.const_expr(SKIP):
            # Only staged rows that can reach a stored cell count: tail tiles stage wrapped rows
            # (e.g. the bottom halo) that influence no valid output.
            if cutlass.const_expr(D == 2):
                reach = z_off + Zo - 1 + R
            else:
                reach = n_axis - 1 + R
            viol = zero
            if cutlass.const_expr(ASYNC3 != 1):     # (D: the mu half was voted after phase 2)
                for j in cutlass.range_constexpr(NLOAD):
                    e = tid + j * T
                    if e < NS:
                        if cutlass.const_expr(D == 0):
                            erow = e % NA
                        else:
                            erow = e // B
                        if (sMu[e] != zero) & (s0 + erow - R <= reach):
                            viol = one
            for j in cutlass.range_constexpr(NC):
                for c in cutlass.range_constexpr(1, 5):
                    if okcell[j] & (res[j][c] == zero):
                        viol = one
            if viol != zero:
                sFlag[0] = one
            cute.arch.sync_threads()
            busy = sFlag[0] != zero
        else:
            busy = tid >= 0
        if cutlass.const_expr(PREF and PML and FAT == 1):
            prefetch_epilogue()
        # res crosses the (CTA-uniform) dynamic region through a register tensor.
        rt = cute.make_rmem_tensor(cute.make_layout(NC * 5), cutlass.Float64)
        for j in cutlass.range_constexpr(NC):
            for c in cutlass.range_constexpr(1, 5):
                if cutlass.const_expr(SKIP):
                    # Skip outcome: rim cells end at +0 (see S above), every other cell unchanged.
                    sv = zero
                    if okcell[j]:
                        sv = res[j][c]
                    rt[j * 5 + c] = sv
                else:
                    rt[j * 5 + c] = res[j][c]
        if busy:
            # ---------------------------------------------------------------- phase 3: +D6(V)/h
            # All four viscous-flux components (stresses t0..t2 and the energy flux t3) staged in one pass.
            if cutlass.const_expr(ASYNC3 == 1 and SKIP):
                if sFlag[1] == zero:
                    # Busy through a zero res only: no copy was issued after phase 2.
                    for j in cutlass.range_constexpr(UPT):
                        un3c = tid + j * T
                        if un3c < UN:
                            so3c = un3c * UMUL
                            go3c = uidx[j]
                            acpu(cpa, cpl, gDv, go3c, dbuf3, so3c)
                            for i in cutlass.range_constexpr(3):
                                acpu(cpa, cpl, gG, SIDX[(i, D)] * vol + go3c, sbuf3[i], so3c)
                    cute.arch.cp_async_commit_group()
            if cutlass.const_expr(ASYNC3):
                cute.arch.cp_async_wait_group(0)
                if cutlass.const_expr(WIDE):
                    cute.arch.sync_threads()    # pairs were copied by other threads
            if cutlass.const_expr(BATCHLD and not ASYNC3):
                l3 = []
                for j in cutlass.range_constexpr(NLOAD):
                    ib3 = gidx[j]
                    if cutlass.const_expr(STRAIN):
                        l3.append((gDv[ib3], [gG[SIDX[(i, D)] * vol + ib3] for i in range(3)], None,
                                   zero if cutlass.const_expr(KAP) else gKp[ib3]))
                    else:
                        l3.append((gDv[ib3], [gG[(i * 3 + D) * vol + ib3] for i in range(3)],
                                   [gG[(D * 3 + i) * vol + ib3] for i in range(3)],
                                   zero if cutlass.const_expr(KAP) else gKp[ib3]))
            for j in cutlass.range_constexpr(NLOAD):
                e = tid + j * T
                if e < NS:
                    i3 = gidx[j]
                    mu = sMu[e]
                    if cutlass.const_expr(ASYNC3):
                        dd = c_tt * dbuf3[e]
                    elif cutlass.const_expr(BATCHLD):
                        dd = c_tt * l3[j][0]
                    else:
                        dd = c_tt * gDv[i3]
                    ts = []
                    for i in cutlass.range_constexpr(3):
                        if cutlass.const_expr(ASYNC3):
                            # (D: S5..S7 are read here before V_1..V_3 overwrite them below.)
                            si = sbuf3[i][e]
                        elif cutlass.const_expr(STRAIN and BATCHLD):
                            si = l3[j][1][i]
                        elif cutlass.const_expr(STRAIN):
                            # S_iD = G_iD + G_Di, formed by the prepare (IEEE addition commutes: same bits).
                            si = gG[SIDX[(i, D)] * vol + i3]
                        elif cutlass.const_expr(BATCHLD):
                            si = l3[j][1][i] + l3[j][2][i]
                        else:
                            si = gG[(i * 3 + D) * vol + i3] + gG[(D * 3 + i) * vol + i3]
                        if cutlass.const_expr(i == D):
                            ts.append(mu * (si - dd))
                        else:
                            ts.append(mu * (si - dd * zero))
                    sS[e] = ts[0]
                    sS5[e] = ts[1]
                    sS6[e] = ts[2]
                    work = sU[e] * ts[0]
                    work = work + sV[e] * ts[1]
                    work = work + sW[e] * ts[2]
                    if cutlass.const_expr(D == 0):
                        arow = e % NA
                    else:
                        arow = e // B
                    dT = zero
                    if arow >= 3 and arow < NA - 3:
                        at = cV[0] * (sT[e + STEP] - sT[e - STEP])
                        at = at + cV[1] * (sT[e + 2 * STEP] - sT[e - 2 * STEP])
                        at = at + cV[2] * (sT[e + 3 * STEP] - sT[e - 3 * STEP])
                        if cutlass.const_expr(MESH):
                            at = at / sH[arow]
                        else:
                            at = at / c_h
                        if srow_ok[j]:
                            dT = at
                    if cutlass.const_expr(KAP):
                        kq = (one if mu == zero else mu) / c_den
                        kpv = mu if mu == zero2 else kq
                    elif cutlass.const_expr(BATCHLD and not ASYNC3):
                        kpv = l3[j][3]
                    else:
                        kpv = gKp[i3]
                    sS7[e] = work + kpv * dT
            cute.arch.sync_threads()
            for c in cutlass.range_constexpr(4):
                sb = sbufs[c]
                for j in cutlass.range_constexpr(NC):
                    ce = cell_e[j]
                    acc = cV[0] * (sb[ce + STEP] - sb[ce - STEP])
                    acc = acc + cV[1] * (sb[ce + 2 * STEP] - sb[ce - 2 * STEP])
                    acc = acc + cV[2] * (sb[ce + 3 * STEP] - sb[ce - 3 * STEP])
                    v = zero
                    if okcell[j]:
                        if cutlass.const_expr(GUARD):
                            qv = (one if acc == zero else acc) / hcell[j]
                            v = acc if acc == zero2 else qv
                        else:
                            v = acc / hcell[j]
                    res[j][c + 1] = res[j][c + 1] + v
            cute.arch.sync_threads()

            # ---------------------------------------------------------------- phase 4: hyper responses
            # Field order u, K, v, w, T (K is loaded into the u buffer once u is done); every field's
            # response is independent, and the components combine below in the reference order.
            rK = [zero for _ in range(NC)]
            coefs = []
            weights = []
            for K in cutlass.range_constexpr(4, 7):
                CB = C_COEF + (K - 4) * (K + 3) // 2
                coefs.append([gC[CB + n] for n in range(K)])
                weights.append(gC[C_W + K - 4])
            NW = (L + R) * B                 # rows [0, L + R): every W_K row any output cell reads
            if cutlass.const_expr(MIDCACHE):
                # Thread-private: the field passes below map w -> (wa, we) identically, so each thread
                # reads back only the faces it wrote (no barrier needed).
                if cutlass.const_expr(MIDCACHE == 2):
                    # K = 6 goes into the mu buffer itself: keep it in a register until every thread has
                    # read mu (one barrier), then store.
                    m6 = cute.make_rmem_tensor(cute.make_layout((NW + T - 1) // T), cutlass.Float64)
                for j in cutlass.range_constexpr((NW + T - 1) // T):
                    wqi = tid + j * T
                    if wqi < NW:
                        if cutlass.const_expr(D == 0):
                            waq = wqi % (L + R)
                            weq = (wqi // (L + R)) * NA + waq
                        else:
                            waq = wqi // B
                            weq = waq * B + wqi % B
                        for K in cutlass.range_constexpr(4, 7):
                            if waq >= R - K:
                                midq = sMu[weq + (K // 2) * STEP]
                                if cutlass.const_expr(K % 2 == 1):
                                    midq = half * (midq + sMu[weq + (K // 2 + 1) * STEP])
                                if cutlass.const_expr(MESH):
                                    hq = sH[waq + K // 2]
                                    if cutlass.const_expr(K % 2 == 1):
                                        hq = half * (hq + sH[waq + K // 2 + 1])
                                    if cutlass.const_expr(GUARD):
                                        mqq = (one if midq == zero else midq) / hq
                                        midq = midq if midq == zero2 else mqq
                                    else:
                                        midq = midq / hq
                                if cutlass.const_expr(MIDCACHE == 2 and K == 6):
                                    m6[j] = midq
                                else:
                                    mbufs[K - 4][weq] = midq
                if cutlass.const_expr(MIDCACHE == 2):
                    cute.arch.sync_threads()
                    for j in cutlass.range_constexpr((NW + T - 1) // T):
                        wqi = tid + j * T
                        if wqi < NW:
                            if cutlass.const_expr(D == 0):
                                weq = (wqi // (L + R)) * NA + wqi % (L + R)
                            else:
                                weq = (wqi // B) * B + wqi % B
                            sMu[weq] = m6[j]
            for f in cutlass.range_constexpr(5):
                fidx = (0, 3, 1, 2, 4)[f]
                buf = fields[fidx]
                wset = wbufs2 if f % 2 == 1 else wbufs      # (Q: K and w use the second set)
                if cutlass.const_expr(fidx == 3 and KIN):
                    # u pass done (barrier above): K = 0.5 |u|^2 over the thread's own entries, in place.
                    for j in cutlass.range_constexpr(NLOAD):
                        e = tid + j * T
                        if e < NS:
                            ku = sU[e]
                            kv = sV[e]
                            kw = sW[e]
                            sU[e] = half * ((ku * ku + kv * kv) + kw * kw)
                    cute.arch.sync_threads()
                elif cutlass.const_expr(fidx == 3):
                    if cutlass.const_expr(BATCHLD):
                        lk = [gF[3 * vol + gidx[j]] for j in range(NLOAD)]
                        for j in cutlass.range_constexpr(NLOAD):
                            e = tid + j * T
                            if e < NS:
                                sU[e] = lk[j]
                    else:
                        for j in cutlass.range_constexpr(NLOAD):
                            e = tid + j * T
                            if e < NS:
                                sU[e] = gF[3 * vol + gidx[j]]
                    cute.arch.sync_threads()
                for j in cutlass.range_constexpr((NW + T - 1) // T):
                    w = tid + j * T
                    if w < NW:
                        if cutlass.const_expr(D == 0):
                            wa = w % (L + R)
                            we = (w // (L + R)) * NA + wa
                        else:
                            wa = w // B
                            we = wa * B + w % B
                        dl = [buf[we + (n + 1) * STEP] - buf[we + n * STEP] for n in range(6)]
                        for K in cutlass.range_constexpr(4, 7):
                            if wa >= R - K:
                                cf = coefs[K - 4]
                                gw = cf[0] * dl[0]
                                for n in cutlass.range_constexpr(1, K):
                                    gw = gw + cf[n] * dl[n]
                                if cutlass.const_expr(MIDCACHE):
                                    mid = mbufs[K - 4][we]
                                else:
                                    mid = sMu[we + (K // 2) * STEP]
                                    if cutlass.const_expr(K % 2 == 1):
                                        mid = half * (mid + sMu[we + (K // 2 + 1) * STEP])
                                if cutlass.const_expr(MESH and not MIDCACHE):
                                    hmid = sH[wa + K // 2]
                                    if cutlass.const_expr(K % 2 == 1):
                                        hmid = half * (hmid + sH[wa + K // 2 + 1])
                                    if cutlass.const_expr(GUARD):
                                        mq = (one if mid == zero else mid) / hmid
                                        mid = mid if mid == zero2 else mq
                                    else:
                                        mid = mid / hmid
                                wv = gw * mid
                                if cutlass.const_expr(fidx == 4):
                                    if cutlass.const_expr(GUARD):
                                        wq = (one if wv == zero else wv) / c_den
                                        wv = wv if wv == zero2 else wq
                                    else:
                                        wv = wv / c_den
                                wset[K - 4][we] = wv
                cute.arch.sync_threads()
                if cutlass.const_expr(ROUT and fidx == 2):
                    # R: u / K, v and w are done with their field buffers: out components 0..3 of this thread's
                    # cells into them (they fly during the rest of this pass and the T pass).
                    for j in cutlass.range_constexpr(NC):
                        xr = cell_x[j]
                        yr = cell_y[j]
                        zr = cell_zo[j]
                        if xr < X and yr < Y and zr < Zo:
                            oir = (zr * Y + yr) * X + xr
                            for c in cutlass.range_constexpr(4):
                                acp(cpa1, cpl1, gOut, c * ovol + oir, sF4, c * (L * B) + tid + j * T)
                    cute.arch.cp_async_commit_group()
                if cutlass.const_expr(ROUT and fidx == 4):
                    # ... and T has staged its weights: component 4 (into the tail of w and the head of T).
                    for j in cutlass.range_constexpr(NC):
                        xr4 = cell_x[j]
                        yr4 = cell_y[j]
                        zr4 = cell_zo[j]
                        if xr4 < X and yr4 < Y and zr4 < Zo:
                            acp(cpa1, cpl1, gOut, 4 * ovol + (zr4 * Y + yr4) * X + xr4, sF4, 4 * (L * B) + tid + j * T)
                    cute.arch.cp_async_commit_group()
                for j in cutlass.range_constexpr(NC):
                    ce = cell_e[j]
                    if cutlass.const_expr(MESH):
                        h2 = hcell[j]
                    else:
                        h2 = c_h2
                    r = zero
                    for K in cutlass.range_constexpr(4, 7):
                        cf = coefs[K - 4]
                        sw = wset[K - 4]
                        acc = cf[0] * (sw[ce - STEP] - sw[ce])
                        for mm in cutlass.range_constexpr(1, K):
                            acc = acc + cf[mm] * (sw[ce - (mm + 1) * STEP] - sw[ce - mm * STEP])
                        if cutlass.const_expr(GUARD):
                            tw = weights[K - 4] * acc
                            tq = (one if tw == zero else tw) / h2
                            r = r - (tw if tw == zero2 else tq)
                        else:
                            r = r - (weights[K - 4] * acc) / h2
                    if cutlass.const_expr(FREEZE):
                        gfr = cell_s[j] + f_first
                        rr = zero
                        if gfr >= 3 and gfr < f_total - 3:
                            rr = r
                        r = rr
                    if cutlass.const_expr(fidx < 3):
                        res[j][fidx + 1] = res[j][fidx + 1] + r
                    elif cutlass.const_expr(fidx == 3):
                        rK[j] = r
                    else:
                        res[j][4] = res[j][4] + (rK[j] + r)
                if cutlass.const_expr(not ((NOFINAL and f in (0, 4)) or (DBUF and f in (1, 2, 3)))):
                    # (N: the K formation after the u pass is thread-private and the barrier before the K weights
                    # orders the u responses before any overwrite; after the T pass only thread-private shared data
                    # (R / O copies) is read. Q: the next pass writes the other weight set, and the barrier after
                    # its weights orders this pass's reads before the set is written again.)
                    cute.arch.sync_threads()

            for j in cutlass.range_constexpr(NC):
                for c in cutlass.range_constexpr(1, 5):
                    rt[j * 5 + c] = res[j][c]
        if cutlass.const_expr(ASYNC3 == 2):
            cute.arch.cp_async_wait_group(0)    # a skipping CTA never waited for its E group
        if cutlass.const_expr(ROUT and SKIP):
            if sFlag[0] == zero:
                # R, a CTA that skipped phases 3-4: every field buffer is idle, copy all five components now.
                for j in cutlass.range_constexpr(NC):
                    xs = cell_x[j]
                    ys = cell_y[j]
                    zs = cell_zo[j]
                    if xs < X and ys < Y and zs < Zo:
                        ois = (zs * Y + ys) * X + xs
                        for c in cutlass.range_constexpr(5):
                            acp(cpa1, cpl1, gOut, c * ovol + ois, sF4, c * (L * B) + tid + j * T)
                cute.arch.cp_async_commit_group()
        for j in cutlass.range_constexpr(NC):
            for c in cutlass.range_constexpr(1, 5):
                res[j][c] = rt[j * 5 + c]

        # ---------------------------------------------------------------- phase 5: PML coupling, accumulate
        if cutlass.const_expr((OPRE and not ASYNC) or ROUT):
            cute.arch.cp_async_wait_group(0)    # the O group (under C it completed with phase 1) / R's out copies
        if cutlass.const_expr(PML):
            dt = gDt[0]
            beta = gC[C_BETA]
        for j in cutlass.range_constexpr(NC):
            x = cell_x[j]
            y = cell_y[j]
            zo = cell_zo[j]
            if x < X and y < Y and zo < Zo:
                oidx = (zo * Y + y) * X + x
                if cutlass.const_expr(INIT):
                    # First direction of an RHS: out starts as owned(q) * 0 (signed zeros / NaN kept), formed
                    # here instead of by a separate zeroing kernel plus an out read.
                    iq = ((zo + z_off) * Y + y) * X + x
                    if cutlass.const_expr(OPRE):
                        ov0 = [sQc[c * (L * B) + tid + j * T] * zero for c in range(5)]
                    else:
                        ov0 = [gQ[c * vol + iq] * zero for c in range(5)]
                if cutlass.const_expr(not PML):
                    if cutlass.const_expr(INIT):
                        for c in cutlass.range_constexpr(5):
                            gOut[c * ovol + oidx] = ov0[c] + res[j][c]
                    elif cutlass.const_expr(BATCH):
                        if cutlass.const_expr(ROUT):
                            ov = [sF4[c * (L * B) + tid + j * T] for c in range(5)]
                        else:
                            ov = [gOut[c * ovol + oidx] for c in range(5)]
                        for c in cutlass.range_constexpr(5):
                            gOut[c * ovol + oidx] = ov[c] + res[j][c]
                    else:
                        for c in cutlass.range_constexpr(5):
                            gOut[c * ovol + oidx] = gOut[c * ovol + oidx] + res[j][c]
                elif cutlass.const_expr(BATCH):
                    if cutlass.const_expr(D == 0):
                        coord = x
                    elif cutlass.const_expr(D == 1):
                        coord = y
                    else:
                        coord = zo
                    in0 = (coord >= lo0) & (coord < hi0)
                    in1 = coord < 0
                    if cutlass.const_expr(NBOX == 2):
                        in1 = (coord >= lo1) & (coord < hi1)
                    if cutlass.const_expr(INIT):
                        ov = ov0
                    elif cutlass.const_expr(ROUT):
                        ov = [sF4[c * (L * B) + tid + j * T] for c in range(5)]
                    else:
                        ov = [gOut[c * ovol + oidx] for c in range(5)]
                    if in0 or in1:
                        pc = cell_s[j]
                        sig = gSig[pc]
                        inside = zero
                        if sig > zero:
                            inside = one
                        w0 = hi0 - lo0
                        w1 = hi1 - lo1
                        if cutlass.const_expr(D == 0):
                            off0 = (zo * Y + y) * w0 + (x - lo0)
                            st0 = Zo * Y * w0
                            off1 = (zo * Y + y) * w1 + (x - lo1)
                            st1 = Zo * Y * w1
                        elif cutlass.const_expr(D == 1):
                            off0 = (zo * w0 + (y - lo0)) * X + x
                            st0 = Zo * w0 * X
                            off1 = (zo * w1 + (y - lo1)) * X + x
                            st1 = Zo * w1 * X
                        else:
                            off0 = ((zo - lo0) * Y + y) * X + x
                            st0 = w0 * Y * X
                            off1 = ((zo - lo1) * Y + y) * X + x
                            st1 = w1 * Y * X
                        ic = ((zo + z_off) * Y + y) * X + x
                        if cutlass.const_expr(BETA):
                            uc = gF[D * vol + ic]
                            pcen = gP[ic]
                            q1 = gQ[vol + ic]
                            q2 = gQ[2 * vol + ic]
                            q3 = gQ[3 * vol + ic]
                            q4 = gQ[4 * vol + ic]
                        # Every load of this cell (aux, rollback) before any store (no aliasing:
                        # boxes, rollback/target and out are distinct buffers, validated on launch).
                        avs = []
                        rbs = []
                        for c in cutlass.range_constexpr(5):
                            av = zero
                            if in0:
                                av = gA0[c * st0 + off0]
                            if cutlass.const_expr(NBOX == 2):
                                if in1:
                                    av = gA1[c * st1 + off1]
                            avs.append(av)
                            rbv = zero
                            if in0 & (stage >= 2):
                                rbv = gB0[c * st0 + off0]
                            if cutlass.const_expr(NBOX == 2):
                                if in1 & (stage >= 2):
                                    rbv = gB1[c * st1 + off1]
                            rbs.append(rbv)
                        if cutlass.const_expr(BETA):
                            ec0 = q1 * uc
                            ec1 = q2 * uc
                            ec2 = q3 * uc
                            if cutlass.const_expr(D == 0):
                                ec0 = ec0 + pcen
                                ecs = (q1, ec0, ec1, ec2, (q4 + pcen) * uc)
                            elif cutlass.const_expr(D == 1):
                                ec1 = ec1 + pcen
                                ecs = (q2, ec0, ec1, ec2, (q4 + pcen) * uc)
                            else:
                                ec2 = ec2 + pcen
                                ecs = (q3, ec0, ec1, ec2, (q4 + pcen) * uc)
                        for c in cutlass.range_constexpr(5):
                            av = avs[c]
                            if cutlass.const_expr(BETA):
                                corr = beta * (ecs[c] - gC[C_EREF + c])
                            else:
                                corr = zero
                            contribution = res[j][c] - sig * (av + corr)
                            value = contribution * inside
                            if stage == 0:
                                if memory != 0:
                                    if in0:
                                        gB0[c * st0 + off0] = value
                                    if cutlass.const_expr(NBOX == 2):
                                        if in1:
                                            gB1[c * st1 + off1] = value
                            elif stage == 1:
                                if in0:
                                    gB0[c * st0 + off0] = av + dt * value
                                if cutlass.const_expr(NBOX == 2):
                                    if in1:
                                        gB1[c * st1 + off1] = av + dt * value
                            elif stage == 2:
                                if in0:
                                    gA0[c * st0 + off0] = gC[C_THREE_QUARTERS] * rbs[c] + gC[C_QUARTER] * (av + dt * value)
                                if cutlass.const_expr(NBOX == 2):
                                    if in1:
                                        gA1[c * st1 + off1] = gC[C_THREE_QUARTERS] * rbs[c] + gC[C_QUARTER] * (av + dt * value)
                            else:
                                rbv = rbs[c]
                                r3 = rbv / gC[C_THREE]
                                if in0:
                                    gA0[c * st0 + off0] = r3 + c_tt * (av + dt * value)
                                if cutlass.const_expr(NBOX == 2):
                                    if in1:
                                        gA1[c * st1 + off1] = r3 + c_tt * (av + dt * value)
                            gOut[c * ovol + oidx] = ov[c] + contribution
                    else:
                        for c in cutlass.range_constexpr(5):
                            gOut[c * ovol + oidx] = ov[c] + res[j][c]
                else:
                    if cutlass.const_expr(D == 0):
                        coord = x
                    elif cutlass.const_expr(D == 1):
                        coord = y
                    else:
                        coord = zo
                    in0 = (coord >= lo0) & (coord < hi0)
                    in1 = coord < 0
                    if cutlass.const_expr(NBOX == 2):
                        in1 = (coord >= lo1) & (coord < hi1)
                    if in0 or in1:
                        pc = cell_s[j]
                        sig = gSig[pc]
                        inside = zero
                        if sig > zero:
                            inside = one
                        w0 = hi0 - lo0
                        w1 = hi1 - lo1
                        if cutlass.const_expr(D == 0):
                            off0 = (zo * Y + y) * w0 + (x - lo0)
                            st0 = Zo * Y * w0
                            off1 = (zo * Y + y) * w1 + (x - lo1)
                            st1 = Zo * Y * w1
                        elif cutlass.const_expr(D == 1):
                            off0 = (zo * w0 + (y - lo0)) * X + x
                            st0 = Zo * w0 * X
                            off1 = (zo * w1 + (y - lo1)) * X + x
                            st1 = Zo * w1 * X
                        else:
                            off0 = ((zo - lo0) * Y + y) * X + x
                            st0 = w0 * Y * X
                            off1 = ((zo - lo1) * Y + y) * X + x
                            st1 = w1 * Y * X
                        ic = ((zo + z_off) * Y + y) * X + x
                        if cutlass.const_expr(BETA):
                            uc = gF[D * vol + ic]
                            pcen = gP[ic]
                            q1 = gQ[vol + ic]
                            q2 = gQ[2 * vol + ic]
                            q3 = gQ[3 * vol + ic]
                            q4 = gQ[4 * vol + ic]
                            ec0 = q1 * uc
                            ec1 = q2 * uc
                            ec2 = q3 * uc
                            if cutlass.const_expr(D == 0):
                                ec0 = ec0 + pcen
                                ecs = (q1, ec0, ec1, ec2, (q4 + pcen) * uc)
                            elif cutlass.const_expr(D == 1):
                                ec1 = ec1 + pcen
                                ecs = (q2, ec0, ec1, ec2, (q4 + pcen) * uc)
                            else:
                                ec2 = ec2 + pcen
                                ecs = (q3, ec0, ec1, ec2, (q4 + pcen) * uc)
                        for c in cutlass.range_constexpr(5):
                            av = zero
                            if in0:
                                av = gA0[c * st0 + off0]
                            if cutlass.const_expr(NBOX == 2):
                                if in1:
                                    av = gA1[c * st1 + off1]
                            if cutlass.const_expr(BETA):
                                corr = beta * (ecs[c] - gC[C_EREF + c])
                            else:
                                corr = zero
                            contribution = res[j][c] - sig * (av + corr)
                            value = contribution * inside
                            # stage 0: optional memory store; 1: target = a + dt*value;
                            # 2/3: aux updated in place from the read-only rollback boxes.
                            if stage == 0:
                                if memory != 0:
                                    if in0:
                                        gB0[c * st0 + off0] = value
                                    if cutlass.const_expr(NBOX == 2):
                                        if in1:
                                            gB1[c * st1 + off1] = value
                            elif stage == 1:
                                if in0:
                                    gB0[c * st0 + off0] = av + dt * value
                                if cutlass.const_expr(NBOX == 2):
                                    if in1:
                                        gB1[c * st1 + off1] = av + dt * value
                            elif stage == 2:
                                if in0:
                                    r0v = gB0[c * st0 + off0]
                                    gA0[c * st0 + off0] = gC[C_THREE_QUARTERS] * r0v + gC[C_QUARTER] * (av + dt * value)
                                if cutlass.const_expr(NBOX == 2):
                                    if in1:
                                        r1v = gB1[c * st1 + off1]
                                        gA1[c * st1 + off1] = gC[C_THREE_QUARTERS] * r1v + gC[C_QUARTER] * (av + dt * value)
                            else:
                                if in0:
                                    r0v = gB0[c * st0 + off0]
                                    gA0[c * st0 + off0] = r0v / gC[C_THREE] + c_tt * (av + dt * value)
                                if cutlass.const_expr(NBOX == 2):
                                    if in1:
                                        r1v = gB1[c * st1 + off1]
                                        gA1[c * st1 + off1] = r1v / gC[C_THREE] + c_tt * (av + dt * value)
                            if cutlass.const_expr(INIT):
                                gOut[c * ovol + oidx] = ov0[c] + contribution
                            else:
                                gOut[c * ovol + oidx] = gOut[c * ovol + oidx] + contribution
                    else:
                        # Outside every auxiliary box the coupled contribution is the directional value.
                        for c in cutlass.range_constexpr(5):
                            if cutlass.const_expr(INIT):
                                gOut[c * ovol + oidx] = ov0[c] + res[j][c]
                            else:
                                gOut[c * ovol + oidx] = gOut[c * ovol + oidx] + res[j][c]

    @cute.jit
    def launcher(gQ: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor, gG: cute.Tensor,
                 gDv: cute.Tensor, gKp: cute.Tensor, gOut: cute.Tensor, gSig: cute.Tensor,
                 gA0: cute.Tensor, gA1: cute.Tensor, gB0: cute.Tensor, gB1: cute.Tensor,
                 gC: cute.Tensor, gDt: cute.Tensor, gHm: cute.Tensor,
                 Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, Zo: cutlass.Int32,
                 z_off: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32,
                 f_first: cutlass.Int32, f_total: cutlass.Int32,
                 lo0: cutlass.Int32, hi0: cutlass.Int32, lo1: cutlass.Int32, hi1: cutlass.Int32,
                 stage: cutlass.Int32, memory: cutlass.Int32,
                 g0: cutlass.Int32, g1: cutlass.Int32, g2: cutlass.Int32,
                 stream: cuda_driver.CUstream):
        kernel(gQ, gF, gP, gMu, gG, gDv, gKp, gOut, gSig, gA0, gA1, gB0, gB1, gC, gDt, gHm,
               Z, Y, X, Zo, z_off, gz_first, gnz, f_first, f_total, lo0, hi0, lo1, hi1,
               stage, memory).launch(grid=[g0, g1, g2], block=[T, 1, 1], stream=stream,
                                     min_blocks_per_mp=MIN_BLOCKS)

    return launcher


def _grid(D, nx, ny, zo, gridz=False, gord=0):
    L, B = TILES[D]
    if D == 0:
        return ((nx + L - 1) // L, (ny + B - 1) // B, zo)
    if D == 1:
        return ((nx + B - 1) // B, (ny + L - 1) // L, zo)
    if gridz and gord == 1:
        return ((zo + L - 1) // L, (nx + B - 1) // B, ny)
    if gridz:
        return ((nx + B - 1) // B, (zo + L - 1) // L, ny)
    return ((nx + B - 1) // B, ny, (zo + L - 1) // L)


def fused_energy_direction(q, common, config, direction, *, owned_slice=None, out, pml=None,
                           block=None, num_warps=4, check_layout=True, init=False):
    """``out += contribution_j`` for one direction; same contract as energy_triton.fused_energy_direction.
    ``init=True``: ``out = owned(q) * 0 + contribution_j`` (the previous contents of out are ignored): the
    zeroing ``torch.mul(owned(q), 0, out=out)`` of an RHS fused into its first direction."""
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    from ..core2d.stage_kernels import cute_wrap_all

    p = _launch_parameters(q, common, config, direction, owned_slice=owned_slice, out=out, pml=pml,
                           check_layout=check_layout)
    nz, ny, nx = q.shape[1:]
    if 9 * nz * ny * nx >= 2 ** 31 or 5 * p['zo'] * ny * nx >= 2 ** 31:
        raise ValueError('CuTe energy kernel uses 32-bit indices; slab too large')
    tensors = (q, p['fields'], p['pressure'], p['mu'], p['gradient'], p['divergence'], p['kappa'], out,
               p['sig'], p['a0'], p['a1'], p['b0'], p['b1'], p['constants'], p['dt'], p['hm'])
    args, aligns = cute_wrap_all(tensors)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    (skip, batch, capall, guard, batchld, midcache, pair, kin, kap, async1,
     async3, wide, opre, rout, gridz, pref, nofinal, dbuf, wrapj) = _schedule(config, direction, p['z_off'], p['zo'])
    if not p['strain']:
        async3 = 0      # D / E stage the symmetric strain only (the 3 x 3 gradient needs seven buffers)
    # W: pairs along x are contiguous and 16-byte aligned only for an even X and 16-byte aligned bases of
    # every staged input (q, fields, p, mu, gradient / strain, divergence).
    wide = bool(wide and (async1 or async3) and nx % 2 == 0 and all(a == 16 for a in aligns[:6]))
    gord = int(OPTIONS['gord']) if gridz else 0
    pref = bool(pref and p['pml'])
    fat = int(OPTIONS['fat']) if pref else 0
    fbeta = bool(int(OPTIONS['fbeta'])) if pref else False
    flags = (direction, p['rim_local'], p['global_z'], p['freeze'], p['pml'], p['nbox'], p['beta'], p['mesh'],
             skip, batch, capall, guard, bool(init), batchld, midcache, pair, kin, kap, bool(p['strain']),
             async1, async3, wide, bool(opre and init), bool(rout and not init and batch), bool(gridz), pref,
             bool(nofinal), gord, fat, fbeta, bool(dbuf), bool(wrapj))
    key = (str(q.device), flags, aligns)
    entry = _KERNELS.get(key)
    g0, g1, g2 = _grid(direction, nx, ny, p['zo'], bool(gridz), gord)
    scalars = (nz, ny, nx, p['zo'], p['z_off'], p['gz_first'], p['gnz'], p['f_first'], p['f_total'],
               p['lo0'], p['hi0'], p['lo1'], p['hi1'], p['stage'], int(p['memory']), g0, g1, g2)
    if entry is None:
        launcher = _build(*flags)
        entry = _KERNELS[key] = cute.compile(launcher, *args, *scalars, stream)
    entry(*args, *scalars, stream)
    return out


def _launch_parameters(q, common, config, direction, *, owned_slice, out, pml, check_layout):
    """energy_triton.fused_energy_direction's validation and launch parameters (unchanged logic)."""
    et = _et
    if direction not in (0, 1, 2):
        raise ValueError('direction must be 0, 1 or 2')
    if not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[0] != 5:
        raise ValueError('q must be a (5, Z, Y, X) tensor')
    if q.dtype != torch.float64 or not q.is_contiguous():
        raise ValueError('q must be a contiguous FP64 tensor')
    fields, pressure, mu, gradient, divergence, kappa = common
    nz, ny, nx = q.shape[1:]
    strain = isinstance(gradient, torch.Tensor) and tuple(gradient.shape) == (6, nz, ny, nx)
    expected = {'fields': (fields, (5, nz, ny, nx)), 'pressure': (pressure, (nz, ny, nx)),
                'mu': (mu, (nz, ny, nx)), 'gradient': (gradient, ((6,) if strain else (3, 3)) + (nz, ny, nx)),
                'divergence': (divergence, (nz, ny, nx)), 'kappa': (kappa, (nz, ny, nx))}
    for name, (tensor, shape) in expected.items():
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f'{name} must have shape {shape}')
        if tensor.dtype != torch.float64 or tensor.device != q.device or not tensor.is_contiguous():
            raise ValueError(f'{name} must be a contiguous FP64 tensor on the q device')
    z_off, z_stop = et._owned_bounds(owned_slice, nz)
    zo = z_stop - z_off
    if (not isinstance(out, torch.Tensor) or tuple(out.shape) != (5, zo, ny, nx) or out.dtype != torch.float64
            or out.device != q.device or not out.is_contiguous()):
        raise ValueError('out must be a contiguous FP64 (5, Zo, Y, X) tensor on the q device')
    inputs = (q, fields, pressure, mu, gradient, divergence, kappa)
    if any(et._overlap(out, tensor) for tensor in inputs):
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
        pml = et._without_layer_cells(pml, direction, z_off, z_stop, check_layout)
    if pml is not None:
        n_owned = (nx, ny, zo)[direction]
        boxes = et._check_boxes(pml['aux'], direction, n_owned, zo, ny, nx, q, 'aux')
        nbox = len(boxes)
        (lo0, hi0, a0), (lo1, hi1, a1) = boxes[0], boxes[-1]
        if nbox == 1:
            lo1 = hi1 = 0
        sig = pml['sigma'].reshape(-1)
        if sig.numel() != (nx, ny, nz)[direction] or sig.dtype != torch.float64 or sig.device != q.device:
            raise ValueError('sigma must be the FP64 directional profile (z: spans the padded slab)')
        sig = sig.contiguous()
        beta = float(pml.get('beta', 0.))
        if beta:
            eref = _reference_flux(pml['reference'], config, direction)
        if check_layout:
            positive = (sig > 0).nonzero().reshape(-1).tolist()
            if direction == 2:
                positive = [v - z_off for v in positive if z_off <= v < z_stop]
            if any(not any(lo <= v < hi for lo, hi, _ in boxes) for v in positive):
                raise ValueError('auxiliary boxes must cover every owned cell with sigma>0')
        request = pml.get('stage')
        k = None if request is None else request[0]
        if k is None:
            if pml.get('memory') is not None:
                memo = et._check_boxes(pml['memory'], direction, n_owned, zo, ny, nx, q, 'memory')
                et._same_layout(memo, boxes, 'memory')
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
                second = et._check_boxes(target, direction, n_owned, zo, ny, nx, q, 'target')
            else:
                if target is not None and (len(target) != len(boxes)
                                           or any(t[2] is not b[2] for t, b in zip(target, boxes))):
                    raise ValueError('stages 2/3 update the auxiliary boxes in place')
                second = et._check_boxes(aux0, direction, n_owned, zo, ny, nx, q, 'aux0')
            et._same_layout(second, boxes, 'stage')
            b0, b1 = second[0][2], second[-1][2]
            stage = k
        for tensor in [box[2] for box in boxes] + [box[2] for box in second]:
            if any(et._overlap(tensor, other) for other in inputs + (out,)):
                raise ValueError('auxiliary boxes must not alias q, the shared fields or out')
        for tensor in [box[2] for box in second]:
            if any(et._overlap(tensor, box[2]) for box in boxes):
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
    if dt is dummy:
        dt = constants   # never read unless a stage update runs
    return {'fields': fields, 'pressure': pressure, 'mu': mu, 'gradient': gradient, 'divergence': divergence,
            'kappa': kappa, 'sig': sig, 'a0': a0, 'a1': a1, 'b0': b0, 'b1': b1, 'constants': constants,
            'dt': dt.reshape(-1) if dt.dim() == 0 else dt, 'hm': hm, 'zo': zo, 'z_off': z_off,
            'gz_first': gz_first, 'gnz': gnz, 'f_first': f_first, 'f_total': f_total,
            'lo0': lo0, 'hi0': hi0, 'lo1': lo1, 'hi1': hi1, 'nbox': nbox, 'beta': bool(beta),
            'stage': stage, 'memory': memory, 'pml': pml is not None, 'rim_local': rim_local,
            'global_z': global_z, 'freeze': freeze, 'mesh': mesh, 'strain': strain}


__all__ = ['fused_energy_direction', 'TILES', 'THREADS']
