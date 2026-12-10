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
from collections import namedtuple

import torch

from . import energy_triton as _et

# FP64 constant-buffer layout: the Triton layout followed by exact helpers.
C_DRP, C_D6, C_H, C_H2, C_W, C_DEN, C_TT, C_BETA, C_EREF, C_COEF = 0, 3, 6, 7, 8, 11, 12, 13, 14, 19
C_EXTRA = _et.N_CONSTANTS
(C_ZERO, C_ONE, C_HALF, C_QUARTER, C_THREE_QUARTERS, C_THREE, C_ZERO2, C_TINY, C_HUGE,
 C_FMAX, C_SDN, C_SUP, C_CUP, C_CDN, C_T51, C_TM51, C_T52) = (C_EXTRA + i for i in range(17))
# C_ZERO2 is a second +0.0 that the compiler cannot prove equal to C_ZERO (division guard H).
C_GM1 = C_EXTRA + 17
# C_TINY / C_HUGE bound the numerators the reciprocal division X handles on its main path; the exact powers of two
# C_SDN .. C_T52 and the largest finite C_FMAX serve its division-free rare path (_xdiv_rare).
EXTRA_VALUES = (0.0, 1.0, 0.5, 0.25, 0.75, 3.0, 0.0, 2.0 ** -900, 2.0 ** 900,
                1.7976931348623157e308, 2.0 ** -512, 2.0 ** 512, 2.0 ** 1023, 2.0 ** -1023, 2.0 ** 51, 2.0 ** -51,
                2.0 ** 52)
R = 6                     # halo along the direction (hyper stencil radius)
THREADS = 256
# __launch_bounds__-style register cap (3 CTAs of 256 threads per SM) for the register-heavy
# PML+beta variant (z on the edge ranks): 28.5 -> 26.4 ms on H100; it slows the other variants.
MIN_BLOCKS_PML_BETA = 3
TILES = {0: (128, 2), 1: (32, 16), 2: (32, 16)}   # direction -> (L along j, B across)
# PCC_CUTE_ENERGY_TILES, e.g. "y=64x8,z=64x8": per-direction tile override (L x B with L * B = THREADS or
# 2 * THREADS, L even).  Every cell is computed by the same expressions whatever tile owns it, so any tile is
# bitwise the default; a longer L stages fewer halo rows per cell (y / z: 2 R / L = 37.5 % at L = 32, 19 % at 64).
TILES_ENV = 'PCC_CUTE_ENERGY_TILES'
# Symmetric strain layout (prepare_cute STRAIN_INDEX): S_ij = G_ij + G_ji in the order 00, 11, 22, 01, 02, 12.
SIDX = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}

# Per-direction schedule (every choice is bitwise-identical; picked by measurement on real slabs):
#   S  CTA-uniform viscous skip. In the absorbing layers mu == 0 (viscous mask), so every viscous and
#      hyper-viscous contribution is a signed zero; adding it leaves res unchanged unless res is
#      itself +-0. A CTA whose staged mu (rows that reach a stored cell) are all zero and whose
#      non-rim res components 1..4 are all nonzero skips phases 3-4. Rim cells (outer three cells)
#      leave phase 2 at -0 and the full phases 3-4 always add the constant +0 there, so a skipping
#      CTA writes that +0 directly. Edge slabs (meeting a z layer) skip ~40% of their CTAs.
#   B  epilogue issues every global load of a cell (out, aux, rollback) before its stores.
#   K  register cap of 3 CTAs/SM for the variant (the PML+beta variant always has it).
#   V  register cap of 4 CTAs/SM (<= 64 registers; overrides K). Shared memory must also fit four CTAs
#      (x tiles: 41 KB; y / z: 57.7 KB, i.e. 231 of 228 KB carve-out plus reserve on B200, so L1 shrinks to ~25 KB).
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
#   H  division guard for the viscous / hyper divisions: a +-0 numerator sends the FP64 div.rn
#      sequence to its slow-path call (~10% of an interior slab's samples, 28% with mu == 0
#      everywhere). Divide a substituted 1 instead and select the numerator back (+-0 / h == +-0,
#      every divisor here is positive). The final select is keyed on a second, separately loaded
#      zero: with one shared condition LLVM folds select(z, x, (z ? 1 : x) / h) into x / h again.
#   G  (z) launch order: the z tiles of a column are neighbours in the launch order (grid (x tiles, z tiles, y),
#      OPTIONS['gord'] = 1: (z tiles, x tiles, y)) instead of 46 000 CTAs apart (grid (x tiles, y, z tiles)), so
#      the 2 R = 12 staged rows two consecutive z tiles share are read from DRAM once and hit L2 the second time
#      (x and y tiles already share their halos this way).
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
#   X  divisions by the spacing h, the odd-order face spacing h_mid and den = (gamma - 1) Pr through the
#      correctly rounded reciprocal r = RN(1 / d) (one real division per staged row / face row / kernel):
#      when every h and h_mid of the CTA is a power of two (vote after the flux staging; the uniform block of
#      a stretched mesh, or a uniform mesh) a quotient is mul.rn(x, r), exactly x / d; otherwise
#      q = mul.rn(x, r) and two Markstein corrections q += fma(-q, d, x) * r (exact remainders), then
#      copysign(q, x) keeps -0. Markstein: r within 1/2 ulp of 1 / d and q within 1 ulp of x / d give
#      RN(q + (x - d q) r) = RN(x / d), and the first correction leaves q within 1/2 ulp + 2^-51 ulp, so the
#      second returns the IEEE quotient of div.rn bit for bit. Nonzero numerators outside [2^-900, 2^900]
#      (subnormal, inf, NaN) take the real division. Removes the reciprocal approximation, the Newton steps,
#      the range test and the slow-path calls (+-0 numerators of the unguarded divisions) of ~42 divisions
#      per cell (case-20 ncu: MUFU 42, CALL 6.4 per cell, ~45 % of the instructions).
# Register count decides 3 vs 2 CTAs/SM (the cliff is 85 registers), so the best set differs per
# direction and between edge slabs and interior slabs.
# Measured on 8x H100 PCIe production slabs (seg11 checkpoint; tools/bench_pml_cand.py): edge slabs
# x 27.5 -> 16.6-17.1, y 23.5 -> 15.7-16.5, z 32.7 -> 20.5-22.0 ms per call; interior slabs
# x 26.1 -> 21.6-23.1, y 22.4 -> 19.5-20.5, z 23.4 -> 19.9-20.3 ms.
# L / M / P / U / A and the fused out initialisation (2026-11-05 evening, tools/bench_energy_rhs.py, one SSPRK
# stage incl. the zeroing pass): interior slab 68.6 -> 54.0 ms, edge slab 61.4 -> 49.0 ms per stage on an
# H100 PCIe. P helps z only on edge slabs; H costs interior z (masked columns are rare there).
# z round (2026-11-06, tools/bench_energy_rhs.py on an H100 NVL, slabs 2 / 5 / 3 interior, 0 / 7 edge, alternated with
# the frozen/239 table): G (z tiles of a column launched together, gord 1: -17 to -20 % DRAM reads), P and H now also
# on the interior z, N (two phase-4 barriers fewer); z -5 to -7 % interior, -9 to -10 % edge. x gains N Q (second
# hyper weight set; -1.3 to -2.9 %). F (L2 prefetch of the PML epilogue: slower), Q on y / z (+15 KB shared memory:
# slower) and J (cheap row wrap: neutral) are not used.
# X (reciprocal division, 2026-11-30) on every direction: with the 3-D solver's fast mode (Solver3D.step redoes a step
# whose fast divisions met a rare numerator; bit-identical) the kernels lose the division sequences and their slow-path
# calls. Measured on 8x B200 (case-39): single stage x + y + z -16 to -19 % on CROR slabs, -4 / -7 % on rotor12 slabs;
# rotor12 restarted from its production checkpoint 145.9 -> 134.1 ms/step (-8.1 %, no redo), histories bit-identical;
# CROR from t = 0 redoes start-up steps (subnormal disturbance fronts) and stays bit-identical.
SCHEDULE = {'edge': ('BSHLMUACDONQX', 'BSKHMUACWRX', 'BSHMPUACDKWRGNX'),
            'interior': ('BSHLMUACDONQX', 'BSKHMUACWRX', 'BSHMPUACDKWRGNX')}
# Blackwell (compute capability 10.x) default: V (4 CTAs/SM) on x.  Measured on 8x B200, CROR h = 1/128 (2026-11-30):
# x + V -1.7 ms/step of fluid on every rank; V on y / z as well +3.7 ms/step (their 57.7 KB tiles leave ~25 KB of L1).
SCHEDULE_SM100 = {'edge': ('BSHLMUACDONQXV', 'BSKHMUACWRX', 'BSHMPUACDKWRGNX'),
                  'interior': ('BSHLMUACDONQXV', 'BSKHMUACWRX', 'BSHMPUACDKWRGNX')}
_BASE = []


def _base_schedule():
    """The measured default table of the current device's architecture (every table is bitwise-identical)."""
    if not _BASE:
        table = SCHEDULE
        try:
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10:
                table = SCHEDULE_SM100
        except Exception:      # no usable device: the generic table
            pass
        _BASE.append(table)
    return _BASE[0]

SCHEDULE_ENV = 'PCC_CUTE_ENERGY_SCHEDULE'   # e.g. "edge=BS,BSK,BSH;interior=BS,BSK,BS"
LETTERS = 'SBKHLMPUACDEWORGFNQJVX'
# Tuning knobs of G / F (part of the compile key): gord = z launch order under G (0: x tiles fastest, then z tiles;
# 1: z tiles fastest), fat = F issue point (0: kernel start, 1: after the viscous gate), fbeta = F also prefetches
# the beta inputs of the cell.
# xfb (X): 1 = the division-free exact rare path for nonzero numerators outside [2^-900, 2^900] (exact for every
# input; the default); measurement only, NOT bit-identical for subnormal / huge / non-finite numerators: 0 = no
# range test, 3 = range test and branch with x * r as the rare value.
OPTIONS = {'gord': 1, 'fat': 0, 'fbeta': 0, 'xfb': 1}


def _auto_length(n, lengths=(32, 64)):
    """Tile length along the direction that stages the fewest rows per owned cell for n cells: ceil(n / L)
    tiles of L + 2 R rows each (a thin root slab keeps L = 32, a 120-plane slab takes 64)."""
    return min(lengths, key=lambda length: (((n + length - 1) // length) * (length + 2 * R), length))


def _tile(direction, n=None, *, owned_length=None, pml=False):
    """(L, B) of the direction: TILES, or the PCC_CUTE_ENERGY_TILES override; "z=auto" picks L in (32, 64)
    with B = 2 * THREADS / L from the number of owned planes n."""
    text = os.environ.get(TILES_ENV, '').strip()
    if not text:
        # The Cartesian six-cell face has one short stencil dimension. Keep a
        # full 256-thread CTA busy along the other dimension of its output.
        if owned_length == 6 and os.environ.get('PCC_CUTE_SKIN_TILES') == '1':
            return (8, 32)
        if owned_length is not None and os.environ.get('PCC_CUTE_BRICK_TILES') == '1':
            # At 129–192 output cells an x CTA of length 128 spends up to half
            # its second block on masked lanes. The H200 6×6×4 probe favors
            # three 64-cell blocks. Directional PML kernels have different
            # register use and favor a longer y/z block on the same bricks.
            if direction == 0 and 128 < owned_length <= 192:
                return (64, 4)
            if pml and ((direction == 1 and 128 < owned_length <= 192)
                        or (direction == 2 and 240 <= owned_length <= 256)):
                return (64, 8)
        return TILES[direction]
    table = dict(TILES)
    for part in text.split(','):
        name, _, value = part.partition('=')
        name = name.strip().lower()
        if name not in ('x', 'y', 'z'):
            raise ValueError(f'{TILES_ENV}: expected "y=64x8,z=64x8" (directions x, y, z)')
        if name == 'z' and value.strip().lower() == 'auto':
            if n is not None and direction == 2:
                length = _auto_length(int(n))
                table[2] = (length, 2 * THREADS // length)
            continue
        try:
            length, width = (int(v) for v in value.lower().split('x'))
        except ValueError:
            raise ValueError(f'{TILES_ENV}: tile {value!r} is not LxB') from None
        if length * width not in (THREADS, 2 * THREADS) or length % 2 or length < 2 or width < 1:
            raise ValueError(f'{TILES_ENV}: {value} needs L * B in ({THREADS}, {2 * THREADS}) and an even L')
        table['xyz'.index(name)] = (length, width)
    return table[direction]


def _schedule_table():
    text = os.environ.get(SCHEDULE_ENV, '').strip()
    if not text:
        return _base_schedule()
    table = dict(_base_schedule())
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
    return ('S' in entry, 'B' in entry, (4 if 'V' in entry else 3 if 'K' in entry else 0), 'H' in entry, 'L' in entry,
            (2 if 'M' in entry else 0), 'P' in entry, 'U' in entry, 'A' in entry, 'C' in entry,
            (1 if 'D' in entry else 2 if 'E' in entry else 0), 'W' in entry, 'O' in entry, 'R' in entry,
            'G' in entry and direction == 2, 'F' in entry, 'N' in entry, 'Q' in entry, 'J' in entry, 'X' in entry)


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


# ---------------------------------------------------------------------------- X: quotients through RN(1 / d)
# @cute.jit device helpers, built once (cutlass is imported lazily). Every kernel value is an argument (kernels
# call them inside staged if / for regions): x numerator, d divisor (> 0, finite), r = RN(1 / d) (a real
# division), flag (vote, see vote below), z a +0.0, tiny / huge = 2^-900 / 2^900 (C_TINY / C_HUGE).
_XDIV = {}


def _keep():
    """Empty asm with side effects: the branch holding it can be neither hoisted (speculated) nor if-converted
    into selects by LLVM (without it the correction block and the rare division run for every quotient)."""
    from cutlass._mlir.dialects import llvm
    llvm.inline_asm(None, [], "", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


def _unlikely(cond):
    """llvm.expect(cond, false): LLVM turns it into branch weights, so block placement moves the guarded block out of
    the hot instruction stream (the rare X path would otherwise be interleaved with it: +80 % code in the hot loop)."""
    import cutlass
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import arith, llvm
    i1 = ir.IntegerType.get_signless(1)
    false = arith.constant(i1, 0)
    return cutlass.Boolean(llvm.call_intrinsic(i1, "llvm.expect.i1", [cond.ir_value(), false], [], []))


def _cta_all(value):
    """A CTA-wide Boolean conjunction; every live thread executes the same barrier."""
    import cutlass
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    signed = ir.IntegerType.get_signless(32)
    flag = llvm.inline_asm(signed, [cutlass.Int32(value).ir_value()],
        "{ .reg .pred p, q; setp.ne.u32 p, $1, 0; bar.red.and.pred q, 0, p; selp.u32 $0, 1, 0, q; }",
        "=r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return cutlass.Int32(flag) != 0


def _exit_uniform_cta():
    from cutlass._mlir.dialects import llvm
    llvm.inline_asm(None, [], "exit;", "~{memory}", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _ieee_lane_divide(x,d):
    """Emit round-to-nearest double division, including subnormal inputs/results."""
    import cutlass
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    value=llvm.inline_asm(ir.F64Type.get(),[x.ir_value(),d.ir_value()],"div.rn.f64 $0, $1, $2;",
        "=d,d,d",has_side_effects=False,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
    return cutlass.Float64(value)


def xdiv_helpers():
    """{'full', 'pow2', 'vote'} (+ measurement-only 'full_nofb', 'vote_nofb'): quotient helpers returning x / d
    bit for bit (the IEEE quotient of div.rn, signed zeros included) for d > 0 finite with r = RN(1 / d).

    full: d of unknown form (den; a uniform spacing that is not a power of two): q = mul.rn(x, r), two
          Markstein corrections q += fma(-q, d, x) * r with exact remainders, copysign(q, x); nonzero x outside
          [tiny, huge] (subnormal, tiny, huge, inf, NaN) take the division-free rare path.
    pow2: d a power of two (r exact): mul.rn(x, r) for every x.
    vote: pow2 when flag == z (every divisor of the CTA is a power of two), full otherwise (CTA-uniform).
    Arguments: x, d, r, flag, z (+0.0), tiny, huge (2^-900, 2^900) and gc, the FP64 constant buffer (the rare
    path reads its constants there, so they occupy no register on the main path).
    mul.rn / add.rn are never contracted into neighbouring FMAs; the branches hold _keep() so that LLVM keeps
    them as branches (no speculation of the corrections or of the rare path, no if-conversion to selects)."""
    if not _XDIV:
        import cutlass
        import cutlass.cute as cute
        RN = cute.math.RoundingMode.NEAREST_EVEN

        @cute.jit
        def mk(x, d, r):
            # Markstein: RN(x / d) for x with all intermediate quantities in the normal range.
            q = cute.math.mul(x, r, rounding=RN)
            e0 = cute.math.fma(-q, d, x)
            q1 = cute.math.fma(e0, r, q)
            e1 = cute.math.fma(-q1, d, x)
            q2 = cute.math.fma(e1, r, q1)
            return cute.math.copysign(q2, x)

        @cute.jit
        def rare(x, d, r, gc):
            # Exact x / d without a division for nonzero x outside [2^-900, 2^900] (see energy_rewrite PLAN: checked
            # with exact rationals on 153k subnormal / tiny / tie / huge cases).
            #   inf, NaN: x * r.   huge: (|x| 2^-512 / d) 2^512 (scaling commutes with rounding; the overflow
            #   threshold maps onto a midpoint).   tiny: x2 = |x| 2^1074 exactly, t = RN(x2 / d); a subnormal
            #   result is RN to an integer of x2 / d: n = (t + 2^52) - 2^52 (t < 2^52), and when t is a
            #   half-integer the sign of the exact remainder x2 - d t decides (zero: ties to even, = n); then
            #   n 2^-1074 = (n 2^-51) 2^-1023 is exact; a normal result t 2^-1074 is exact as well.
            _keep()
            q = cute.math.mul(x, r, rounding=RN)
            ax = cute.math.abs(x)
            if ax <= gc[C_FMAX]:
                if ax > gc[C_HUGE]:
                    t = mk(cute.math.mul(ax, gc[C_SDN], rounding=RN), d, r)
                    q = cute.math.copysign(cute.math.mul(t, gc[C_SUP], rounding=RN), x)
                else:
                    x2 = cute.math.mul(cute.math.mul(ax, gc[C_CUP], rounding=RN), gc[C_T51], rounding=RN)
                    t = mk(x2, d, r)
                    two52 = gc[C_T52]
                    if t < two52:
                        n = cute.math.add(cute.math.add(t, two52, rounding=RN), -two52, rounding=RN)
                        h = cute.math.add(t, -n, rounding=RN)
                        half = gc[C_HALF]
                        if cute.math.abs(h) == half:
                            rem = cute.math.fma(-d, t, x2)
                            if rem > gc[C_ZERO]:
                                n = cute.math.add(t, half, rounding=RN)
                            if rem < gc[C_ZERO]:
                                n = cute.math.add(t, -half, rounding=RN)
                        t = n
                    q = cute.math.copysign(cute.math.mul(cute.math.mul(t, gc[C_TM51], rounding=RN), gc[C_CDN],
                                                         rounding=RN), x)
            return q

        @cute.jit
        def full_nofb(x, d, r, flag, z, tiny, huge, gc):
            return mk(x, d, r)

        @cute.jit
        def vote_nofb(x, d, r, flag, z, tiny, huge, gc):
            q = cute.math.mul(x, r, rounding=RN)
            if flag != z:
                _keep()
                q = mk(x, d, r)
            return q

        @cute.jit
        def full(x, d, r, flag, z, tiny, huge, gc):
            qf = mk(x, d, r)
            ax = cute.math.abs(x)
            inside = (ax >= tiny) & (ax <= huge)
            if _unlikely((~inside) & (x != z)):
                qf = rare(x, d, r, gc)
            return qf

        @cute.jit
        def pow2(x, d, r, flag, z, tiny, huge, gc):
            return cute.math.mul(x, r, rounding=RN)

        @cute.jit
        def vote(x, d, r, flag, z, tiny, huge, gc):
            q = cute.math.mul(x, r, rounding=RN)
            if flag != z:
                _keep()
                q = mk(x, d, r)
                ax = cute.math.abs(x)
                inside = (ax >= tiny) & (ax <= huge)
                if _unlikely((~inside) & (x != z)):
                    q = rare(x, d, r, gc)
            return q

        @cute.jit
        def full_chk(x, d, r, flag, z, tiny, huge, gc):
            # Measurement only (OPTIONS['xfb'] = 3): the range test and branch of 'full' with x * r as the rare value.
            qf = mk(x, d, r)
            ax = cute.math.abs(x)
            inside = (ax >= tiny) & (ax <= huge)
            if (~inside) & (x != z):
                _keep()
                qf = cute.math.mul(x, r, rounding=RN)
            return qf

        @cute.jit
        def vote_chk(x, d, r, flag, z, tiny, huge, gc):
            q = cute.math.mul(x, r, rounding=RN)
            if flag != z:
                _keep()
                q = mk(x, d, r)
                ax = cute.math.abs(x)
                inside = (ax >= tiny) & (ax <= huge)
                if (~inside) & (x != z):
                    _keep()
                    q = cute.math.mul(x, r, rounding=RN)
            return q

        @cute.jit
        def full_fast(x, d, r, flag, z, tiny, huge, gr):
            # Fast mode (solver redo protocol, see fast_division): a rare numerator raises the device flag gr[0]
            # and takes x * r; the solver redoes the step with exact divisions, so no rare code is in the loop.
            qf = mk(x, d, r)
            ax = cute.math.abs(x)
            inside = (ax >= tiny) & (ax <= huge)
            if (~inside) & (x != z):
                _keep()
                gr[0] = cutlass.Int32(1)
                qf = cute.math.mul(x, r, rounding=RN)
            return qf

        @cute.jit
        def vote_fast(x, d, r, flag, z, tiny, huge, gr):
            q = cute.math.mul(x, r, rounding=RN)
            if flag != z:
                _keep()
                q = mk(x, d, r)
                ax = cute.math.abs(x)
                inside = (ax >= tiny) & (ax <= huge)
                if (~inside) & (x != z):
                    _keep()
                    gr[0] = cutlass.Int32(1)
                    q = cute.math.mul(x, r, rounding=RN)
            return q

        def precise_exception(vote_mode):
            @cute.jit
            def divide(x,d,r,flag,z,tiny,huge,aux):
                value=cute.math.mul(x,r,rounding=RN)
                need=True
                if cutlass.const_expr(vote_mode):
                    need=flag!=z
                if need:
                    _keep()
                    value=mk(x,d,r)
                    ax=cute.math.abs(x)
                    if _unlikely(((ax<tiny) | (ax>huge) | (ax!=ax)) & (x!=z)):
                        _keep()
                        value=_ieee_lane_divide(x,d)
                return value
            return divide

        def certified(fast, vote_mode):
            @cute.jit
            def divide(x,d,r,flag,z,tiny,huge,aux):
                reciprocal=cute.math.abs(r) if cutlass.const_expr(vote_mode==3) else r
                value=cute.math.mul(x,reciprocal,rounding=RN)
                needs_correction=True
                if cutlass.const_expr(vote_mode):
                    needs_correction=flag!=z
                if needs_correction:
                    _keep()
                    error=cute.math.fma(-value,d,x)
                    q1=cute.math.fma(error,reciprocal,value)
                    corrected=q1
                    if cutlass.const_expr(vote_mode):
                        single=r<z if cutlass.const_expr(vote_mode==3) else flag==cutlass.Float64(2.0)
                        if not single:
                            _keep()
                            corrected=cute.math.fma(cute.math.fma(-q1,d,x),reciprocal,q1)
                    value=cute.math.copysign(corrected,x)
                    ax=cute.math.abs(x)
                    if _unlikely(((ax<tiny) | (ax>huge) | (ax!=ax)) & (x!=z)):
                        if cutlass.const_expr(fast==2):
                            _keep()
                            value=_ieee_lane_divide(x,d)
                        elif cutlass.const_expr(fast):
                            _keep()
                            aux[0]=cutlass.Int32(1)
                            value=cute.math.mul(x,reciprocal,rounding=RN)
                        else:
                            value=rare(x,d,reciprocal,aux)
                return value
            return divide

        for mode in (0,2,3):
            for fast in (False,True,2):
                _XDIV[(mode,fast)]=certified(fast,mode)
        _XDIV['native_full']=precise_exception(False)
        _XDIV['native_vote']=precise_exception(True)
        _XDIV.update(full=full, pow2=pow2, vote=vote, full_nofb=full_nofb, vote_nofb=vote_nofb, rare=rare,
                     full_chk=full_chk, vote_chk=vote_chk, full_fast=full_fast, vote_fast=vote_fast)
    return _XDIV


def _constants(config, direction, beta, eref, device):
    """The Triton constant layout plus exact helpers; host-side key (no device readback)."""
    from .energy_viscosity import D6, HYPER_WEIGHTS
    from .numerics import DRP
    h = config.spacing[direction]
    gm1 = config.gamma - 1
    den = gm1 * config.prandtl
    key = (device, h, gm1, den, float(beta), tuple(eref), D6, HYPER_WEIGHTS, DRP)
    buffer = _CONSTANTS.get(key)
    if buffer is None:
        values = (*DRP, *D6, h, h ** 2, *HYPER_WEIGHTS, den, 2 / 3,
                  float(beta), *eref, *_et.hyper_coefficients(), *EXTRA_VALUES, gm1)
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
           GORD=0, FAT=0, FBETA=False, DBUF=False, WRAPJ=False, TILE=None, XDIV=False, XP2=False, XFB=1,
           PRESSURE_REG=False, OWNED_XY=False, STRESS=False, RK_STAGE=0, METRIC_INV=0.0, LITERAL_HYPER=False,
           UNIFORM_VISC=False, PML_PITCH=(), REFERENCE_PROOF=0, ACTIVE_REFERENCE=False, REF_SCOUT=False,
           OUTSIDE_PML=False, CONTRACT_HYPER=False, REFERENCE_PML=False, TILE_REF=False, REF_XY_BOXES=(), METRIC_TABLE=False, ONE_DEN=False, UNIT_VELOCITY=False, WIDE_HYPER_VELOCITY=False, CONSTANT_MU=False, LOCAL_HYPER_INV=0.0, CTA_OFFSET=0, BROADCAST_REFERENCE=False, FACE_COUPLINGS=False, JOINT_REFERENCE=False, PASSIVE_AXIS=-1, PASSIVE_NATIVE=0, PASSIVE_HEAT=False, EULER_PROFILE_AXIS=-1, EULER_PROFILE_COUNT=False, EULER_PROFILE_METRIC=False, COMPACT_STRESS=False, PRIMITIVE_CENTER=(), ASYNC_PRIMITIVE=False, AUX_STORAGE=(), REFERENCE_BLOCKS=(), PRIVATE_PARTIAL=False, DENSITY_STAGING=False, TRANSVERSE=(), COUPLED_LAPLACE=0, TMA_SHAPE=(), Z_CTA_ORDER=(), CASE_SCALARS=()):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync
    from cutlass.utils import SmemAllocator
    from cuda.bindings import driver as cuda_driver

    effective_mu=0.
    if isinstance(KAP,tuple) and len(KAP)==3 and KAP[0]=='effective-mu':
        _,effective_mu,KAP=KAP
    unit_transport=isinstance(KAP,tuple)
    unit_mu,unit_den,unit_kappa=KAP if unit_transport else (0.,0.,0.)
    KAP=bool(KAP)
    bounded_center_heat=isinstance(PASSIVE_HEAT,tuple) and len(PASSIVE_HEAT)==2 and PASSIVE_HEAT[-1]=='center-heat'
    if bounded_center_heat:
        PASSIVE_HEAT=PASSIVE_HEAT[0]
    omit_constant_work=isinstance(PASSIVE_HEAT,tuple) and PASSIVE_HEAT[-1]=='short-hyper'
    if omit_constant_work:
        PASSIVE_HEAT=PASSIVE_HEAT[0]
    joint_thermal=isinstance(PASSIVE_HEAT,tuple)
    if joint_thermal:
        PASSIVE_HEAT,reference_axial,transverse_limit=PASSIVE_HEAT
    else:
        reference_axial,transverse_limit=0.,0.
    hyper_coeff = tuple(_et.hyper_coefficients())
    L, B = TILE if TILE else TILES[D]
    T = THREADS
    _XH = xdiv_helpers() if XDIV else {}
    specialize_stencil=len(CASE_SCALARS)>3
    if METRIC_TABLE==4:
        from .dyadic_quotient import build as dyadic_lane_divide
        divide_mixed=dyadic_lane_divide(XFB,_XH)
    if XDIV and XFB in (6,7):
        from .rounded_quotient import build as rounded_quotient
        rounded_full=rounded_quotient(XFB==7,False)
        rounded_vote=rounded_quotient(XFB==7,True)
    NA = L + 2 * R                  # staged rows along j
    NS = NA * B                     # entries per shared buffer
    NC = (L * B) // T               # output cells per thread
    NLOAD = (NS + T - 1) // T       # staging entries per thread
    STEP = 1 if D == 0 else B       # shared-memory stride of one cell along j
    TMA_STRESS=bool(len(TMA_SHAPE)>4 and TMA_SHAPE[4])
    if TMA_STRESS:
        ASYNC3=2
    MIN_BLOCKS = CAPALL if CAPALL else (MIN_BLOCKS_PML_BETA if (PML and BETA) else 0)
    assert NC * T == L * B
    if TRANSVERSE:
        assert ASYNC and PRESSURE_REG and STRESS and KIN and KAP and not DENSITY_STAGING and not PRIMITIVE_CENTER
    if PRIMITIVE_CENTER:
        assert STRESS and KIN and KAP and PRESSURE_REG and not UNIT_VELOCITY and not REFERENCE_PROOF
        if not ASYNC_PRIMITIVE:
            ASYNC=False
    # FP32 stress words are promoted before any viscous divergence or traction work.
    # The native asynchronous transfer stages raw FP64 words into FP64 shared planes.
    if COMPACT_STRESS:
        assert STRESS
        if COMPACT_STRESS == 1:
            ASYNC3 = 0
    assert ASYNC3 in (0, 1, 2) and (STRAIN or not ASYNC3), 'D / E need the symmetric strain input'
    WIDE = WIDE and bool(ASYNC or ASYNC3)
    STRIDED_PML = bool(PML_PITCH)
    PREF = PREF and not STRIDED_PML  # The prefetch schedule addresses dense auxiliary scratch.
    # Counting the reference operator takes the optional x/y/z witness slots
    # for this pass. The rare-division marker always retains its own word.
    COUNT_UNIFORM = UNIFORM_VISC == 2 and REFERENCE_PROOF not in (2,4)
    UNIFORM_VISC = bool(UNIFORM_VISC and STRESS and KIN and KAP and SKIP)
    COUNT_REFERENCE = REFERENCE_PROOF in (2,4)
    PACKED_REFERENCE = REFERENCE_PROOF in (3,4)
    REFERENCE_PROOF = bool(REFERENCE_PROOF and (not PML or (BATCH and (OUTSIDE_PML or REFERENCE_PML))) and PRESSURE_REG and STRESS and KIN and KAP
                           and (not METRIC_INV or 2.0**-100 < METRIC_INV < 2.0**250))
    # The speculative division mode can set its redo flag during staging,
    # even for values past the last active output. Preserve its full proof.
    ACTIVE_REFERENCE = bool(ACTIVE_REFERENCE and not (XDIV and XFB in (4,7)))
    if PRIVATE_PARTIAL:
        # Native buffered prefetch assumes eight-byte RHS entries.
        ROUT = False
    OPRE = OPRE and INIT
    # R needs the batched epilogue and room for out: components 0..3 in three field buffers, all five in four.
    ROUT = ROUT and not INIT and BATCH and 4 * L * B <= 3 * NS and 5 * L * B <= 4 * NS
    # Pairs (2e, 2e + 1) stay on one line and one row pair: even NS, NA (x) / B (y, z), L and R.
    assert not WIDE or (NS % 2 == 0 and (NA % 2 == 0 if D == 0 else B % 2 == 0) and L % 2 == 0 and R % 2 == 0)
    NPAIR = NS // 2
    NPL = (NPAIR + T - 1) // T          # pairs per thread (W)

    if COUPLED_LAPLACE:
        from .coupled_laplacian import build as build_laplacian
        coupled_gradient,direct_laplacian=build_laplacian(STEP)
    if COUPLED_LAPLACE>=5:
        from .variable_laplacian import build as build_variable_laplacian
        face_weights,apply_face_weights=build_variable_laplacian(STEP)
    if CONTRACT_HYPER:
        from .hyper_contraction import build_response
        contracted_response, contracted_forward = build_response(STEP, METRIC_INV or LOCAL_HYPER_INV, CONTRACT_HYPER >= 3, not (METRIC_INV or LOCAL_HYPER_INV))
        if CONSTANT_MU:
            from .uniform_viscosity_hyper import build
            same_mu, symmetric_response = build(STEP,METRIC_INV or LOCAL_HYPER_INV)
        if FACE_COUPLINGS:
            from .hyper_face_coupling import build as pairwise_faces
            face_strength,face_response=pairwise_faces(STEP,METRIC_INV or LOCAL_HYPER_INV)
        if PASSIVE_AXIS>=0:
            from .passive_hyper_fields import build as build_transverse
            transverse_response=build_transverse(STEP,METRIC_INV or LOCAL_HYPER_INV,PASSIVE_AXIS)
        ROUT = False  # The ordinary buffered-out prefetch reuses velocity during its five sequential passes.

    if REFERENCE_BLOCKS and REFERENCE_PROOF:
        from .reference_block_map import build_query
        covered_by_reference_blocks=build_query(D,L,B,REFERENCE_BLOCKS)
    RN = cute.math.RoundingMode.NEAREST_EVEN

    from .unit_density_velocity import build_lookup
    lookup_velocity=build_lookup(UNIT_VELOCITY)
    if UNIT_VELOCITY==1:
        from .unit_density_velocity import build_source
        velocity_source=build_source()

    @cute.jit
    def gm1_value(constants):
        if cutlass.const_expr(specialize_stencil):
            return cutlass.Float64(CASE_SCALARS[6])
        return constants[C_GM1]

    @cute.jit
    def pressure_from_flux_inputs(gm1, half, q1, q2, q3, q4, u, v, w):
        # The Hopper split prepare emits one multiply followed by three FMAs.
        # Keep its final rounded pressure boundary before the consuming flux FMA.
        qv = cute.math.mul(q2, v, rounding=RN)
        xy = cute.math.fma(q1, u, qv)
        xyz = cute.math.fma(q3, w, xy)
        thermal = cute.math.fma(-half, xyz, q4)
        return cute.math.mul(gm1, thermal, rounding=RN)

    @cute.jit
    def primitive_value(raw, component: cutlass.Constexpr):
        if cutlass.const_expr(bool(PRIMITIVE_CENTER)):
            return cutlass.Float64(raw)+cutlass.Float64(PRIMITIVE_CENTER[component])
        return raw

    from .rhs_partial import build_partial_io
    load_partial,store_partial = build_partial_io(PRIVATE_PARTIAL)

    @cute.jit
    def emit(stage, gout, q, qbase, dest, dt, cc, c, rhs_index, iq, state_index, rhs):
        if cutlass.const_expr(RK_STAGE):
            current = q[iq]
            evolved = cute.math.fma(dt[0], rhs, current)
            if cutlass.const_expr(RK_STAGE == 4):
                # One uniform launch scalar selects the exact original epilogue.
                value = evolved
                if stage == 2:
                    updated = cute.math.mul(evolved, cc[C_QUARTER], rounding=RN)
                    value = cute.math.fma(qbase[state_index], cc[C_THREE_QUARTERS], updated)
            elif cutlass.const_expr(RK_STAGE == 1):
                value = evolved
            elif cutlass.const_expr(RK_STAGE == 2):
                updated = cute.math.mul(evolved, cc[C_QUARTER], rounding=RN)
                value = cute.math.fma(qbase[state_index], cc[C_THREE_QUARTERS], updated)
            else:
                # Inductor lowers q0/3 to its rounded binary64 scalar reciprocal.
                updated = cute.math.mul(evolved, cc[C_TT], rounding=RN)
                value = cute.math.fma(qbase[state_index], cutlass.Float64(1.0/3.0), updated)
            dest[state_index] = value
        else:
            store_partial(gout,dest,rhs_index,state_index,rhs)

    @cute.jit
    def emit_in_box(X, Y, Zo, c_tt, gA0, gA1, gB0, gB1, gBase, gC, gDest, gDt, gKp, gOut, gP, gQ, gSig, half, hi0, hi1, lo0, lo1, memory, one, ovol, rk_f, stage, velocities, vol, xl, yl, z_off, zero, x, y, zo, pc, in0, in1, oidx, cur_idx, rk_idx, ov, spatial, dt, beta, broadcast: cutlass.Constexpr=False, scalar: cutlass.Constexpr=False):
        # The ordinary and certified spatial operators share all PML reads,
        # correction, rollback, RK operations and writes at these coordinates.
        sig = gSig[pc]
        inside = zero
        if sig > zero:
            inside = one
        w0 = hi0 - lo0
        w1 = hi1 - lo1
        if cutlass.const_expr(STRIDED_PML):
            st0,pz0,py0,st1,pz1,py1 = PML_PITCH
            if cutlass.const_expr(D == 0):
                off0 = zo*pz0 + (y-yl)*py0 + (x-lo0)
                off1 = zo*pz1 + (y-yl)*py1 + (x-lo1)
            elif cutlass.const_expr(D == 1):
                off0 = zo*pz0 + (y-lo0)*py0 + (x-xl)
                off1 = zo*pz1 + (y-lo1)*py1 + (x-xl)
            else:
                off0 = (zo-lo0)*pz0 + (y-yl)*py0 + (x-xl)
                off1 = (zo-lo1)*pz1 + (y-yl)*py1 + (x-xl)
        elif cutlass.const_expr(D == 0):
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
            if cutlass.const_expr(broadcast):
                q1,q2,q3,q4=gQ[vol],gQ[2*vol],gQ[3*vol],gQ[4*vol]
                uc=(q1,q2,q3)[D]
                pcen=pressure_from_flux_inputs(gm1_value(gC),half,q1,q2,q3,q4,q1,q2,q3)
            else:
                uc = primitive_value(lookup_velocity(gKp,velocities,vol,ic,16 if WIDE else 8)[D * vol + ic], D)
                q1 = gQ[vol + ic]
                q2 = gQ[2 * vol + ic]
                q3 = gQ[3 * vol + ic]
                q4 = gQ[4 * vol + ic]
                if cutlass.const_expr(PRESSURE_REG):
                    pcen = pressure_from_flux_inputs(gm1_value(gC), half, q1, q2, q3, q4,
                                                     primitive_value(lookup_velocity(gKp,velocities,vol,ic,16 if WIDE else 8)[ic], 0), primitive_value(lookup_velocity(gKp,velocities,vol,ic,16 if WIDE else 8)[vol + ic], 1), primitive_value(lookup_velocity(gKp,velocities,vol,ic,16 if WIDE else 8)[2 * vol + ic], 2))
                else:
                    pcen = gP[ic]
        # Every load of this cell (aux, rollback) before any store (no aliasing:
        # boxes, rollback/target and out are distinct buffers, validated on launch).
        avs = []
        rbs = []
        if cutlass.const_expr(not scalar):
            for c in cutlass.range_constexpr(5):
                av = zero
                if in0:
                    av = cutlass.Float64(gA0[c * st0 + off0])
                if cutlass.const_expr(NBOX == 2):
                    if in1:
                        av = cutlass.Float64(gA1[c * st1 + off1])
                avs.append(av)
                rbv = zero
                if in0 & (stage >= 2):
                    rbv = cutlass.Float64(gB0[c * st0 + off0])
                if cutlass.const_expr(NBOX == 2):
                    if in1 & (stage >= 2):
                        rbv = cutlass.Float64(gB1[c * st1 + off1])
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
            if cutlass.const_expr(scalar):
                av = zero
                if in0:
                    av = cutlass.Float64(gA0[c * st0 + off0])
                if cutlass.const_expr(NBOX == 2):
                    if in1:
                        av = cutlass.Float64(gA1[c * st1 + off1])
                rbv = zero
                if in0 & (stage >= 2):
                    rbv = cutlass.Float64(gB0[c * st0 + off0])
                if cutlass.const_expr(NBOX == 2):
                    if in1 & (stage >= 2):
                        rbv = cutlass.Float64(gB1[c * st1 + off1])
            else:
                av, rbv = avs[c], rbs[c]
            if cutlass.const_expr(BETA):
                corr = beta * (ecs[c] - gC[C_EREF + c])
            else:
                corr = zero
            contribution = spatial[c] - sig * (av + corr)
            value = contribution * inside
            if stage == 0:
                if memory != 0:
                    if in0:
                        gB0[c * st0 + off0] = gB0.element_type(value)
                    if cutlass.const_expr(NBOX == 2):
                        if in1:
                            gB1[c * st1 + off1] = gB1.element_type(value)
            elif stage == 1:
                if in0:
                    gB0[c * st0 + off0] = gB0.element_type(av + dt * value)
                if cutlass.const_expr(NBOX == 2):
                    if in1:
                        gB1[c * st1 + off1] = gB1.element_type(av + dt * value)
            elif stage == 2:
                if in0:
                    gA0[c * st0 + off0] = gA0.element_type(gC[C_THREE_QUARTERS] * rbv + gC[C_QUARTER] * (av + dt * value))
                if cutlass.const_expr(NBOX == 2):
                    if in1:
                        gA1[c * st1 + off1] = gA1.element_type(gC[C_THREE_QUARTERS] * rbv + gC[C_QUARTER] * (av + dt * value))
            else:
                rbv = rbv
                r3 = rbv / gC[C_THREE]
                if in0:
                    gA0[c * st0 + off0] = gA0.element_type(r3 + c_tt * (av + dt * value))
                if cutlass.const_expr(NBOX == 2):
                    if in1:
                        gA1[c * st1 + off1] = gA1.element_type(r3 + c_tt * (av + dt * value))
            emit(stage, gOut, gQ, gBase, gDest, gDt, gC, c, c * ovol + oidx,
                 c * vol + cur_idx, c * rk_f + rk_idx, ov[c] + contribution)

    @cute.jit
    def load_effective_mu(labels,dense,site,volume):
        if cutlass.const_expr(bool(effective_mu)):
            hint=cute.recast_tensor(labels,cutlass.Uint8)[31*cutlass.Int64(volume)+site]
            value=cutlass.Float64(0.)
            if hint==1:
                value=cutlass.Float64(effective_mu)
            elif hint!=2:
                value=dense[site]
            return value
        return dense[site]

    @cute.jit
    def emit_reference_tile(X, Y, Zo, c_tt, cell_s, cell_x, cell_y, cell_zo, gA0, gA1, gB0, gB1, gBase, gC, gDest, gDt, gKp, gOut, gP, gQ, gRare, gSig, half, hi0, hi1, lo0, lo1, memory, one, output_x, output_y, ovol, rk_f, rk_y, rk_z, stage, tid, velocities, vol, x0, xl, y0, yl, z_off, zero, zo_t):
        if cutlass.const_expr(COUNT_REFERENCE):
            if tid == 0:
                if cutlass.const_expr(D == 0):
                    sites = min(L,output_x-x0)*min(B,output_y-y0)
                elif cutlass.const_expr(D == 1):
                    sites = min(B,output_x-x0)*min(L,output_y-y0)
                else:
                    sites = min(B,output_x-x0)*min(L,Zo-zo_t)
                cute.arch.atomic_add(gRare.iterator + D + 1, sites, sem="relaxed", scope="gpu")
        for j in cutlass.range_constexpr(NC):
            x, y, zo = cell_x[j], cell_y[j], cell_zo[j]
            if x < output_x and y < output_y and zo < Zo:
                oi = (zo * Y + y) * X + x
                qi = ((zo + z_off) * Y + y) * X + x
                ri = zo * rk_z + (y - yl) * rk_y + x - xl
                if cutlass.const_expr(PML and REFERENCE_PML):
                    position = (x,y,zo)[D]
                    first = (position>=lo0) & (position<hi0)
                    second = position<0
                    if cutlass.const_expr(NBOX==2):
                        second = (position>=lo1) & (position<hi1)
                    if cutlass.const_expr(INIT):
                        ov = [gQ[c*vol+qi]*zero for c in range(5)]
                    else:
                        ov = [load_partial(gOut,gDest,c*ovol+oi,c*rk_f+ri) for c in range(5)]
                    spatial = [-zero,zero,zero,zero,zero]
                    if first or second:
                        emit_in_box(X,Y,Zo,c_tt,gA0,gA1,gB0,gB1,gBase,gC,gDest,gDt,gKp,gOut,gP,gQ,gSig,half,hi0,hi1,lo0,lo1,memory,one,ovol,rk_f,stage,velocities,vol,xl,yl,z_off,zero,x,y,zo,cell_s[j],first,second,oi,qi,ri,ov,spatial,gDt[0],gC[C_BETA])
                    else:
                        for c in cutlass.range_constexpr(5):
                            emit(stage, gOut,gQ,gBase,gDest,gDt,gC,c,c*ovol+oi,c*vol+qi,c*rk_f+ri,ov[c]+spatial[c])
                else:
                    for c in cutlass.range_constexpr(5):
                        if cutlass.const_expr(INIT):
                            previous = gQ[c * vol + qi] * zero
                        else:
                            previous = load_partial(gOut,gDest,c*ovol+oi,c*rk_f+ri)
                        contribution = -zero if cutlass.const_expr(c == 0) else zero
                        emit(stage, gOut,gQ,gBase,gDest,gDt,gC,c,c*ovol+oi,c*vol+qi,c*rk_f+ri,previous+contribution)
        _exit_uniform_cta()

    @cute.jit
    def emit_sparse_reference(X, Y, Zo, c_tt, cell_s, cell_x, cell_y, cell_zo, gA0, gA1, gB0, gB1, gBase, gC, gDest, gDt, gKp, gOut, gP, gQ, gRare, gSig, half, hi0, hi1, lo0, lo1, memory, one, output_x, output_y, ovol, rk_f, rk_y, rk_z, stage, tid, velocities, vol, x0, xl, y0, yl, z_off, zero, zo_t):
        if cutlass.const_expr(COUNT_REFERENCE):
            if tid == 0:
                if cutlass.const_expr(D == 0):
                    sites = min(L,output_x-x0)*min(B,output_y-y0)
                elif cutlass.const_expr(D == 1):
                    sites = min(B,output_x-x0)*min(L,output_y-y0)
                else:
                    sites = min(B,output_x-x0)*min(L,Zo-zo_t)
                cute.arch.atomic_add(gRare.iterator+D+1,sites,sem="relaxed",scope="gpu")
        if cutlass.const_expr(D==2 or PML):
            for j in cutlass.range_constexpr(NC):
                x,y,zo=cell_x[j],cell_y[j],cell_zo[j]
                if x<output_x and y<output_y and zo<Zo:
                    pos=(x,y,zo)[D]
                    first=pos<0
                    second=pos<0
                    if cutlass.const_expr(PML):
                        first=(pos>=lo0) & (pos<hi0)
                        if cutlass.const_expr(NBOX==2):
                            second=(pos>=lo1) & (pos<hi1)
                    if cutlass.const_expr(D==2) or first or second:
                        oi=(zo*Y+y)*X+x
                        qi=((zo+z_off)*Y+y)*X+x
                        if cutlass.const_expr(BROADCAST_REFERENCE):
                            qi=0
                        ri=zo*rk_z+(y-yl)*rk_y+x-xl
                        has_x=x<0
                        has_y=y<0
                        if cutlass.const_expr(D>=1):
                            for box in cutlass.range_constexpr(len(REF_XY_BOXES[0])):
                                has_x=has_x | ((x>=REF_XY_BOXES[0][box][0]) & (x<REF_XY_BOXES[0][box][1]))
                        if cutlass.const_expr(D==2):
                            for box in cutlass.range_constexpr(len(REF_XY_BOXES[1])):
                                has_y=has_y | ((y>=REF_XY_BOXES[1][box][0]) & (y<REF_XY_BOXES[1][box][1]))
                        spatial=[-zero,zero,zero,zero,zero]
                        values=[gQ[c*vol+qi]*zero for c in range(5)]
                        for c in cutlass.range_constexpr(5):
                            if cutlass.const_expr(D>=1):
                                if has_x or has_y:
                                    values[c]=load_partial(gOut,gDest,c*ovol+oi,c*rk_f+ri)
                                else:
                                    values[c]=cute.math.add(values[c],spatial[c],rounding=RN)
                            if cutlass.const_expr(D==2):
                                if not has_y:
                                    values[c]=cute.math.add(values[c],spatial[c],rounding=RN)
                        if cutlass.const_expr(PML):
                            if first or second:
                                emit_in_box(X,Y,Zo,c_tt,gA0,gA1,gB0,gB1,gBase,gC,gDest,gDt,gKp,gOut,gP,gQ,gSig,half,hi0,hi1,lo0,lo1,memory,one,ovol,rk_f,stage,velocities,vol,xl,yl,z_off,zero,x,y,zo,cell_s[j],first,second,oi,qi,ri,values,spatial,gDt[0],gC[C_BETA],BROADCAST_REFERENCE)
                            else:
                                for c in cutlass.range_constexpr(5):
                                    emit(stage, gOut,gQ,gBase,gDest,gDt,gC,c,c*ovol+oi,c*vol+qi,c*rk_f+ri,values[c]+spatial[c])
                        else:
                            for c in cutlass.range_constexpr(5):
                                emit(stage, gOut,gQ,gBase,gDest,gDt,gC,c,c*ovol+oi,c*vol+qi,c*rk_f+ri,values[c]+spatial[c])
        _exit_uniform_cta()

    HAS_TMA=bool(TMA_SHAPE)
    if HAS_TMA:
        from .direction_tma import build as build_direction_tma
        make_transport,issue_transport=build_direction_tma(D,L,B,TMA_SHAPE)

    @cute.kernel
    def kernel(gQ: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor, gG: cute.Tensor,
               gDv: cute.Tensor, gKp: cute.Tensor, gOut: cute.Tensor, gSig: cute.Tensor,
               gA0: cute.Tensor, gA1: cute.Tensor, gB0: cute.Tensor, gB1: cute.Tensor,
               gC: cute.Tensor, gDt: cute.Tensor, gHm: cute.Tensor, gRare: cute.Tensor,
               gBase: cute.Tensor, gDest: cute.Tensor,
               Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, Zo: cutlass.Int32, ovol: cutlass.Int32,
               z_off: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32,
               f_first: cutlass.Int32, f_total: cutlass.Int32,
               lo0: cutlass.Int32, hi0: cutlass.Int32, lo1: cutlass.Int32, hi1: cutlass.Int32,
               stage: cutlass.Int32, memory: cutlass.Int32, xl: cutlass.Int32, xh: cutlass.Int32,
               yl: cutlass.Int32, yh: cutlass.Int32, rk_f: cutlass.Int32, rk_z: cutlass.Int32, rk_y: cutlass.Int32, transport):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        smem = SmemAllocator()
        if cutlass.const_expr(ROUT or HAS_TMA):
            # One block for the four field buffers (R stages out across them; NS * 8 bytes keeps 16-byte bases).
            sF4 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(4 * NS), byte_alignment=128 if HAS_TMA else 16)
            sU = cute.make_tensor(sF4.iterator, cute.make_layout(NS))
            sV = cute.make_tensor(sF4.iterator + NS, cute.make_layout(NS))
            sW = cute.make_tensor(sF4.iterator + 2 * NS, cute.make_layout(NS))
            sT = cute.make_tensor(sF4.iterator + 3 * NS, cute.make_layout(NS))
        else:
            sU = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sV = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sW = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sT = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        sMu = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=128 if HAS_TMA else 16)
        if cutlass.const_expr(HAS_TMA):
            barrier = smem.allocate_tensor(cutlass.Int64,cute.make_layout(1),byte_alignment=8)
        sS = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        if cutlass.const_expr(HAS_TMA):
            sQ4=smem.allocate_tensor(cutlass.Float64,cute.make_layout(4*NS),byte_alignment=128)
            sS5=cute.make_tensor(sQ4.iterator,cute.make_layout(NS))
            sS6=cute.make_tensor(sQ4.iterator+NS,cute.make_layout(NS))
            sS7=cute.make_tensor(sQ4.iterator+2*NS,cute.make_layout(NS))
            sS8=cute.make_tensor(sQ4.iterator+3*NS,cute.make_layout(NS))
        else:
            sS5 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sS6 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sS7 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sS8 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
        if cutlass.const_expr(not METRIC_INV):
            sH = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NA), byte_alignment=16)
        if cutlass.const_expr(XDIV and MESH and not METRIC_INV):
            # X: RN(1 / h) per staged row, RN(1 / h_mid) per odd-order (K = 5) face row, and the CTA vote
            # "some h / h_mid is not a power of two" (0: all are, every quotient is one mul.rn).
            sRH = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NA), byte_alignment=16)
            sRH5 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(L + R), byte_alignment=16)
            if cutlass.const_expr(not METRIC_TABLE):
                sXP = smem.allocate_tensor(cutlass.Float64, cute.make_layout(2), byte_alignment=16)
        if cutlass.const_expr(MIDCACHE == 1):
            sM4 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sM5 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            sM6 = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NS), byte_alignment=16)
            mbufs = (sM4, sM5, sM6)
        elif cutlass.const_expr(MIDCACHE == 2):
            mbufs = (sS7, sS8, sMu)     # free in phase 4 (mu only feeds the faces cached here)
        if cutlass.const_expr(SKIP):
            sFlag = smem.allocate_tensor(cutlass.Float64, cute.make_layout(2), byte_alignment=16)
        if cutlass.const_expr(ASYNC3 and COMPACT_STRESS):
            # These temporaries can be read by different threads from the eventual
            # viscous flux writer. Keep the narrow copy separate from sS5..sS7.
            sx0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(NS), byte_alignment=16)
            sx1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(NS), byte_alignment=16)
            sx2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(NS), byte_alignment=16)
            sbuf3 = (sx0, sx1, sx2)
        elif cutlass.const_expr(ASYNC3 == 2):
            if cutlass.const_expr(TMA_STRESS):
                raw_tau=smem.allocate_tensor(cutlass.Float64,cute.make_layout(3*NS),byte_alignment=128)
                sX0=cute.make_tensor(raw_tau.iterator,cute.make_layout(NS))
                sX1=cute.make_tensor(raw_tau.iterator+NS,cute.make_layout(NS))
                sX2=cute.make_tensor(raw_tau.iterator+2*NS,cute.make_layout(NS))
                dbuf3=sMu  # The prepared stresses already include the divergence.
            else:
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
        if cutlass.const_expr(ASYNC and bool(PRIMITIVE_CENTER)):
            # The low 32 bits of each native FP64 shared slot are its own
            # staging area. The same lane expands each slot after cp.async.wait.
            narrow_fields = (cute.recast_tensor(sU,cutlass.Float32),cute.recast_tensor(sV,cutlass.Float32),
                             cute.recast_tensor(sW,cutlass.Float32),cute.recast_tensor(sT,cutlass.Float32))
            narrow_copy = cute.make_copy_atom(cpasync.CopyG2SOp(),cutlass.Float32,num_bits_per_copy=32)
        if cutlass.const_expr(ASYNC3):
            if cutlass.const_expr(COMPACT_STRESS):
                # cp.async.ca supports both 4-byte scalar and 8-byte pair copies.
                stress_copy = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float32,
                                                  num_bits_per_copy=64 if cutlass.const_expr(WIDE) else 32)
            else:
                stress_copy = cpa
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
        if cutlass.const_expr(UNIT_VELOCITY==1):
            velocities=velocity_source(gQ,gF,gKp,vol,16 if WIDE else 8)
        else:
            velocities=gF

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
            if cutlass.const_expr(bool(Z_CTA_ORDER)):
                # Preserve each (x,y,z) output owner, changing only the sequence
                # of adjacent CTAs that touches its six-cell Z halo.
                band,x_tiles,z_tiles=Z_CTA_ORDER
                if cutlass.const_expr(GRIDZ and GORD==1):
                    ordinal=zo_t//L+z_tiles*(x0//B)
                else:
                    ordinal=x0//B+x_tiles*(zo_t//L)
                group=ordinal//(x_tiles*band)
                inside=ordinal-group*(x_tiles*band)
                band_width=band
                if cutlass.const_expr(z_tiles%band):
                    if group==z_tiles//band:
                        band_width=z_tiles%band
                x0=(inside//band_width)*B
                zo_t=(group*band+inside%band_width)*L
            s0 = zo_t + z_off
            n_axis = Z

        if cutlass.const_expr(CTA_OFFSET):
            if cutlass.const_expr(D==0):
                x0=x0+CTA_OFFSET*L
            elif cutlass.const_expr(D==1):
                y0=y0+CTA_OFFSET*L
            else:
                zo_t=zo_t+CTA_OFFSET*L
            s0=s0+CTA_OFFSET*L

        if cutlass.const_expr(OWNED_XY):
            x0 = x0 + xl
            y0 = y0 + yl
            if cutlass.const_expr(D == 0):
                s0 = x0
            elif cutlass.const_expr(D == 1):
                s0 = y0
            output_x, output_y = xh, yh
        else:
            output_x, output_y = X, Y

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
        if cutlass.const_expr(specialize_stencil):
            c_h=cutlass.Float64(CASE_SCALARS[3])
            c_h2=cutlass.Float64(CASE_SCALARS[4])
            c_den=cutlass.Float64(CASE_SCALARS[5])
            cE=(cutlass.Float64(CASE_SCALARS[7]),cutlass.Float64(CASE_SCALARS[8]),cutlass.Float64(CASE_SCALARS[9]))
            cV=(cutlass.Float64(CASE_SCALARS[10]),cutlass.Float64(CASE_SCALARS[11]),cutlass.Float64(CASE_SCALARS[12]))
        if cutlass.const_expr(XDIV):
            x_tiny = gC[C_TINY]
            x_huge = gC[C_HUGE]
            r_den = one / c_den                  # RN(1 / den): one real division per thread
            if cutlass.const_expr(not MESH):
                r_h = one / c_h
                r_h2 = one / c_h2
            if cutlass.const_expr(bool(CASE_SCALARS)):
                # These positives are the originally rounded binary64 reciprocals.
                r_den=cutlass.Float64(CASE_SCALARS[0])
                if cutlass.const_expr(not MESH):
                    r_h=cutlass.Float64(CASE_SCALARS[1])
                    r_h2=cutlass.Float64(CASE_SCALARS[2])

        # X: quotients through RN(1 / d) (xdiv_helpers; XFB = 0 drops the fallback: measurement only).
        if cutlass.const_expr(XDIV):
            if cutlass.const_expr(XFB in (6,7)):
                xdiv_full=rounded_full
                hvote=rounded_vote
            elif cutlass.const_expr(XFB == 1):
                xdiv_full = _XH['full']
                hvote = _XH['vote']
            elif cutlass.const_expr(XFB == 3):
                xdiv_full = _XH['full_chk']
                hvote = _XH['vote_chk']
            elif cutlass.const_expr(XFB == 5):
                xdiv_full = _XH['native_full']
                hvote = _XH['native_vote']
            elif cutlass.const_expr(XFB == 4):
                xdiv_full = _XH['full_fast']
                hvote = _XH['vote_fast']
            else:
                xdiv_full = _XH['full_nofb']
                hvote = _XH['vote_nofb']
            if cutlass.const_expr(MESH):
                hdiv = hvote
            elif cutlass.const_expr(XP2):
                hdiv = _XH['pow2']
            else:
                hdiv = xdiv_full
            den_div=xdiv_full
            if cutlass.const_expr(ONE_DEN):
                den_div=_XH[(0,2 if XFB==5 else XFB==4)]
            if cutlass.const_expr(METRIC_TABLE in (2,3)):
                hdiv=_XH[(METRIC_TABLE,2 if XFB==5 else XFB==4)]
            elif cutlass.const_expr(METRIC_TABLE==4):
                hdiv=divide_mixed
            # The tensor the rare path uses: the constants (exact rare path) or the device flag (fast mode).
            if cutlass.const_expr(XFB in (4,7)):
                xaux = gRare
            else:
                xaux = gC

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
        proof_group = []
        proof_lane = []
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
            xx, yy = tid, tid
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
            if cutlass.const_expr(REFERENCE_PROOF and PACKED_REFERENCE):
                if cutlass.const_expr(D == 0):
                    group = ((zo_t + z_off)*Y + yy)*((X+7)//8) + sm//8
                    lane = sm % 8
                elif cutlass.const_expr(D == 1):
                    group = ((zo_t + z_off)*Y + sm)*((X+7)//8) + xx//8
                    lane = xx % 8
                else:
                    group = (sm*Y + y0)*((X+7)//8) + xx//8
                    lane = xx % 8
                proof_group.append(group)
                proof_lane.append(lane)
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




        if cutlass.const_expr(TILE_REF):
            if gKp[(vol+31)//32+2] == one:
                if cutlass.const_expr(JOINT_REFERENCE):
                    _exit_uniform_cta()
                elif cutlass.const_expr(bool(REF_XY_BOXES)):
                    emit_sparse_reference(X,Y,Zo,c_tt,cell_s,cell_x,cell_y,cell_zo,gA0,gA1,gB0,gB1,gBase,gC,gDest,gDt,gKp,gOut,gP,gQ,gRare,gSig,half,hi0,hi1,lo0,lo1,memory,one,output_x,output_y,ovol,rk_f,rk_y,rk_z,stage,tid,velocities,vol,x0,xl,y0,yl,z_off,zero,zo_t)
                else:
                    emit_reference_tile(X,Y,Zo,c_tt,cell_s,cell_x,cell_y,cell_zo,gA0,gA1,gB0,gB1,gBase,gC,gDest,gDt,gKp,gOut,gP,gQ,gRare,gSig,half,hi0,hi1,lo0,lo1,memory,one,output_x,output_y,ovol,rk_f,rk_y,rk_z,stage,tid,velocities,vol,x0,xl,y0,yl,z_off,zero,zo_t)

        if cutlass.const_expr(REFERENCE_PROOF and bool(REFERENCE_BLOCKS) and (not PML or REFERENCE_PML)):
            if covered_by_reference_blocks(gKp,X,Y,Z,x0,y0,zo_t+z_off,tid):
                low=cutlass.Float64(2.0**-250)
                high=cutlass.Float64(2.0**100)
                ordinary=(c_den>low)&(c_den<high)&(cute.math.abs(gC[C_GM1])<high)
                if cutlass.const_expr(MESH and not METRIC_INV):
                    for j in cutlass.range_constexpr((NA+T-1)//T):
                        line=tid+j*T
                        if line<NA:
                            h=gHm[s0+line-R]
                            ordinary=ordinary & (h>low) & (h<high)
                elif cutlass.const_expr(not MESH):
                    ordinary=ordinary & (c_h>low) & (c_h<high)
                if _cta_all(ordinary):
                    emit_reference_tile(X,Y,Zo,c_tt,cell_s,cell_x,cell_y,cell_zo,gA0,gA1,gB0,gB1,gBase,gC,gDest,gDt,gKp,gOut,gP,gQ,gRare,gSig,half,hi0,hi1,lo0,lo1,memory,one,output_x,output_y,ovol,rk_f,rk_y,rk_z,stage,tid,velocities,vol,x0,xl,y0,yl,z_off,zero,zo_t)
        if cutlass.const_expr(REFERENCE_PROOF and not REFERENCE_BLOCKS):
            # Each positive flag has the original five freestream words, all
            # six stored Newton stresses zero, and finite bounded viscosity.
            # gidx enumerates the exact directional footprint, including its
            # halo. Under the checked metrics the finite differences vanish.
            allowed = True
            if cutlass.const_expr(REF_SCOUT):
                allowed = gKp[(vol+31)//32+1] == one
            if cutlass.const_expr(PML and not REFERENCE_PML):
                # In the batch operator the auxiliary and its rollback are
                # read and updated only at a matching output coordinate.
                # The remainder is exactly the ordinary directional RHS.
                if cutlass.const_expr(D == 0):
                    first_coord, end_coord = x0, min(output_x,x0+L)
                elif cutlass.const_expr(D == 1):
                    first_coord, end_coord = y0, min(output_y,y0+L)
                else:
                    first_coord, end_coord = zo_t, min(Zo,zo_t+L)
                allowed = allowed & ((end_coord <= lo0) | (first_coord >= hi0))
                if cutlass.const_expr(NBOX == 2):
                    allowed = allowed & ((end_coord <= lo1) | (first_coord >= hi1))
            anchor_valid = False
            if allowed:
                if cutlass.const_expr(PACKED_REFERENCE):
                    anchor = ((zo_t + z_off)*Y + y0)*((X+7)//8) + x0//8
                    word = cutlass.Int32(gF[3 * vol + anchor])
                    anchor_valid = ((word >> (x0 % 8)) & 1) != 0
                else:
                    anchor = ((zo_t + z_off) * Y + y0) * X + x0
                    anchor_valid = gF[3 * vol + anchor] == one
            if anchor_valid:
                low = cutlass.Float64(2.0 ** -250)
                high = cutlass.Float64(2.0 ** 100)
                ordinary = (c_den > low) & (c_den < high) & (cute.math.abs(gC[C_GM1]) < high)
                length, lines = L, B
                if cutlass.const_expr(ACTIVE_REFERENCE):
                    if cutlass.const_expr(D == 0):
                        length, lines = min(L,output_x-x0), min(B,output_y-y0)
                    elif cutlass.const_expr(D == 1):
                        length, lines = min(L,output_y-y0), min(B,output_x-x0)
                    else:
                        length, lines = min(L,Zo-zo_t), min(B,output_x-x0)
                for j in cutlass.range_constexpr(NLOAD):
                    sample = tid + j*T
                    required = sample < NS
                    if cutlass.const_expr(ACTIVE_REFERENCE):
                        if cutlass.const_expr(D == 0):
                            required = required & (sample % NA < length+2*R) & (sample // NA < lines)
                        else:
                            required = required & (sample // B < length+2*R) & (sample % B < lines)
                    if required:
                        if cutlass.const_expr(PACKED_REFERENCE):
                            word = cutlass.Int32(gF[3 * vol + proof_group[j]])
                            ordinary = ordinary & (((word >> proof_lane[j]) & 1) != 0)
                        else:
                            ordinary = ordinary & (gF[3 * vol + gidx[j]] == one)
                if cutlass.const_expr(MESH and not METRIC_INV):
                    for j in cutlass.range_constexpr((NA + T - 1) // T):
                        a = tid + j * T
                        if a < length+2*R:
                            row = (s0 + a - R + 8*n_axis) % n_axis
                            h = gHm[row]
                            ordinary = ordinary & (h > low) & (h < high)
                elif cutlass.const_expr(not MESH):
                    ordinary = ordinary & (c_h > low) & (c_h < high)
                if _cta_all(ordinary):
                    emit_reference_tile(X,Y,Zo,c_tt,cell_s,cell_x,cell_y,cell_zo,gA0,gA1,gB0,gB1,gBase,gC,gDest,gDt,gKp,gOut,gP,gQ,gRare,gSig,half,hi0,hi1,lo0,lo1,memory,one,output_x,output_y,ovol,rk_f,rk_y,rk_z,stage,tid,velocities,vol,x0,xl,y0,yl,z_off,zero,zo_t)

        def prefetch_epilogue():
            # F: prefetch.global.L2 of every auxiliary entry the PML epilogue will read for the thread's in-box
            # cells (aux; the rollback boxes at stages 2 / 3; FBETA: the beta inputs), same addresses as there.
            for j in cutlass.range_constexpr(NC):
                xf = cell_x[j]
                yf = cell_y[j]
                zf = cell_zo[j]
                if xf < output_x and yf < output_y and zf < Zo:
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
                            _prefetch_l2(lookup_velocity(gKp,velocities,vol,icf,16 if WIDE else 8).iterator + (D * vol + icf))
                            if cutlass.const_expr(not PRESSURE_REG):
                                _prefetch_l2(gP.iterator + icf)
                            for c in cutlass.range_constexpr(1, 5):
                                _prefetch_l2(gQ.iterator + (c * vol + icf))

        if cutlass.const_expr(OPRE):
            # O: owned q of this thread's cells for the epilogue's q * 0 (joins the phase-1 group under C).
            for j in cutlass.range_constexpr(NC):
                xo = cell_x[j]
                yo = cell_y[j]
                zoo = cell_zo[j]
                if xo < output_x and yo < output_y and zoo < Zo:
                    iqo = ((zoo + z_off) * Y + yo) * X + xo
                    for c in cutlass.range_constexpr(5):
                        acp(cpa1, cpl1, gQ, c * vol + iqo, sQc, c * (L * B) + tid + j * T)
            if cutlass.const_expr(not ASYNC):
                cute.arch.cp_async_commit_group()

        packet_complete=True
        # ---------------------------------------------------------------- phase 1: fields, mu, metric
        # `e` is assigned at top level by the plain staging below and reassigned inside the staged busy region
        # (phase 3); under C the plain staging is not traced, so bind it here (one type on every path).
        e = tid
        bulk=False
        if cutlass.const_expr(ASYNC):
            # Phase 1 and the raw phase-2 inputs (p -> S, q1..q4 -> S5..S8) in one cp.async group.
            if cutlass.const_expr(HAS_TMA):
                # The original transfer wraps along the axis and clamps transverse tails.
                # Bulk-copy only tiles for which every source address is the same regular box.
                if cutlass.const_expr(D==0):
                    bulk=(y0>=0) & (y0+B<=Y) & (s0>=R) & (s0+L+R<=X)
                else:
                    bulk=(x0>=0) & (x0+B<=X) & (s0>=R) & (s0+L+R<=n_axis)
                if bulk:
                    if tid==0:
                        cute.arch.mbarrier_init(barrier.iterator,1)
                        cute.arch.fence_proxy("async.shared",space="cta")
                    cute.arch.sync_threads()
                    if tid==0:
                        cute.arch.mbarrier_arrive_and_expect_tx(barrier.iterator,(12 if TMA_STRESS else 9)*NS*8)
                    if tid<32:
                        # Each CuTe TMA copy elects its issuing lane with the full warp mask.
                        cute.arch.sync_warp()
                        if cutlass.const_expr(TMA_STRESS):
                            stress_dest=sbuf3
                        else:
                            stress_dest=None
                        if cutlass.const_expr(D==0):
                            issue_transport(transport,sU,sT,sMu,sS5,s0-R,y0,zo_t+z_off,barrier.iterator,stress_dest)
                        elif cutlass.const_expr(D==1):
                            issue_transport(transport,sU,sT,sMu,sS5,x0,s0-R,zo_t+z_off,barrier.iterator,stress_dest)
                        else:
                            issue_transport(transport,sU,sT,sMu,sS5,x0,y0,s0-R,barrier.iterator,stress_dest)
                    if cutlass.const_expr(TMA_SHAPE[3]):
                        if tid==0:
                            cute.arch.atomic_add(gRare.iterator+D+1,cutlass.Int32(1),sem='relaxed',scope='gpu')
            if not bulk:
                if cutlass.const_expr(bool(PRIMITIVE_CENTER)):
                    for j in cutlass.range_constexpr(NLOAD):
                        narrow_e = tid + j*T
                        if narrow_e < NS:
                            for f in cutlass.range_constexpr(4):
                                channel = (0,1,2,4)[f]
                                acp(narrow_copy,cpl1,gF,channel*vol+gidx[j],narrow_fields[f],2*narrow_e)
                for j in cutlass.range_constexpr(UPT):
                    un1 = tid + j * T
                    if un1 < UN:
                        so1 = un1 * UMUL
                        go1 = uidx[j]
                        if cutlass.const_expr(bool(TRANSVERSE)):
                            if gF[3*vol+go1//32]!=one:
                                if cutlass.const_expr(PASSIVE_NATIVE==3 or len(TRANSVERSE)==5):
                                    packet_complete=False
                                acpu(cpa,cpl,gF,go1,sU,so1)
                                acpu(cpa,cpl,gF,vol+go1,sV,so1)
                                acpu(cpa,cpl,gF,2*vol+go1,sW,so1)
                                acpu(cpa,cpl,gF,4*vol+go1,sT,so1)
                                acpu(cpa,cpl,gQ,3*vol+go1,sS7,so1)
                                acpu(cpa,cpl,gQ,4*vol+go1,sS8,so1)
                        elif cutlass.const_expr(not PRIMITIVE_CENTER):
                            if cutlass.const_expr(DENSITY_STAGING in (1,3)):
                                acpu(cpa,cpl,gQ,go1,sU,so1)
                            elif cutlass.const_expr(not DENSITY_STAGING):
                                acpu(cpa, cpl, lookup_velocity(gKp,velocities,vol,go1,16 if WIDE else 8), go1, sU, so1)
                                acpu(cpa, cpl, lookup_velocity(gKp,velocities,vol,go1,16 if WIDE else 8), vol + go1, sV, so1)
                                acpu(cpa, cpl, lookup_velocity(gKp,velocities,vol,go1,16 if WIDE else 8), 2 * vol + go1, sW, so1)
                            if cutlass.const_expr(DENSITY_STAGING<3):
                                acpu(cpa, cpl, gF, 4 * vol + go1, sT, so1)
                        if cutlass.const_expr(bool(effective_mu)):
                            for mw in cutlass.range_constexpr(UMUL):
                                sMu[so1+mw]=load_effective_mu(gF,gMu,go1+mw,vol)
                        else:
                            acpu(cpa, cpl, gMu, go1, sMu, so1)
                        if cutlass.const_expr(not PRESSURE_REG):
                            acpu(cpa, cpl, gP, go1, sS, so1)
                        acpu(cpa, cpl, gQ, vol + go1, sS5, so1)
                        acpu(cpa, cpl, gQ, 2 * vol + go1, sS6, so1)
                        if cutlass.const_expr(not TRANSVERSE):
                            acpu(cpa, cpl, gQ, 3 * vol + go1, sS7, so1)
                            acpu(cpa, cpl, gQ, 4 * vol + go1, sS8, so1)
            cute.arch.cp_async_commit_group()
        elif cutlass.const_expr(BATCHLD):
            # gidx of an entry >= NS is still in bounds (wrapped row, clamped line): load everything first.
            l1 = []
            for j in cutlass.range_constexpr(NLOAD):
                ib1 = gidx[j]
                l1.append((primitive_value(lookup_velocity(gKp,velocities,vol,ib1,16 if WIDE else 8)[ib1], 0), primitive_value(lookup_velocity(gKp,velocities,vol,ib1,16 if WIDE else 8)[vol + ib1], 1), primitive_value(lookup_velocity(gKp,velocities,vol,ib1,16 if WIDE else 8)[2 * vol + ib1], 2), primitive_value(gF[4 * vol + ib1], 4), load_effective_mu(gF,gMu,ib1,vol)))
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
                    sU[e] = primitive_value(lookup_velocity(gKp,velocities,vol,i1,16 if WIDE else 8)[i1], 0)
                    sV[e] = primitive_value(lookup_velocity(gKp,velocities,vol,i1,16 if WIDE else 8)[vol + i1], 1)
                    sW[e] = primitive_value(lookup_velocity(gKp,velocities,vol,i1,16 if WIDE else 8)[2 * vol + i1], 2)
                    sT[e] = primitive_value(gF[4 * vol + i1], 4)
                    sMu[e] = load_effective_mu(gF,gMu,i1,vol)
        if cutlass.const_expr(ASYNC3 == 2):
            # E: raw phase-3 inputs (divergence, S_iD) into the extra buffers, a second group.
            if not TMA_STRESS or not bulk:
                for j in cutlass.range_constexpr(UPT):
                    un3a = tid + j * T
                    if un3a < UN:
                        so3a = un3a * UMUL
                        go3a = uidx[j]
                        if cutlass.const_expr(not STRESS):
                            acpu(cpa, cpl, gDv, go3a, dbuf3, so3a)
                        for i in cutlass.range_constexpr(3):
                            acpu(stress_copy, cpl, gG, SIDX[(i, D)] * vol + go3a, sbuf3[i], so3a)
            cute.arch.cp_async_commit_group()
        if cutlass.const_expr(PREF and PML and FAT == 0):
            prefetch_epilogue()
        if cutlass.const_expr(SKIP):
            if tid == 0:
                sFlag[0] = zero
                if cutlass.const_expr(ASYNC3 == 1):
                    sFlag[1] = zero
        if cutlass.const_expr(XDIV and MESH and not METRIC_INV and not METRIC_TABLE):
            if tid == 0:
                sXP[0] = zero
        if cutlass.const_expr(MESH and not METRIC_INV):
            for j in cutlass.range_constexpr((NA + T - 1) // T):
                ah = tid + j * T
                # (wrapped outside the staged if: wrap_row captures kernel values; unused for ah >= NA)
                hrow = wrap_row(s0 + ah - R)
                if ah < NA:
                    if cutlass.const_expr(XDIV):
                        xv_h = gHm[hrow]
                        sH[ah] = xv_h
                        if cutlass.const_expr(METRIC_TABLE):
                            sRH[ah] = gHm[n_axis+hrow]
                        else:
                            sRH[ah] = one / xv_h
                    else:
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
            if cutlass.const_expr(HAS_TMA):
                if bulk:
                    cute.arch.mbarrier_wait(barrier.iterator,0)
            if cutlass.const_expr(WIDE):
                cute.arch.sync_threads()        # pairs were copied by other threads
            for j in cutlass.range_constexpr(NLOAD):
                ea2 = tid + j * T
                if ea2 < NS:
                    if cutlass.const_expr(bool(PRIMITIVE_CENTER)):
                        targets=(sU,sV,sW,sT)
                        for f in cutlass.range_constexpr(4):
                            targets[f][ea2]=primitive_value(narrow_fields[f][2*ea2],(0,1,2,4)[f])
                    packet_match=False
                    if cutlass.const_expr(bool(TRANSVERSE)):
                        packet_site=gidx[j]
                        if cutlass.const_expr(WIDE and D!=0):
                            if (x0+(ea2%B)>=X) & (ea2%2==0):
                                packet_site=packet_site-1
                        packet_match=gF[3*vol+packet_site//32]==one
                        if packet_match:
                            sU[ea2]=sS5[ea2]
                            sV[ea2]=sS6[ea2]
                            sW[ea2]=cutlass.Float64(TRANSVERSE[0])
                            sT[ea2]=one
                            sS7[ea2]=cutlass.Float64(TRANSVERSE[0])
                            sS8[ea2]=cutlass.Float64(TRANSVERSE[1])
                    if cutlass.const_expr(DENSITY_STAGING):
                        # Momentum and density have arrived in the same shared-memory copy group.
                        # At rho=+1, each finite FP64 division returns the untouched momentum word.
                        m0,m1,m2=sS5[ea2],sS6[ea2],sS7[ea2]
                        site=gidx[j]
                        if cutlass.const_expr(WIDE and D!=0):
                            # Match the 16-byte pair used by the native staging at the clipped rim.
                            if (x0+(ea2%B)>=X) & (ea2%2==0):
                                site=site-1
                        if cutlass.const_expr(DENSITY_STAGING in (2,4)):
                            addresses=cute.recast_tensor(gKp,cutlass.Int64)
                            use_momenta=addresses[vol//2+site//32]==(gQ.iterator+vol).toint()
                        else:
                            use_momenta=(sU[ea2]==one) & (m0==m0) & (m1==m1) & (m2==m2)
                        if use_momenta:
                            sU[ea2],sV[ea2],sW[ea2]=m0,m1,m2
                        else:
                            sU[ea2]=gF[site]
                            sV[ea2]=gF[vol+site]
                            sW[ea2]=gF[2*vol+site]
                    u2a = uD[ea2]
                    q1a = sS5[ea2]
                    q2a = sS6[ea2]
                    q3a = sS7[ea2]
                    q4a = sS8[ea2]
                    if cutlass.const_expr(len(TRANSVERSE)==5):
                        pva=cutlass.Float64(TRANSVERSE[4])
                        if not packet_match:
                            pva=pressure_from_flux_inputs(gm1_value(gC),half,q1a,q2a,q3a,q4a,sU[ea2],sV[ea2],sW[ea2])
                    elif cutlass.const_expr(PRESSURE_REG):
                        pva = pressure_from_flux_inputs(gm1_value(gC), half, q1a, q2a, q3a, q4a, sU[ea2], sV[ea2], sW[ea2])
                    else:
                        pva = sS[ea2]
                    if cutlass.const_expr(DENSITY_STAGING>=3):
                        if use_momenta & (pva==pva):
                            # At rho=1 the pointwise temperature is gamma*p with the native rounded pressure.
                            sT[ea2]=cute.math.mul(gC[C_GM1]+one,pva,rounding=RN)
                        else:
                            sT[ea2]=gF[4*vol+site]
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
                    l2.append((zero if cutlass.const_expr(PRESSURE_REG) else gP[ib2],
                               gQ[vol + ib2], gQ[2 * vol + ib2], gQ[3 * vol + ib2], gQ[4 * vol + ib2]))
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
                        pv = zero if cutlass.const_expr(PRESSURE_REG) else gP[i2]
                        q1 = gQ[vol + i2]
                        q2 = gQ[2 * vol + i2]
                        q3 = gQ[3 * vol + i2]
                        q4 = gQ[4 * vol + i2]
                    if cutlass.const_expr(PRESSURE_REG):
                        pv = pressure_from_flux_inputs(gm1_value(gC), half, q1, q2, q3, q4, sU[e], sV[e], sW[e])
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
        if cutlass.const_expr(METRIC_TABLE):
            for j in cutlass.range_constexpr((L+R+T-1)//T):
                face=tid+j*T
                row=wrap_row(s0+face+2-R)
                if face<L+R:
                    sRH5[face]=gHm[2*n_axis+row]
        elif cutlass.const_expr(XDIV and MESH and not METRIC_INV):
            # X vote (sH / sRH are complete after the barrier above in every staging mode; read after the next
            # barrier): r * d == 1 exactly iff d is a power of two (r = RN(1 / d) is then exact). Odd-order
            # faces: h_mid = 0.5 * (h[a + 2] + h[a + 3]), the expression of phase 4.
            for j in cutlass.range_constexpr((NA + T - 1) // T):
                xv_row = tid + j * T
                if xv_row < NA:
                    if cute.math.fma(sRH[xv_row], sH[xv_row], -one) != zero:
                        sXP[0] = one
            for j in cutlass.range_constexpr((L + R + T - 1) // T):
                xv_face = tid + j * T
                if xv_face < L + R:
                    xv_h5 = half * (sH[xv_face + 2] + sH[xv_face + 3])
                    xv_r5 = one / xv_h5
                    sRH5[xv_face] = xv_r5
                    if cute.math.fma(xv_r5, xv_h5, -one) != zero:
                        sXP[0] = one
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
        fixed_flux=False
        if cutlass.const_expr(EULER_PROFILE_AXIS>=0):
            # These are the actual, already rounded Euler fluxes that the
            # native DRP operator reads. Each transverse line may differ.
            valid_flux=(tid>=0)
            if cutlass.const_expr(len(TRANSVERSE)==5):
                valid_flux=packet_complete
            else:
                for c in cutlass.range_constexpr(5):
                    if cutlass.const_expr(c==D+1 or (D==EULER_PROFILE_AXIS and c in (0,4))):
                        plane_flux=sbufs[c]
                        words_flux=cute.recast_tensor(plane_flux,cutlass.Int64)
                        for j in cutlass.range_constexpr(NLOAD):
                            eflux=tid+j*T
                            if eflux<NS:
                                anchor_flux=(eflux//NA)*NA if cutlass.const_expr(D==0) else eflux%B
                                valid_flux=valid_flux & (words_flux[eflux]==words_flux[anchor_flux])
                                valid_flux=valid_flux & (cute.math.abs(plane_flux[eflux])<cutlass.Float64(2.0**500))
            if cutlass.const_expr(EULER_PROFILE_METRIC):
                if cutlass.const_expr(MESH and not METRIC_INV):
                    for j in cutlass.range_constexpr((NA+T-1)//T):
                        euler_h=tid+j*T
                        if euler_h<NA:
                            valid_flux=valid_flux & (sH[euler_h]>cutlass.Float64(2.0**-80)) & (sH[euler_h]<cutlass.Float64(2.0**80))
                elif cutlass.const_expr(not MESH):
                    valid_flux=valid_flux & (c_h>cutlass.Float64(2.0**-80)) & (c_h<cutlass.Float64(2.0**80))
            fixed_flux=_cta_all(valid_flux)
            if cutlass.const_expr(EULER_PROFILE_COUNT):
                if fixed_flux & (tid==0):
                    cute.arch.atomic_add(gRare.iterator+D+1,cutlass.Int32(1),sem='relaxed',scope='gpu')
        for c in cutlass.range_constexpr(5):
            sb = sbufs[c]
            need_flux=True
            if cutlass.const_expr(EULER_PROFILE_AXIS>=0 and (c==D+1 or (D==EULER_PROFILE_AXIS and c in (0,4)))):
                need_flux=not fixed_flux
            if need_flux:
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
                        if cutlass.const_expr(not STRESS):
                            acpu(cpa, cpl, gDv, go3b, dbuf3, so3b)
                        for i in cutlass.range_constexpr(3):
                            acpu(stress_copy, cpl, gG, SIDX[(i, D)] * vol + go3b, sbuf3[i], so3b)
                cute.arch.cp_async_commit_group()

        # Divide by h at the output cell and apply the rim mask; d_c = -e_c.
        if cutlass.const_expr(METRIC_TABLE):
            xflag = gHm[3*n_axis+s0]
        elif cutlass.const_expr(XDIV and MESH and not METRIC_INV):
            xflag = sXP[0]          # the vote (barrier above); CTA-uniform
        elif cutlass.const_expr(XDIV):
            xflag = zero            # (unused: the divisor form is known at compile time)
        hcell = []
        rhcell = []
        okcell = []
        for j in cutlass.range_constexpr(NC):
            if cutlass.const_expr(METRIC_INV):
                h = cutlass.Float64(1.0 / METRIC_INV)
            elif cutlass.const_expr(MESH):
                h = sH[cell_r[j]]
            else:
                h = c_h
            hcell.append(h)
            if cutlass.const_expr(METRIC_INV):
                rhcell.append(cutlass.Float64(METRIC_INV))
            elif cutlass.const_expr(XDIV and MESH):
                rhcell.append(sRH[cell_r[j]])
            elif cutlass.const_expr(XDIV):
                rhcell.append(r_h)
            okcell.append(deriv_ok(cell_s[j]))
            for c in cutlass.range_constexpr(5):
                v = zero
                need_divide=okcell[j]
                if cutlass.const_expr(EULER_PROFILE_METRIC and EULER_PROFILE_AXIS>=0 and (c==D+1 or (D==EULER_PROFILE_AXIS and c in (0,4)))):
                    # The zero DRP numerator divided by bounded positive h is
                    # +0 in all native divide, XP2 and guarded retry modes.
                    need_divide=need_divide & (not fixed_flux)
                if need_divide:
                    if cutlass.const_expr(METRIC_INV):
                        v = cute.math.mul(res[j][c], cutlass.Float64(METRIC_INV), rounding=RN)
                    elif cutlass.const_expr(XDIV):
                        v = hdiv(res[j][c], h, rhcell[j], xflag, zero, x_tiny, x_huge, xaux)
                    else:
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
            if cutlass.const_expr(UNIFORM_VISC):
                if busy:
                    # Constant staged u/v/w/T make every D6(T) and all fifteen
                    # hyper face differences zero. The transverse stresses must
                    # be checked separately: a line-constant u can still shear.
                    low, high = cutlass.Float64(2.0 ** -250), cutlass.Float64(2.0 ** 250)
                    ordinary = (c_den > low) & (c_den < high)
                    first_u, first_v, first_w, first_t = sU[0], sV[0], sW[0], sT[0]
                    for v0 in (first_u, first_v, first_w, first_t):
                        ordinary = ordinary & (cute.math.abs(v0) < high)
                    for j in cutlass.range_constexpr(NLOAD):
                        e = tid + j * T
                        if e < NS:
                            mu = sMu[e]
                            ordinary = (ordinary & (sU[e] == first_u) & (sV[e] == first_v)
                                        & (sW[e] == first_w) & (sT[e] == first_t)
                                        & ((mu == zero) | ((mu > low) & (mu < high))))
                    if cutlass.const_expr(MESH and not METRIC_INV):
                        for j in cutlass.range_constexpr((NA + T - 1) // T):
                            e = tid + j * T
                            if e < NA:
                                h = sH[e]
                                ordinary = ordinary & (h > low) & (h < high)
                    elif cutlass.const_expr(not MESH):
                        ordinary = ordinary & (c_h > low) & (c_h < high)
                    for j in cutlass.range_constexpr(NC):
                        for c in cutlass.range_constexpr(1,5):
                            ordinary = ordinary & (cute.math.abs(res[j][c]) < high)
                    if _cta_all(ordinary):
                        stresses_zero = tid >= 0
                        for j in cutlass.range_constexpr(NLOAD):
                            if tid + j * T < NS:
                                for i in cutlass.range_constexpr(3):
                                    stresses_zero = stresses_zero & (gG[SIDX[(i,D)] * vol + gidx[j]] == zero)
                        busy = not _cta_all(stresses_zero)
                        if cutlass.const_expr(COUNT_UNIFORM):
                            if (not busy) & (tid == 0):
                                cute.arch.atomic_add(gRare.iterator + (D + 1), cutlass.Int32(1), sem="relaxed", scope="gpu")
        else:
            busy = tid >= 0
        if cutlass.const_expr(PREF and PML and FAT == 1):
            prefetch_epilogue()
        # res crosses the (CTA-uniform) dynamic region through a register tensor.
        rt = cute.make_rmem_tensor(cute.make_layout(NC * 5), cutlass.Float64)
        for j in cutlass.range_constexpr(NC):
            for c in cutlass.range_constexpr(1, 5):
                if cutlass.const_expr(UNIFORM_VISC):
                    # The final zero hyper response canonicalizes either sign
                    # of a zero Euler or viscous result to +0 in fields 1..4.
                    rt[j * 5 + c] = cute.math.add(res[j][c], zero, rounding=RN)
                elif cutlass.const_expr(SKIP):
                    # Skip outcome: rim cells end at +0 (see S above), every other cell unchanged.
                    sv = zero
                    if okcell[j]:
                        sv = res[j][c]
                    rt[j * 5 + c] = sv
                else:
                    rt[j * 5 + c] = res[j][c]
        used_laplacian=False
        if busy:
            thermal_zero=False
            if cutlass.const_expr(PASSIVE_HEAT in (2,3)):
                # All T differences are +0. Bounded positive material and metric
                # guarantee finite midpoint coefficients and preserve redo flags.
                valid_thermal=(c_den>cutlass.Float64(2.**-40)) & (c_den<cutlass.Float64(2.**40))
                for tj in cutlass.range_constexpr(NLOAD):
                    te=tid+tj*T
                    if te<NS:
                        tm=sMu[te]
                        valid_thermal=valid_thermal & (sT[te]==cutlass.Float64(1.)) & (
                                (tm==zero) | ((tm>cutlass.Float64(2.**-200)) & (tm<cutlass.Float64(2.**100))))
                        if cutlass.const_expr(joint_thermal):
                            # The rational midpoint margin covers both native multiply/add
                            # contractions. W and K consequently have one binary64 word
                            # throughout the staged halo, even with nonzero transverse flow.
                            valid_thermal=(valid_thermal & (sW[te]==cutlass.Float64(reference_axial))
                                    & (cute.math.abs(sU[te])<cutlass.Float64(transverse_limit))
                                    & (cute.math.abs(sV[te])<cutlass.Float64(transverse_limit)))
                if cutlass.const_expr(MESH and not METRIC_INV):
                    for tj in cutlass.range_constexpr((NA+T-1)//T):
                        tr=tid+tj*T
                        if tr<NA:
                            th=sH[tr]
                            valid_thermal=valid_thermal & (th>cutlass.Float64(2.**-40)) & (th<cutlass.Float64(2.**40))
                elif cutlass.const_expr(not MESH):
                    valid_thermal=valid_thermal & (c_h>cutlass.Float64(2.**-40)) & (c_h<cutlass.Float64(2.**40))
                thermal_zero=_cta_all(valid_thermal)
                if cutlass.const_expr(PASSIVE_HEAT==3):
                    if thermal_zero & (tid==0):
                        cute.arch.atomic_add(gRare.iterator+D+1,cutlass.Int32(1),sem='relaxed',scope='gpu')
            native_profiles=False
            if cutlass.const_expr(PASSIVE_NATIVE):
                # Positive bounded h and ordinary nonnegative viscosity
                # keep every face coefficient and midpoint finite. Hidden
                # X numerators (mu, half-sums, zero forward terms) cannot
                # raise a missing speculative retry, even on stretched rows.
                valid=(c_den>cutlass.Float64(2.0**-40)) & (c_den<cutlass.Float64(2.0**40))
                if cutlass.const_expr(PASSIVE_NATIVE==3):
                    # Pointwise A certified the actual native q_z,E,T and K of
                    # every staged word. The kernel still checks final mu and h.
                    valid=valid & packet_complete
                for j in cutlass.range_constexpr(NLOAD):
                    e=tid+j*T
                    if e<NS:
                        if cutlass.const_expr(PASSIVE_NATIVE!=3):
                            anchor=(e//NA)*NA if cutlass.const_expr(D==0) else e%B
                            fields3=(sU,sV,sW)
                            u_,v_,w_=sU[e],sV[e],sW[e]
                            ua,va,wa=sU[anchor],sV[anchor],sW[anchor]
                            ke=half*((u_*u_+v_*v_)+w_*w_)
                            ka=half*((ua*ua+va*va)+wa*wa)
                            valid=valid & (fields3[PASSIVE_AXIS][e]==fields3[PASSIVE_AXIS][anchor]) & (ke==ka)
                            valid=valid & (sT[e]==sT[anchor]) & (cute.math.abs(sT[e])<cutlass.Float64(2.0**250))
                            valid=valid & (ke<cutlass.Float64(2.0**250)) & (sT[e]>zero)
                        mu=sMu[e]
                        valid=valid & ((mu==zero) | ((mu>cutlass.Float64(2.0**-200)) & (mu<cutlass.Float64(2.0**100))))
                if cutlass.const_expr(MESH and not METRIC_INV):
                    for j in cutlass.range_constexpr((NA+T-1)//T):
                        proof_spacing_row=tid+j*T
                        if proof_spacing_row<NA:
                            valid=valid & (sH[proof_spacing_row]>cutlass.Float64(2.0**-40)) & (sH[proof_spacing_row]<cutlass.Float64(2.0**40))
                elif cutlass.const_expr(not MESH):
                    valid=valid & (c_h>cutlass.Float64(2.0**-40)) & (c_h<cutlass.Float64(2.0**40))
                native_profiles=_cta_all(valid)
                if cutlass.const_expr(PASSIVE_NATIVE==2):
                    if native_profiles & (tid==0):
                        cute.arch.atomic_add(gRare.iterator+D+1,cutlass.Int32(1),sem='relaxed',scope='gpu')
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
                            if cutlass.const_expr(not STRESS):
                                acpu(cpa, cpl, gDv, go3c, dbuf3, so3c)
                            for i in cutlass.range_constexpr(3):
                                acpu(stress_copy, cpl, gG, SIDX[(i, D)] * vol + go3c, sbuf3[i], so3c)
                    cute.arch.cp_async_commit_group()
            if cutlass.const_expr(ASYNC3):
                cute.arch.cp_async_wait_group(0)
                if cutlass.const_expr(WIDE):
                    cute.arch.sync_threads()    # pairs were copied by other threads
            lap_inverse=zero
            if cutlass.const_expr(COUPLED_LAPLACE):
                if cutlass.const_expr(METRIC_INV):
                    lap_h=cutlass.Float64(1./METRIC_INV)
                elif cutlass.const_expr(MESH):
                    lap_h=sH[0]
                else:
                    lap_h=c_h
                low=cutlass.Float64(2.**-70)
                high=cutlass.Float64(2.**70)
                valid=(lap_h>low) & (lap_h<high) & (c_den>low) & (c_den<high)
                if cutlass.const_expr(COUPLED_LAPLACE in (3,4,7,8,11,12) and XDIV):
                    # Only dyadic h/h² quotients elide the native numerator range flag.
                    if cutlass.const_expr(MESH):
                        valid=valid & (xflag==zero)
                    elif cutlass.const_expr(not XP2):
                        valid=False
                for j in cutlass.range_constexpr(NLOAD):
                    e=tid+j*T
                    if e<NS:
                        anchor=(e//NA)*NA if cutlass.const_expr(D==0) else e%B
                        material=sMu[e]
                        if cutlass.const_expr(COUPLED_LAPLACE>=5):
                            valid=valid & ((material==zero) | (material>low)) & (material<high)
                        else:
                            valid=valid & (material==sMu[anchor]) & (material>low) & (material<high)
                        if cutlass.const_expr(COUPLED_LAPLACE in (3,4,7,8,11,12) and XDIV):
                            # Native heat differences use integer binomial coefficients.
                            # Bounded normal T words and zero are multiples of 2^-122.
                            # Nonzero g(T)*mu/h therefore stays above the 2^-900
                            # redo threshold, even after midpoint and RNE operations.
                            temperature_magnitude=cute.math.abs(sT[e])
                            valid=valid & ((temperature_magnitude==zero) | (temperature_magnitude>low))
                        valid=valid & srow_ok[j]
                        if cutlass.const_expr(FREEZE):
                            absolute=srow[j]+f_first
                            valid=valid & (absolute>=3) & (absolute<f_total-3)
                        for c in cutlass.range_constexpr(4):
                            valid=valid & (cute.math.abs((sU,sV,sW,sT)[c][e])<high)
                        for c in cutlass.range_constexpr(3):
                            if cutlass.const_expr(ASYNC3):
                                tau=sbuf3[c][e]
                            else:
                                tau=gG[SIDX[(c,D)]*vol+gidx[j]]
                            valid=valid & (cute.math.abs(tau)<cutlass.Float64(2.**180))
                if cutlass.const_expr(MESH and not METRIC_INV):
                    for slot in cutlass.range_constexpr((NA+T-1)//T):
                        lap_metric_row=tid+slot*T
                        if lap_metric_row<NA:
                            valid=valid & (sH[lap_metric_row]==lap_h)
                used_laplacian=_cta_all(valid)
                if used_laplacian:
                    lap_inverse=one/lap_h
                    if cutlass.const_expr(COUPLED_LAPLACE in (2,4,6,8,10,12)):
                        if tid==0:
                            cute.arch.atomic_add(gRare.iterator+D+1,cutlass.Int32(1),sem='relaxed',scope='gpu')
                    for j in cutlass.range_constexpr(NLOAD):
                        e=tid+j*T
                        if e<NS:
                            lap_u,lap_v,lap_w=sU[e],sV[e],sW[e]
                            sS8[e]=half*((lap_u*lap_u+lap_v*lap_v)+lap_w*lap_w)
                    cute.arch.sync_threads()
            if cutlass.const_expr(BATCHLD and not ASYNC3):
                l3 = []
                for j in cutlass.range_constexpr(NLOAD):
                    ib3 = gidx[j]
                    if cutlass.const_expr(STRAIN):
                        l3.append((zero if cutlass.const_expr(STRESS) else gDv[ib3], [gG[SIDX[(i, D)] * vol + ib3] for i in range(3)], None,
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
                    if cutlass.const_expr(STRESS):
                        dd = zero
                    elif cutlass.const_expr(ASYNC3):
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
                        if cutlass.const_expr(STRESS):
                            ts.append(cutlass.Float64(si) if cutlass.const_expr(COMPACT_STRESS) else si)
                        elif cutlass.const_expr(i == D):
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
                    if used_laplacian:
                        # Only the radius-three flux support is ever differenced at an owned cell.
                        # The outer three rows retain spare inputs for the inner gradient.
                        sS7[e]=work
                        if arow>=3 and arow<NA-3:
                            if cutlass.const_expr(COUPLED_LAPLACE):
                                for component in cutlass.range_constexpr(3):
                                    vbuf=(sU,sV,sW)[component]
                                    sbufs[component][e]=ts[component]-mu*coupled_gradient(vbuf,e,cV[0],cV[1],cV[2],lap_inverse)
                                sS7[e]=work-mu*coupled_gradient(sS8,e,cV[0],cV[1],cV[2],lap_inverse)
                    else:
                        omit_heat=False
                        if cutlass.const_expr(PASSIVE_HEAT==1):
                            omit_heat=native_profiles
                        if omit_heat:
                            # Equal positive temperature samples, positive spacing
                            # and the native D6 coefficient signs give dT=+0.
                            # The sign of kappa matches mu (also for -0).
                            sS7[e]=work+mu*zero
                        else:
                            dT=zero
                            kpv=mu
                            use_center_heat=False
                            if cutlass.const_expr(bounded_center_heat):
                                # Positive finite kappa and mu have the same signed product with +0.
                                # Zero viscosities retain their original division/sign handling.
                                use_center_heat=thermal_zero & (mu>zero)
                            if not use_center_heat:
                                dT = zero
                                if arow >= 3 and arow < NA - 3:
                                    at = cV[0] * (sT[e + STEP] - sT[e - STEP])
                                    at = at + cV[1] * (sT[e + 2 * STEP] - sT[e - 2 * STEP])
                                    at = at + cV[2] * (sT[e + 3 * STEP] - sT[e - 3 * STEP])
                                    if cutlass.const_expr(METRIC_INV):
                                        at = cute.math.mul(at, cutlass.Float64(METRIC_INV), rounding=RN)
                                    elif cutlass.const_expr(XDIV and MESH):
                                        at = hdiv(at, sH[arow], sRH[arow], xflag, zero, x_tiny, x_huge, xaux)
                                    elif cutlass.const_expr(XDIV):
                                        at = hdiv(at, c_h, r_h, xflag, zero, x_tiny, x_huge, xaux)
                                    elif cutlass.const_expr(MESH):
                                        at = at / sH[arow]
                                    else:
                                        at = at / c_h
                                    if srow_ok[j]:
                                        dT = at
                                kpv=zero
                                if cutlass.const_expr(KAP):
                                    use_material=False
                                    if cutlass.const_expr(unit_transport):
                                        use_material=(mu==cutlass.Float64(unit_mu)) & (c_den==cutlass.Float64(unit_den))
                                    if use_material:
                                        kpv=cutlass.Float64(unit_kappa)
                                    else:
                                        if cutlass.const_expr(XDIV):
                                            kpv = den_div(mu, c_den, r_den, zero, zero, x_tiny, x_huge, xaux)
                                        else:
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
                        if cutlass.const_expr(METRIC_INV):
                            v = cute.math.mul(acc, cutlass.Float64(METRIC_INV), rounding=RN)
                        elif cutlass.const_expr(XDIV):
                            v = hdiv(acc, hcell[j], rhcell[j], xflag, zero, x_tiny, x_huge, xaux)
                        elif cutlass.const_expr(GUARD):
                            qv = (one if acc == zero else acc) / hcell[j]
                            v = acc if acc == zero2 else qv
                        else:
                            v = acc / hcell[j]
                    res[j][c + 1] = res[j][c + 1] + v
            cute.arch.sync_threads()

            # ---------------------------------------------------------------- phase 4: hyper responses
            contracted = used_laplacian
            if cutlass.const_expr(COUPLED_LAPLACE):
                if used_laplacian:
                    if cutlass.const_expr(COUPLED_LAPLACE>=5):
                        # The four traction arrays are free after their divergences.
                        # Compute each positive edge weight once and reuse it from both ends.
                        for j in cutlass.range_constexpr(NLOAD):
                            e=tid+j*T
                            if e<NS:
                                lap_face_row=e%NA if cutlass.const_expr(D==0) else e//B
                                if (lap_face_row>=2) & (lap_face_row<NA-3):
                                    lap_faces=face_weights(sMu,e)
                                    for d in cutlass.range_constexpr(4):
                                        sbufs[d][e]=lap_faces[d]
                        cute.arch.sync_threads()
                        for j in cutlass.range_constexpr(NC):
                            ce=cell_e[j]
                            strength=lap_inverse*lap_inverse
                            if cutlass.const_expr(COUPLED_LAPLACE>=9):
                                # Retire each pair of weights after all five responses consume it.
                                fields=(sU,sV,sW,sS8,sT)
                                centers=[fields[c][ce] for c in range(5)]
                                sums=[zero for c in range(5)]
                                for d in cutlass.range_constexpr(4):
                                    distance=(d+1)*STEP
                                    forward=sbufs[d][ce]
                                    backward=sbufs[d][ce-distance]
                                    for c in cutlass.range_constexpr(5):
                                        sums[c]=sums[c]+forward*(fields[c][ce+distance]-centers[c])
                                        sums[c]=sums[c]+backward*(fields[c][ce-distance]-centers[c])
                                for c in cutlass.range_constexpr(3):
                                    rt[5*j+c+1]=res[j][c+1]+strength*sums[c]
                                kinetic=strength*sums[3]
                                thermal=(strength/c_den)*sums[4]
                            else:
                                positive=[sbufs[d][ce] for d in range(4)]
                                negative=[sbufs[d][ce-(d+1)*STEP] for d in range(4)]
                                for c in cutlass.range_constexpr(3):
                                    rt[5*j+c+1]=res[j][c+1]+strength*apply_face_weights((sU,sV,sW)[c],ce,positive,negative)
                                kinetic=strength*apply_face_weights(sS8,ce,positive,negative)
                                thermal=(strength/c_den)*apply_face_weights(sT,ce,positive,negative)
                            rt[5*j+4]=res[j][4]+(kinetic+thermal)
                    else:
                        for j in cutlass.range_constexpr(NC):
                            ce=cell_e[j]
                            strength=(sMu[ce]*lap_inverse)*lap_inverse
                            for c in cutlass.range_constexpr(3):
                                rt[5*j+c+1]=res[j][c+1]+strength*direct_laplacian((sU,sV,sW)[c],ce)
                            kinetic=strength*direct_laplacian(sS8,ce)
                            thermal=(strength/c_den)*direct_laplacian(sT,ce)
                            rt[5*j+4]=res[j][4]+(kinetic+thermal)
                    if cutlass.const_expr(ROUT):
                        cute.arch.sync_threads()
            if cutlass.const_expr(CONTRACT_HYPER):
                # Stay within a range where both associations produce finite
                # intermediates and a normal Prandtl-number divisor. A single
                # exceptional staged word sends this entire CTA to its native
                # path, which preserves libdevice NaN/zero handling.
                bounded = (c_den > cutlass.Float64(2.0**-40)) & (c_den < cutlass.Float64(2.0**40))
                for j in cutlass.range_constexpr(NLOAD):
                    e = tid + j*T
                    if e < NS:
                        values=(sU[e],sV[e],sW[e],sT[e],sMu[e])
                        for part in cutlass.range_constexpr(5):
                            mag=cute.math.abs(values[part])
                            if cutlass.const_expr(WIDE_HYPER_VELOCITY==2 and part<3):
                                # Only the temperature response invokes the flagged nonmetric divisor.
                                # All dyadic metric quotients use exact power-of-two scaling in this CTA.
                                bounded=bounded & (mag<=cutlass.Float64(2.0**100))
                            else:
                                low=cutlass.Float64(2.0**-220 if WIDE_HYPER_VELOCITY and part<3 else 2.0**-100)
                                bounded=bounded & ((mag==zero) | ((mag>=low) & (mag<=cutlass.Float64(2.0**100))))
                if cutlass.const_expr(not (METRIC_INV or LOCAL_HYPER_INV)):
                    for j in cutlass.range_constexpr((NA+T-1)//T):
                        a = tid + j*T
                        if a < NA:
                            h = sH[a]
                            bounded = bounded & (h > cutlass.Float64(2.0**-40)) & (h < cutlass.Float64(2.0**40))
                if cutlass.const_expr(LOCAL_HYPER_INV and MESH):
                    for j in cutlass.range_constexpr((NA+T-1)//T):
                        local_row=tid+j*T
                        if local_row<NA:
                            bounded=bounded & (sH[local_row]==cutlass.Float64(1.0/LOCAL_HYPER_INV))
                    if cutlass.const_expr(XDIV and XFB==4):
                        # No skipped metric divide may raise the global redo flag.
                        bounded=bounded & (xflag==zero)
                contracted = _cta_all(bounded)
                if contracted:
                    if cutlass.const_expr(CONTRACT_HYPER in (2,4,6) and not CONSTANT_MU and PASSIVE_AXIS<0):
                        if tid == 0:
                            cute.arch.atomic_add(gRare.iterator+(D+1),cutlass.Int32(1),sem='relaxed',scope='gpu')
                    for j in cutlass.range_constexpr(NLOAD):
                        e = tid + j*T
                        if e < NS:
                            ku, kv, kw = sU[e], sV[e], sW[e]
                            sS[e] = half * ((ku*ku + kv*kv) + kw*kw)
                            if cutlass.const_expr(FACE_COUPLINGS):
                                weights_temp=(sS5,sS6,sS7,sS8)
                                face_row=e%NA if cutlass.const_expr(D==0) else e//B
                                for distance in cutlass.range_constexpr(1,5):
                                    if (face_row>=R-distance) & (face_row<R+L):
                                        weights_temp[distance-1][e]=face_strength(sMu,e,distance,zero)
                    cute.arch.sync_threads()
                    passive_profiles=False
                    if cutlass.const_expr(PASSIVE_AXIS>=0):
                        # Each staged line may have its own constants. The
                        # native kinetic energy (including its rounding) is in
                        # sS already. All thirteen stencil samples participate.
                        same=tid>=0
                        for slot in cutlass.range_constexpr(NLOAD):
                            entry=tid+slot*T
                            if entry<NS:
                                anchor=(entry//NA)*NA if cutlass.const_expr(D==0) else entry%B
                                same=same & ((sU,sV,sW)[PASSIVE_AXIS][entry]==(sU,sV,sW)[PASSIVE_AXIS][anchor])
                                same=same & (sS[entry]==sS[anchor]) & (sT[entry]==sT[anchor])
                        passive_profiles=_cta_all(same)
                        if cutlass.const_expr(CONTRACT_HYPER==2):
                            if passive_profiles & (tid==0):
                                cute.arch.atomic_add(gRare.iterator+D+1,cutlass.Int32(1),sem='relaxed',scope='gpu')
                    if cutlass.const_expr(CONTRACT_HYPER >= 3):
                        forward = cute.make_rmem_tensor(cute.make_layout(5*NLOAD),cutlass.Float64)
                        inputs = (sU,sV,sW,sS,sT)
                        differences = (sS,sS5,sS6,sS7,sS8)
                        for j in cutlass.range_constexpr(NLOAD):
                            e = tid + j*T
                            difference_row = e % NA if cutlass.const_expr(D == 0) else e // B
                            if (e < NS) & (difference_row+4 < NA):
                                for f in cutlass.range_constexpr(5):
                                    forward[5*j+f] = contracted_forward(inputs[f],e)
                        cute.arch.sync_threads()
                        for j in cutlass.range_constexpr(NLOAD):
                            e = tid + j*T
                            response_row = e % NA if cutlass.const_expr(D == 0) else e // B
                            if (e < NS) & (response_row+4 < NA):
                                for f in cutlass.range_constexpr(5):
                                    differences[f][e] = forward[5*j+f]
                            if cutlass.const_expr(not (METRIC_INV or LOCAL_HYPER_INV)):
                                # The velocities are dead after all five fourth
                                # differences entered registers. Reuse their
                                # storage for even-order and odd-order midpoints.
                                if e < NS:
                                    ve, he = sMu[e], sH[response_row]
                                    if ve != zero:
                                        ve = ve / he
                                    sU[e] = ve
                                    if response_row+1 < NA:
                                        vo = half*(sMu[e]+sMu[e+STEP])
                                        ho = half*(he+sH[response_row+1])
                                        if vo != zero:
                                            vo = vo / ho
                                        sV[e] = vo
                        cute.arch.sync_threads()
                    for j in cutlass.range_constexpr(NC):
                        if cutlass.const_expr(not (METRIC_INV or LOCAL_HYPER_INV)):
                            response = contracted_response(sS,sS5,sS6,sS7,sS8,sU,sV,cell_e[j],hcell[j],c_den,zero)
                        elif cutlass.const_expr(CONTRACT_HYPER >= 3):
                            response = contracted_response(sS,sS5,sS6,sS7,sS8,sMu,sMu,cell_e[j],hcell[j],c_den,zero)
                        elif cutlass.const_expr(FACE_COUPLINGS):
                            response=face_response(sU,sV,sW,sS,sT,sMu,sS5,sS6,sS7,sS8,cell_e[j],c_den,zero)
                        elif cutlass.const_expr(PASSIVE_AXIS>=0):
                            response=(zero,zero,zero,zero,zero)
                            if passive_profiles:
                                response=transverse_response(sU,sV,sW,sMu,cell_e[j],zero)
                            else:
                                response = contracted_response(sU,sV,sW,sS,sT,sMu,sMu,cell_e[j],hcell[j],c_den,zero)
                        elif cutlass.const_expr(CONSTANT_MU):
                            response=(zero,zero,zero,zero,zero)
                            equal_mu = same_mu(sMu,cell_e[j])
                            if equal_mu:
                                response=symmetric_response(sU,sV,sW,sS,sT,sMu,cell_e[j],c_den,zero)
                                if cutlass.const_expr(CONTRACT_HYPER==2):
                                    if (cell_x[j]<output_x) & (cell_y[j]<output_y) & (cell_zo[j]<Zo):
                                        cute.arch.atomic_add(gRare.iterator+D+1,cutlass.Int32(1),sem='relaxed',scope='gpu')
                            else:
                                response=contracted_response(sU,sV,sW,sS,sT,sMu,sMu,cell_e[j],hcell[j],c_den,zero)
                        else:
                            response = contracted_response(sU,sV,sW,sS,sT,sMu,sMu,cell_e[j],hcell[j],c_den,zero)
                        keep = True
                        if cutlass.const_expr(FREEZE):
                            gf = cell_s[j] + f_first
                            keep = (gf >= 3) & (gf < f_total-3)
                        for c in cutlass.range_constexpr(1,5):
                            delta = zero
                            if keep:
                                if cutlass.const_expr(c < 4):
                                    delta = response[c-1]
                                else:
                                    delta = response[3] + response[4]
                            rt[j*5+c] = res[j][c] + delta
            if not contracted:
                # Field order u, K, v, w, T (K is loaded into the u buffer once u is done); every field's
                # response is independent, and the components combine below in the reference order.
                rK = [zero for _ in range(NC)]
                coefs = []
                weights = []
                for K in cutlass.range_constexpr(4, 7):
                    CB = C_COEF + (K - 4) * (K + 3) // 2
                    if cutlass.const_expr(LITERAL_HYPER):
                        coefs.append([cutlass.Float64(hyper_coeff[CB - C_COEF + n]) for n in range(K)])
                    else:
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
                                    if cutlass.const_expr(METRIC_INV):
                                        midq = cute.math.mul(midq, cutlass.Float64(METRIC_INV), rounding=RN)
                                    elif cutlass.const_expr(MESH):
                                        hq = sH[waq + K // 2]
                                        if cutlass.const_expr(K % 2 == 1):
                                            hq = half * (hq + sH[waq + K // 2 + 1])
                                        use_material=False
                                        if cutlass.const_expr(unit_transport):
                                            use_material=midq==cutlass.Float64(unit_mu)
                                        if use_material:
                                            # Identical cell or arithmetic-face FP64 divisor, including wrap at the rank end.
                                            material_row=s0+waq+K//2-R
                                            if n_axis>=NA:
                                                if material_row<0:
                                                    material_row=material_row+n_axis
                                                if material_row>=n_axis:
                                                    material_row=material_row-n_axis
                                            else:
                                                material_row=(material_row+8*n_axis)%n_axis
                                            midq=gHm[(4+K%2)*n_axis+material_row]
                                        else:
                                            if cutlass.const_expr(XDIV):
                                                if cutlass.const_expr(K % 2 == 1):
                                                    rhq = sRH5[waq]
                                                else:
                                                    rhq = sRH[waq + K // 2]
                                                midq = hdiv(midq, hq, rhq, xflag, zero, x_tiny, x_huge, xaux)
                                            elif cutlass.const_expr(GUARD):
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
                    native_pass=True
                    if cutlass.const_expr(PASSIVE_HEAT in (2,3) and (fidx==4 or (joint_thermal and fidx in (2,3)))):
                        # Original outer sum starts at +0. Each finite signed-zero
                        # face contribution subtracted from +0 leaves exactly +0.
                        native_pass=not thermal_zero
                    if cutlass.const_expr(PASSIVE_NATIVE and fidx in (PASSIVE_AXIS,3,4)):
                        native_pass=not native_profiles
                    wset = wbufs2 if f % 2 == 1 else wbufs      # (Q: K and w use the second set)
                    if cutlass.const_expr(fidx == 3 and KIN):
                        # With no consumer for kinetic energy, its shared storage stays
                        # untouched. The following face barrier still fences u before v.
                        if not cutlass.const_expr(omit_constant_work) or native_pass:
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
                        if (w < NW) and native_pass:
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
                                    if cutlass.const_expr(LITERAL_HYPER >= 2):
                                        gw = cute.math.mul(cf[1], dl[1], rounding=RN)
                                        gw = cute.math.fma(cf[0], dl[0], gw)
                                        for n in cutlass.range_constexpr(2, K):
                                            gw = cute.math.fma(cf[n], dl[n], gw)
                                    else:
                                        gw = cf[0] * dl[0]
                                        for n in cutlass.range_constexpr(1, K):
                                            gw = gw + cf[n] * dl[n]
                                    if cutlass.const_expr(MIDCACHE):
                                        mid = mbufs[K - 4][we]
                                    else:
                                        mid = sMu[we + (K // 2) * STEP]
                                        if cutlass.const_expr(K % 2 == 1):
                                            mid = half * (mid + sMu[we + (K // 2 + 1) * STEP])
                                    if cutlass.const_expr(METRIC_INV and not MIDCACHE):
                                        mid = cute.math.mul(mid, cutlass.Float64(METRIC_INV), rounding=RN)
                                    elif cutlass.const_expr(MESH and not MIDCACHE):
                                        hmid = sH[wa + K // 2]
                                        if cutlass.const_expr(K % 2 == 1):
                                            hmid = half * (hmid + sH[wa + K // 2 + 1])
                                        use_material=False
                                        if cutlass.const_expr(unit_transport):
                                            use_material=mid==cutlass.Float64(unit_mu)
                                        if use_material:
                                            # Identical cell or arithmetic-face FP64 divisor, including wrap at the rank end.
                                            material_row=s0+wa+K//2-R
                                            if n_axis>=NA:
                                                if material_row<0:
                                                    material_row=material_row+n_axis
                                                if material_row>=n_axis:
                                                    material_row=material_row-n_axis
                                            else:
                                                material_row=(material_row+8*n_axis)%n_axis
                                            mid=gHm[(4+K%2)*n_axis+material_row]
                                        else:
                                            if cutlass.const_expr(XDIV):
                                                if cutlass.const_expr(K % 2 == 1):
                                                    rhm = sRH5[wa]
                                                else:
                                                    rhm = sRH[wa + K // 2]
                                                mid = hdiv(mid, hmid, rhm, xflag, zero, x_tiny, x_huge, xaux)
                                            elif cutlass.const_expr(GUARD):
                                                mq = (one if mid == zero else mid) / hmid
                                                mid = mid if mid == zero2 else mq
                                            else:
                                                mid = mid / hmid
                                    wv = gw * mid
                                    if cutlass.const_expr(fidx == 4):
                                        if cutlass.const_expr(XDIV):
                                            wv = den_div(wv, c_den, r_den, zero, zero, x_tiny, x_huge, xaux)
                                        elif cutlass.const_expr(GUARD):
                                            wq = (one if wv == zero else wv) / c_den
                                            wv = wv if wv == zero2 else wq
                                        else:
                                            wv = wv / c_den
                                    wset[K - 4][we] = wv
                    # On a certified CTA, only u and v exchange face data. The
                    # v face barrier has retired all primitive-field reads before
                    # ROUT copies the incoming partial sums into those buffers.
                    if not cutlass.const_expr(omit_constant_work and fidx in (2,4)) or native_pass:
                        cute.arch.sync_threads()
                    if cutlass.const_expr(ROUT and fidx == 2):
                        # R: u / K, v and w are done with their field buffers: out components 0..3 of this thread's
                        # cells into them (they fly during the rest of this pass and the T pass).
                        for j in cutlass.range_constexpr(NC):
                            xr = cell_x[j]
                            yr = cell_y[j]
                            zr = cell_zo[j]
                            if xr < output_x and yr < output_y and zr < Zo:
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
                            if xr4 < output_x and yr4 < output_y and zr4 < Zo:
                                acp(cpa1, cpl1, gOut, 4 * ovol + (zr4 * Y + yr4) * X + xr4, sF4, 4 * (L * B) + tid + j * T)
                        cute.arch.cp_async_commit_group()
                    for j in cutlass.range_constexpr(NC):
                        ce = cell_e[j]
                        if cutlass.const_expr(MESH):
                            h2 = hcell[j]
                        else:
                            h2 = c_h2
                        if cutlass.const_expr(XDIV and MESH):
                            rh2 = rhcell[j]
                        elif cutlass.const_expr(XDIV):
                            rh2 = r_h2
                        r = zero
                        if native_pass:
                            for K in cutlass.range_constexpr(4, 7):
                                cf = coefs[K - 4]
                                sw = wset[K - 4]
                                if cutlass.const_expr(LITERAL_HYPER >= 2):
                                    d1 = sw[ce - 2 * STEP] - sw[ce - STEP]
                                    acc = cute.math.mul(cf[1], d1, rounding=RN)
                                    acc = cute.math.fma(cf[0], sw[ce - STEP] - sw[ce], acc)
                                    for mm in cutlass.range_constexpr(2, K):
                                        delta = sw[ce - (mm + 1) * STEP] - sw[ce - mm * STEP]
                                        acc = cute.math.fma(cf[mm], delta, acc)
                                else:
                                    acc = cf[0] * (sw[ce - STEP] - sw[ce])
                                    for mm in cutlass.range_constexpr(1, K):
                                        acc = acc + cf[mm] * (sw[ce - (mm + 1) * STEP] - sw[ce - mm * STEP])
                                if cutlass.const_expr(METRIC_INV):
                                    scaled = cute.math.mul(weights[K - 4], acc, rounding=RN)
                                    r = r - cute.math.mul(scaled, cutlass.Float64(METRIC_INV), rounding=RN)
                                elif cutlass.const_expr(XDIV):
                                    r = r - hdiv(weights[K - 4] * acc, h2, rh2, xflag, zero, x_tiny, x_huge, xaux)
                                elif cutlass.const_expr(GUARD):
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
                        if not cutlass.const_expr(omit_constant_work and fidx in (2,4)) or native_pass:
                            cute.arch.sync_threads()

                for j in cutlass.range_constexpr(NC):
                    for c in cutlass.range_constexpr(1, 5):
                        rt[j * 5 + c] = res[j][c]
        if cutlass.const_expr(ASYNC3 == 2):
            cute.arch.cp_async_wait_group(0)    # a skipping CTA never waited for its E group
        if cutlass.const_expr(UNIFORM_VISC and ASYNC3 == 1):
            if not busy:
                cute.arch.cp_async_wait_group(0)
        if cutlass.const_expr(ROUT and (SKIP or COUPLED_LAPLACE)):
            if (not busy) | used_laplacian:
                # R, a CTA that skipped phases 3-4: every field buffer is idle, copy all five components now.
                for j in cutlass.range_constexpr(NC):
                    xs = cell_x[j]
                    ys = cell_y[j]
                    zs = cell_zo[j]
                    if xs < output_x and ys < output_y and zs < Zo:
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
            if x < output_x and y < output_y and zo < Zo:
                oidx = (zo * Y + y) * X + x
                cur_idx = ((zo + z_off) * Y + y) * X + x
                rk_idx = zo * rk_z + (y - yl) * rk_y + x - xl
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
                            emit(stage, gOut, gQ, gBase, gDest, gDt, gC, c, c * ovol + oidx,
                                 c * vol + cur_idx, c * rk_f + rk_idx, ov0[c] + res[j][c])
                    elif cutlass.const_expr(BATCH):
                        if cutlass.const_expr(ROUT):
                            ov = [sF4[c * (L * B) + tid + j * T] for c in range(5)]
                        else:
                            ov = [load_partial(gOut,gDest,c*ovol+oidx,c*rk_f+rk_idx) for c in range(5)]
                        for c in cutlass.range_constexpr(5):
                            emit(stage, gOut, gQ, gBase, gDest, gDt, gC, c, c * ovol + oidx,
                                 c * vol + cur_idx, c * rk_f + rk_idx, ov[c] + res[j][c])
                    else:
                        for c in cutlass.range_constexpr(5):
                            emit(stage, gOut, gQ, gBase, gDest, gDt, gC, c, c * ovol + oidx,
                                 c * vol + cur_idx, c * rk_f + rk_idx, load_partial(gOut,gDest,c*ovol+oidx,c*rk_f+rk_idx) + res[j][c])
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
                    if cutlass.const_expr(INIT):
                        ov = ov0
                    elif cutlass.const_expr(BATCH and ROUT):
                        ov = [sF4[c * (L * B) + tid + j * T] for c in range(5)]
                    else:
                        ov = [load_partial(gOut,gDest,c*ovol+oidx,c*rk_f+rk_idx) for c in range(5)]
                    if in0 or in1:
                        emit_in_box(X,Y,Zo,c_tt,gA0,gA1,gB0,gB1,gBase,gC,gDest,gDt,gKp,gOut,gP,gQ,gSig,half,hi0,hi1,lo0,lo1,memory,one,ovol,rk_f,stage,velocities,vol,xl,yl,z_off,zero,x,y,zo,cell_s[j],in0,in1,oidx,cur_idx,rk_idx,ov,res[j],dt,beta,False,not BATCH)
                    else:
                        for c in cutlass.range_constexpr(5):
                            emit(stage, gOut, gQ, gBase, gDest, gDt, gC, c, c * ovol + oidx,
                                 c * vol + cur_idx, c * rk_f + rk_idx, ov[c] + res[j][c])

    @cute.jit
    def launcher(gQ: cute.Tensor, gF: cute.Tensor, gP: cute.Tensor, gMu: cute.Tensor, gG: cute.Tensor,
                 gDv: cute.Tensor, gKp: cute.Tensor, gOut: cute.Tensor, gSig: cute.Tensor,
                 gA0: cute.Tensor, gA1: cute.Tensor, gB0: cute.Tensor, gB1: cute.Tensor,
                 gC: cute.Tensor, gDt: cute.Tensor, gHm: cute.Tensor, gRare: cute.Tensor,
               gBase: cute.Tensor, gDest: cute.Tensor,
                 Z: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, Zo: cutlass.Int32, ovol: cutlass.Int32,
                 z_off: cutlass.Int32, gz_first: cutlass.Int32, gnz: cutlass.Int32,
                 f_first: cutlass.Int32, f_total: cutlass.Int32,
                 lo0: cutlass.Int32, hi0: cutlass.Int32, lo1: cutlass.Int32, hi1: cutlass.Int32,
                 stage: cutlass.Int32, memory: cutlass.Int32, xl: cutlass.Int32, xh: cutlass.Int32,
                 yl: cutlass.Int32, yh: cutlass.Int32, rk_f: cutlass.Int32, rk_z: cutlass.Int32, rk_y: cutlass.Int32,
                 g0: cutlass.Int32, g1: cutlass.Int32, g2: cutlass.Int32,
                 stream: cuda_driver.CUstream):
        transport=None
        if cutlass.const_expr(HAS_TMA):
            transport=make_transport(gQ,gF,gMu,gG)
        kernel(gQ, gF, gP, gMu, gG, gDv, gKp, gOut, gSig, gA0, gA1, gB0, gB1, gC, gDt, gHm, gRare, gBase, gDest,
               Z, Y, X, Zo, ovol, z_off, gz_first, gnz, f_first, f_total, lo0, hi0, lo1, hi1,
               stage, memory, xl, xh, yl, yh, rk_f, rk_z, rk_y, transport).launch(grid=[g0, g1, g2], block=[T, 1, 1], stream=stream,
                                     min_blocks_per_mp=MIN_BLOCKS)

    if TILE_REF and JOINT_REFERENCE:
        launcher._pcc_reference_gate=('direction_'+'xyz'[D],6)
    return launcher


def _power_of_two(value):
    """value is a power of two in [2^-500, 2^500]: then 1 / value, value ** 2 and 1 / value ** 2 are exact
    normal numbers (the uniform-mesh X path divides by h and h ** 2 through their reciprocals)."""
    import math
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        return False
    mantissa, exponent = math.frexp(value)
    return mantissa == 0.5 and -499 <= exponent <= 501


_CONSTANT_METRICS = {}


def _constant_metric_inverse(metric):
    """Certify the values actually stored on the device, once per metric version."""
    if metric.is_cuda and torch.cuda.is_current_stream_capturing():
        # Generic graph callers may mutate a metric before replay. The private
        # Cartesian graph checks this exact tensor/version before every launch.
        from .cute_launch import private_graph_capture
        if not private_graph_capture():
            return 0.0
        try:
            version = metric._version
        except RuntimeError:
            return 0.0
        key = (metric.device, metric.data_ptr(), metric.numel())
        cached = _CONSTANT_METRICS.get(key)
        if cached is None or cached[1] != version:
            raise RuntimeError('Private RHS graph requires a warm metric certificate')
        return cached[2]
    try:
        version = metric._version
    except RuntimeError:
        return 0.0
    key = (metric.device, metric.data_ptr(), metric.numel())
    cached = _CONSTANT_METRICS.get(key)
    if cached is None or cached[1] != version:
        values = metric.detach().cpu().reshape(-1).numpy()
        h = float(values[0])
        inverse = 1.0 / h if _power_of_two(h) and (values == h).all() else 0.0
        if len(_CONSTANT_METRICS) >= 1024:
            _CONSTANT_METRICS.clear()
        cached = _CONSTANT_METRICS[key] = (metric, version, inverse)
    return cached[2]


def _grid(D, nx, ny, zo, gridz=False, gord=0, tile=None):
    L, B = tile if tile else TILES[D]
    if D == 0:
        return ((nx + L - 1) // L, (ny + B - 1) // B, zo)
    if D == 1:
        return ((nx + B - 1) // B, (ny + L - 1) // L, zo)
    if gridz and gord == 1:
        return ((zo + L - 1) // L, (nx + B - 1) // B, ny)
    if gridz:
        return ((nx + B - 1) // B, (zo + L - 1) // L, ny)
    return ((nx + B - 1) // B, ny, (zo + L - 1) // L)


# ---------------------------------------------------------------------------- X fast mode (solver redo protocol)
# With X in the schedule the exact rare path (a division-free algorithm for subnormal / huge / non-finite numerators)
# sits beside every quotient; even though it never runs in a normal state it costs ~15-30 % of the kernel time
# (code size in the hot loop). The fast mode keeps only the range test: a rare numerator raises the per-device flag
# rare_flag(device) and takes x * r. The 3-D solver (Solver3D.step) enables it, reads the flag once per step
# (collectively) and, if it was raised, redoes the step from its unchanged rollback registers with X suspended (the
# base kernels' divisions) and keeps X suspended for FAST_SUSPEND_STEPS steps. A step computed in fast mode without
# a raised flag is bit-identical to the exact computation (every quotient took the exact path), so the run is too.
_FAST = {'enabled': False, 'suspended': 0, 'backoff': 0, 'clean': 0}
_RARE = {}
FAST_SUSPEND_STEPS = 25          # first suspension after a redo; doubled per further redo (capped)
FAST_SUSPEND_MAX_DOUBLINGS = 6   # 25 .. 1600 steps (a start-up transient with subnormal fronts costs a few redos)
FAST_RESET_STEPS = 200           # consecutive fast steps without a redo restore the first suspension length


def rare_flag(device):
    """The per-device int32 flag the fast-mode kernels set on a rare numerator (allocated zeroed)."""
    from .rare_flag_scope import current
    private = current(device)
    if private is not None:
        return private
    key = str(device)
    flag = _RARE.get(key)
    if flag is None:
        flag = _RARE[key] = torch.zeros(4, dtype=torch.int32, device=device)
    return flag


def enable_fast_division(enabled=True):
    """Fast mode on / off (only callers that read take_rare_flag and redo raised steps may enable it)."""
    _FAST['enabled'] = bool(enabled)
    _FAST['suspended'] = 0
    _FAST['backoff'] = 0
    _FAST['clean'] = 0


def fast_division_enabled():
    return _FAST['enabled']


def fast_division_active():
    """Fast mode on and not suspended: the next energy calls take the fast path."""
    return _FAST['enabled'] and _FAST['suspended'] <= 0


def suspend_fast_division(steps=None):
    """Exact divisions (X dropped) for `steps` calls of step_fast_division; default: FAST_SUSPEND_STEPS doubled per
    redo since the last FAST_RESET_STEPS clean fast steps (exponential backoff through a start-up transient)."""
    if steps is None:
        steps = FAST_SUSPEND_STEPS * 2 ** min(_FAST['backoff'], FAST_SUSPEND_MAX_DOUBLINGS)
        _FAST['backoff'] += 1
    _FAST['suspended'] = int(steps)
    _FAST['clean'] = 0


def step_fast_division():
    """Advance the suspension countdown by one solver step (all ranks call it in lockstep)."""
    if _FAST['suspended'] > 0:
        _FAST['suspended'] -= 1
    elif _FAST['enabled']:
        _FAST['clean'] += 1
        if _FAST['clean'] >= FAST_RESET_STEPS:
            _FAST['backoff'] = 0


def take_rare_flag(device):
    """Read and clear the device flag (a host synchronisation): 1 if a fast-mode quotient met a rare numerator."""
    flag = rare_flag(device)
    value = int(flag[0].item())
    if value:
        flag.zero_()
    return value


def conservative_epilogue(q, out, owned_xy, stage, views):
    """Validate an owned RK output before the first directional kernel mutates any auxiliary."""
    k, _, _, dt = stage
    base, dest = views
    _, nz, ny, nx = out.shape
    xl,xh,yl,yh = owned_xy if owned_xy is not None else (0,nx,0,ny)
    if not (0 <= xl < xh <= nx and 0 <= yl < yh <= ny and k in (1,2,3)):
        raise ValueError('Invalid owned conservative stage or export window')
    if not isinstance(dt, torch.Tensor) or dt.device != q.device or dt.dtype != torch.float64 or dt.numel() != 1:
        raise ValueError('The fused conservative stage needs one FP64 device time step')
    shape = (5,nz,yh-yl,xh-xl)
    if not isinstance(dest, torch.Tensor) or dest.shape != shape or dest.device != q.device or dest.dtype != q.dtype:
        raise ValueError('The conservative destination must be a matching FP64 owned-rectangle view')
    f, z, y, x = dest.stride()
    if x != 1 or y < shape[3] or z < (shape[2]-1)*y + shape[3] or f < (nz-1)*z + (shape[2]-1)*y + shape[3]:
        raise ValueError('Rows, planes, and conservative fields of the destination must be disjoint')
    span = 1 + 4*f + (nz-1)*z + (shape[2]-1)*y + shape[3]-1
    if span >= 2**31 or max(f,z,y) >= 2**31:
        raise ValueError('Conservative stage offsets exceed the signed 32-bit kernel ABI')
    if _et._overlap(dest,q) or _et._overlap(dest,dt):
        raise ValueError('The conservative destination must be independent of the current state and dt')
    if _et._overlap(dest,out):
        partial = out[:,:,yl:yh,xl:xh]
        if partial.data_ptr() != dest.data_ptr() or partial.stride() != dest.stride():
            raise ValueError('A shared partial-RHS/destination allocation must align every output cell')
    if k != 1:
        if (not isinstance(base, torch.Tensor) or base.shape != shape or base.stride() != dest.stride()
                or base.dtype != q.dtype or base.device != q.device or _et._overlap(base,dest)
                or _et._overlap(base,out)):
            raise ValueError('Rollback and destination views need matching pitches and independent storage')
    flat = dest.as_strided((span,), (1,))
    return k, flat if k == 1 else base.as_strided((span,), (1,)), flat, dt.reshape(1), f, z, y


def fused_energy_direction(q, common, config, direction, *, owned_slice=None, out, pml=None,
                           block=None, num_warps=4, check_layout=True, init=False, owned_xy=None, conservative_rk=None,
                           _shared=None, _reference_proof=0, _joint_reference=None, _tile_override=None):
    """``out += contribution_j`` for one direction; same contract as energy_triton.fused_energy_direction.
    ``init=True``: ``out = owned(q) * 0 + contribution_j`` (the previous contents of out are ignored): the
    zeroing ``torch.mul(owned(q), 0, out=out)`` of an RHS fused into its first direction."""
    from cuda.bindings import driver as cuda_driver
    from . import cute_launch

    p = _launch_parameters(q, common, config, direction, owned_slice=owned_slice, out=out, pml=pml,
                           check_layout=check_layout, shared=_shared, owned_xy=owned_xy)
    nz, ny, nx = q.shape[1:]
    xl, xh, yl, yh = owned_xy if owned_xy is not None else (0, nx, 0, ny)
    if not (0 <= xl < xh <= nx and 0 <= yl < yh <= ny):
        raise ValueError('owned_xy must be a nonempty (x0, x1, y0, y1) window of the RHS tile')
    windowed = (xl, xh, yl, yh) != (0, nx, 0, ny)
    flat_out = p['flat_out']
    rk_stage = 0
    rk0 = rk_dst = flat_out
    rk_f = rk_z = rk_y = 0
    partial_destination = getattr(out, '_pcc_partial_destination', None)
    if partial_destination is not None:
        _, _, rk_dst, _, rk_f, rk_z, rk_y = partial_destination
    if conservative_rk is not None:
        if direction != 2 or init:
            raise ValueError('Only the final z accumulation can consume the conservative RK stage')
        rk_stage, rk0, rk_dst, rk_dt, rk_f, rk_z, rk_y = conservative_rk
        p['dt'] = rk_dt
    if (_joint_reference is not None and getattr(common[0], '_pcc_host_joint_proven',False)
            and getattr(common[0], '_pcc_reference_q',lambda:None)() is q):
        # The common object is private to this synchronous evaluation. The
        # later joint kernel consumes all three validated launch descriptors.
        _joint_reference.append(p)
        return out
    proof = 0
    if _reference_proof and getattr(common[0], '_pcc_reference_q', lambda: None)() is q:
        proof = 2 if _reference_proof in (2,4) else 1
        if common[0]._pcc_reference_grouped:
            proof += 2
    (skip, batch, capall, guard, batchld, midcache, pair, kin, kap, async1,
     async3, wide, opre, rout, gridz, pref, nofinal, dbuf, wrapj, xdiv) = _schedule(config, direction, p['z_off'], p['zo'])
    if not p['strain']:
        async3 = 0      # D / E stage the symmetric strain only (the 3 x 3 gradient needs seven buffers)
    xfb = int(OPTIONS.get('xfb', 1))
    exact_retry=bool(xdiv and _FAST['enabled'] and _FAST['suspended']>0
                     and os.getenv('PCC_CUTE_EXACT_SUSPENDED')=='1')
    if xdiv and _FAST['enabled']:
        if _FAST['suspended'] > 0:
            xdiv = False        # a redo / suspension: the exact divisions of the base kernel
        else:
            xfb = 5 if os.getenv("PCC_CUTE_EXCEPTION_DIVIDE")=="native" else 4
    gord = int(OPTIONS['gord']) if gridz else 0
    pref = bool(pref and p['pml'])
    fat = int(OPTIONS['fat']) if pref else 0
    fbeta = bool(int(OPTIONS['fbeta'])) if pref else False
    metric_inv = (_constant_metric_inverse(p['hm']) if p['mesh']
                  and os.environ.get('PCC_CUTE_CONSTANT_METRIC') == '1' else 0.0)
    tile = _tile_override or _tile(direction, p['zo'], owned_length=(xh-xl, yh-yl, p['zo'])[direction], pml=p['pml'])
    metrics = p['hm']
    table = None
    correction={'1':1,'2':2,'3':3,'4':4}.get(os.getenv('PCC_CUTE_METRIC_TABLE'),0)
    one_den=False
    if xdiv and correction:
        from .energy_metric_table import for_launch,one_correction
        if xfb not in (1,4,5):
            correction=1
        if correction in (2,3):
            one_den=one_correction((config.gamma-1)*config.prandtl)
        if p['mesh'] and not metric_inv:
            table=for_launch(metrics,tile[0],correction)
            if table is not None:
                metrics=table
    rounded=os.getenv('PCC_CUTE_ROUNDED_METRICS')
    if rounded=='1' and xdiv and xfb in (1,4,5) and not correction and not proof:
        # Restrict the denominator ranges using the actual metric words. The
        # default correction table's dyadic vote also preserves fast-path redo.
        h=float(config.spacing[direction])
        den=float((config.gamma-1)*config.prandtl)
        if 2.**-40<h<2.**40 and 2.**-80<den<2.**80:
            if p['mesh'] and not metric_inv:
                from .energy_metric_table import for_launch
                table=for_launch(metrics,tile[0],1)
                if table is not None:
                    metrics=table
                    correction=1
            if not p['mesh'] or metric_inv or table is not None:
                xfb=7 if xfb==4 else 6
    if exact_retry:
        # A reject still executes the native suspended operation. Nonordinary
        # numerators take div.rn directly and never mark an accepted retry.
        from .suspended_quotient import for_retry
        den=float((config.gamma-1)*config.prandtl)
        admitted,checked=for_retry(p['hm'],float(config.spacing[direction]),den,metric_inv,tile[0],p['mesh'])
        if admitted:
            xdiv,xfb=True,5
            # Retain the two exact residual corrections even if another arm
            # requested a one-correction or intentionally rounded steady path.
            one_den=False
            correction=1 if checked is not None else 0
            if checked is not None:
                table=metrics=checked
    if (os.getenv('PCC_CUTE_UNIT_TRANSPORT')=='1' and kap and p['mesh'] and not metric_inv
            and (not xdiv or xfb in (1,4,5))):
        from .material_metric_table import case_words,for_launch
        fixed_mu=case_words(config)
        if fixed_mu:
            material_table=for_launch(p['hm'],tile[0],correction if table is not None else 1,fixed_mu[0])
            if material_table is not None:
                metrics=material_table
                kap=fixed_mu
    tensors = (q, p['fields'], p['pressure'], p['mu'], p['gradient'], p['divergence'], p['kappa'], flat_out,
               p['sig'], p['a0'], p['a1'], p['b0'], p['b1'], p['constants'], p['dt'], metrics, rare_flag(q.device), rk0, rk_dst)
    if _shared is not None and _shared.runtime is not None:
        direct, stream, prefix = _shared.runtime
        if direct >= 2:
            args, aligns = cute_launch.validated_arguments(tensors, prefix)
        else:
            args, aligns = cute_launch.arguments(tensors, direct)
    else:
        direct = cute_launch.direct_launch()
        args, aligns = cute_launch.arguments(tensors, direct)
        stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    # W: pairs along x are contiguous and 16-byte aligned only for an even X and 16-byte aligned bases of
    # every staged input (q, fields, p, mu, gradient / strain, divergence).
    wide = bool(wide and (async1 or async3) and nx % 2 == 0 and xl % 2 == 0 and all(a == 16 for a in aligns[:6]))
    contract_mode = {'1':1,'2':2,'3':3,'4':4,'5':5,'6':6}.get(os.getenv('PCC_CUTE_CONTRACT_HYPER'),0)
    local_inverse=0.0
    if contract_mode in (1,2) and not metric_inv and os.getenv('PCC_CUTE_HYPER_LOCAL_METRIC')=='1':
        h=float(config.spacing[direction])
        if _power_of_two(h) and 2.0**-40<h<2.0**40:
            local_inverse=1.0/h
    if direction in (1,2) and min(xh-xl,yh-yl,p['zo'])>=48:
        occupancy=os.getenv(('','PCC_CUTE_BULK_BLOCKS_Y','PCC_CUTE_BULK_BLOCKS_Z')[direction])
        if occupancy in ('1','2','3','4'):
            capall=int(occupancy)
    if kap and os.getenv('PCC_CUTE_EFFECTIVE_MU_TAG')=='1':
        from .effective_mu_tag import for_direction
        tagged_mu=for_direction(common[0],q,common[2])
        if tagged_mu:
            kap=('effective-mu',tagged_mu,kap)
    shared_stage = (rk_stage in (1,2) and not p['pml'] and direct >= 2
                    and os.getenv('PCC_RHS_RUNTIME_RK') == 'pair')
    flags = (direction, p['rim_local'], p['global_z'], p['freeze'], p['pml'], p['nbox'], p['beta'], p['mesh'],
             skip, batch, capall, guard, bool(init), batchld, midcache, pair, kin, kap, bool(p['strain']),
             async1, async3, wide, bool(opre and init), bool(rout and not init and batch), bool(gridz), pref,
             bool(nofinal), gord, fat, fbeta, bool(dbuf), bool(wrapj),
             tile,
             bool(xdiv), bool(xdiv and not p['mesh'] and _power_of_two(config.spacing[direction])),
             xfb if xdiv else 1, common[1] is None, windowed, common[4] is None, 4 if shared_stage else rk_stage, metric_inv,
             {'1': 1, '2': 2}.get(os.environ.get('PCC_CUTE_LITERAL_HYPER'), 0),
             {'1': 1, '2': 2}.get(os.environ.get('PCC_CUTE_UNIFORM_VISC'), 0), p['owned_pitch'],
             proof, bool(proof and os.environ.get('PCC_CUTE_REFERENCE_ACTIVE_FOOTPRINT') == '1'),
             bool(proof and common[0]._pcc_reference_scout),
             bool(proof and os.environ.get('PCC_CUTE_REFERENCE_OUTSIDE_PML') == '1'),
             (contract_mode if common[4] is None and kin and kap and (p['mesh'] or local_inverse)
               and (2.0**-40 < metric_inv < 2.0**40 or local_inverse or (not metric_inv and contract_mode>=5))
               and (not fast_division_active() or (os.getenv('PCC_CUTE_CONTRACT_X_ORDINARY')=='1'
                    and (metric_inv or local_inverse) and contract_mode in (1,2,3,4))) and proof not in (2,4) and os.getenv('PCC_CUTE_UNIFORM_VISC')!='2' else 0),
             bool(proof and p['pml'] and batch and os.getenv('PCC_CUTE_REFERENCE_PML')=='1'),
             bool(proof and getattr(common[0], '_pcc_reference_tile', False)),
             getattr(common[0], '_pcc_reference_xy_boxes', ()) if proof else (), correction if table is not None else 0, one_den,
             getattr(common[0], '_pcc_unit_velocity_mode', 0) if getattr(common[0], '_pcc_unit_velocity_q', lambda:None)() is q else 0,
             ({'1':1,'2':2}.get(os.getenv('PCC_CUTE_CONTRACT_WIDE_VELOCITY'),0) if contract_mode in (1,2,3,4) else 0),
             bool(contract_mode in (1,2) and (metric_inv or local_inverse) and os.getenv('PCC_CUTE_HYPER_UNIFORM_MU')=='1'), local_inverse)
    flags=(*flags,0, bool(proof and getattr(common[0], '_pcc_reference_tile', False) and os.getenv('PCC_CUTE_REFERENCE_ANCHOR')=='1'))
    flags=(*flags, bool(contract_mode in (1,2) and (metric_inv or local_inverse)
                        and os.getenv('PCC_CUTE_HYPER_FACE_COUPLINGS')=='1'))
    if _joint_reference is not None:
        _joint_reference.append(p)
    flags=(*flags, _joint_reference is not None)
    passive_axis=-1
    setting=os.getenv('PCC_CUTE_HYPER_PASSIVE_AXIS')
    native_passive=0
    any_native_metric=os.getenv('PCC_CUTE_HYPER_PASSIVE_MESH')=='1'
    if setting in ('x','y','z','mean') and (metric_inv or local_inverse or any_native_metric or os.getenv('PCC_CUTE_SPLIT_DYADIC_RUNS')=='1'):
        if contract_mode in (1,2) and os.getenv('PCC_CUTE_HYPER_FACE_COUPLINGS')!='1' and os.getenv('PCC_CUTE_HYPER_UNIFORM_MU')!='1':
            passive_axis=(max(range(3),key=lambda d:abs(config.velocity[d])) if setting=='mean' else 'xyz'.index(setting))
        elif not contract_mode and (2.0**-40<metric_inv<2.0**40 or any_native_metric) and kin and kap:
            native_passive={'1':1,'2':2}.get(os.getenv('PCC_CUTE_HYPER_PASSIVE_NATIVE'),0)
            if native_passive:
                passive_axis=(max(range(3),key=lambda d:abs(config.velocity[d])) if setting=='mean' else 'xyz'.index(setting))
    packet=getattr(common[0],'_pcc_transverse_packet',()) if (
        async1 and (direction==0 or tile[1]%2==0)
        and (os.getenv('PCC_CUTE_TRANSVERSE_STAGING')=='all' or
             'xyz'[direction] in os.getenv('PCC_CUTE_TRANSVERSE_STAGING',''))
        and getattr(common[0],'_pcc_transverse_q',lambda:None)() is q) else ()
    if len(packet)>=3 and not contract_mode and p['strain'] and common[4] is None and kin and kap:
        passive_axis,native_passive=2,3
    heat_mode=bool(native_passive in (1,2) and os.getenv('PCC_CUTE_NATIVE_ISOTHERMAL')=='1')
    if not native_passive and not contract_mode and kin and kap:
        setting=os.getenv('PCC_CUTE_UNIT_THERMAL_HYPER')
        if setting in ('1','count','joint','joint-count') and (not metric_inv or 2.**-40<metric_inv<2.**40):
            heat_mode=3 if 'count' in setting else 2
            if setting.startswith('joint'):
                from .pml import reference_vector
                from .transverse_reference import flux_constants
                ref=reference_vector(config)
                axial=float(ref[3])/float(ref[0])
                margin=flux_constants(axial,float(ref[4]),float(config.gamma)-1.)
                if margin:
                    heat_mode=(heat_mode,axial,margin[1])
    if isinstance(heat_mode,tuple) and os.getenv('PCC_CUTE_SHORT_HYPER')=='1':
        heat_mode=(heat_mode,'short-hyper')
    if os.getenv('PCC_CUTE_BOUND_CENTER_HEAT')=='1' and heat_mode and not native_passive:
        heat_mode=(heat_mode,'center-heat')
    flags=(*flags,passive_axis,native_passive,heat_mode)
    euler_profile=os.getenv('PCC_CUTE_EULER_LINE_PROFILE')
    euler_axis=max(range(3),key=lambda d:abs(config.velocity[d])) if euler_profile in ('1','2') else -1
    if os.getenv('PCC_CUTE_EULER_LINE_MEAN_ONLY')=='1' and direction!=euler_axis:
        euler_axis=-1
    if len(packet)==5:
        euler_axis=2
    flags=(*flags,euler_axis,euler_profile=='2' and euler_axis>=0,
           euler_axis>=0 and os.getenv('PCC_CUTE_EULER_LINE_METRIC')=='1', (2 if os.getenv('PCC_CUTE_STRESS_LOAD')=='async' else 1) if p['gradient'].dtype == torch.float32 else 0)
    primitive_centers = getattr(common[0],'_pcc_primitive_centers',())
    flags=(*flags,primitive_centers,bool(primitive_centers and os.getenv('PCC_CUTE_PRIMITIVE_LOAD')=='async'))
    # Raw launch pointers carry no dtype. Specialize the four auxiliary views.
    flags=(*flags,tuple(p[k].dtype == torch.float32 for k in ('a0','a1','b0','b1')))
    flags=(*flags,getattr(common[0], '_pcc_reference_blocks', ()) if proof else ())
    flags=(*flags, getattr(out,'_pcc_partial_mode',0) if partial_destination is not None else 0)
    use_density=(async1 and (direction==0 or tile[1]%2==0)
                 and getattr(common[0],'_pcc_density_staging_q',lambda:None)() is q)
    flags=(*flags,getattr(common[0],'_pcc_density_staging_kind',0) if use_density else 0)
    flags=(*flags,packet if not use_density else ())
    lap=os.getenv('PCC_CUTE_COUPLED_LAPLACE','')
    lap_mode=0
    lap_fast=fast_division_active()
    lap_fast_safe=(os.getenv('PCC_CUTE_COUPLED_LAPLACE_XFAST')=='1' and table is None and not one_den)
    large_output=(os.getenv('PCC_CUTE_COUPLED_LAPLACE_BULK')!='1' or min(xh-xl,yh-yl,p['zo'])>=48)
    if (large_output and lap in ('y','z','yz','xyz') and 'xyz'[direction] in lap and not contract_mode and not proof
            and (not lap_fast or lap_fast_safe) and common[4] is None and p['strain'] and kin and kap
            and p['gradient'].dtype==torch.float64 and not getattr(common[0],'_pcc_primitive_centers',())
            and getattr(common[0],'_pcc_coupled_laplacian_q',lambda:None)() is q):
        lap_mode=(1+int(os.getenv('PCC_CUTE_COUPLED_LAPLACE_COUNT')=='1')+2*int(lap_fast)
                  +4*int(os.getenv('PCC_CUTE_VARIABLE_LAPLACE')=='1'))
        if lap_mode>=5 and os.getenv('PCC_CUTE_VARIABLE_LAPLACE_ORDER')=='offset':
            lap_mode+=4
    flags=(*flags,lap_mode)
    transport=()
    tma=os.getenv('PCC_CUTE_DIRECTION_TMA')
    if (tma in ('x','y','z','xy','xz','yz','xyz') and 'xyz'[direction] in tma and async1 and (wide or direction==0)
            and (not proof or (os.getenv('PCC_CUTE_TMA_REFERENCE_MIXED')=='1'
                               and not getattr(common[0], '_pcc_reference_tile', False)))
            and ((tile[0]+2*R)*tile[1])%16==0 and common[1] is None and bool(windowed) and xl%2==0 and nx%2==0 and min(xh-xl,yh-yl,p['zo'])>=48
            and all(aligns[i]==16 for i in (0,1,3)) and common[0].dtype==torch.float64 and q.dtype==torch.float64
            and not any(getattr(common[0],attr,()) for attr in ('_pcc_primitive_centers','_pcc_transverse_packet','_pcc_density_staging_kind','_pcc_unit_velocity_mode'))
            and os.getenv('PCC_CARTESIAN_RHS_GRAPH','0') in ('','0') and not cute_launch.private_graph_capture()
            and torch.cuda.get_device_capability(q.device)==(9,0)):
        tau=(os.getenv('PCC_CUTE_TMA_STRESSES')=='1' and common[4] is None and p['strain']
             and p['gradient'].dtype==torch.float64 and aligns[4]==16)
        # A surviving mixed-state CTA reaches the same copy sites as the ordinary path.
        # Whole-tile admission may intentionally leave the material workspaces unwritten.
        counting=os.getenv('PCC_CUTE_DIRECTION_TMA_COUNT')
        transport=(nx,ny,nz,counting=='1' or (counting=='reference' and bool(proof)),tau)
    flags=(*flags,transport)
    order=()
    setting=os.getenv('PCC_CUTE_Z_CTA_ORDER')
    if (direction==2 and setting in ('2','4','8') and windowed and min(xh-xl,yh-yl,p['zo'])>=48
            and os.getenv('PCC_CUTE_SPLIT_DYADIC_RUNS')!='1'):
        length,width=tile or TILES[2]
        x_tiles=(xh-xl+width-1)//width
        z_tiles=(p['zo']+length-1)//length
        if x_tiles>1 and z_tiles>1:
            order=(int(setting),x_tiles,z_tiles)
    flags=(*flags,order)
    case_mode=os.getenv('PCC_CUTE_CASE_SCALARS')
    if case_mode in ('reciprocal','stencil'):
        from .direction_constants import for_constants
        literals=for_constants(config,direction,p['constants'],case_mode)
        if literals:
            flags=(*flags,literals)
    key = (str(q.device), flags, aligns, direct)
    if shared_stage:
        # The raw launcher wraps flattened tensors. Restrict its reuse to an identical ABI.
        key += (tuple((t.dtype, t.numel()) for t in tensors),)
    entry = _KERNELS.get(key)
    g0, g1, g2 = _grid(direction, xh - xl, yh - yl, p['zo'], bool(gridz), gord, tile)
    scalars = (nz, ny, nx, p['zo'], out.stride(0), p['z_off'], p['gz_first'], p['gnz'], p['f_first'], p['f_total'],
               p['lo0'], p['hi0'], p['lo1'], p['hi1'], rk_stage if shared_stage else p['stage'], int(p['memory']), xl, xh, yl, yh, rk_f, rk_z, rk_y, g0, g1, g2)
    if (p['mesh'] and not metric_inv and not proof and os.getenv('PCC_CUTE_SPLIT_DYADIC_RUNS')=='1'
            and os.getenv('PCC_CUTE_METRIC_TABLE','0') in ('','0') and contract_mode in (0,1,2)):
        from . import axis_metric_runs
        h=float(config.spacing[direction])
        if _power_of_two(h) and 2.0**-40<h<2.0**40:
            first=(xl,yl,p['z_off'])[direction]
            length=(xh-xl,yh-yl,p['zo'])[direction]
            span=(tile or TILES[direction])[0]
            runs=axis_metric_runs.plan(p['hm'],first,length,span,h)
            if runs:
                ordinary=(common[4] is None and kin and kap and os.getenv('PCC_CUTE_UNIFORM_VISC')!='2'
                          and (not fast_division_active() or os.getenv('PCC_CUTE_CONTRACT_X_ORDINARY')=='1'))
                axis_metric_runs.dispatch(runs,direction,h,contract_mode if ordinary else 0,flags,q.device,
                                          aligns,direct,args,scalars,stream,_build,_KERNELS,cute_launch)
                return out
    prewarm = None
    if entry is None and (prewarm := os.getenv('PCC_CUTE_DIRECTION_PREWARM')):
        from . import direction_prewarm
        entry = direction_prewarm.take(key,args,scalars,_KERNELS)
        if entry is not None:
            _KERNELS[key] = entry
    if entry is None:
        launcher = _build(*flags)
        if direct>=2 and os.getenv('PCC_CUTE_OBJECT_CACHE'):
            # Device code consumes these 19 operands only as unit-stride pointers.
            launcher._pcc_flat_direction=True
            launcher._pcc_object_flags=(flags,THREADS,R,MIN_BLOCKS_PML_BETA,tuple(sorted(TILES.items())),tuple(sorted(SIDX.items())))
        # Slot 14 is a typed runtime Int32. Use one disk-cache exemplar for the shared epilogue.
        compile_scalars = (*scalars[:14], 1, *scalars[15:]) if shared_stage else scalars
        entry = _KERNELS[key] = cute_launch.compile_launcher(launcher, args, aligns, compile_scalars, stream, direct)
        if prewarm:
            direction_prewarm.prepare(prewarm,key,args,scalars,stream,_KERNELS,_build_divide_twin)
    cute_launch.invoke(entry, args, scalars, stream, direct)
    return out


def _build_divide_twin(flags):
    launcher = _build(*flags)
    if os.getenv('PCC_CUTE_OBJECT_CACHE'):
        launcher._pcc_flat_direction = True
        launcher._pcc_object_flags = (flags,THREADS,R,MIN_BLOCKS_PML_BETA,tuple(sorted(TILES.items())),tuple(sorted(SIDX.items())))
    return launcher


_CommonLaunch = namedtuple('_CommonLaunch',
    'q common out owned_slice inputs shape z_first z_stop strain protected flat_out runtime')


def _common_launch(q, common, owned_slice, out, *, cache_runtime=False, private_partial=False):
    """One RHS evaluation owns these live field layouts, spans, and pitched output."""
    if not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[0] != 5:
        raise ValueError('q must be a (5, Z, Y, X) tensor')
    if q.dtype != torch.float64 or not q.is_contiguous():
        raise ValueError('q must be a contiguous FP64 tensor')
    fields, pressure, mu, gradient, divergence, kappa = common
    stored_stress = divergence is None
    if stored_stress:
        if gradient.ndim != 4 or gradient.shape[0] != 6:
            raise ValueError('Stored stress requires six symmetric tensor components')
        divergence = mu
    if pressure is None:
        pressure = mu  # ABI placeholder; all pressure reads are compiled out.
    nz, ny, nx = q.shape[1:]
    strain = isinstance(gradient, torch.Tensor) and tuple(gradient.shape) == (6, nz, ny, nx)
    expected = {'fields': (fields, (5, nz, ny, nx)), 'pressure': (pressure, (nz, ny, nx)),
                'mu': (mu, (nz, ny, nx)), 'gradient': (gradient, ((6,) if strain else (3, 3)) + (nz, ny, nx)),
                'divergence': (divergence, (nz, ny, nx)), 'kappa': (kappa, (nz, ny, nx))}
    for name, (tensor, shape) in expected.items():
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f'{name} must have shape {shape}')
        valid_dtype = tensor.dtype == torch.float64 or (
            name == 'gradient' and stored_stress and tensor.dtype == torch.float32 and tensor.data_ptr() % 8 == 0) or (
            name == 'fields' and stored_stress and tensor.dtype == torch.float32 and tensor.data_ptr() % 8 == 0
            and len(getattr(tensor,'_pcc_primitive_centers',()))==5)
        if not valid_dtype or tensor.device != q.device or not tensor.is_contiguous():
            raise ValueError(f'{name} has an unsupported dtype, device, or layout for the CuTe direction')
    z_off, z_stop = _et._owned_bounds(owned_slice, nz)
    zo = z_stop - z_off
    from .energy_streaming import _field_pitched
    output_dtype = torch.float64
    if private_partial:
        output_dtype = torch.uint8 if getattr(out, '_pcc_partial_mode', 0) == 3 else torch.float32
    if (not isinstance(out, torch.Tensor) or tuple(out.shape) != (5, zo, ny, nx)
            or out.dtype != output_dtype
            or out.device != q.device or not (out.is_contiguous() or _field_pitched(out))):
        storage = 'FP64' if output_dtype == torch.float64 else str(output_dtype)
        raise ValueError(f'out must match {storage} storage and device with a contiguous or field-pitched five-field layout')
    inputs = (q, fields, pressure, mu, gradient, divergence, kappa)
    output_interval = _et._storage_range(out)
    input_intervals = tuple(_et._storage_range(t) for t in inputs)
    if any(lo < output_interval[1] and output_interval[0] < hi for lo,hi in input_intervals):
        raise ValueError('out must not alias the RHS inputs')
    span = 4 * out.stride(0) + zo * ny * nx
    if 9 * nz * ny * nx >= 2**31 or span >= 2**31:
        raise ValueError('CuTe energy kernel uses 32-bit indices; slab too large')
    flat_out = out.as_strided((span,), (1,))
    runtime = None
    if cache_runtime:
        from cuda.bindings import driver as cuda_driver
        from . import cute_launch
        direct = cute_launch.direct_launch()
        stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        base = tuple(t.data_ptr() for t in (*inputs, flat_out)) if direct >= 2 else ()
        runtime = (direct, stream, base)
    return _CommonLaunch(q, common, out, owned_slice, inputs, (nz, ny, nx), z_off, z_stop,
                         strain, (*input_intervals, output_interval), flat_out, runtime)


def _launch_parameters(q, common, config, direction, *, owned_slice, out, pml, check_layout, shared=None, owned_xy=None):
    """Validate direction-specific buffers against this invocation's common fields."""
    et = _et
    if direction not in (0, 1, 2):
        raise ValueError('direction must be 0, 1 or 2')
    if shared is None:
        shared = _common_launch(q, common, owned_slice, out)
    elif shared.q is not q or shared.common is not common or shared.out is not out or shared.owned_slice != owned_slice:
        raise ValueError('Shared launch fields belong to another RHS evaluation')
    _, fields, pressure, mu, gradient, divergence, kappa = shared.inputs
    nz, ny, nx = shared.shape
    z_off, z_stop = shared.z_first, shared.z_stop
    zo = z_stop - z_off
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
    dummy = mu  # Unread device argument for disabled branches, always contiguous.
    sig = a0 = a1 = b0 = b1 = dt = dummy
    lo0 = hi0 = lo1 = hi1 = 0
    nbox, beta, stage, memory = 1, 0., 0, False
    eref = (0.,) * 5
    if pml is not None and isinstance(pml.get('aux'), (list, tuple)) and not pml['aux']:
        pml = et._without_layer_cells(pml, direction, z_off, z_stop, check_layout)
    pitch = ()
    if pml is not None:
        n_owned = (nx, ny, zo)[direction]
        row_pitches = pml.get('_row_pitches')
        def checked(row, label):
            if row_pitches is None:
                return et._check_boxes(row, direction, n_owned, zo, ny, nx, q, label)
            from .pml_owned_views import checked_boxes
            return checked_boxes(row, row_pitches, direction, owned_xy, zo, ny, nx, q)
        boxes = checked(pml['aux'], 'aux')
        if row_pitches is not None:
            pitch = (*row_pitches[0], *row_pitches[-1])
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
                memo = checked(pml['memory'], 'memory')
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
                second = checked(target, 'target')
            else:
                if target is not None and (len(target) != len(boxes)
                                           or any(t[2] is not b[2] for t, b in zip(target, boxes))):
                    raise ValueError('stages 2/3 update the auxiliary boxes in place')
                second = checked(aux0, 'aux0')
            et._same_layout(second, boxes, 'stage')
            b0, b1 = second[0][2], second[-1][2]
            stage = k
        current_ranges = tuple(et._storage_range(t) for _, _, t in boxes)
        other_ranges = tuple(et._storage_range(t) for _, _, t in second)
        for lo, hi in (*current_ranges, *other_ranges):
            if any(lo < b and a < hi for a, b in shared.protected):
                raise ValueError('auxiliary boxes must not alias q, the shared fields or out')
        for lo, hi in other_ranges:
            if any(lo < b and a < hi for a,b in current_ranges):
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
    return {'owned_pitch': pitch, 'flat_out': shared.flat_out, 'fields': fields, 'pressure': pressure, 'mu': mu, 'gradient': gradient, 'divergence': divergence,
            'kappa': kappa, 'sig': sig, 'a0': a0, 'a1': a1, 'b0': b0, 'b1': b1, 'constants': constants,
            'dt': dt.reshape(-1) if dt.dim() == 0 else dt, 'hm': hm, 'zo': zo, 'z_off': z_off,
            'gz_first': gz_first, 'gnz': gnz, 'f_first': f_first, 'f_total': f_total,
            'lo0': lo0, 'hi0': hi0, 'lo1': lo1, 'hi1': hi1, 'nbox': nbox, 'beta': bool(beta),
            'stage': stage, 'memory': memory, 'pml': pml is not None, 'rim_local': rim_local,
            'global_z': global_z, 'freeze': freeze, 'mesh': mesh, 'strain': shared.strain}


__all__ = ['fused_energy_direction', 'TILES', 'THREADS']
