"""CuTe DSL fused background (sixth-difference) filter of an owned z slab: Fz(Fy(Fx(q))).

Same operator as numerics_gpu.filter_axis applied x, y, z on the halo-padded slab, i.e. the
distributed `_filter_owned` path: per axis

    high = (20 q - 15 (q[-1] + q[+1]) + 6 (q[-2] + q[+2]) - (q[-3] + q[+3])) / 64,  q - sigma * high,

with torch.roll wrap along x/y, high = 0 on the three outer cells of a non-periodic x/y axis, and
the z pass reading three raw halo planes on each side (neighbour planes or the reference at a
physical face) that receive the same x/y passes first.  Only the evaluation order of the FMA
contractions can differ from the compiled Torch passes (round-off level).

Schedule: a CTA owns a TX x TY column tile of one conservative component and marches over ZC
owned planes plus three halo planes on each side.  Each plane is staged with a 3-cell x/y halo
in shared memory, x-filtered over the TY+6 rows, y-filtered in place, and pushed into a 7-plane
register queue per column for the z pass.  q is read once (+ halo reuse) and the owned result is
written once: no padded copy, no owned extraction, a 3-plane instead of a 6-plane exchange.
"""
# NOTE: no `from __future__ import annotations` (CuTe DSL evaluates annotations).
import torch

TX, TY, ZC = 32, 8, 32
THREADS = TX * TY
R = 3
RX, RY = TX + 2 * R, TY + 2 * R
NRAW = RX * RY            # staged raw plane entries (with x/y halo)
NFX = RY * TX             # x-filtered rows (with y halo)
K_SIGMA, K_C20, K_C15, K_C6, K_C64, K_ZERO, K_INV64 = range(7)

# PIPE: stage plane p+1 (global loads issued before the passes of plane p, stored into the other half
# of a double-buffered shared tile afterwards) - the load latency hides behind the x/y/z passes.
PIPE_ENV = 'PCC_CUTE_FILTER_PIPE'
# PCC_CUTE_FILTER_PIPE=async[N] (N = 2..8, default 4): a ring of N raw-plane buffers filled by cp.async, N - 1
# planes ahead of the passes (no registers hold the loads in flight); every value and pass is the same.
_KERNELS = {}
_CONSTANTS = {}


def _constants(sigma, device):
    key = (str(device), float(sigma))
    buffer = _CONSTANTS.get(key)
    if buffer is None:
        if len(_CONSTANTS) > 16:
            _CONSTANTS.clear()
        buffer = _CONSTANTS[key] = torch.tensor((float(sigma), 20.0, 15.0, 6.0, 64.0, 0.0, 0.015625), dtype=torch.float64,
                                                device=device)
    return buffer


def _pipe_mode():
    """(PIPE, NB) from PCC_CUTE_FILTER_PIPE: '0' (default) / '1' (register double buffer) / 'async[N]'."""
    import os
    value = os.environ.get(PIPE_ENV, '0').strip().lower() or '0'
    if value in ('0', '1'):
        return value == '1', 0
    if value.startswith('async'):
        nb = int(value[5:] or 4)
        if not 2 <= nb <= 8:
            raise ValueError(f'{PIPE_ENV}=asyncN needs 2 <= N <= 8')
        return False, nb
    raise ValueError(f'{PIPE_ENV} must be 0, 1 or async[N]')


def _build(PX, PY, PIPE=True, NB=0):
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator
    from cutlass.cute.nvgpu import cpasync
    from cuda.bindings import driver as cuda_driver
    assert not (PIPE and NB)

    T = THREADS
    NSTAGE = (NRAW + T - 1) // T
    NXS = (NFX + T - 1) // T

    @cute.kernel
    def kernel(gQ: cute.Tensor, gLo: cute.Tensor, gHi: cute.Tensor, gOut: cute.Tensor, gC: cute.Tensor,
               Zo: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, nchunk: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        smem = SmemAllocator()
        sR = smem.allocate_tensor(cutlass.Float64, cute.make_layout((NB if NB else 2 if PIPE else 1) * NRAW),
                                  byte_alignment=16)
        sF = smem.allocate_tensor(cutlass.Float64, cute.make_layout(NFX), byte_alignment=16)

        plane = Y * X
        comp = bz // nchunk
        z0 = (bz % nchunk) * ZC
        z1 = z0 + ZC
        if z1 > Zo:
            z1 = Zo
        x0 = bx * TX
        y0 = by * TY
        tx = tid % TX
        ty = tid // TX
        x = x0 + tx
        y = y0 + ty
        own = (x < X) & (y < Y)

        sigma = gC[K_SIGMA]
        c20 = gC[K_C20]
        c15 = gC[K_C15]
        c6 = gC[K_C6]
        c64 = gC[K_C64]
        zero = gC[K_ZERO]
        # x / 64 == x * 2**-6 exactly (a power-of-two scaling is exact, also for subnormal results),
        # so the FP64 division sequence is replaced by one multiply without changing a bit.
        inv64 = gC[K_INV64]

        # Staging map of the raw (TY+6) x (TX+6) tile, wrapped like torch.roll.
        sidx = []
        for k in cutlass.range_constexpr(NSTAGE):
            r = tid + k * T
            rx = r % RX
            ry = r // RX
            gx = (x0 + rx - R + 8 * X) % X
            gy = (y0 + ry - R + 8 * Y) % Y
            sidx.append(gy * X + gx)
        # x-filter work map: (row in [0, TY+6), column in [0, TX)).
        fxr = []
        fxc = []
        fxok = []
        for k in cutlass.range_constexpr(NXS):
            w = tid + k * T
            fr = w // TX
            fc = w % TX
            fxr.append(fr)
            fxc.append(fc)
            gxc = x0 + fc
            okx = gxc >= 0
            if cutlass.const_expr(not PX):
                okx = (gxc >= 3) & (gxc < X - 3)
            fxok.append(okx)
        oky = y >= 0
        if cutlass.const_expr(not PY):
            oky = (y >= 3) & (y < Y - 3)

        q0 = zero
        q1 = q0
        q2 = q0
        q3 = q0
        q4 = q0
        q5 = q0
        cbase = comp * Zo * plane
        hbase = comp * 3 * plane
        # The cp.async atom, its layout and helper exist in every variant: the staged plane loop below names them
        # (inside const_expr branches), and the DSL collects every name its body uses.
        cpa1 = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.Float64, num_bits_per_copy=64)
        cpl1 = cute.make_layout(1)

        def acp(atom, lay, gsrc, goff, sdst, soff):
            # One FP64 (8 bytes): gsrc[goff] -> sdst[soff] (captures no kernel value: DSL closure rule).
            cute.copy(atom, cute.make_tensor(gsrc.iterator + goff, lay), cute.make_tensor(sdst.iterator + soff, lay))

        if cutlass.const_expr(NB > 0):
            # Prologue: planes z0 - 3 .. z0 + NB - 5 into ring slots 0 .. NB - 2, one cp.async group each.
            for s_ in cutlass.range_constexpr(NB - 1):
                pf = z0 - 3 + s_
                if pf < z1 + 3:
                    for k in cutlass.range_constexpr(NSTAGE):
                        r = tid + k * T
                        if r < NRAW:
                            if pf < 0:
                                acp(cpa1, cpl1, gLo, hbase + (pf + 3) * plane + sidx[k], sR, s_ * NRAW + r)
                            elif pf >= Zo:
                                acp(cpa1, cpl1, gHi, hbase + (pf - Zo) * plane + sidx[k], sR, s_ * NRAW + r)
                            else:
                                acp(cpa1, cpl1, gQ, cbase + pf * plane + sidx[k], sR, s_ * NRAW + r)
                cute.arch.cp_async_commit_group()
        if cutlass.const_expr(PIPE):
            # Prologue: plane z0 - 3 into half 0.
            pf = z0 - 3
            for k in cutlass.range_constexpr(NSTAGE):
                r = tid + k * T
                if r < NRAW:
                    v = sigma
                    if pf < 0:
                        v = gLo[hbase + (pf + 3) * plane + sidx[k]]
                    elif pf >= Zo:
                        v = gHi[hbase + (pf - Zo) * plane + sidx[k]]
                    else:
                        v = gQ[cbase + pf * plane + sidx[k]]
                    sR[r] = v
            cute.arch.sync_threads()
        for p in range(z0 - 3, z1 + 3):
            if cutlass.const_expr(NB > 0):
                # Plane p has landed once at most NB - 2 younger groups are pending; the barrier makes every
                # thread's copies visible and orders the previous iteration (its x pass read the slot of plane
                # p - 1, its y pass read sF) before the copy of plane p + NB - 1 into that slot.
                cute.arch.cp_async_wait_group(NB - 2)
                cute.arch.sync_threads()
                boff = ((p - z0 + 3) % NB) * NRAW
                pn = p + (NB - 1)
                if pn < z1 + 3:
                    nslot = ((pn - z0 + 3) % NB) * NRAW
                    for k in cutlass.range_constexpr(NSTAGE):
                        r = tid + k * T
                        if r < NRAW:
                            if pn < 0:
                                acp(cpa1, cpl1, gLo, hbase + (pn + 3) * plane + sidx[k], sR, nslot + r)
                            elif pn >= Zo:
                                acp(cpa1, cpl1, gHi, hbase + (pn - Zo) * plane + sidx[k], sR, nslot + r)
                            else:
                                acp(cpa1, cpl1, gQ, cbase + pn * plane + sidx[k], sR, nslot + r)
                cute.arch.cp_async_commit_group()       # an empty group past the last plane keeps the count
            elif cutlass.const_expr(PIPE):
                boff = ((p - z0 + 3) % 2) * NRAW
                # Issue the loads of plane p + 1 now; they land in registers during the passes.
                pn = p + 1
                more = pn < z1 + 3
                nxt = []
                for k in cutlass.range_constexpr(NSTAGE):
                    r = tid + k * T
                    v = sigma
                    if (r < NRAW) & more:
                        if pn < 0:
                            v = gLo[hbase + (pn + 3) * plane + sidx[k]]
                        elif pn >= Zo:
                            v = gHi[hbase + (pn - Zo) * plane + sidx[k]]
                        else:
                            v = gQ[cbase + pn * plane + sidx[k]]
                    nxt.append(v)
            else:
                boff = 0
                # Stage raw plane p (owned plane, or a halo plane from the lower/upper buffers).
                for k in cutlass.range_constexpr(NSTAGE):
                    r = tid + k * T
                    if r < NRAW:
                        v = sigma
                        if p < 0:
                            v = gLo[hbase + (p + 3) * plane + sidx[k]]
                        elif p >= Zo:
                            v = gHi[hbase + (p - Zo) * plane + sidx[k]]
                        else:
                            v = gQ[cbase + p * plane + sidx[k]]
                        sR[r] = v
                cute.arch.sync_threads()
            # x pass over the TY+6 staged rows.
            for k in cutlass.range_constexpr(NXS):
                w = tid + k * T
                if w < NFX:
                    e = boff + fxr[k] * RX + fxc[k] + R
                    c = sR[e]
                    hx = c20 * c - c15 * (sR[e - 1] + sR[e + 1])
                    hx = hx + c6 * (sR[e - 2] + sR[e + 2])
                    hx = hx - (sR[e - 3] + sR[e + 3])
                    hx = hx * inv64
                    fv = c
                    if fxok[k]:
                        fv = c - sigma * hx
                    sF[w] = fv
            cute.arch.sync_threads()
            # y pass at this thread's column.
            e = (ty + R) * TX + tx
            c = sF[e]
            hy = c20 * c - c15 * (sF[e - TX] + sF[e + TX])
            hy = hy + c6 * (sF[e - 2 * TX] + sF[e + 2 * TX])
            hy = hy - (sF[e - 3 * TX] + sF[e + 3 * TX])
            hy = hy * inv64
            q6 = c
            if oky:
                q6 = c - sigma * hy
            # z pass for plane p - 3 once the queue holds planes p-6 .. p.
            if p >= z0 + 3:
                hz = c20 * q3 - c15 * (q2 + q4)
                hz = hz + c6 * (q1 + q5)
                hz = hz - (q0 + q6)
                hz = hz * inv64
                if own:
                    gOut[cbase + (p - 3) * plane + y * X + x] = q3 - sigma * hz
            q0 = q1
            q1 = q2
            q2 = q3
            q3 = q4
            q4 = q5
            q5 = q6
            if cutlass.const_expr(PIPE):
                # Plane p + 1 into the other half; the barrier orders it before the next x pass and
                # every y-pass read of sF before the next x pass writes it.
                for k in cutlass.range_constexpr(NSTAGE):
                    r = tid + k * T
                    if r < NRAW:
                        sR[NRAW - boff + r] = nxt[k]
                cute.arch.sync_threads()
            # (Unpipelined: no barrier here - sR is not read after the x pass, ordered by the second
            # barrier, and the next x pass writes sF only after the next staging barrier.)

    @cute.jit
    def launcher(gQ: cute.Tensor, gLo: cute.Tensor, gHi: cute.Tensor, gOut: cute.Tensor, gC: cute.Tensor,
                 Zo: cutlass.Int32, Y: cutlass.Int32, X: cutlass.Int32, nchunk: cutlass.Int32,
                 g0: cutlass.Int32, g1: cutlass.Int32, g2: cutlass.Int32, stream: cuda_driver.CUstream):
        kernel(gQ, gLo, gHi, gOut, gC, Zo, Y, X, nchunk).launch(grid=[g0, g1, g2], block=[THREADS, 1, 1],
                                                              stream=stream)

    return launcher


def filter_owned_cute(q, lower, upper, sigma, *, periodic_x, periodic_y, out=None):
    """Filtered owned slab (5, Zo, Y, X) from the owned q and three raw halo planes per side."""
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    from ..core2d.stage_kernels import cute_wrap_all

    if not isinstance(q, torch.Tensor) or q.ndim != 4 or q.shape[0] != 5 or q.dtype != torch.float64:
        raise ValueError('q must be a (5, Zo, Y, X) FP64 tensor')
    if not q.is_cuda or not q.is_contiguous():
        raise ValueError('q must be a contiguous CUDA tensor')
    _, zo, ny, nx = q.shape
    face = (5, 3, ny, nx)
    for name, t in (('lower', lower), ('upper', upper)):
        if (not isinstance(t, torch.Tensor) or tuple(t.shape) != face or t.dtype != q.dtype or t.device != q.device
                or not t.is_contiguous()):
            raise ValueError(f'{name} must be a contiguous FP64 (5, 3, Y, X) tensor on the q device')
    if min(nx, ny) < 2 * R + 1 or zo < 1:
        raise ValueError('slab too small for the CuTe filter')
    if 5 * zo * ny * nx >= 2 ** 31:
        raise ValueError('CuTe filter uses 32-bit indices; slab too large')
    if out is None:
        out = torch.empty_like(q)
    if tuple(out.shape) != tuple(q.shape) or not out.is_contiguous() or out.data_ptr() == q.data_ptr():
        raise ValueError('out must be a distinct contiguous tensor shaped like q')
    constants = _constants(sigma, q.device)
    args, aligns = cute_wrap_all((q, lower, upper, out, constants))
    import os
    flags = (bool(periodic_x), bool(periodic_y), *_pipe_mode())
    key = (str(q.device), flags, aligns)
    nchunk = (zo + ZC - 1) // ZC
    grid = ((nx + TX - 1) // TX, (ny + TY - 1) // TY, 5 * nchunk)
    scalars = (zo, ny, nx, nchunk, *grid)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    entry = _KERNELS.get(key)
    if entry is None:
        entry = _KERNELS[key] = cute.compile(_build(*flags), *args, *scalars, stream)
    entry(*args, *scalars, stream)
    return out


__all__ = ['filter_owned_cute']
