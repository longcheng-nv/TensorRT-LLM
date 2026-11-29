"""Fused LDDRK stage kernels + dispatch seam.

The hottest block of the LDDRK stage (about 2/3 of the stage time) is, per
direction::

    df = DRP7(flux_stack, axis)                # derivative w/ one-sided edges
    k[core]  -= dt * df[core]                  # main residual
    kau_half -= dt * df * region               # PML auxiliary residual

This module fuses the three passes into ONE kernel per direction and provides
three interchangeable implementations behind ``fused_drp_residual``:

- ``reference`` — the unfused stacked torch/numpy ops of the stage. This is
  the behavioral reference: the numpy fingerprints are locked to it
  bit-exactly.
- ``triton``    — fused Triton kernel (fp64). Selected by default on the
  torch+CUDA backend (``stage_kernel="auto"``).
- ``cute_dsl``  — fused NVIDIA CuTe DSL kernel (fp64), same algorithm.

Selection: ``CaseConfig2D.stage_kernel`` in {"auto", "reference",
"triton", "cute_dsl"}. Explicitly requesting an unavailable backend raises.

DRP7 index algebra shared by both generated kernels: for every output
position ``p`` on an axis of length ``n``, the seven taps sit at
``base + t`` with ``base = clamp(p-3, 0, n-7)`` and the coefficient row is
selected by the position class ``cls = p`` (p<3), ``3`` (interior), or
``p-n+7`` (p>=n-3) from the (7,7) table [AA06,AA15,AA24,AA33,AA42,AA51,AA60].
This reproduces the reference one-sided/central branches exactly; generated
kernels may differ from the reference by FMA-contraction round-off only
(covered by the rtol=1e-12 parity/golden gates, numpy stays bit-identical).

CuTe DSL tensor wrapping: ``cute_flat_tensor`` wraps every argument with the
alignment its data pointer actually has (16 when possible, else the 8-byte
element size, which is all these scalar-access kernels need) and the
per-argument alignment is part of the compile-cache key because
``assumed_align`` is baked into the tensor type. The y-half ``ws.kau[5:]`` of
the (10, ny, nx) fp64 residual buffer starts 40*ny*nx bytes into its
allocation — 8 mod 16 on every grid with an odd cell count — so a fixed
``assumed_align=16`` would fail with "Tensor data pointer is not aligned to
16 bytes" (e.g. on a 163x163 grid).
"""

# NOTE: no `from __future__ import annotations` here — the CuTe DSL decorators
# eval the kernel/launcher annotations at build time, and stringified
# annotations would look up `cute`/`cutlass` in *module* globals where the
# lazily imported DSL names do not exist.
from typing import Any, Callable

import numpy as np

from ..stencil import AA06, AA15, AA24, AA33, AA42, AA51, AA60, drp7

DRP7_COEFF_TABLE = np.array(
    [AA06, AA15, AA24, AA33, AA42, AA51, AA60], dtype=np.float64
)

_device_caches: dict[str, dict[str, Any]] = {"triton": {}, "cute_dsl": {}}


# --------------------------------------------------------------------------
# Reference implementation (unfused stacked ops, the bit-exact reference)
# --------------------------------------------------------------------------

def _fused_reference(state, ws, direction: str) -> None:
    cfg = state.config
    core = (slice(None), slice(cfg.na, cfg.ny - cfg.na), slice(cfg.na, cfg.nx - cfg.na))
    if direction == "x":
        drp7(state.f_stack, cfg.delta, axis=-1, out=ws.dfx)
        ws.k[core] -= cfg.dt * ws.dfx[core]
        ws.kau[:5] -= cfg.dt * ws.dfx * ws.x_region
    else:
        drp7(state.g_stack, cfg.delta, axis=-2, out=ws.dfy)
        ws.k[core] -= cfg.dt * ws.dfy[core]
        ws.kau[5:] -= cfg.dt * ws.dfy * ws.y_region


# --------------------------------------------------------------------------
# Triton implementation
# --------------------------------------------------------------------------

def _build_triton():
    import triton
    import triton.language as tl

    @triton.jit
    def fused_kernel(
        f_ptr, k_ptr, kau_ptr, region_ptr, coef_ptr, scal_ptr,
        total, ny, nx, na,
        AXIS_X: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        x = offs % nx
        y = (offs // nx) % ny
        dt = tl.load(scal_ptr)        # fp64 runtime scalars via buffer so no
        inv_dx = tl.load(scal_ptr + 1)  # fp32 truncation can sneak in
        if AXIS_X:
            pos, n, stride = x, nx, 1
        else:
            pos, n, stride = y, ny, nx
        base = tl.minimum(tl.maximum(pos - 3, 0), n - 7)
        cls = tl.where(pos < 3, pos, tl.where(pos >= n - 3, pos - n + 7, 3))
        tap0 = offs + (base - pos) * stride
        acc = tl.zeros([BLOCK], dtype=tl.float64)
        for t in tl.static_range(7):
            coeff = tl.load(coef_ptr + cls * 7 + t, mask=mask, other=0.0)
            val = tl.load(f_ptr + tap0 + t * stride, mask=mask, other=0.0)
            acc += coeff * val
        d = acc * inv_dx
        incore = mask & (x >= na) & (x < nx - na) & (y >= na) & (y < ny - na)
        kv = tl.load(k_ptr + offs, mask=incore, other=0.0)
        tl.store(k_ptr + offs, kv - dt * d, mask=incore)
        reg = tl.load(region_ptr + offs % (ny * nx), mask=mask, other=0.0)
        kav = tl.load(kau_ptr + offs, mask=mask, other=0.0)
        tl.store(kau_ptr + offs, kav - dt * d * reg, mask=mask)

    return fused_kernel


def _scal_buffer(state, ws):
    """Per-state fp64 [dt, 1/delta] device buffer (config-dependent!)."""

    scal = ws.stage_kernel_data.get("scal")
    if scal is None:
        import torch

        scal = torch.tensor(
            [state.config.dt, 1.0 / state.config.delta],
            dtype=torch.float64, device=state.u.device,
        )
        ws.stage_kernel_data["scal"] = scal
    return scal


def _triton_cache(state) -> dict[str, Any]:
    cache = _device_caches["triton"]
    device = str(state.u.device)
    if device not in cache:
        import torch

        cache[device] = {
            "kernel": _build_triton(),
            "coef": torch.from_numpy(DRP7_COEFF_TABLE).to(state.u.device),
        }
    return cache[device]


def _fused_triton(state, ws, direction: str) -> None:
    cfg = state.config
    cache = _triton_cache(state)
    scal = _scal_buffer(state, ws)
    if direction == "x":
        flux, kau, region, axis_x = state.f_stack, ws.kau[:5], ws.x_region, True
    else:
        flux, kau, region, axis_x = state.g_stack, ws.kau[5:], ws.y_region, False
    total = flux.numel()
    block = 256
    grid = ((total + block - 1) // block,)
    cache["kernel"][grid](
        flux, ws.k, kau, region, cache["coef"], scal,
        total, cfg.ny, cfg.nx, cfg.na,
        AXIS_X=axis_x, BLOCK=block, num_warps=4,
    )


# --------------------------------------------------------------------------
# CuTe DSL implementation
# --------------------------------------------------------------------------

def _build_cute():
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver

    @cute.kernel
    def fused_kernel(
        gF: cute.Tensor, gK: cute.Tensor, gKau: cute.Tensor,
        gRegion: cute.Tensor, gCoef: cute.Tensor, gScal: cute.Tensor,
        total: cutlass.Constexpr[int], ny: cutlass.Constexpr[int],
        nx: cutlass.Constexpr[int], na: cutlass.Constexpr[int],
        axis_x: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx
        if idx < total:
            dt = gScal[0]
            inv_dx = gScal[1]
            x = idx % nx
            y = (idx // nx) % ny
            # Static branch: axis_x is a Constexpr, so const_expr elaborates
            # one direction at compile time (dynamic-flow variable rules do
            # not apply).
            if cutlass.const_expr(axis_x):
                pos = x
                n = nx
                stride = 1
            else:
                pos = y
                n = ny
                stride = nx
            # Dynamic clamps: variables pre-initialized before the branches.
            base = pos - 3
            if base < 0:
                base = 0
            if base > n - 7:
                base = n - 7
            cls = 3
            if pos < 3:
                cls = pos
            if pos >= n - 3:
                cls = pos - n + 7
            tap0 = idx + (base - pos) * stride
            acc = cutlass.Float64(0.0)
            for t in cutlass.range_constexpr(7):
                acc += gCoef[cls * 7 + t] * gF[tap0 + t * stride]
            d = acc * inv_dx
            if x >= na and x < nx - na and y >= na and y < ny - na:
                gK[idx] = gK[idx] - dt * d
            gKau[idx] = gKau[idx] - dt * d * gRegion[idx % (ny * nx)]

    @cute.jit
    def launcher(
        gF: cute.Tensor, gK: cute.Tensor, gKau: cute.Tensor,
        gRegion: cute.Tensor, gCoef: cute.Tensor, gScal: cute.Tensor,
        total: cutlass.Constexpr[int], ny: cutlass.Constexpr[int],
        nx: cutlass.Constexpr[int], na: cutlass.Constexpr[int],
        axis_x: cutlass.Constexpr[bool], stream: cuda_driver.CUstream,
    ):
        block = 256
        grid = (total + block - 1) // block
        fused_kernel(
            gF, gK, gKau, gRegion, gCoef, gScal, total, ny, nx, na, axis_x
        ).launch(grid=[grid, 1, 1], block=[block, 1, 1], stream=stream)

    return launcher


def _cute_cache(state) -> dict[str, Any]:
    cache = _device_caches["cute_dsl"]
    device = str(state.u.device)
    if device not in cache:
        import torch

        cache[device] = {
            "launcher": _build_cute(),
            "coef": torch.from_numpy(DRP7_COEFF_TABLE.reshape(-1)).to(state.u.device),
            "compiled": {},
        }
    return cache[device]


def cute_flat_tensor(t):
    """Wrap a contiguous fp64 torch tensor as a flat CuTe tensor -> (tensor, align).

    The generated kernels only ever read/write individual fp64 scalars, so the
    8-byte element size is all the alignment they need; 16 is kept whenever the
    data pointer allows it. ``assumed_align`` is baked into the CuTe tensor
    type (hence into the compiled kernel), so callers MUST put the returned
    alignment into their compile-cache key. Slices of a larger buffer such as
    ``ws.kau[5:]`` (byte offset 40*ny*nx, i.e. 8 mod 16 on odd cell counts)
    are the reason a fixed ``assumed_align=16`` is not an option.
    """

    from cutlass.cute.runtime import from_dlpack

    flat = t.reshape(-1)
    if flat.data_ptr() != t.data_ptr():
        raise ValueError("CuTe stage kernels require contiguous tensors (reshape copied)")
    align = 16 if flat.data_ptr() % 16 == 0 else 8
    return from_dlpack(flat, assumed_align=align), align


def cute_wrap_all(tensors):
    """``cute_flat_tensor`` over a sequence -> (tensor_args, alignments)."""

    wrapped = [cute_flat_tensor(t) for t in tensors]
    return tuple(w for w, _ in wrapped), tuple(a for _, a in wrapped)


def _fused_cute(state, ws, direction: str) -> None:
    import cutlass.cute as cute
    import torch
    from cuda.bindings import driver as cuda_driver

    cfg = state.config
    cache = _cute_cache(state)
    scal = _scal_buffer(state, ws)
    if direction == "x":
        flux, kau, region, axis_x = state.f_stack, ws.kau[:5], ws.x_region, True
    else:
        flux, kau, region, axis_x = state.g_stack, ws.kau[5:], ws.y_region, False
    total = flux.numel()
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)

    tensor_args, aligns = cute_wrap_all(
        (flux, ws.k, kau, region, cache["coef"], scal)
    )
    # Cache key carries every Constexpr the compile bakes in — total alone
    # would collide for two configs with equal cell counts but swapped axes —
    # plus the per-argument pointer alignment baked into the tensor types
    # (the kau y-half is only 8-byte aligned on odd ny*nx grids).
    key = (axis_x, total, cfg.ny, cfg.nx, cfg.na, aligns)
    compiled = cache["compiled"].get(key)
    if compiled is None:
        compiled = cute.compile(
            cache["launcher"], *tensor_args, total, cfg.ny, cfg.nx, cfg.na, axis_x, stream
        )
        cache["compiled"][key] = compiled
    # Constexpr args (total/ny/nx/na/axis_x) are baked at compile time and
    # must be dropped from the runtime call (DSL calling convention).
    compiled(*tensor_args, stream)


# --------------------------------------------------------------------------
# Dispatch seam
# --------------------------------------------------------------------------

def _available(name: str) -> bool:
    try:
        if name == "triton":
            import triton  # noqa: F401
        elif name == "cute_dsl":
            import cutlass.cute  # noqa: F401
        return True
    except ImportError:
        return False


_IMPLS: dict[str, Callable] = {
    "reference": _fused_reference,
    "triton": _fused_triton,
    "cute_dsl": _fused_cute,
}


def select_stage_kernel(state) -> str:
    """Resolve the fused-stage-kernel implementation for this state."""

    cfg = state.config
    choice = getattr(cfg, "stage_kernel", "auto")
    on_cuda = state.backend.is_torch and str(cfg.device).startswith("cuda")
    if choice == "auto":
        # Default on CUDA: the fused Triton kernel when Triton is installed.
        if on_cuda and _available("triton"):
            return "triton"
        return "reference"
    if choice in ("triton", "cute_dsl"):
        if not on_cuda:
            raise ValueError(f"stage_kernel={choice!r} requires backend='torch', device='cuda*'")
        if not _available(choice):
            raise ImportError(f"stage_kernel={choice!r} requested but the package is not installed")
    return choice


def fused_drp_residual(state, ws, direction: str) -> None:
    """DRP7 derivative + K/KAu residual accumulation, one fused pass."""

    impl = ws.stage_kernel_impl
    if impl is None:
        impl = _IMPLS[select_stage_kernel(state)]
        ws.stage_kernel_impl = impl
    impl(state, ws, direction)
