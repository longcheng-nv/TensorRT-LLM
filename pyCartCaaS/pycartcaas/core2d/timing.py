"""Structured per-phase step timing + NVTX ranges.

Two independent instruments share the ``phase(name)`` context manager that the
solver/LDDRK hot path wraps around each algorithm phase:

- **NVTX ranges** (always on, effectively free without a profiler attached):
  ``nsys profile python ...`` shows the eager step broken into named phases —
  derivatives, PML, update, filter, IB forcing, viscous — so the cost of
  each phase is attributable instead of guessed. Host-side only; safe under
  CUDA-graph capture (the markers simply don't replay) and under
  ``torch.cuda.set_sync_debug_mode`` (NVTX never syncs).

- **Collector mode** (opt-in, diagnostic only): ``collect_phase_times`` runs
  *eager* steps with a device synchronization at every phase boundary and
  returns accumulated milliseconds per phase. The syncs make it accurate and
  slow — never enable it around a regular run's step loop or a graph capture.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

try:  # torch is optional at this layer
    import torch

    _NVTX = torch.cuda.is_available()
except ImportError:  # pragma: no cover - numpy-only environments
    torch = None
    _NVTX = False

_collector: dict[str, float] | None = None


def _sync() -> None:
    if _NVTX:
        torch.cuda.synchronize()


@contextmanager
def phase(name: str):
    """Mark one algorithm phase (NVTX range + optional collector timing)."""

    if _NVTX:
        torch.cuda.nvtx.range_push(name)
    col = _collector
    if col is None:
        try:
            yield
        finally:
            if _NVTX:
                torch.cuda.nvtx.range_pop()
        return
    _sync()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _sync()
        col[name] = col.get(name, 0.0) + (time.perf_counter() - t0)
        if _NVTX:
            torch.cuda.nvtx.range_pop()


def collect_phase_times(solver, steps: int = 10) -> dict[str, float]:
    """Run ``steps`` eager solver steps and return per-phase milliseconds.

    Uses the eager path explicitly (a captured CUDA graph replays as one
    opaque launch, so there is nothing to attribute there) and restores the
    module state afterwards. The first call may include one-time warmup; pass
    a pre-stepped solver for steady-state numbers.

    Phases nest (``lddrk`` contains ``drp_x``/``drp_y``/``pml_source``/
    ``stage_update``/``fluxes``/``viscous``): a parent's time includes its
    children, so compare siblings, not parents against children.
    """

    global _collector
    if _collector is not None:
        raise RuntimeError("phase-time collection is already active")
    _collector = {}
    try:
        for _ in range(steps):
            solver.step_eager()
    finally:
        times, _collector = _collector, None
    return {name: 1000.0 * value / steps for name, value in times.items()}
