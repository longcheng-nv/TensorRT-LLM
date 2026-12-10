"""Opt-in NVTX ranges for Nsight Systems profiles of the 3-D solver.

Off unless the environment variable ``PCC_NVTX`` is set to a non-empty value other than ``0``
when this module is first imported; then every helper is a no-op (no torch import, no call).

* ``nvtx_range(name)`` - a nested (push/pop) range for a code block, e.g. the IB phases.
* ``range_start(name)`` / ``range_end(handle)`` - a start/end range that does not take part in
  the push/pop nesting; ``SectionTimer`` uses these for its flat ``sec:<section>`` and ``step``
  ranges so that they never interleave with the nested ranges.

NVTX calls never synchronise the GPU and do not initialise CUDA. ``PCC_PROFILE_STEPS=a:b`` (read
by the distributed harness) limits an ``nsys --capture-range=cudaProfilerApi`` capture to the
timed steps a <= step < b.
"""
from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext

ENABLED = os.environ.get("PCC_NVTX", "") not in ("", "0")
_NULL = nullcontext()

if ENABLED:
    import torch.cuda.nvtx as _nvtx

    @contextmanager
    def nvtx_range(name):
        _nvtx.range_push(name)
        try:
            yield
        finally:
            _nvtx.range_pop()

    def range_start(name):
        return _nvtx.range_start(name)

    def range_end(handle):
        if handle is not None:
            _nvtx.range_end(handle)
else:
    def nvtx_range(name):
        return _NULL

    def range_start(name):
        return None

    def range_end(handle):
        return None


def profile_window(text=None):
    """``PCC_PROFILE_STEPS`` (``"a:b"``, timed-step indices, a < b) as ``(a, b)``; None when unset."""
    text = os.environ.get("PCC_PROFILE_STEPS", "") if text is None else text
    if not text.strip():
        return None
    first, sep, last = text.partition(":")
    try:
        window = (int(first), int(last))
    except ValueError:
        window = None
    if not sep or window is None or not 0 <= window[0] < window[1]:
        raise ValueError(f"PCC_PROFILE_STEPS must be 'a:b' with 0 <= a < b, got {text!r}")
    return window


__all__ = ["ENABLED", "nvtx_range", "range_start", "range_end", "profile_window"]
