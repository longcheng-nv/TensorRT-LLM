"""Variable artificial selective damping (VSAD, ``vsad_flag=1``).

Tam's artificial selective damping for CAA (semi-wavelength sigma = 0.3*pi),
in its constant background form: the damping stencils ``Da33/Da22/Da11`` of
both directions, scaled by ``1/(grid_re*delta)``. The velocity-sensing
shock-capturing variant of the damping is not implemented.

Added to the PML source arrays S2, S3, S5 (momentum + energy; the mass source
S1 is deliberately not damped) after every PML source evaluation -- both once
per step and inside each LDDRK stage (``lddrk.evaluate_stage_sources``).

Edge degradation per direction (zero-based index i over 0..n-1):
  i=0 / i=n-1    : no damping
  i=1 / i=n-2    : 3-point ``Da11``
  i=2 / i=n-3    : 5-point ``Da22``
  otherwise      : 7-point ``Da33``
"""

from __future__ import annotations

import numpy as np

from .state import State2D

DA33 = np.array([
    -0.023853048191278, 0.10630357876989, -0.22614695180872,
    0.287392842460216014,
    -0.22614695180872, 0.10630357876989, -0.023853048191278,
])
DA22 = np.array([0.0625, -0.25, 0.375, -0.25, 0.0625])
DA11 = np.array([-0.25, 0.5, -0.25])


def _damping_1d(q: np.ndarray, axis: int, xp) -> np.ndarray:
    """Apply the Da stencils along ``axis`` with the edge degradation of the module docstring."""

    q = xp.moveaxis(q, axis, -1)
    out = xp.zeros_like(q)
    n = q.shape[-1]
    # interior 7-point (0-based rows 3 .. n-4)
    for k in range(7):
        out[..., 3 : n - 3] += DA33[k] * q[..., k : n - 6 + k]
    # 5-point at rows 2 and n-3
    for k in range(5):
        out[..., 2] += DA22[k] * q[..., k]
        out[..., n - 3] += DA22[k] * q[..., n - 5 + k]
    # 3-point at rows 1 and n-2
    for k in range(3):
        out[..., 1] += DA11[k] * q[..., k]
        out[..., n - 2] += DA11[k] * q[..., n - 3 + k]
    # rows 0 and n-1: no damping
    return xp.moveaxis(out, -1, axis)


def artificial_viscosity(state: State2D) -> None:
    """Add background artificial damping to S2/S3/S5 (no-op if vsad_flag==0)."""

    cfg = state.config
    if getattr(cfg, "vsad_flag", 0) != 1:
        return
    xp = state.backend.xp
    scale = 1.0 / (cfg.grid_re * cfg.delta)
    for name in ("q2", "q3", "q5"):
        q = state.q[name]
        state.s[name] += (_damping_1d(q, -1, xp) + _damping_1d(q, -2, xp)) * scale
