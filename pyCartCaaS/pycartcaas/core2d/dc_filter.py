"""Adaptive discontinuity-capturing filter (ADCF) of thesis section 3.2.3.

Thesis eqs (3.7)-(3.12), after Bogey, de Cacqueray & Bailly, "A shock-capturing
methodology based on adaptive spatial filtering for high-order non-linear
computations", J. Comput. Phys. 228 (2009) 1447-1465. Opt-in via
``CaseConfig2D.dc_filter_flag=1``.

Per direction (x first, then y), with ``U`` each of the five conservative
variables ``Q1..Q5`` in computational space (``state.q_stack``, the
Jacobian-weighted Q the solver marches) and ``p`` the pressure along the
same direction::

    Dp_i      = f11 . (p_{i-1}, p_i, p_{i+1}),   f11 = (-1/4, 1/2, -1/4)       (3.12)
    Dp^magn_i = 1/2 [ (Dp_i - Dp_{i+1})^2 + (Dp_i - Dp_{i-1})^2 ]              (3.12)
    r_i       = Dp^magn_i / p_i^2 + eps                                        (3.11)
    sigma_i   = 1/2 ( 1 - r_th / r_i + | 1 - r_th / r_i | )                    (3.10)
    sigma_{i+1/2} = (sigma_i + sigma_{i+1}) / 2,  sigma_{i-1/2} = (sigma_i + sigma_{i-1}) / 2
    D_{i+1/2} = sum_j c_j U_{i+j},   D_{i-1/2} = sum_j c_j U_{i+j-1}            (3.8)
    U_i      -= sigma_{i+1/2} D_{i+1/2} - sigma_{i-1/2} D_{i-1/2}               (3.7)

``sigma_i`` is exactly zero wherever ``r_i < r_th`` (``1 - r_th/r_i < 0`` makes
``g + |g|`` vanish in floating point), so the filter is inactive -- and the
scheme keeps its high order -- away from discontinuities; it tends to one on
strong jumps. The update is in conservative (flux-difference) form, so the sum
of each ``U`` over the update region changes only by the two edge fluxes.
``r_th`` is ``CaseConfig2D.dc_threshold`` and ``eps`` is ``dc_epsilon``, which
makes a perfectly uniform field give ``sigma = 0`` instead of ``0/0``.

Filter stencils ``c_j`` (``dc_stencil_flag``; tables ``DC_STENCILS`` and
``DC_STENCIL_OFFSETS`` below):

* 0: the standard second-order 2-point filter of Bogey et al. (2009),
  ``c_0 = 1/4``, ``c_1 = -1/4``;
* 1: the standard 4-point filter ``(-1/16, 3/16, -3/16, 1/16)``, ``j = -1..2``;
* 2: the optimised 4-point filter of thesis (3.9), ``j = -1..2`` (default).

Dilatation detector (``dc_sensor_flag=1``, not used by the thesis): the same
``Dp``/``Dp^magn`` operator is applied to ``div = u_xi xi_x + v_eta eta_y`` and
``r = Dmagn(div) delta^2 / c0^2 + eps`` with ``c0^2 = gamma p / rho``. The
derivatives are SECOND-ORDER CENTRAL DIFFERENCES
``(f_{i+1} - f_{i-1}) / (2 delta)`` (``central_difference`` below), NOT the
7-point DRP stencil; ``u`` is differentiated along x and ``v`` along y. The
two array ends, which have no ghost cells, use the one-sided two-point
differences ``(f_1 - f_0)/delta`` and ``(f_{n-1} - f_{n-2})/delta``, which can
change ``sigma`` only within three points of the frozen rim (never inside the
update region for ``na >= 4``). Two further notes on this sensor:

* ``c0^2`` enters as ``|gamma p / rho|`` so that a locally negative pressure
  (a transient this filter exists to repair) keeps ``r > 0`` and ``sigma`` in
  ``[0, 1)`` as thesis (3.10) states; ``r < 0`` would give ``sigma > 1``
  (anti-damping). The pressure sensor divides by ``p^2`` and needs no such
  guard.
* At thresholds far below the field's natural ``r`` (e.g. ``r_th`` ~ 1e-10 on
  a smooth acoustic pulse) the dilatation sensor fires on third differences
  of ``div`` at round-off level; such marginal detections make cross-backend
  (numpy vs CUDA, FMA ordering) differences grow by ~x100 per step. Quote
  ``r_th`` with every cross-backend parity number for this sensor and prefer
  ``r_th >= 1e-7`` (thesis 1e-5) with a genuine discontinuity. Eager versus
  CUDA-graph parity on one device is unaffected (identical arithmetic).

Index ranges and boundary treatment (single rank, no ghost cells):

* The outer ``na`` rim stays frozen, as in every other operator (LDDRK core
  slice, background filter), so the update runs over ``na : n-na`` along the
  filtered axis; with ``na >= 3`` every stencil read (two points beyond the
  update region) stays inside the array. ``sigma`` is evaluated at
  ``2 : n-2`` (the full range the 3+3-point detector allows) and is zero on
  the two outermost points; only ``na-1 : n-na+1`` enter the update.
* Along the other axis each pass covers the full extent, rim included: the x
  pass updates every row, so a jump sitting on the frozen y rim rows is
  filtered there too; on the uniform PML edge ``sigma`` is zero and nothing
  moves.
* All five stacked rows of ``state.q_stack`` are filtered (the ``q4`` row is
  identically zero in 2-D).

Where it runs and what the detector sees:

* The ADCF is called from ``filter.apply_filter_xy`` right after the two
  background filter passes and therefore runs only on background-filter
  applications -- post-step every ``filter_interval`` steps when
  ``filter_enabled``, plus inside every LDDRK stage when
  ``coupled_filter_enabled`` (thesis Table 5, step (b)). ``CaseConfig2D``
  rejects ``dc_filter_flag=1`` together with ``filter_enabled=False`` instead of
  running an inert filter.
* The detector reads the pressure of the current field: the background
  passes refresh the primitives and fluxes, and so does every pass here
  (``refresh=True``, as in ``filter_conservative``), so the x pass sees the
  background-filtered field and the y pass recomputes ``sigma`` from the
  x-filtered one. The thesis states the detector as a function of the
  current field; a sigma computed from a stale pressure could leave the
  just-filtered oscillation unfiltered or filter a jump the background pass
  has already smeared.

Everything is backend-neutral (NumPy or torch, inferred from the arrays),
vectorised slice arithmetic only, free of data-dependent Python branches and
host synchronisations, and writes ``state.q_stack`` in place, so it is safe
inside the CUDA-graph stepper. The last ``sigma_x`` / ``sigma_y`` fields are
kept in the per-state workspace (``ws.dc_sigma_x`` / ``ws.dc_sigma_y``,
written in place) for diagnostics and plots.
"""

from __future__ import annotations

from typing import Any

from ..backend import infer_backend
from .fluxes import update_fluxes, update_primitive_variables
from .state import State2D

# Coefficient tables of thesis (3.8)-(3.12).
# Python floats (not numpy scalars) so ``coeff * tensor`` stays a torch op.
DC_DETECTOR: tuple[float, float, float] = (-0.25, 0.5, -0.25)  # detector f11 at offsets -1..1, thesis (3.12)
DC_STENCILS: dict[int, tuple[float, ...]] = {
    0: (0.25, -0.25),                                 # standard 2-point (Bogey 2009): D_{i+1/2} = (U_i - U_{i+1})/4
    1: (-0.0625, 0.1875, -0.1875, 0.0625),            # standard 4-point, offsets -1..2
    2: (-0.039617, 0.210383, -0.210383, 0.039617),    # optimised 4-point, offsets -1..2, thesis (3.9)
}
# Flag 0 uses the standard second-order filter of Bogey, de Cacqueray & Bailly
# (2009), c_0 = 1/4, c_1 = -1/4, in the convention of (3.7)-(3.8) (c_0 > 0, so
# that D_{i+1/2} - D_{i-1/2} is minus a second difference and the update is
# diffusive); the thesis itself only uses the optimised stencil (3.9) = flag 2.
# Offsets j of U_{i+j} in D_{i+1/2} for each stencil (D_{i-1/2} reads U_{i+j-1}).
DC_STENCIL_OFFSETS: dict[int, tuple[int, ...]] = {0: (0, 1), 1: (-1, 0, 1, 2), 2: (-1, 0, 1, 2)}
DC_SHOCK_KEXI_DEFAULT = 1.0e-16     # default detector regularisation epsilon (CaseConfig2D.dc_epsilon)


def _array_axis(axis: int) -> int:
    """Map the filter direction (0 = x, 1 = y) onto the trailing array axis."""

    if axis == 0:
        return -1
    if axis == 1:
        return -2
    raise ValueError("axis must be 0 for the x-direction or 1 for the y-direction filter")


def _slc(ndim: int, axis: int, start: int, stop: int) -> tuple[slice, ...]:
    items = [slice(None)] * ndim
    items[axis % ndim] = slice(start, stop)
    return tuple(items)


def dc_detector_magnitude(field: Any, axis: int) -> Any:
    """``Dp^magn`` of thesis (3.12) along ``axis`` for the interior points 2..n-3.

    Returns an array shortened by two points at each end of ``axis``: entry
    ``k`` holds ``Dp^magn`` at point ``k + 2``. The f11 detector stencil
    (``DC_DETECTOR``) gives ``Dp`` at points ``1..n-2``, followed by the
    half-sum of squared neighbour differences.
    """

    nd = field.ndim
    a = axis % nd
    n = field.shape[a]
    if n < 5:
        raise ValueError("the discontinuity detector needs at least five points along the axis")
    c_m, c_0, c_p = DC_DETECTOR
    # Dp at points 1..n-2 (entry k <-> point k+1).
    dp = c_m * field[_slc(nd, a, 0, n - 2)] + c_0 * field[_slc(nd, a, 1, n - 1)] + c_p * field[_slc(nd, a, 2, n)]
    m = n - 2
    centre = dp[_slc(nd, a, 1, m - 1)]
    d_plus = centre - dp[_slc(nd, a, 2, m)]
    d_minus = centre - dp[_slc(nd, a, 0, m - 2)]
    return 0.5 * (d_plus * d_plus + d_minus * d_minus)


def central_difference(field: Any, delta: float, axis: int) -> Any:
    """Second-order central difference along ``axis`` (derivatives of the dilatation sensor).

    Interior: ``(f_{i+1} - f_{i-1}) / (2 delta)``; the two array ends, which
    have no ghost cells to read, use the one-sided two-point differences
    ``(f_1 - f_0) / delta`` and ``(f_{n-1} - f_{n-2}) / delta``.
    """

    nd = field.ndim
    a = axis % nd
    n = field.shape[a]
    if n < 3:
        raise ValueError("the central difference needs at least three points along the axis")
    out = infer_backend(field).zeros_like(field)
    out[_slc(nd, a, 1, n - 1)] = (field[_slc(nd, a, 2, n)] - field[_slc(nd, a, 0, n - 2)]) / (2.0 * delta)
    out[_slc(nd, a, 0, 1)] = (field[_slc(nd, a, 1, 2)] - field[_slc(nd, a, 0, 1)]) / delta
    out[_slc(nd, a, n - 1, n)] = (field[_slc(nd, a, n - 1, n)] - field[_slc(nd, a, n - 2, n - 1)]) / delta
    return out


def dilatation(state: State2D) -> Any:
    """Velocity divergence ``u_xi xi_x + v_eta eta_y`` by second-order central differences.

    The derivatives use :func:`central_difference` (the 2-point central
    difference), not the 7-point DRP stencil: ``u`` along x, ``v`` along y
    (see the module docstring).
    """

    cfg = state.config
    mesh = state.mesh
    du = central_difference(state.u, cfg.delta, axis=-1)
    dv = central_difference(state.v, cfg.delta, axis=-2)
    return du * mesh.xi_x.reshape(1, -1) + dv * mesh.eta_y.reshape(-1, 1)


def dc_sigma(state: State2D, axis: int, out: Any = None) -> Any:
    """Filter strength ``sigma^DC`` (thesis (3.10)-(3.12)) along ``axis`` as a (ny, nx) field.

    ``axis`` 0 = x (the detector differences run along ``nx``), 1 = y. The two
    outermost points of the filtered axis, where the 3+3-point detector does
    not fit, are zero. ``out`` optionally receives the result in place (the
    workspace buffers ``dc_sigma_x`` / ``dc_sigma_y``); it is fully overwritten.
    Pressure sensor (``dc_sensor_flag=0``): ``r = Dp^magn / p^2 + eps``;
    dilatation sensor (flag 1): ``r = Dmagn(div) delta^2 / |c0^2| + eps`` with
    the divergence from :func:`dilatation` and ``|c0^2|`` so that ``sigma``
    stays in ``[0, 1)`` for a negative pressure.
    """

    cfg = state.config
    a = _array_axis(axis)
    p = state.p
    nd = p.ndim
    n = p.shape[a]
    if out is None:
        out = infer_backend(p).zeros_like(p)
    inner = _slc(nd, a, 2, n - 2)
    if cfg.dc_sensor_flag == 0:
        dmagn = dc_detector_magnitude(p, a)
        p_in = p[inner]
        r = dmagn / (p_in * p_in) + cfg.dc_epsilon
    else:
        dmagn = dc_detector_magnitude(dilatation(state), a)
        # |c0^2|: keeps r > 0 (hence sigma in [0, 1)) where p or rho has gone
        # negative; identical to c0**2 for a physical state.
        c0_sq = abs(cfg.gamma * p[inner] / state.rho[inner])
        r = dmagn * (cfg.delta * cfg.delta) / c0_sq + cfg.dc_epsilon
    g = 1.0 - cfg.dc_threshold / r
    out[inner] = 0.5 * (g + abs(g))
    out[_slc(nd, a, 0, 2)] = 0.0
    out[_slc(nd, a, n - 2, n)] = 0.0
    return out


def dc_workspace_buffers(state: State2D):
    """Return the workspace holding ``dc_sigma_x`` / ``dc_sigma_y`` (allocated on first use)."""

    from .workspace import ensure_workspace

    ws = ensure_workspace(state)
    if ws.dc_sigma_x is None:
        ws.dc_sigma_x = state.backend.zeros(state.shape)
    if ws.dc_sigma_y is None:
        ws.dc_sigma_y = state.backend.zeros(state.shape)
    return ws


def discontinuity_filter(state: State2D, axis: int, *, refresh: bool = True) -> Any:
    """One directional pass of thesis (3.7)-(3.8) on all five rows of ``state.q_stack``.

    Computes ``sigma`` along ``axis`` into the workspace buffer, applies
    ``U_i -= sigma_{i+1/2} D_{i+1/2} - sigma_{i-1/2} D_{i-1/2}`` over
    ``na : n-na`` of the filtered axis and the full extent of the other one,
    then (``refresh=True``) rebuilds the primitives and fluxes like
    ``filter_conservative``. Returns the sigma field used. ``D_{i+1/2}`` and
    ``D_{i-1/2}`` are the forward and rearward stencils of thesis (3.8),
    weighted by the interface strengths ``sigma_{i+1/2}`` / ``sigma_{i-1/2}``.
    """

    cfg = state.config
    ws = dc_workspace_buffers(state)
    sigma = ws.dc_sigma_x if axis == 0 else ws.dc_sigma_y
    dc_sigma(state, axis, out=sigma)

    a = _array_axis(axis)
    q = state.q_stack
    nd = q.ndim
    n = q.shape[a]
    lo, hi = cfg.na, n - cfg.na
    coeffs = DC_STENCILS[cfg.dc_stencil_flag]
    offsets = DC_STENCIL_OFFSETS[cfg.dc_stencil_flag]
    if lo + min(offsets) - 1 < 0 or hi + max(offsets) > n:
        raise ValueError("na is too small for the discontinuity-capturing stencil")

    s_centre = sigma[_slc(sigma.ndim, a, lo, hi)]
    s_plus = 0.5 * (s_centre + sigma[_slc(sigma.ndim, a, lo + 1, hi + 1)])     # sigma_{i+1/2}
    s_minus = 0.5 * (s_centre + sigma[_slc(sigma.ndim, a, lo - 1, hi - 1)])    # sigma_{i-1/2}

    d_plus = coeffs[0] * q[_slc(nd, a, lo + offsets[0], hi + offsets[0])]      # D_{i+1/2}
    d_minus = coeffs[0] * q[_slc(nd, a, lo + offsets[0] - 1, hi + offsets[0] - 1)]  # D_{i-1/2}
    for coeff, j in zip(coeffs[1:], offsets[1:], strict=True):
        d_plus = d_plus + coeff * q[_slc(nd, a, lo + j, hi + j)]
        d_minus = d_minus + coeff * q[_slc(nd, a, lo + j - 1, hi + j - 1)]

    q[_slc(nd, a, lo, hi)] -= s_plus * d_plus - s_minus * d_minus
    if refresh:
        update_primitive_variables(state)
        update_fluxes(state)
    return sigma


def apply_dc_filter_xy(state: State2D) -> None:
    """Thesis Table 5 step (b): x pass, then y pass with sigma recomputed from the filtered field."""

    discontinuity_filter(state, axis=0)
    discontinuity_filter(state, axis=1)
