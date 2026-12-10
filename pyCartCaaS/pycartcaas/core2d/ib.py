"""Single-rank 2D immersed-boundary method: regularized-delta kernels, effect windows, spreading /
interpolation operators, influence-matrix (IMM) forcing and the alternative body-force models."""

from __future__ import annotations

import math
import warnings
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import CaseConfig2D
from .fluxes import update_conservative_variables
from .state import State2D, make_cylinder_geometry

# ---------------------------------------------------------------------------
# Operator assembly modes.
#
# "dense"  - the DEFAULT: the spreading operator is held as a dense host
#            matrix (L, ny*nx), the effect matrix is the BLAS Gram product
#            ``S @ S.T`` and the runtime operators are the dense ndarray + its
#            ``.T`` view (numpy) or the dense->CSR conversion (torch). The
#            dense matrix costs O(L*ny*nx) memory and the Gram O(L^2*ny*nx)
#            flops per rebuild (1.65 s and 3.2 GB for 180 points on a
#            1500x1500 mesh).
# "sparse" - OPT-IN windowed assembly: weights/columns of shape (L, (2 na+1)^2),
#            scipy CSR (numpy) / torch sparse CSR (torch) operators, the Gram
#            from the sparse product on compacted columns (O(nnz log nnz),
#            independent of the grid size): 2-3 ms per rebuild on the same
#            case. Results differ from "dense" by floating-point re-association
#            only (effect matrix <= ~7e-16 relative). Suited to moving bodies,
#            whose operators are rebuilt every step.
#
# Selection order (``resolve_operator_mode``): the ``operator_mode`` argument
# of ``build_cylinder_ib`` > ``config.ib_operator`` (when CaseConfig2D carries
# that field) > ``DEFAULT_IB_OPERATOR``. Scripts without the config field can
# set ``pycartcaas.core2d.ib.DEFAULT_IB_OPERATOR = "sparse"`` before
# ``Solver2D.initialize``, or set ``solver.ib.operator_mode`` and call
# ``refresh_ib_operators`` afterwards.
# ---------------------------------------------------------------------------
IB_OPERATOR_MODES = ("dense", "sparse")
DEFAULT_IB_OPERATOR = "dense"

# ---------------------------------------------------------------------------
# Body-force models (thesis 3.4.3 / appendix F, Fig. 50, Table 13), selected
# by ``CaseConfig2D.body_force_model``:
#
# "imm"          - BF2-1, the influence-matrix predictor-corrector forcing
#                  (``forcing_solver`` / ``forcing_solver_ns`` below), the
#                  DEFAULT.
# "feedback"     - BF1-1, Goldstein feedback forcing (A36), ``forcing_feedback``.
# "direct"       - BF1-2, direct/differential forcing (A37), ``forcing_direct``.
# "penalization" - BF3, volume penalisation (A38)-(A39), ``forcing_penalization``.
#
# The three alternatives are opt-in research models for the thesis
# comparison; the two module defaults below pick the discretisation details
# the thesis leaves open (see the function docstrings for the reasoning).
# They are read into ``IBData.direct_scaling`` /
# ``IBData.penalization_scheme`` at construction and can be changed on the
# IBData afterwards (``solver.ib.direct_scaling = "diagonal"``).
# ---------------------------------------------------------------------------
BODY_FORCE_MODELS = ("imm", "feedback", "direct", "penalization")
# "direct" force scaling: "cell" = F_L = gamma h ds_L RHS_L (grid spacing h
# times the Lagrangian cell length ds_L), "diagonal" = F_L =
# gamma RHS_L / A_LL (Jacobi step of the IMM system; overshoots the smooth
# modes by ~2.7x at gamma = 1, see ``forcing_direct``).
DIRECT_SCALINGS = ("cell", "diagonal")
DEFAULT_DIRECT_SCALING = "cell"
# "penalization" relaxation over one forcing call: "exponential" = exact
# integrating factor 1 - exp(-dt/mu) (unconditionally stable), "explicit" =
# the literal Euler increment dt/mu of (A38) (diverges for dt/mu > 2).
PENALIZATION_SCHEMES = ("exponential", "explicit")
DEFAULT_PENALIZATION_SCHEME = "exponential"
# Cadence of the Lagrangian models "feedback" / "direct": "frozen" = the
# force is evaluated ONCE per step from the PRE-step state (momentum error and
# point force formed before the LDDRK step) and that frozen force F_L ds_L is
# re-applied unchanged by every in-stage forcing call and by the post-step
# call; "per_call" = re-evaluated from the live state at every forcing call
# (per-call time weight ``forcing_call_weight``). See the "Alternative
# body-force models" section.
BF_CADENCES = ("frozen", "per_call")
DEFAULT_BF_CADENCE = "frozen"


def _phi_scalar(r: float, flag: int) -> float:
    """Scalar 1-D regularized-delta kernel ``phi(r)`` (``distri_flag`` 2/3/4/5/105).

    This is the reference arithmetic (Python ``math`` = libm). Keep it byte
    for byte: ``distribution_1d`` is required to reproduce it exactly.
    """

    if flag == 2:
        return 1.0 - r if r < 1.0 else 0.0
    if flag == 3:
        if r < 0.5:
            return (1.0 + math.sqrt(-3.0 * r * r + 1.0)) / 3.0
        if r < 1.5:
            return (5.0 - 3.0 * r - math.sqrt(-3.0 * (1.0 - r) ** 2 + 1.0)) / 6.0
        return 0.0
    if flag == 4:
        return (1.0 + math.cos(math.pi * r / 2.0)) / 4.0 if r <= 2.0 else 0.0
    if flag == 5:
        if r < 1.0:
            return (3.0 - 2.0 * r + math.sqrt(1.0 + 4.0 * r - 4.0 * r * r)) / 8.0
        if r < 2.0:
            rr = 2.0 - r
            return 0.5 - (3.0 - 2.0 * rr + math.sqrt(1.0 + 4.0 * rr - 4.0 * rr * rr)) / 8.0
        return 0.0
    if flag == 105:
        if r <= 0.5:
            return 3.0 / 8.0 + math.pi / 32.0 - r * r / 4.0
        if r <= 1.5:
            return (
                0.25
                + (1.0 - r) * math.sqrt(max(0.0, -2.0 + 8.0 * r - 4.0 * r * r)) / 8.0
                - math.asin(math.sqrt(2.0) * (r - 1.0)) / 8.0
            )
        if r <= 2.5:
            return (
                17.0 / 16.0
                - math.pi / 64.0
                - 3.0 * r / 4.0
                + r * r / 8.0
                + (r - 2.0) * math.sqrt(max(0.0, -14.0 + 16.0 * r - 4.0 * r * r)) / 16.0
                + math.asin(math.sqrt(2.0) * (r - 2.0)) / 16.0
            )
        return 0.0
    raise NotImplementedError(f"Distribution flag {flag} is not implemented")


def distribution(coordinate: np.ndarray, point: np.ndarray, h: float, model_flag: int = 0, flag: int = 105) -> float:
    """Scalar regularized delta ``phi(|dx|/h) phi(|dy|/h) / h^2`` between ``coordinate`` and ``point``
    (divided once more by ``h`` for ``model_flag=1``)."""

    r1 = abs((point[0] - coordinate[0]) / h)
    r2 = abs((point[1] - coordinate[1]) / h)
    value = _phi_scalar(r1, flag) * _phi_scalar(r2, flag) / (h * h)
    if model_flag == 1:
        value /= h
    return value


# ---------------------------------------------------------------------------
# Vectorised 1-D kernel.
#
# numpy dispatches float64 ``arcsin`` to SVML on AVX-512 hosts, which differs
# from libm ``asin`` (what the scalar ``math`` reference uses) in the last bit
# for ~8 % of arguments; CPython's ``x ** 2`` calls libm ``pow`` whereas numpy
# squares. The windowed assembly must reproduce the scalar reference weights
# bit for bit, so the few transcendental evaluations go through libm
# element-wise (frompyfunc over the masked band only: a few thousand calls per
# rebuild, about a millisecond) while every algebraic operation is vectorised.
# ``+ - * / sqrt`` are correctly rounded in both numpy and Python, and the
# expressions below keep the exact evaluation order of ``_phi_scalar``.
# ---------------------------------------------------------------------------
_LIBM_ASIN = np.frompyfunc(math.asin, 1, 1)
_LIBM_COS = np.frompyfunc(math.cos, 1, 1)
_LIBM_POW = np.frompyfunc(math.pow, 2, 1)


_LIBM_HELPER = []


def _libm_helper():
    """Opt-in (PCC_LIBM_HELPER=<path of libpcc_libm.so>): element-wise glibc pow / asin / cos over whole
    arrays through ctypes (GIL released), the very functions math.pow / math.asin / math.cos call, hence the
    same bits without the per-element frompyfunc overhead."""
    if not _LIBM_HELPER:
        import os
        path = os.environ.get("PCC_LIBM_HELPER", "")
        lib = None
        if path:
            import ctypes
            lib = ctypes.CDLL(path)
            pointer = ctypes.POINTER(ctypes.c_double)
            lib.pcc_pow_scalar_exponent.argtypes = [pointer, ctypes.c_double, pointer, ctypes.c_size_t]
            lib.pcc_asin.argtypes = [pointer, pointer, ctypes.c_size_t]
            lib.pcc_cos.argtypes = [pointer, pointer, ctypes.c_size_t]
            if hasattr(lib, "pcc_delta3_axis"):
                lib.index_pointer = ctypes.POINTER(ctypes.c_int64)
                lib.pcc_delta3_axis.argtypes = [pointer, ctypes.c_size_t, ctypes.c_int, pointer, ctypes.c_size_t,
                                                ctypes.c_double, ctypes.c_int, lib.index_pointer, pointer]
                lib.pcc_delta3_axis.restype = ctypes.c_int
            lib.pointer = pointer
        _LIBM_HELPER.append(lib)
    return _LIBM_HELPER[0]


def _libm(ufunc, *args) -> np.ndarray:
    lib = _libm_helper()
    if lib is not None:
        x = np.ascontiguousarray(args[0], dtype=np.float64)
        out = np.empty_like(x)
        if ufunc is _LIBM_POW and len(args) == 2 and np.ndim(args[1]) == 0:
            lib.pcc_pow_scalar_exponent(x.ctypes.data_as(lib.pointer), float(args[1]), out.ctypes.data_as(lib.pointer), x.size)
            return out
        if ufunc is _LIBM_ASIN and len(args) == 1:
            lib.pcc_asin(x.ctypes.data_as(lib.pointer), out.ctypes.data_as(lib.pointer), x.size)
            return out
        if ufunc is _LIBM_COS and len(args) == 1:
            lib.pcc_cos(x.ctypes.data_as(lib.pointer), out.ctypes.data_as(lib.pointer), x.size)
            return out
    return np.asarray(ufunc(*args), dtype=np.float64)


def distribution_1d(r, flag: int = 105) -> np.ndarray:
    """Vectorised ``phi(r)`` for an array of (non-negative) scaled distances.

    Bit-identical to ``_phi_scalar`` for flags 2/3/4/5/105 (asserted in
    ``tests/test_thesis_ib_ops.py``); zero outside the kernel support.
    """

    r = np.asarray(r, dtype=np.float64)
    out = np.zeros(r.shape, dtype=np.float64)
    if flag == 2:
        mask = r < 1.0
        out[mask] = 1.0 - r[mask]
    elif flag == 3:
        m1 = r < 0.5
        r1 = r[m1]
        out[m1] = (1.0 + np.sqrt(-3.0 * r1 * r1 + 1.0)) / 3.0
        m2 = (r >= 0.5) & (r < 1.5)
        r2 = r[m2]
        out[m2] = (5.0 - 3.0 * r2 - np.sqrt(-3.0 * _libm(_LIBM_POW, 1.0 - r2, 2.0) + 1.0)) / 6.0
    elif flag == 4:
        mask = r <= 2.0
        rm = r[mask]
        out[mask] = (1.0 + _libm(_LIBM_COS, math.pi * rm / 2.0)) / 4.0
    elif flag == 5:
        m1 = r < 1.0
        r1 = r[m1]
        out[m1] = (3.0 - 2.0 * r1 + np.sqrt(1.0 + 4.0 * r1 - 4.0 * r1 * r1)) / 8.0
        m2 = (r >= 1.0) & (r < 2.0)
        rr = 2.0 - r[m2]
        out[m2] = 0.5 - (3.0 - 2.0 * rr + np.sqrt(1.0 + 4.0 * rr - 4.0 * rr * rr)) / 8.0
    elif flag == 105:
        m1 = r <= 0.5
        r1 = r[m1]
        out[m1] = 3.0 / 8.0 + math.pi / 32.0 - r1 * r1 / 4.0
        m2 = (r > 0.5) & (r <= 1.5)
        r2 = r[m2]
        out[m2] = (
            0.25
            + (1.0 - r2) * np.sqrt(np.maximum(0.0, -2.0 + 8.0 * r2 - 4.0 * r2 * r2)) / 8.0
            - _libm(_LIBM_ASIN, math.sqrt(2.0) * (r2 - 1.0)) / 8.0
        )
        m3 = (r > 1.5) & (r <= 2.5)
        r3 = r[m3]
        out[m3] = (
            17.0 / 16.0
            - math.pi / 64.0
            - 3.0 * r3 / 4.0
            + r3 * r3 / 8.0
            + (r3 - 2.0) * np.sqrt(np.maximum(0.0, -14.0 + 16.0 * r3 - 4.0 * r3 * r3)) / 16.0
            + _libm(_LIBM_ASIN, math.sqrt(2.0) * (r3 - 2.0)) / 16.0
        )
    else:
        raise NotImplementedError(f"Distribution flag {flag} is not implemented")
    return out


@dataclass
class IBData:
    points: np.ndarray
    normals: np.ndarray
    cell_s: np.ndarray
    effect_range: np.ndarray
    matrix: Any
    surf_uvw: np.ndarray
    points_per_body: np.ndarray
    # Spreading operator S (L, ny*nx) and its pre-built transpose:
    # ``S @ u_flat`` interpolates, ``S^T @ f`` spreads. Runtime form by
    # ``operator_mode``: "dense" = dense ndarray + ``.T`` view (numpy) / torch
    # sparse CSR converted from the dense matrix (torch); "sparse" = scipy CSR
    # (numpy) / torch sparse CSR from the windowed assembly.
    spread: Any = None
    spread_t: Any = None
    # Backend-side copies of the boundary geometry
    # (normals/surface velocity), built lazily so the per-step forcing chain
    # performs no host->device transfers. Cleared whenever the body moves
    # (``apply_body_moving``) so it can never go stale.
    dev: dict = field(default_factory=dict, repr=False)
    # Assembly mode, see the module header. Changing it on an existing IBData
    # takes effect at the next ``refresh_ib_operators`` call.
    operator_mode: str = DEFAULT_IB_OPERATOR
    # Fluid area enclosed by the body/bodies (thesis ch. 3, diagnostic): pi R^2
    # for the built-in cylinder, shoelace polygon area for closed shape files,
    # 0 for open shapes.
    body_area: float = 0.0
    # Area used by the prescribed-motion inertial term of
    # ``body_moving.apply_body_moving`` (``body_moving_flag=1``, Ma > 0).
    # ``None`` (default, the "legacy" convention) uses the constant 0.25*pi,
    # the area of the D=1 cylinder, for every body. Opt in to the geometric
    # area with ``config.inertial_area="geometric"`` (-> ``body_area``: 1.0
    # for the thesis's unit square cylinder) or a number, or set the attribute.
    inertial_area: float | None = None
    # Per-point Lagrangian force ON THE FLUID (backend arrays (L,), before the
    # -2/Ma^2 output scaling), recorded by ``forcing_solver``/
    # ``forcing_solver_ns`` in persistent buffers written in place:
    #   last_force_*: the force of the MOST RECENT forcing call. With
    #     ``coupled_flag=1`` that is one of the 5-6 calls of a step (the
    #     post-step one), NOT the step's force - its sum is not even
    #     sign-consistent with ``cl_ib/cd_ib``; it equals the step force only
    #     for ``coupled_flag=0`` (one call per step).
    #   step_force_*: the force accumulated over every forcing call since the
    #     last ``begin_step_force(ib)`` (reset at the start of the step
    #     together with the force coefficients, summed at every forcing call):
    #     the thesis Fig. 39 "body-force distribution along the FSI" is its
    #     time average.
    #     ``-step_force_y.sum()*2/Ma^2 + inertial_y == cl_ib`` up to
    #     re-association. ``apply_body_moving`` (called by the eager solver at
    #     the start of EVERY step, moving body or not) opens the step; on the
    #     CUDA-graph path the zeroing is recorded into each captured graph at
    #     its first forcing call (``record_point_force`` detects the capture),
    #     so every replay is self-contained and the eager warm-up passes of a
    #     capture cannot leak into the buffers. ``begin_step_force`` stays
    #     available for scripts (harmless when redundant).
    last_force_x: Any = field(default=None, repr=False)
    last_force_y: Any = field(default=None, repr=False)
    step_force_x: Any = field(default=None, repr=False)
    step_force_y: Any = field(default=None, repr=False)
    # True while the forcing calls of one CUDA-graph capture are being
    # recorded (host bookkeeping of ``record_point_force``).
    capture_open: bool = field(default=False, repr=False)
    # Host copies of the 1-D mesh axes keyed by the mesh object (the mesh is
    # immutable during a run); avoids a device->host copy per rebuild.
    host_axes: Any = field(default=None, repr=False)
    # Alternative body-force models (``config.body_force_model``, module
    # header "Body-force models"). ``feedback_integral``: the (L, 2) backend
    # buffer I = int (rho V_fw - rho V_w) dt of the Goldstein feedback forcing
    # (alpha_BF is applied when the force is formed; on the Euler path the
    # NORMAL momentum error is integrated in column 0 and column 1 stays 0).
    # Allocated zero at the first "feedback" forcing call and accumulated in
    # place (persistent buffer). Advanced once per step by dt under the frozen
    # cadence (rectangle rule), by ``forcing_call_weight`` per call under
    # "per_call". ``Solver2D.save_state``
    # does not know it: round-trip it through ``body_force_checkpoint_extras``
    # / ``restore_body_force_extras`` (the ``extra`` dict of the checkpoint),
    # otherwise a resumed run restarts the integral from zero.
    feedback_integral: Any = field(default=None, repr=False)
    # Discretisation choices of the "direct" / "penalization" models (module
    # defaults DEFAULT_DIRECT_SCALING / DEFAULT_PENALIZATION_SCHEME).
    direct_scaling: str = DEFAULT_DIRECT_SCALING
    penalization_scheme: str = DEFAULT_PENALIZATION_SCHEME
    # Forcing cadence of the Lagrangian models (module default
    # DEFAULT_BF_CADENCE; a ``config.bf_cadence`` attribute, when a future
    # config carries one, takes precedence - see ``bf_cadence``).
    bf_cadence: str = DEFAULT_BF_CADENCE
    # Weak reference to the State2D the IB was built for (``build_cylinder_ib``),
    # so the per-step hook ``begin_step_force(ib)`` reached through
    # ``apply_body_moving`` (which has no state argument) can take the frozen
    # cadence's pre-step snapshot. None for hand-built IBData.
    state_ref: Any = field(default=None, repr=False)
    # Frozen cadence state (persistent backend buffers written in place):
    # ``frozen_snapshot`` (3, ny, nx) = (rho u, rho v, rho) at the step start,
    # ``frozen_force_x/y`` (L,) = the step's frozen point force F_L ds_L,
    # ``frozen_pending`` = the snapshot awaits its evaluation at the first
    # forcing call of the step, ``forcing_calls`` = forcing calls since the
    # last ``begin_step_force`` (host ints; the guard of ``_open_forcing_call``).
    frozen_snapshot: Any = field(default=None, repr=False)
    frozen_force_x: Any = field(default=None, repr=False)
    frozen_force_y: Any = field(default=None, repr=False)
    frozen_pending: bool = field(default=False, repr=False)
    forcing_calls: int = field(default=0, repr=False)
    # One-shot flag of the frozen-direct linear-stability warning (``frozen_direct_gain``).
    frozen_warned: bool = field(default=False, repr=False)


def resolve_operator_mode(config: CaseConfig2D | None, operator_mode: str | None = None) -> str:
    """Operator assembly mode: argument > ``config.ib_operator`` > module default."""

    mode = operator_mode
    if mode is None and config is not None:
        mode = getattr(config, "ib_operator", None)
    if mode is None:
        mode = DEFAULT_IB_OPERATOR
    if mode not in IB_OPERATOR_MODES:
        raise ValueError(f"unsupported IB operator mode {mode!r}; choices: {IB_OPERATOR_MODES}")
    return mode


def resolve_inertial_area(config: CaseConfig2D | None, body_area: float) -> float | None:
    """Inertial-term area from ``config.inertial_area`` (when the field exists).

    ``None`` or ``"legacy"`` -> ``None``, i.e. the constant 0.25*pi (see
    ``IBData.inertial_area``), ``"geometric"`` -> ``body_area``, a number -> that area.
    """

    spec = getattr(config, "inertial_area", None) if config is not None else None
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec == "geometric":
            return float(body_area)
        if spec == "legacy":
            return None
        raise ValueError(f"unsupported inertial_area {spec!r}: None, 'geometric', 'legacy' or a number")
    return float(spec)


def polygon_area(points: np.ndarray, points_per_body: np.ndarray) -> float:
    """Sum of the shoelace areas of the (closed) bodies; 0 for collinear points."""

    total = 0.0
    offset = 0
    for count in np.asarray(points_per_body, dtype=int):
        body = np.asarray(points[offset : offset + int(count)], dtype=float)
        x = body[:, 0]
        y = body[:, 1]
        total += 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        offset += int(count)
    return total


def surface_geometry(
    points: np.ndarray,
    points_per_body: np.ndarray,
    *,
    closed: bool = True,
    normals: np.ndarray | None = None,
    cell_s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normals and Lagrangian cell lengths of the body point list(s).

    ``closed=True`` (default, bodies of finite thickness): the point list wraps
    around, the normal at point i is the rotated chord (P[i-1] -> P[i+1]) and
    ``cell_s[i] = |P[i] - P[i+1]|``. ``closed=False`` (zero-thickness open
    shapes such as the flat plate): no wrap-around; the first point takes the
    one-sided chord P[0] -> P[2] (two cells, so that the span matches the
    central two-cell chord), the last point the edge P[n-2] -> P[n-1], and the
    last point's ``cell_s`` is the distance to its predecessor.

    The sign of the normals is irrelevant for the Euler normal-only solve:
    flipping ``n_L`` flips row L and column L of the effect matrix
    ``A_LM = (n_L . n_M) h^2 sum delta_L delta_M`` (D A D with D = diag(+-1))
    and the RHS entry L, so the solution flips (``f' = D f``) and the spread
    force ``f_L n_L`` and the summed coefficients are unchanged; the N-S
    branch never uses the normals. The direction only matters for
    diagnostics (which side is "outward").

    Per-point Python loop kept on purpose: ``np.linalg.norm`` of a 3-vector
    goes through BLAS ``ddot`` (FMA-contracted tail loop) and a vectorised
    ``sqrt(sum(d*d))`` is not bit-identical to it; the loop costs ~10 us per
    point, far below the operator assembly it accompanies.
    """

    if normals is None:
        normals = np.zeros_like(points)
    if cell_s is None:
        cell_s = np.zeros(points.shape[0])
    normals.fill(0.0)
    cell_s.fill(0.0)
    offset = 0
    for body_count in points_per_body:
        n = int(body_count)
        start = offset
        stop = offset + n
        for local_idx in range(n):
            global_idx = start + local_idx
            next_idx = start + ((local_idx + 1) % n)
            prev_idx = start + ((local_idx - 1) % n)
            cell_idx = next_idx
            if closed:
                if local_idx == 0:
                    normal_a, normal_b = stop - 1, next_idx
                elif local_idx == n - 1:
                    normal_a, normal_b = prev_idx, start
                else:
                    normal_a, normal_b = prev_idx, next_idx
            else:
                if local_idx == 0:
                    normal_a, normal_b = global_idx, start + min(2, n - 1)
                elif local_idx == n - 1:
                    normal_a, normal_b = prev_idx, global_idx
                    cell_idx = prev_idx
                else:
                    normal_a, normal_b = prev_idx, next_idx
            cell_s[global_idx] = float(np.linalg.norm(points[global_idx] - points[cell_idx]))
            edge = points[normal_b] - points[normal_a]
            length = float(np.linalg.norm(edge))
            if length > 0.0:
                normals[global_idx, 0] = edge[1] / length
                normals[global_idx, 1] = -edge[0] / length
        offset = stop
    return normals, cell_s


def build_cylinder_ib(config: CaseConfig2D, state: State2D, *, operator_mode: str | None = None) -> IBData:
    """Immersed-boundary data for ``config`` (built-in cylinder or shape file).

    ``operator_mode`` overrides the assembly mode (see the module header);
    the default resolves to the dense assembly.
    """

    shape_closed = bool(config.shape_closed)
    if config.shape_file is not None:
        points, points_per_body = read_shapes_file(config.shape_file, centre_z=config.centre[2])
        points, normals, cell_s, _l_ref, _r_pml0 = models_2d(
            points,
            points_per_body,
            aoa_degrees=config.aoa_degrees,
            centre=np.asarray(config.centre),
            closed=shape_closed,
        )
        body_area = polygon_area(points, points_per_body) if shape_closed else 0.0
    else:
        points, normals, cell_s = make_cylinder_geometry(config)
        points_per_body = np.array([points.shape[0]], dtype=int)
        # pi*R*R: for R = 0.5 this is bit-identical to the constant 0.25*pi of
        # the default inertial term (both are exact power-of-two scalings of pi).
        body_area = math.pi * config.cylinder_radius * config.cylinder_radius
    ib = IBData(
        points=points,
        normals=normals,
        cell_s=cell_s,
        effect_range=np.zeros((points.shape[0], 6), dtype=int),
        matrix=None,
        surf_uvw=np.zeros_like(points),
        points_per_body=points_per_body,
        operator_mode=resolve_operator_mode(config, operator_mode),
        body_area=float(body_area),
        inertial_area=resolve_inertial_area(config, float(body_area)),
    )
    # Lets the per-step hook ``begin_step_force(ib)`` (reached via
    # ``apply_body_moving`` without a state argument) take the frozen-cadence
    # snapshot of the body-force models; weak, so the IB never keeps a state alive.
    ib.state_ref = weakref.ref(state)
    refresh_ib_operators(ib, state)
    return ib


def refresh_ib_operators(ib: IBData, state: State2D) -> None:
    """Rebuild effect ranges, spread operator, and effect matrix from current points.

    The windows and the matrix must match the current geometry. They are
    built once at initialisation; call this after any body motion so
    ``forcing_solver`` never solves with stale operators.

    Both modes start from the same windowed weights (vectorised kernel,
    bit-identical to the scalar ``distribution``). "dense" scatters them into
    the dense (L, ny*nx) host matrix and continues with the BLAS Gram and
    dense/CSR runtime operators; "sparse" (opt-in) keeps the CSR arrays:
    2-3 ms per rebuild for 180 points on a 1500x1500 numpy mesh instead of
    1.65 s and a 3.2 GB matrix.
    """

    cfg = state.config
    mode = ib.operator_mode
    if mode not in IB_OPERATOR_MODES:
        raise ValueError(f"unsupported IB operator mode {mode!r}; choices: {IB_OPERATOR_MODES}")
    axes = _ib_host_axes(ib, state)
    ib.effect_range = get_effect_range(ib.points, state, host_axes=axes)
    weights, cols = build_spread_windows(ib.points, ib.effect_range, state, host_axes=axes)
    ln = ib.points.shape[0]
    ncell = state.shape[0] * state.shape[1]
    if mode == "sparse":
        data, indices, indptr = csr_arrays_from_windows(weights, cols)
        gram = _gram_from_csr_arrays(data, indices, indptr, ln)
        ib.matrix = state.backend.asarray(
            _effect_matrix_from_gram(gram, ib.normals, cfg.delta, ns_flag=cfg.ns_flag)
        )
        ib.spread, ib.spread_t = _backend_spread_pair_from_csr(state, data, indices, indptr, (ln, ncell))
    else:
        host_spread = dense_spread_from_windows(weights, cols, ncell)
        ib.matrix = state.backend.asarray(
            _effect_matrix_from_spread(host_spread, ib.normals, cfg.delta, ns_flag=cfg.ns_flag)
        )
        ib.spread, ib.spread_t = _backend_spread_pair(state, host_spread)
    # The matrix/geometry changed: drop the device-side geometry copies and
    # the cached LU factorization.
    ib.dev.clear()


# ---------------------------------------------------------------------------
# Shape files and canonical Lagrangian point sets (thesis chapter-3 bodies)
# ---------------------------------------------------------------------------


def read_shapes_file(path: str | Path, *, centre_z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Read a shape file: the number of bodies, the points per body, then one ``x y [z]`` row per point
    (text after ``!`` is ignored; ``z`` defaults to ``centre_z``)."""

    lines = [
        line.split("!", 1)[0].strip()
        for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    ]
    records = [line for line in lines if line]
    if len(records) < 2:
        raise ValueError(f"shape file {path} must contain the body-count and points-per-body records")
    num_body = int(float(records[0].split()[0]))
    points_per_body = np.array([int(float(value)) for value in records[1].replace(",", " ").split()], dtype=int)
    if points_per_body.size != num_body:
        raise ValueError(f"shape file {path} declares {num_body} bodies but has {points_per_body.size} points-per-body entries")
    ln = int(np.sum(points_per_body))
    if len(records[2:]) < ln:
        raise ValueError(f"shape file {path} contains {len(records[2:])} point rows, expected {ln}")
    points = np.zeros((ln, 3))
    for idx, row in enumerate(records[2 : 2 + ln]):
        values = [float(value) for value in row.replace(",", " ").split()]
        if len(values) < 2:
            raise ValueError(f"shape point row {idx + 3} has fewer than two coordinates")
        points[idx, 0] = values[0]
        points[idx, 1] = values[1]
        points[idx, 2] = values[2] if len(values) > 2 else centre_z
    return points, points_per_body


def write_shapes_file(path: str | Path, bodies: list) -> Path:
    """Write the shape-file layout read by ``read_shapes_file``::

        n_bodies
        points_per_body(1) points_per_body(2) ...
        x y z            (one row per Lagrangian point, bodies concatenated)

    ``bodies`` is a list of (N_b, 2) or (N_b, 3) arrays; ``repr`` formatting
    keeps the coordinates exact on the round trip.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(body, dtype=float) for body in bodies]
    for body in arrays:
        if body.ndim != 2 or body.shape[1] not in (2, 3) or body.shape[0] < 1:
            raise ValueError("each body must be an (N, 2) or (N, 3) array with at least one point")
    lines = [f"{len(arrays)}", " ".join(str(int(body.shape[0])) for body in arrays)]
    for body in arrays:
        for row in body:
            z = float(row[2]) if body.shape[1] == 3 else 0.0
            lines.append(f"{float(row[0])!r} {float(row[1])!r} {z!r}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def lagrangian_count(perimeter: float, dx: float, ds_ratio: float = 0.95) -> int:
    """Number of Lagrangian points for the thesis ``dx / ds = ds_ratio`` rule
    (thesis 3.4: 0.95 in every DNC case; 0.8 / 1.0 / 1.2 in Fig. 39).

    ``ds = dx / ds_ratio``, so ``M = round(perimeter * ds_ratio / dx)``; e.g. the
    D = 1 cylinder at dx = 1/60 gives 179 (the thesis quotes M = 180 at
    "dx 0.017") - pass the thesis's M explicitly where the exact count matters.
    """

    if dx <= 0.0 or ds_ratio <= 0.0:
        raise ValueError("dx and ds_ratio must be positive")
    return int(round(perimeter * ds_ratio / dx))


def square_points(side: float = 1.0, n_per_side: int = 40) -> np.ndarray:
    """Counter-clockwise square of side ``side`` centred at (0, 0).

    ``n_per_side`` uniformly spaced points per side (spacing ``side/n_per_side``),
    the four corners included once each: ``4*n_per_side`` points in total,
    starting at the lower-left corner and running along the bottom edge. The
    counter-clockwise listing makes the ``(edge_y, -edge_x)`` normals of
    ``surface_geometry`` point outward (same orientation as the built-in
    cylinder).
    """

    if n_per_side < 1:
        raise ValueError("n_per_side must be at least 1")
    half = 0.5 * side
    t = np.arange(n_per_side) * (side / n_per_side) - half  # corner ... just before the next corner
    bottom = np.column_stack([t, np.full(n_per_side, -half)])          # (-h,-h) -> (+h,-h)
    right = np.column_stack([np.full(n_per_side, half), t])            # (+h,-h) -> (+h,+h)
    t_rev = -t + 0.0  # + 0.0 clears the -0.0 of the negated corner coordinate
    top = np.column_stack([t_rev, np.full(n_per_side, half)])          # (+h,+h) -> (-h,+h)
    left = np.column_stack([np.full(n_per_side, -half), t_rev])        # (-h,+h) -> (-h,-h)
    return np.vstack([bottom, right, top, left])


def flat_plate_points(chord: float = 1.0, n_points: int = 200) -> np.ndarray:
    """One row of ``n_points`` from ``-chord/2`` to ``+chord/2`` at ``y = 0``
    (both ends included; 200 points per plate by default). Open shape: run it
    with ``shape_closed=False``."""

    if n_points < 2:
        raise ValueError("a plate needs at least two points")
    x = np.linspace(-0.5 * chord, 0.5 * chord, n_points)
    return np.column_stack([x, np.zeros(n_points)])


def cylinder_points(radius: float = 0.5, n: int = 180) -> np.ndarray:
    """Counter-clockwise circle, ``n`` points, first point on the +x axis
    (same parametrisation as ``state.make_cylinder_geometry``)."""

    if n < 3:
        raise ValueError("a cylinder needs at least three points")
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])


def rotate_body(point: np.ndarray, body_centre: np.ndarray, aoa_degrees: float) -> np.ndarray:
    """Rotate ``point`` clockwise by ``aoa_degrees`` about ``body_centre`` in the x-y plane (z unchanged)."""

    angle = -aoa_degrees * math.pi / 180.0
    rel = point - body_centre
    rotated = point.copy()
    rotated[0] = rel[0] * math.cos(angle) - rel[1] * math.sin(angle) + body_centre[0]
    rotated[1] = rel[0] * math.sin(angle) + rel[1] * math.cos(angle) + body_centre[1]
    rotated[2] = point[2]
    return rotated


def models_2d(
    shapes: np.ndarray,
    points_per_body: np.ndarray,
    *,
    aoa_degrees: float,
    centre: np.ndarray,
    closed: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Place a shape: rotate it by the angle of attack about its bounding-box centre, move that centre
    to ``centre`` and compute normals / cell lengths (``closed``: see ``surface_geometry``). Returns
    ``(points, normals, cell_s, l_ref, r_pml0)``: ``l_ref`` is the bounding-box size of the placed body,
    ``r_pml0`` half the smaller in-plane extent of the unrotated shape."""

    points = np.asarray(shapes, dtype=float).copy()
    shape_length = np.max(points, axis=0) - np.min(points, axis=0)
    r_pml0 = float(np.min(shape_length[:2]) / 2.0)
    body_centre = 0.5 * (np.max(points, axis=0) + np.min(points, axis=0))
    for idx in range(points.shape[0]):
        points[idx] = rotate_body(points[idx], body_centre, aoa_degrees)
    points += centre - body_centre

    normals, cell_s = surface_geometry(points, points_per_body, closed=closed)
    l_ref = np.max(points, axis=0) - np.min(points, axis=0)
    return points, normals, cell_s, l_ref, r_pml0


# ---------------------------------------------------------------------------
# Effect windows and spreading operator
# ---------------------------------------------------------------------------


def _host_axes(state: State2D) -> tuple[np.ndarray, np.ndarray]:
    return state.backend.to_numpy(state.mesh_x), state.backend.to_numpy(state.mesh_y)


def _ib_host_axes(ib: IBData, state: State2D) -> tuple[np.ndarray, np.ndarray]:
    cached = ib.host_axes
    if cached is None or cached[0] is not state.mesh:
        mesh_x, mesh_y = _host_axes(state)
        ib.host_axes = (state.mesh, mesh_x, mesh_y)
        cached = ib.host_axes
    return cached[1], cached[2]


def get_effect_range(points: np.ndarray, state: State2D, *, host_axes=None) -> np.ndarray:
    """Per-point (2 na + 1)-cell effect windows, vectorised.

    The window of a point at ``x`` is anchored at the node ``j`` with
    ``x_j <= x < x_{j+1}`` (inside the uniform block: the block's first node
    index plus ``floor((x - x_block0)/h)``) and spans
    ``[j - (na-1), j - (na-1) + 2 na]`` inclusive: 2 na + 1 cells, enough for
    the 2.5 h support of the flag-105 kernel also at na = 3. Here ``j`` is
    located on the actual mesh axes (``searchsorted``, works for the uniform
    and the stretched mode alike and equals the floor formula inside the
    uniform block, where the body must lie), the windows are clamped to the
    array (``state.shape``, not ``config.nx/ny``, which differ in the
    stretched mode). Columns 4 and 5 (z) stay 0 in 2-D.
    """

    cfg = state.config
    ny, nx = state.shape
    points = np.asarray(points, dtype=float)
    mesh_x, mesh_y = host_axes if host_axes is not None else _host_axes(state)
    jx = np.searchsorted(mesh_x, points[:, 0], side="right") - 1
    jy = np.searchsorted(mesh_y, points[:, 1], side="right") - 1
    ix0 = jx - (cfg.na - 1)
    iy0 = jy - (cfg.na - 1)
    ranges = np.zeros((points.shape[0], 6), dtype=int)
    ranges[:, 0] = np.maximum(0, ix0)
    ranges[:, 1] = np.minimum(nx - 1, ix0 + 2 * cfg.na)
    ranges[:, 2] = np.maximum(0, iy0)
    ranges[:, 3] = np.minimum(ny - 1, iy0 + 2 * cfg.na)
    return ranges


def build_spread_windows(
    points: np.ndarray, ranges: np.ndarray, state: State2D, *, host_axes=None
) -> tuple[np.ndarray, np.ndarray]:
    """Windowed spreading weights ``(L, W)`` and flat cell columns ``(L, W)``.

    ``W = (2 na + 1)^2``; window cell ``(iy, ix)`` is stored at
    ``w = jy*(2 na + 1) + jx`` (row-major, iy outer), so the columns of one row
    increase monotonically - the order the dense->CSR conversion produces.
    Cells beyond the given ``ranges`` (windows clipped by the domain edge, or
    narrower ranges handed in by a caller) get weight 0 and a column clamped
    to a valid index, so consumers must drop or mask exact zeros before
    scattering (``csr_arrays_from_windows`` / ``dense_spread_from_windows`` do).
    Weights are ``phi(r_x) phi(r_y) / h^2`` with the vectorised kernel,
    bit-identical to the scalar ``distribution`` of the dense oracle
    ``_build_spread_operator``.
    """

    cfg = state.config
    ny, nx = state.shape
    mesh_x, mesh_y = host_axes if host_axes is not None else _host_axes(state)
    points = np.asarray(points, dtype=float)
    ranges = np.asarray(ranges, dtype=int)
    h = cfg.delta
    width = 2 * cfg.na + 1
    if ranges.shape[0] and (
        int((ranges[:, 1] - ranges[:, 0]).max()) >= width or int((ranges[:, 3] - ranges[:, 2]).max()) >= width
    ):
        raise ValueError(f"effect ranges wider than the {width}-cell window are not supported")
    offsets = np.arange(width)
    ix = ranges[:, 0:1] + offsets
    iy = ranges[:, 2:3] + offsets
    valid_x = ix <= ranges[:, 1:2]
    valid_y = iy <= ranges[:, 3:4]
    ixc = np.minimum(ix, nx - 1)
    iyc = np.minimum(iy, ny - 1)
    r1 = np.abs((mesh_x[ixc] - points[:, 0:1]) / h)
    r2 = np.abs((mesh_y[iyc] - points[:, 1:2]) / h)
    phi_x = np.where(valid_x, distribution_1d(r1, cfg.distri_flag), 0.0)
    phi_y = np.where(valid_y, distribution_1d(r2, cfg.distri_flag), 0.0)
    weights = (phi_x[:, None, :] * phi_y[:, :, None]) / (h * h)
    cols = iyc[:, :, None] * nx + ixc[:, None, :]
    ln = points.shape[0]
    return weights.reshape(ln, width * width), cols.reshape(ln, width * width)


def csr_arrays_from_windows(weights: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR ``(data, indices, indptr)`` of the windowed operator, exact zeros
    dropped (as the dense ``to_sparse_csr`` does); indices sorted per row."""

    mask = weights != 0.0
    counts = mask.sum(axis=1)
    indptr = np.zeros(weights.shape[0] + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    data = np.ascontiguousarray(weights[mask], dtype=np.float64)
    indices = np.ascontiguousarray(cols[mask], dtype=np.int64)
    return data, indices, indptr


def dense_spread_from_windows(weights: np.ndarray, cols: np.ndarray, ncell: int) -> np.ndarray:
    """Dense ``(L, ncell)`` spreading operator from the windowed weights.

    Only the nonzero weights are scattered (the clipped window cells carry a
    clamped column that may coincide with a real cell of the same row); every
    other entry is the 0.0 of ``np.zeros`` exactly as in the per-cell
    reference loop, so the matrix equals ``_build_spread_operator`` bit for bit.
    """

    ln, width = weights.shape
    spread = np.zeros((ln, ncell))
    mask = weights != 0.0
    rows = np.broadcast_to(np.arange(ln)[:, None], (ln, width))
    spread[rows[mask], cols[mask]] = weights[mask]
    return spread


def _scipy_sparse():
    try:
        import scipy.sparse as sp
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the opt-in IB operator mode 'sparse' needs scipy on the numpy backend; "
            "install scipy or use the default operator_mode='dense'"
        ) from exc
    return sp


def _gram_from_csr_arrays(data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, ln: int) -> np.ndarray:
    """Dense ``S S^T`` (L, L) from the sparse product on the host.

    The columns are compacted with ``np.unique`` first so the cost is
    O(nnz log nnz) independent of ``ny*nx``; ``unique`` sorts, so the per-entry
    accumulation order (ascending cell index) equals that of the full-width
    product.
    """

    sp = _scipy_sparse()
    if data.size == 0:
        return np.zeros((ln, ln))
    uniq, inverse = np.unique(indices, return_inverse=True)
    small = sp.csr_matrix((data, inverse.astype(np.int64), indptr), shape=(ln, uniq.size))
    return np.asarray((small @ small.T).toarray(), dtype=np.float64)


def _effect_matrix_from_gram(gram: np.ndarray, normals: np.ndarray, delta: float, *, ns_flag: int = 0) -> np.ndarray:
    ln = gram.shape[0]
    matrix = (delta**2) * gram
    if ns_flag == 0:
        normal_dot = normals[:, :3] @ normals[:, :3].T
        matrix = normal_dot * matrix
    matrix += np.eye(ln) * 1.0e-12
    return matrix


def _effect_matrix_from_spread(
    spread: np.ndarray, normals: np.ndarray, delta: float, *, ns_flag: int = 0
) -> np.ndarray:
    """Effect (influence) matrix: the Euler branch (``ns_flag=0``) projects on
    the normals, A(L,M) = (n_L . n_M) * h^2 * delta_L * delta_M; the N-S
    branch (``ns_flag=1``) drops the normal projection,
    A(L,M) = h^2 * delta_L * delta_M (one shared matrix for Fx/Fy/heat).
    Dense BLAS form: the "dense" (default) runtime and the test oracle; the
    "sparse" mode uses ``_effect_matrix_from_gram`` on the sparse product."""

    gram = spread @ spread.T
    return _effect_matrix_from_gram(gram, normals, delta, ns_flag=ns_flag)


@contextmanager
def _silence_torch_sparse_warnings():
    """torch emits two once-per-process UserWarnings on the first sparse CSR
    construction ("Sparse CSR tensor support is in beta state", "Sparse
    invariant checks are implicitly disabled"); ``check_invariants=False``
    does NOT suppress the second (measured with torch 2.12). Both are
    informational boilerplate for this fixed-structure use, so they are
    filtered for the construction only."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def _backend_spread_pair(state: State2D, host_spread: np.ndarray) -> tuple:
    """Backend runtime forms of the DENSE spread operator and its transpose.

    numpy: the dense matrix and its ``.T`` view. torch: both directions as
    sparse CSR tensors (the dense operator has <= (2*na+1)^2 nonzeros per row), so
    the device never holds the dense matrix and each matvec reads O(nnz)
    instead of O(L*ny*nx). Values are unchanged, so results differ from dense
    matvecs only by re-association round-off (torch parity is asserted at
    rtol=1e-12). This is the default runtime form.
    """

    backend = state.backend
    if not backend.is_torch:
        spread = backend.asarray(host_spread)
        return spread, spread.T
    torch = backend.xp
    dense_cpu = torch.from_numpy(np.ascontiguousarray(host_spread))
    with _silence_torch_sparse_warnings():
        spread = dense_cpu.to_sparse_csr().to(backend.device)
        spread_t = dense_cpu.T.contiguous().to_sparse_csr().to(backend.device)
    return spread, spread_t


def _backend_spread_pair_from_csr(
    state: State2D, data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: tuple[int, int]
) -> tuple:
    """Backend runtime forms of ``S`` (L, N) and ``S^T`` (N, L) from CSR arrays
    ("sparse" mode).

    numpy: ``scipy.sparse.csr_matrix`` for both (``csr @ ndarray`` returns an
    ndarray, so the call sites are unchanged). torch: ``torch.sparse_csr_tensor``
    on the device for both, with the same sorted row-major column order as the
    dense->CSR conversion of the "dense" mode; the transposed structure is built
    on the device (argsort of the unique keys ``col*L + row``, the row pointer
    by ``searchsorted`` on the sorted columns - no ``bincount``, whose CUDA
    implementation reads the input maximum back to the host) so no
    ``(ny*nx + 1)``-long array crosses the PCIe bus and no step synchronises.
    """

    ln, ncell = shape
    backend = state.backend
    if not backend.is_torch:
        sp = _scipy_sparse()
        spread = sp.csr_matrix((data, indices, indptr), shape=shape)
        spread_t = spread.T.tocsr()
        return spread, spread_t
    torch = backend.xp
    device = backend.device
    values = backend.asarray(data)
    col = torch.as_tensor(indices, dtype=torch.int64, device=device)
    crow = torch.as_tensor(indptr, dtype=torch.int64, device=device)
    nnz = int(data.size)
    counts = torch.as_tensor(np.diff(indptr), dtype=torch.int64, device=device)
    rows = torch.repeat_interleave(torch.arange(ln, dtype=torch.int64, device=device), counts, output_size=nnz)
    order = torch.argsort(col * ln + rows)
    col_sorted = col[order]
    crow_t = torch.searchsorted(col_sorted, torch.arange(ncell + 1, dtype=torch.int64, device=device))
    with _silence_torch_sparse_warnings():
        spread = torch.sparse_csr_tensor(crow, col, values, size=(ln, ncell), device=device, check_invariants=False)
        spread_t = torch.sparse_csr_tensor(
            crow_t, rows[order], values[order], size=(ncell, ln), device=device, check_invariants=False
        )
    return spread, spread_t


def _build_spread_operator(points: np.ndarray, ranges: np.ndarray, state: State2D) -> np.ndarray:
    """Dense regularized-delta spreading operator ``S`` of shape ``(L, ny*nx)``
    built cell by cell with the scalar kernel: the reference assembly, used as
    the TEST ORACLE. ``S[l, iy*nx + ix]`` stores the per-cell ``distribution``
    weight of the windowed loops; both runtime modes must reproduce it value
    for value (``dense_spread_from_windows`` bit for bit)."""

    cfg = state.config
    ln = points.shape[0]
    ny, nx = state.shape
    mesh_x = state.backend.to_numpy(state.mesh_x)
    mesh_y = state.backend.to_numpy(state.mesh_y)
    spread = np.zeros((ln, ny * nx))
    for l in range(ln):
        point = points[l]
        ix0, ix1 = int(ranges[l, 0]), int(ranges[l, 1])
        iy0, iy1 = int(ranges[l, 2]), int(ranges[l, 3])
        for iy in range(iy0, iy1 + 1):
            base = iy * nx
            my = mesh_y[iy]
            for ix in range(ix0, ix1 + 1):
                mesh_point = np.array([mesh_x[ix], my, 0.0])
                spread[l, base + ix] = distribution(point, mesh_point, cfg.delta, 0, cfg.distri_flag)
    return spread


def _ensure_spread(ib: IBData, state: State2D):
    if ib.spread is None or ib.spread_t is None:
        axes = _ib_host_axes(ib, state)
        weights, cols = build_spread_windows(ib.points, ib.effect_range, state, host_axes=axes)
        ncell = state.shape[0] * state.shape[1]
        if ib.operator_mode == "sparse":
            data, indices, indptr = csr_arrays_from_windows(weights, cols)
            ib.spread, ib.spread_t = _backend_spread_pair_from_csr(
                state, data, indices, indptr, (ib.points.shape[0], ncell)
            )
        else:
            ib.spread, ib.spread_t = _backend_spread_pair(state, dense_spread_from_windows(weights, cols, ncell))
    return ib.spread


def _device_geometry(ib: IBData, state: State2D) -> dict:
    """Backend-side boundary geometry, transferred once and reused.

    ``normals``/``surf_uvw`` only change through ``apply_body_moving``, which
    clears ``ib.dev``; for a stationary body every step reuses these arrays
    with zero host->device traffic.
    """

    dev = ib.dev
    if not dev:
        backend = state.backend
        normals = ib.normals[:, :2]
        dev["normal_x"] = backend.asarray(np.ascontiguousarray(ib.normals[:, 0]))
        dev["normal_y"] = backend.asarray(np.ascontiguousarray(ib.normals[:, 1]))
        dev["surf_u"] = backend.asarray(np.ascontiguousarray(ib.surf_uvw[:, 0]))
        dev["surf_v"] = backend.asarray(np.ascontiguousarray(ib.surf_uvw[:, 1]))
        dev["wall_normal_velocity"] = backend.asarray((ib.surf_uvw[:, :2] * normals).sum(axis=1))
    return dev


def _solve_effect(ib: IBData, state: State2D, rhs):
    """Solve ``ib.matrix @ x = rhs`` without a per-step device sync.

    ``torch.linalg.solve`` runs cuSOLVER's info check, which synchronizes the
    stream on every call. The effect matrix only changes when the body moves,
    so on the torch backend the LU factorization (the same getrf/getrs pair
    ``solve`` performs internally, hence bit-identical) is cached in ``ib.dev``
    and the per-step work is the non-syncing ``lu_solve``. The NumPy reference
    path keeps plain ``np.linalg.solve``.
    """

    backend = state.backend
    if not backend.is_torch:
        return np.linalg.solve(ib.matrix, rhs)
    torch = backend.xp
    lu = ib.dev.get("matrix_lu")
    if lu is None:
        lu = torch.linalg.lu_factor(ib.matrix)
        ib.dev["matrix_lu"] = lu
    return torch.linalg.lu_solve(*lu, rhs.unsqueeze(-1)).squeeze(-1)


def get_effect_matrix(points: np.ndarray, normals: np.ndarray, ranges: np.ndarray, state: State2D) -> np.ndarray:
    """Dense-form effect matrix for ``points``/``ranges`` on the host."""

    weights, cols = build_spread_windows(points, ranges, state)
    spread = dense_spread_from_windows(weights, cols, state.shape[0] * state.shape[1])
    return _effect_matrix_from_spread(spread, normals, state.config.delta, ns_flag=state.config.ns_flag)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def interpolate_to_points(ib: IBData, state: State2D, field):
    """Thesis (2.22): ``U(X_k) = sum_x u(x) delta_h(x - X_k) h^2`` = ``h^2 S @ u``.

    Backend array of shape (L,); no host sync.
    """

    spread = _ensure_spread(ib, state)
    return (state.config.delta**2) * (spread @ field.reshape(-1))


def wall_velocity_error(ib: IBData, state: State2D) -> tuple:
    """Thesis (3.23)-(3.24): wall-BC error.

    Interpolates the fluid velocity at the Lagrangian points (call it AFTER the
    forcing step for the thesis quantity) and compares it with the prescribed
    wall velocity ``ib.surf_uvw``: both components for the N-S no-slip wall
    (``ns_flag=1``), the normal component for the Euler no-penetration wall.
    Returns backend 0-d scalars ``(l2, linf)`` with
    ``l2 = sqrt(sum_k |e_k|^2 / M)``, ``linf = max_k |e_k|``; no host sync.
    """

    cfg = state.config
    xp = state.backend.xp
    u_f = interpolate_to_points(ib, state, state.u)
    v_f = interpolate_to_points(ib, state, state.v)
    dev = _device_geometry(ib, state)
    du = dev["surf_u"] - u_f
    dv = dev["surf_v"] - v_f
    if cfg.ns_flag == 1:
        err = xp.sqrt(du * du + dv * dv)
    else:
        err = xp.abs(du * dev["normal_x"] + dv * dev["normal_y"])
    l2 = xp.sqrt((err * err).sum() / err.shape[0])
    linf = err.max()
    return l2, linf


def begin_step_force(ib: IBData, state: State2D | None = None) -> None:
    """Open a new step for the per-point force accumulation: zero
    ``step_force_x/y`` in place. The eager solver reaches it through
    ``apply_body_moving`` at the start of every step; captured CUDA graphs
    carry their own zeroing (see ``record_point_force``). A no-op before the
    first forcing call.

    Body-force models: also the per-step hook of the Lagrangian models -
    resets the forcing-call counter (``_open_forcing_call``) and, for
    ``"feedback"`` / ``"direct"`` under the frozen cadence, records the
    pre-step ``(rho u, rho v, rho)`` snapshot the step's force is evaluated
    from (``take_frozen_snapshot``, before the LDDRK step).
    ``state`` defaults to the state the IB was built for (``ib.state_ref``);
    without either, only the zeroing happens. Never snapshots inside a
    CUDA-graph capture (``record_point_force`` calls this hook there for the
    IMM's zeroing; the frozen models themselves refuse the graph stepper).
    """

    for name in ("step_force_x", "step_force_y"):
        buf = getattr(ib, name)
        if buf is not None:
            buf[...] = 0.0
    ib.forcing_calls = 0
    if state is None and ib.state_ref is not None:
        state = ib.state_ref()
    if state is None:
        return
    model = getattr(state.config, "body_force_model", "imm")
    if model in ("feedback", "direct") and bf_cadence(ib, state.config) == "frozen":
        if _capturing_cuda_graph(state.u):
            return
        take_frozen_snapshot(ib, state)


def _capturing_cuda_graph(value) -> bool:
    """True when ``value`` is a CUDA tensor and the current stream is being
    captured into a CUDA graph (a status query, no synchronisation)."""

    if not getattr(value, "is_cuda", False):
        return False
    import torch

    return bool(torch.cuda.is_current_stream_capturing())


def record_point_force(ib: IBData, state: State2D, force_x, force_y) -> None:
    """Record one forcing call's per-point force on the fluid: ``last_force_*``
    (overwritten) and ``step_force_*`` (accumulated, see ``begin_step_force``).

    PERSISTENT buffers written in place (``[...] =`` / ``+=``). Rebinding the
    attribute to the freshly computed tensor would be wrong under CUDA graphs:
    the stepper captures one graph per LDDRK stage parity, and a rebound
    attribute would only track the tensor of the last capture (one step stale
    for the other parity). The buffers are allocated on
    first use (eager warm-up or inside a capture; either way the reference
    keeps them alive) and every captured graph writes into the same memory.
    No host sync. Shared by every body-force model that produces Lagrangian
    point forces.

    CUDA graphs: the replay path runs no host code, so the step's zeroing of
    ``step_force_*`` is recorded INTO the graph here, at the first forcing
    call seen while the stream is being captured (nothing in the step body
    touches the point forces before it). Each replay then zeroes and
    re-accumulates its own step, and the two eager warm-up passes that
    ``CudaGraphStepper._capture`` runs before recording (which also pass
    through here, outside the capture) cannot leak into the buffers."""

    capturing = _capturing_cuda_graph(force_x)
    if capturing and not ib.capture_open:
        begin_step_force(ib)
    ib.capture_open = capturing
    for last_name, step_name, value in (
        ("last_force_x", "step_force_x", force_x),
        ("last_force_y", "step_force_y", force_y),
    ):
        for name, accumulate in ((last_name, False), (step_name, True)):
            buf = getattr(ib, name)
            if buf is None or type(buf) is not type(value) or buf.shape != value.shape:
                buf = state.backend.zeros_like(value)
                setattr(ib, name, buf)
            if accumulate:
                buf[...] += value
            else:
                buf[...] = value


# ---------------------------------------------------------------------------
# Forcing: interpolated wall-condition RHS, influence-matrix solve, spreading
# ---------------------------------------------------------------------------


def get_normal_du_dt(ib: IBData, state: State2D) -> np.ndarray:
    """Build the Euler no-penetration RHS for normal immersed-boundary forcing.

    Vectorized interpolation: ``S`` interpolates the fluid momentum/density
    onto the boundary points in a single matmul.
    """

    cfg = state.config
    spread = _ensure_spread(ib, state)
    d2 = cfg.delta**2
    rho_flat = state.rho.reshape(-1)
    u1 = d2 * (spread @ (rho_flat * state.u.reshape(-1)))
    v1 = d2 * (spread @ (rho_flat * state.v.reshape(-1)))
    rho1 = d2 * (spread @ rho_flat)
    dev = _device_geometry(ib, state)
    normal_x = dev["normal_x"]
    normal_y = dev["normal_y"]
    wall_normal_velocity = dev["wall_normal_velocity"]
    fluid_normal_momentum = u1 * normal_x + v1 * normal_y
    return (rho1 * wall_normal_velocity - fluid_normal_momentum) / cfg.dt


def get_ns_du_dt(ib: IBData, state: State2D) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """No-slip + wall-temperature RHS of the N-S forcing (``ns_flag=1``).

    Interpolates momentum (rho*u, rho*v), density, and rho*T (= gamma*p) onto
    the boundary points; targets are the wall velocity components and, with
    ``ib_heat_flag=1``, the wall temperature ``wall_temp_ratio*T_inlet``
    (default 1.1; T_inlet = 1 nondimensionally). ``dT_dt`` is None otherwise.
    """

    cfg = state.config
    spread = _ensure_spread(ib, state)
    d2 = cfg.delta**2
    rho_flat = state.rho.reshape(-1)
    u1 = d2 * (spread @ (rho_flat * state.u.reshape(-1)))
    v1 = d2 * (spread @ (rho_flat * state.v.reshape(-1)))
    rho1 = d2 * (spread @ rho_flat)
    dev = _device_geometry(ib, state)
    surf_u = dev["surf_u"]
    surf_v = dev["surf_v"]
    du_dt = (rho1 * surf_u - u1) / cfg.dt
    dv_dt = (rho1 * surf_v - v1) / cfg.dt
    if cfg.ib_heat_flag == 1:
        t1 = d2 * (spread @ (cfg.gamma * state.p.reshape(-1)))  # gamma*p = rho*T
        dT_dt = (rho1 * cfg.wall_temp_ratio * 1.0 - t1) / cfg.dt  # T_inlet = 1
    else:
        dT_dt = None
    return du_dt, dv_dt, dT_dt


def forcing_solver_ns(ib: IBData, state: State2D) -> tuple:
    """No-slip N-S forcing (``ns_flag=1``).

    Solves the Fx/Fy systems with the shared (un-projected) effect matrix and
    spreads them into the velocities. The wall heat source is optional:
    ``config.ib_heat_flag=1`` solves the Dirichlet
    ``T_wall = wall_temp_ratio*T_inlet`` system and adds
    ``p += dt * (S^T heat) / gamma``; the default 0 applies no heat source
    (the wall temperature floats)."""

    cfg = state.config
    du_dt, dv_dt, dT_dt = get_ns_du_dt(ib, state)
    fx = _solve_effect(ib, state, du_dt)
    fy = _solve_effect(ib, state, dv_dt)
    _ensure_spread(ib, state)
    state.u += cfg.dt * (ib.spread_t @ fx).reshape(state.shape) / state.rho
    state.v += cfg.dt * (ib.spread_t @ fy).reshape(state.shape) / state.rho
    if cfg.ib_heat_flag == 1:
        heat = _solve_effect(ib, state, dT_dt)
        state.p += cfg.dt * (ib.spread_t @ heat).reshape(state.shape) / cfg.gamma
    update_conservative_variables(state)
    # Per-point Lagrangian force on the fluid (last call + step accumulation).
    record_point_force(ib, state, fx, fy)
    # Return backend scalars (0-d); the caller converts to Python float only
    # at output/diagnostic time so the step path never syncs the device.
    cd = fx.sum()
    cl = fy.sum()
    return cl, cd


# ---------------------------------------------------------------------------
# Alternative body-force models (thesis 3.4.3 / appendix F)
#
# Common Lagrangian machinery shared with the IMM path: the interpolation
# ``h^2 S @ (rho u)`` (thesis (2.22)), the spreading ``S^T @ F`` with the
# velocity correction ``u += dt F/rho`` (thesis (2.27)),
# ``update_conservative_variables`` and the per-point force bookkeeping
# ``record_point_force``. The returned ``(cl, cd)`` are the sums of the force
# ON THE FLUID (backend 0-d scalars, no host sync) with the IMM sign
# convention, so ``Solver2D`` turns them into the body coefficients with the
# same ``-(...) * 2/Ma^2`` as for the IMM.
#
# Cadence of the Lagrangian models (``IBData.bf_cadence``). The
# non-prediction forces (feedback, direct) are evaluated ONCE per step from
# the PRE-step state: the interpolated momentum error and the point force are
# formed BEFORE the LDDRK step (after the body motion, so a moving body's new
# position / wall velocity are used), and that frozen force F_L ds_L is
# re-applied unchanged by every in-stage forcing call (``coupled_flag=1``)
# and by the post-step call. The feedback integral therefore advances once
# per step (rectangle rule, weight dt). ``"frozen"`` (default) implements
# that order through the pre-step snapshot taken by ``begin_step_force`` (the
# eager solver's per-step hook, reached through ``apply_body_moving``);
# ``"per_call"`` re-evaluates the force from the live state at every forcing
# call with the per-call time weight ``forcing_call_weight`` (the counterpart
# of the coupled IMM). Effect of the cadence (96x96, dx 0.05, Re 40, Ma 0.2,
# coupled): the per-call "direct" force leaves a wall error ~5x smaller than
# the frozen cadence, the per-call "feedback" force ~1.5x larger (and ~10x
# larger once per step), so only the frozen cadence is comparable with the
# thesis's Fig. 50 / Table 13. NOTE: ``coupled_flag=0`` is NOT the coupled
# frozen cadence (one application per step instead of one application per
# stage of the same frozen force).
# ---------------------------------------------------------------------------


def body_force_model(config) -> str:
    """The configured body-force model name (``"imm"`` for configs without a
    ``body_force_model`` attribute), validated against ``BODY_FORCE_MODELS``."""

    model = getattr(config, "body_force_model", "imm")
    if model not in BODY_FORCE_MODELS:
        raise ValueError(f"unsupported body_force_model {model!r}; choices: {BODY_FORCE_MODELS}")
    return model


def bf_cadence(ib: IBData, config=None) -> str:
    """The forcing cadence of the Lagrangian models: ``config.bf_cadence`` when
    a (future) config carries one, else ``ib.bf_cadence``; validated against
    ``BF_CADENCES`` (``"frozen"`` = once-per-step evaluation from the
    pre-step state, ``"per_call"`` = re-evaluation at every forcing call)."""

    mode = getattr(config, "bf_cadence", None) or ib.bf_cadence
    if mode not in BF_CADENCES:
        raise ValueError(f"unsupported bf_cadence {mode!r}; choices: {BF_CADENCES}")
    return mode


def forcing_call_weight(config) -> float:
    """Time carried by ONE forcing call in a per-call (re-evaluated) quadrature.

    ``forcing_solver`` is called once per step without coupled forcing and
    once after every LDDRK stage but the last PLUS once after the step with
    ``coupled_flag=1`` (= ``stages`` calls per step: 6 and 5 alternating with
    the default ``lddrk_alternate``). A per-call quadrature must advance by
    ``dt`` per step whatever the cadence, so each call carries ``dt /
    calls_per_step``: ``dt`` uncoupled, ``dt/lddrk_stages`` for a fixed stage
    count, and ``2 dt/11`` for the 6/5 alternation, which is exact over every
    pair of steps (6 + 5 = 11 calls carry 2 dt) and only redistributes the
    weight inside a pair (12/11 dt on a 6-stage step, 10/11 dt on a 5-stage
    one; the stage count of the current step is not visible from here).
    Used by the ``"per_call"`` feedback integral and by the volume
    penalisation (whose source-term form, added in every LDDRK stage, is
    integrated over exactly one ``dt`` per step). The frozen cadence does not
    use it (one evaluation per step, weight ``dt``).
    """

    if getattr(config, "coupled_flag", 0) != 1:
        return float(config.dt)
    if getattr(config, "lddrk_alternate", False):
        return 2.0 * float(config.dt) / 11.0
    return float(config.dt) / float(config.lddrk_stages)


# Alias of ``forcing_call_weight`` (the time weight of the feedback integral).
feedback_integral_weight = forcing_call_weight


def _bf_device_data(ib: IBData, state: State2D) -> dict:
    """``_device_geometry`` plus the entries the alternative models need:
    the Lagrangian cell lengths ``cell_s`` (thesis (2.21) weights) and the
    rigid-body velocity ``body_u``/``body_v`` (mean of ``ib.surf_uvw``, the
    same target ``solid_damping`` relaxes to; 0-d backend scalars). Cached in
    ``ib.dev`` so body motion (which clears the dict) rebuilds them."""

    dev = _device_geometry(ib, state)
    if "cell_s" not in dev:
        backend = state.backend
        dev["cell_s"] = backend.asarray(np.ascontiguousarray(ib.cell_s, dtype=float))
        uvw = np.asarray(ib.surf_uvw, dtype=float)
        body = uvw[:, :2].mean(axis=0) if uvw.size else np.zeros(2)
        dev["body_u"] = backend.asarray(float(body[0]))
        dev["body_v"] = backend.asarray(float(body[1]))
    return dev


def _interpolate_momentum(ib: IBData, state: State2D, rhou_flat, rhov_flat, rho_flat) -> tuple:
    """``(h^2 S @ rho u, h^2 S @ rho v, h^2 S @ rho)`` at the Lagrangian points
    for the given flattened fields (the live state or a pre-step snapshot)."""

    spread = _ensure_spread(ib, state)
    d2 = state.config.delta**2
    return d2 * (spread @ rhou_flat), d2 * (spread @ rhov_flat), d2 * (spread @ rho_flat)


def _momentum_error(ib: IBData, state: State2D, u1, v1, rho1) -> tuple:
    """``e = rho V_fw - rho V_w`` from the interpolated momentum/density:
    ``(e_x, e_y)`` for the N-S no-slip wall, ``(e_n, None)`` (normal
    component) for the Euler no-penetration wall."""

    dev = _device_geometry(ib, state)
    if state.config.ns_flag == 1:
        return u1 - rho1 * dev["surf_u"], v1 - rho1 * dev["surf_v"]
    e_n = (u1 * dev["normal_x"] + v1 * dev["normal_y"]) - rho1 * dev["wall_normal_velocity"]
    return e_n, None


def interpolated_momentum_error(ib: IBData, state: State2D, fields=None) -> tuple:
    """``e = rho V_fw - rho V_w`` at the Lagrangian points (thesis (A36)-(A38)).

    ``rho V_fw = h^2 S @ (rho u)`` is the interpolated momentum and
    ``rho V_w = rho_1 U_w`` with ``rho_1 = h^2 S @ rho`` the interpolated
    density, exactly as ``get_ns_du_dt``/``get_normal_du_dt`` build the IMM
    right-hand side ``(rho V_w - rho V_fw)/dt``. Returns ``(e_x, e_y)`` for
    the N-S no-slip wall (``ns_flag=1``)
    and ``(e_n, None)`` with the NORMAL component for the Euler
    no-penetration wall. Backend arrays of shape (L,), no host sync.
    ``fields`` optionally supplies the ``(rho u, rho v, rho)`` arrays (ny, nx)
    to interpolate instead of the live state (the frozen cadence's pre-step
    snapshot); the wall velocity / normals are always the current ones.
    """

    if fields is None:
        rho = state.rho
        fields = (rho * state.u, rho * state.v, rho)
    u1, v1, rho1 = _interpolate_momentum(ib, state, *(f.reshape(-1) for f in fields))
    return _momentum_error(ib, state, u1, v1, rho1)


def apply_point_forces(ib: IBData, state: State2D, force_x, force_y) -> tuple:
    """Spread the per-point forces on the fluid and correct the velocities the
    way the IMM path does (``u += dt (S^T F)/rho``, thesis (2.27)), rebuild Q,
    record the point forces, and return the IMM-convention
    ``(cl, cd) = (sum F_y, sum F_x)`` as backend scalars."""

    cfg = state.config
    _ensure_spread(ib, state)
    state.u += cfg.dt * (ib.spread_t @ force_x).reshape(state.shape) / state.rho
    state.v += cfg.dt * (ib.spread_t @ force_y).reshape(state.shape) / state.rho
    update_conservative_variables(state)
    record_point_force(ib, state, force_x, force_y)
    return force_y.sum(), force_x.sum()


def _feedback_integral(ib: IBData, state: State2D):
    """The persistent (L, 2) feedback integral buffer (allocated zero on first use)."""

    ln = ib.points.shape[0]
    integral = ib.feedback_integral
    probe = state.u
    if integral is None or tuple(integral.shape) != (ln, 2) or type(integral) is not type(probe):
        integral = state.backend.zeros((ln, 2))
        ib.feedback_integral = integral
    return integral


def lagrangian_point_force(ib: IBData, state: State2D, model: str, e_x, e_y, w_dt: float) -> tuple:
    """The per-point force ON THE FLUID ``(F_x, F_y)`` (backend (L,)) of the
    ``"feedback"`` / ``"direct"`` model for the momentum error ``e`` (N-S:
    ``(e_x, e_y)``; Euler: ``(e_n, None)``, projected on the normals).

    feedback (A36): first the integral is advanced IN PLACE by ``w_dt * e``
    (alpha_BF is applied when the force is formed here), then
    ``F = (alpha_BF I + beta_BF e) ds_L``. direct (A37):
    ``F = scale * (-e)/dt`` with ``direct_force_scale`` (default
    ``gamma_BF h ds_L``). Both carry the arc length ``ds_L`` of the discrete
    force relation (2.21) ``f(x) = sum_k F(X_k) delta_d(x - X_k) ds_k``, so
    the models report their forces in the IMM units. ``w_dt`` is ``dt`` for
    the frozen cadence (one evaluation
    per step) and ``forcing_call_weight`` per call otherwise.
    """

    cfg = state.config
    dev = _bf_device_data(ib, state)
    if model == "feedback":
        integral = _feedback_integral(ib, state)
        cell_s = dev["cell_s"]
        if cfg.ns_flag == 1:
            integral[:, 0] += w_dt * e_x
            integral[:, 1] += w_dt * e_y
            force_x = (cfg.bf_alpha * integral[:, 0] + cfg.bf_beta * e_x) * cell_s
            force_y = (cfg.bf_alpha * integral[:, 1] + cfg.bf_beta * e_y) * cell_s
            return force_x, force_y
        integral[:, 0] += w_dt * e_x
        force_n = (cfg.bf_alpha * integral[:, 0] + cfg.bf_beta * e_x) * cell_s
    elif model == "direct":
        scale = direct_force_scale(ib, state)
        inv_dt = 1.0 / cfg.dt
        if cfg.ns_flag == 1:
            return scale * (-e_x) * inv_dt, scale * (-e_y) * inv_dt
        force_n = scale * (-e_x) * inv_dt
    else:
        raise ValueError(f"lagrangian_point_force: model {model!r} has no Lagrangian point force")
    return force_n * dev["normal_x"], force_n * dev["normal_y"]


def take_frozen_snapshot(ib: IBData, state: State2D) -> None:
    """Record the pre-step ``(rho u, rho v, rho)`` fields for the frozen cadence
    (persistent (3, ny, nx) backend buffer ``ib.frozen_snapshot``, written in
    place) and mark the step's frozen force as pending. Called by
    ``begin_step_force`` at the start of every eager step; harmless when
    called again before the first forcing call."""

    snap = ib.frozen_snapshot
    shape = (3,) + tuple(state.shape)
    if snap is None or tuple(snap.shape) != shape or type(snap) is not type(state.u):
        snap = state.backend.zeros(shape)
        ib.frozen_snapshot = snap
    rho = state.rho
    snap[0][...] = rho * state.u
    snap[1][...] = rho * state.v
    snap[2][...] = rho
    ib.frozen_pending = True


def _open_forcing_call(ib: IBData, state: State2D, model: str, cadence: str) -> None:
    """Count the forcing calls of the current step for the models whose per-step
    bookkeeping (frozen force, feedback integral) must be opened by
    ``begin_step_force``, and refuse calls that no step opened.

    A step produces at most ``stages`` (<= 6) forcing calls with
    ``coupled_flag=1`` and exactly one otherwise. More calls since the last
    ``begin_step_force`` mean the step body is being driven WITHOUT the eager
    solver's per-step hook: the ``CudaGraphStepper`` (its warm-up passes and
    replays never call ``apply_body_moving``; they would re-apply a stale
    frozen force and, for the feedback model, advance ``ib.feedback_integral``
    by the warm-up passes) or a manual forcing loop.
    Both are refused with a clear error instead of producing silently wrong
    results; run such models with ``use_cuda_graphs=False`` (the per-call
    "direct" and the penalisation models are stateless and graph-exact).
    """

    ib.forcing_calls += 1
    limit = 6 if getattr(state.config, "coupled_flag", 0) == 1 else 1
    if ib.forcing_calls > limit:
        raise RuntimeError(
            f"body_force_model={model!r} ({cadence} cadence): forcing call {ib.forcing_calls} of a step that "
            f"allows at most {limit} - no begin_step_force(ib, state) opened a new step. This happens under the "
            "CUDA-graph stepper (its warm-up passes / replays bypass the eager per-step hook) or in a manual "
            "forcing loop: run with use_cuda_graphs=False, or call ib.begin_step_force(ib, state) at the start of "
            "every step."
        )


def frozen_point_force(ib: IBData, state: State2D, model: str) -> tuple:
    """The step's frozen Lagrangian force: computed at the FIRST forcing call
    of the step from the pre-step snapshot of ``begin_step_force`` with the
    CURRENT geometry / wall velocity (order: body motion -> effect windows ->
    interpolated momentum error -> point force -> LDDRK step), stored in the
    persistent ``ib.frozen_force_x/y`` buffers and
    returned unchanged by every later call of the step. Feedback: the integral
    advances once per step by ``dt * e_pre``."""

    if ib.frozen_pending:
        snap = ib.frozen_snapshot
        u1, v1, rho1 = _interpolate_momentum(
            ib, state, snap[0].reshape(-1), snap[1].reshape(-1), snap[2].reshape(-1)
        )
        e_x, e_y = _momentum_error(ib, state, u1, v1, rho1)
        force_x, force_y = lagrangian_point_force(ib, state, model, e_x, e_y, float(state.config.dt))
        for name, value in (("frozen_force_x", force_x), ("frozen_force_y", force_y)):
            buf = getattr(ib, name)
            if buf is None or type(buf) is not type(value) or tuple(buf.shape) != tuple(value.shape):
                buf = state.backend.zeros_like(value)
                setattr(ib, name, buf)
            buf[...] = value
        ib.frozen_pending = False
    elif ib.frozen_force_x is None:
        raise RuntimeError(
            f"body_force_model={model!r} with the frozen cadence: no begin_step_force(ib, state) took the "
            "pre-step snapshot this step's force is evaluated from. Solver2D.step()/step_eager() open every "
            "step through apply_body_moving; a manual forcing loop must call ib.begin_step_force(ib, state) "
            "first (or set ib.bf_cadence = 'per_call')."
        )
    return ib.frozen_force_x, ib.frozen_force_y


def frozen_direct_gain(ib: IBData, state: State2D) -> float:
    """Smooth-mode gain of ONE application of the direct force: the fraction of
    a uniform momentum error ``e = 1`` that one call removes, ``c = mean_L (A @
    scale)_L`` with ``A = h^2 S S^T`` the IMM effect matrix (``ib.matrix``) and
    ``scale`` the per-point scale of ``direct_force_scale`` (``gamma h ds_L``:
    ``c = gamma h mean(A ds)``, 0.38 for Peskin's kernel, 0.35 for the
    smoothed flag-105 kernel, 0.65 for the hat kernel at dx/ds 0.95; the
    diagonal scaling gives ~2.7 gamma). Host float, one device sync; used once
    per run by the stability warning of the frozen cadence."""

    backend = state.backend
    a = np.asarray(backend.to_numpy(ib.matrix), dtype=float)
    scale = np.asarray(backend.to_numpy(direct_force_scale(ib, state)), dtype=float)
    return float((a @ scale).mean())


def _warn_frozen_direct_instability(ib: IBData, state: State2D) -> None:
    """Frozen + coupled direct forcing re-applies the SAME correction at every
    forcing call of a step (6 / 5 with the LDDRK alternation), so a smooth
    error is multiplied by ``1 - N c`` per step: ``|1 - 6 c| |1 - 5 c| >= 1``
    is linearly unstable. With gamma_BF = 1 that is the case for Peskin's
    kernel (c = 0.38: 1.14 per step pair; divergence at t ~ 1.25 on the
    96x96 dx 0.05 grid and by t = 2.5 on a 513x513 dx 0.04 grid), marginal
    for the smoothed kernel (c = 0.35: 0.87). The thesis reports BF1-2 at
    CFL 0.5 (Fig. 50, Table 13 stability "good"), so its runs cannot have
    been this combination: use ``coupled_flag=0`` (the same frozen force once
    per step, factor ``1 - c``), the smoothed kernel, ``gamma_BF <= 1/(6 c)``
    or the per-call cadence.
    Warns once per IBData, only for the frozen cadence with ``coupled_flag=1``."""

    if ib.frozen_warned:
        return
    ib.frozen_warned = True
    cfg = state.config
    if getattr(cfg, "coupled_flag", 0) != 1:
        return
    c = frozen_direct_gain(ib, state)
    if getattr(cfg, "lddrk_alternate", False):
        amp = abs(1.0 - 6.0 * c) * abs(1.0 - 5.0 * c)
        unit = "step pair"
    else:
        amp = abs(1.0 - cfg.lddrk_stages * c) ** 2
        unit = "step pair"
    if amp >= 1.0:
        warnings.warn(
            f"body_force_model='direct' with the frozen cadence and coupled_flag=1 re-applies the same "
            f"correction at every forcing call of a step; smooth-mode gain per application c = {c:.3f} "
            f"(gamma_BF={cfg.bf_gamma:g}, distri_flag={cfg.distri_flag}) gives an amplification of {amp:.2f} per {unit} "
            ">= 1: linearly unstable (expect divergence within a few hundred steps). Use coupled_flag=0 (the "
            "frozen force once per step), the smoothed kernel distri_flag=105, "
            f"bf_gamma <= {1.0 / (6.0 * c) * cfg.bf_gamma:.2f}, or ib.bf_cadence='per_call'.",
            RuntimeWarning,
            stacklevel=3,
        )


def _forcing_lagrangian_model(ib: IBData, state: State2D, model: str) -> tuple:
    """Shared body of ``forcing_feedback`` / ``forcing_direct``: the cadence
    dispatch, then the IMM-style spreading of the point force."""

    cfg = state.config
    cadence = bf_cadence(ib, cfg)
    if cadence == "frozen":
        _open_forcing_call(ib, state, model, cadence)
        if model == "direct" and not ib.frozen_warned:
            _warn_frozen_direct_instability(ib, state)
        force_x, force_y = frozen_point_force(ib, state, model)
    else:
        if model == "feedback":
            # stateful: the integral must not be advanced by calls no step opened
            _open_forcing_call(ib, state, model, cadence)
        e_x, e_y = interpolated_momentum_error(ib, state)
        force_x, force_y = lagrangian_point_force(ib, state, model, e_x, e_y, forcing_call_weight(cfg))
    return apply_point_forces(ib, state, force_x, force_y)


def forcing_feedback(ib: IBData, state: State2D) -> tuple:
    """BF1-1, Goldstein feedback forcing, thesis (A36)::

        F(X) = alpha_BF * int_0^t (rho V_fw - rho V_w) dt + beta_BF * (rho V_fw - rho V_w)

    (thesis (3.29): alpha_BF = -10, beta_BF = 0 - a negative alpha makes the
    integral term restoring). The integral is the persistent
    ``ib.feedback_integral`` (L, 2), advanced IN PLACE before the force is
    formed (``lagrangian_point_force``). The Lagrangian force that is spread
    is ``F(X_L) ds_L`` (thesis (2.21)); the IMM solution already carries the
    ds weight inside ``F_L``, so both models spread and report their forces
    in the same units. N-S: both components; Euler: the normal momentum error
    is integrated (column 0) and the force is projected on the normals.

    Cadence (``ib.bf_cadence``, see the section header): ``"frozen"``
    (default) = one evaluation per step from the pre-step snapshot (integral
    weight ``dt``), the same force applied at every forcing call of the step;
    ``"per_call"`` = re-evaluated at every call from the
    live state with the integral weight ``forcing_call_weight`` (``2 dt/11``
    for the 6/5 LDDRK alternation, exact over step pairs).

    CUDA graphs: the model is stateful across calls, so it needs the eager
    step (``use_cuda_graphs=False``): the graph stepper's warm-up passes and
    replays bypass ``begin_step_force`` and are refused by
    ``_open_forcing_call`` with a RuntimeError (before any capture starts)
    instead of leaking warm-up increments into the integral. Checkpoints:
    ``Solver2D.save_state`` does not know the integral;
    ``body_force_checkpoint_extras`` /
    ``restore_body_force_extras`` round-trip it through the ``extra`` dict.
    """

    return _forcing_lagrangian_model(ib, state, "feedback")


def direct_force_scale(ib: IBData, state: State2D):
    """Per-point scale of the "direct" model (backend (L,), cached in ``ib.dev``).

    ``ib.direct_scaling == "cell"`` (default): ``gamma_BF * h * ds_L``;
    ``"diagonal"``: ``gamma_BF / A_LL`` with ``A`` the (regularised) effect
    matrix ``ib.matrix`` already built for the IMM. See ``forcing_direct``.
    """

    dev = _bf_device_data(ib, state)
    scale = dev.get("direct_scale")
    if scale is None:
        cfg = state.config
        mode = ib.direct_scaling
        if mode == "cell":
            scale = cfg.bf_gamma * cfg.delta * dev["cell_s"]
        elif mode == "diagonal":
            scale = cfg.bf_gamma / ib.matrix.diagonal()
        else:
            raise ValueError(f"unsupported IBData.direct_scaling {mode!r}; choices: {DIRECT_SCALINGS}")
        dev["direct_scale"] = scale
    return scale


def forcing_direct(ib: IBData, state: State2D) -> tuple:
    """BF1-2, direct ("differential") forcing, thesis (A37)::

        F(X) = gamma_BF * (rho V_w - rho V_fw) / dt            (thesis (3.29): gamma_BF = 1)

    i.e. the IMM right-hand side ``RHS_L = (rho V_w - rho V_fw)_L/dt`` of
    ``get_ns_du_dt``/``get_normal_du_dt`` WITHOUT the influence-matrix solve.
    (A37) carries an implicit length: ``F(X)`` is a force per unit arc length
    and ``RHS`` a momentum density per time, so a scale of dimension length
    times the ds_L of (2.21) is needed before spreading. Two normalisations
    (``ib.direct_scaling``, module default ``DEFAULT_DIRECT_SCALING``):

    * ``"cell"`` (default): ``F_L = gamma_BF * h * ds_L * RHS_L`` - the grid
      spacing h as the implicit length times the Lagrangian cell length ds_L
      of (2.21); the normalisation the thesis's gamma_BF = 1 and Fig. 50 /
      Table 13 results belong to.
    * ``"diagonal"``: ``F_L = gamma_BF * RHS_L / A_LL`` - the Jacobi (diagonal)
      approximation of the IMM system ``A F = RHS``.

    Relation between the two: ``A_LL = h^2 sum_x delta_L^2 = (sum_i phi_i^2)^2
    / h^2`` (``sum_i phi^2 = 3/8`` exactly for Peskin's 4-point kernel,
    distri_flag=5, ~0.33 for the smoothed flag-105 kernel), so the diagonal
    form equals the "cell" form times ``h/(ds (sum phi^2)^2)`` ~ 7-9 at
    dx/ds = 0.95. Against the IMM: a smooth (uniform) RHS is solved by the
    row sum ``sum_M A_LM ~ (sum phi^2)/(h ds)``, i.e. ``F_IMM ~ RHS h ds /
    (sum phi^2)``; the "cell" direct force is therefore ``(sum phi^2) ~ 0.33-
    0.375`` of the IMM smooth-mode force (an under-relaxed correction, stable
    at gamma_BF = 1), whereas the diagonal form is ``h/(ds sum phi^2) ~ 2.5-3``
    TIMES the IMM force: an over-correction whose smooth-mode amplification
    ``|1 - 2.7|`` exceeds one, unstable under repeated application unless
    gamma_BF <~ 0.7 (measured on the tiny test grid, see
    tests/test_thesis_bf_models.py). N-S: both components; Euler: the normal
    RHS projected on the normals (a combination the thesis does not use).

    Cadence (``ib.bf_cadence``, see the section header): ``"frozen"``
    (default) = one evaluation per step from the pre-step snapshot re-applied
    at every forcing call of the step - the cadence that sets the thesis's
    BF1-2 wall-error level (~100x the IMM's in Fig. 50; 7e-3..1e-2 on the
    96x96 Re 40 grid, inside the Fig. 50(a) band, while the per-call form
    gives 1e-3..2e-3); ``"per_call"``
    = re-evaluated from the live state at every call (stateless, graph-exact).
    The frozen cadence needs the eager step (``use_cuda_graphs=False``; the
    graph stepper is refused by ``_open_forcing_call``). STABILITY of the
    frozen cadence with ``coupled_flag=1``: the same correction is applied
    ``stages`` times per step, so a smooth error is multiplied by ``1 - N c``
    with ``c = frozen_direct_gain`` (0.38 Peskin, 0.35 smoothed kernel at
    gamma_BF = 1): Peskin's kernel diverges (1.14 per step pair), the
    smoothed kernel is marginal (0.87); ``_warn_frozen_direct_instability``
    warns once when the amplification is >= 1. ``coupled_flag=0`` applies the
    frozen force once per step (factor ``1 - c``) and is stable for every
    kernel at gamma_BF = 1 - the configuration that reproduces the thesis's
    BF1-2 band with Peskin's kernel.
    """

    return _forcing_lagrangian_model(ib, state, "direct")


def _penalization_data(ib: IBData, state: State2D) -> dict:
    """Interior mask chi (thesis (A39)) and its cell-area weights for the
    penalisation model, built on the host from the Lagrangian polygon(s)
    (``solid_damping.interior_mask_field``) and cached in ``ib.dev`` (cleared
    by body motion, so a moved body rebuilds its mask at the next call)."""

    dev = _bf_device_data(ib, state)
    if "penal_mask" not in dev:
        cfg = state.config
        if not bool(getattr(cfg, "shape_closed", True)):
            raise ValueError(
                "body_force_model='penalization' needs a closed body (config.shape_closed=True): an open "
                "Lagrangian polyline such as the zero-thickness flat plate has no interior to penalise"
            )
        from .solid_damping import interior_mask_field

        mask = interior_mask_field(state, ib.points, ib.points_per_body)
        if not bool(mask.any()):
            raise ValueError(
                "body_force_model='penalization': no mesh node lies inside the body polygon "
                "(body thinner than one cell, or an open shape); the volume penalisation has nothing to act on"
            )
        backend = state.backend
        dxs = np.asarray(backend.to_numpy(state.mesh.delta_x), dtype=float)
        dys = np.asarray(backend.to_numpy(state.mesh.delta_y), dtype=float)
        area = np.where(mask, np.outer(dys, dxs), 0.0)
        dev["penal_mask"] = backend.asarray(mask.astype(np.float64))
        dev["penal_area"] = backend.asarray(area)
    return dev


def penalization_mask(ib: IBData, state: State2D):
    """The float (ny, nx) mask chi of the penalisation model (1 inside the body)."""

    return _penalization_data(ib, state)["penal_mask"]


def penalization_factor(ib: IBData, config) -> float:
    """Relaxation fraction of ONE forcing call of the penalisation model.

    The relaxation ratio of a call is ``w/mu_BF`` with ``w =
    forcing_call_weight(config)`` the time the call carries (``dt`` uncoupled,
    ``2 dt/11`` for the coupled 6/5 alternation), so the ``stages`` calls of a
    coupled step integrate to the ``exp(-dt/mu)`` per step of the thesis
    relaxation (exactly over every step pair; applying ``dt/mu`` at EVERY call
    would give ``exp(-6 dt/mu)`` per coupled step, i.e. redefine mu_BF as
    mu/5.5). Schemes
    (``ib.penalization_scheme``): ``"exponential"`` = ``1 - exp(-w/mu)``, the
    exact integrating factor of the split relaxation ODE over ``w``
    (unconditionally stable); ``"explicit"`` = the literal Euler increment
    ``w/mu`` of (A38) (diverges for ``w/mu > 2``: uncoupled, dt/mu > 2 i.e.
    every mesh coarser than dx ~ 0.024 at CFL 0.5, Ma 0.2, mu 0.005; coupled
    with the 6/5 alternation, dt/mu > 11, so the thesis's dx 0.04 / CFL 0.5
    point (dt/mu = 3.33) is stable in both schemes).
    """

    ratio = forcing_call_weight(config) / config.bf_mu
    scheme = ib.penalization_scheme
    if scheme == "exponential":
        return 1.0 - math.exp(-ratio)
    if scheme == "explicit":
        return ratio
    raise ValueError(f"unsupported IBData.penalization_scheme {scheme!r}; choices: {PENALIZATION_SCHEMES}")


def forcing_penalization(ib: IBData, state: State2D) -> tuple:
    """BF3, volume penalisation, thesis (A38)-(A39)::

        f(x) = chi(x) (rho V_w - rho V_fw) / mu_BF,   chi = 1 inside the body   (mu_BF = 0.005, (3.29))

    Grid based, no Lagrangian solve: on the interior mask the momentum is
    relaxed towards the rigid-body velocity ``U_w`` (mean of ``ib.surf_uvw``).
    Written in velocity form, ``u += fac (U_w - u)`` on the mask, ``v``
    likewise, then ``update_conservative_variables``, with
    ``fac = penalization_factor``: the relaxation of one forcing call carries
    the call's time weight, so a coupled step (``stages`` calls) relaxes the
    interior by ``exp(-dt/mu)`` like the thesis source term (exactly over step
    pairs; per step 12/11 resp. 10/11 of ``dt/mu`` in the exponent on 6- resp.
    5-stage steps), an uncoupled step by the same ``exp(-dt/mu)`` in one call.

    Source-term form: (A38) for a body at rest, ``S2 -= (0 - Q2) / mu_BF`` on
    the interior cells (1/mu_BF = 200 for the thesis's mu 0.005), added as a
    SOURCE TERM in every LDDRK stage, is integrated by the time scheme
    together with the fluid over exactly one ``dt`` per step. Its stability is
    the LDDRK real-axis limit: the 6/5-stage pair's two-step amplification for
    a pure decay is below one only for ``dt/mu <~ 3.3`` (computed from the
    scheme coefficients; 3.69 / 3.28 for the 5- / 6-stage members), which at
    dx 0.04, Ma 0.2, mu 0.005 is exactly CFL 0.5 - the thesis's statement
    that (3.29) "allows a maximum CFL of 0.5". The split-step exponential
    form used here has no such limit; the steady wall-condition error (the
    thesis's Fig. 50 metric) is set by the mask geometry in both forms. The
    ``solid_damping`` module is the same relaxation with a smooth ramp and a
    margin; both can be on at once (the damping's force is then reported
    separately as cl_damp/cd_damp).

    Force report: ``(cl, cd)`` = the force ON THE FLUID applied by this call
    per unit time, ``sum_mask rho * (fac (U_w - u)) / dt * dA`` (``dA`` the
    local cell area, ``h^2`` inside the uniform block). ``Solver2D`` sums the
    calls of a step, so the reported value is the STEP-MEAN applied force
    (total interior momentum change of the step over ``dt``), then applies
    the usual ``-(...) 2/Ma^2``. The source-term form suggests another
    estimator: the INSTANTANEOUS density integral ``-int chi rho u/mu dA`` of
    the LAST source evaluation of the step (a force reset at every
    evaluation), not a sum over calls. The two estimators coincide
    for ``dt << mu`` in a steady state (interior momentum constant: the
    momentum removed per step equals the instantaneous relaxation rate times
    ``dt``) and in the time mean of a statistically steady flow; during
    transients they differ. No Lagrangian point forces exist, so
    ``last_force_*``/``step_force_*`` are left untouched. Raises for an open
    shape (``shape_closed=False``: the zero-thickness plate has no interior)
    or an empty mask. Stateless across calls and graph-safe (the mask is
    host-built once and cached; pure tensor ops afterwards; ``fac`` is a
    Python constant).
    """

    cfg = state.config
    dev = _penalization_data(ib, state)
    mask = dev["penal_mask"]
    area = dev["penal_area"]
    fac = penalization_factor(ib, cfg)
    du = (mask * fac) * (dev["body_u"] - state.u)
    dv = (mask * fac) * (dev["body_v"] - state.v)
    state.u += du
    state.v += dv
    update_conservative_variables(state)
    inv_dt = 1.0 / cfg.dt
    rho = state.rho
    cd = (rho * du * area).sum() * inv_dt
    cl = (rho * dv * area).sum() * inv_dt
    return cl, cd


# -- checkpoint helpers (the solver's save_state/load_state do not know the
#    model state; these make a bit-exact resume of the feedback model a
#    two-liner for the run scripts: ``solver.save_state(path, extra=
#    body_force_checkpoint_extras(solver.ib, solver.state))`` and
#    ``restore_body_force_extras(solver.ib, solver.state, solver.load_state(path))``).

FEEDBACK_INTEGRAL_CHECKPOINT_KEY = "ib_feedback_integral"


def body_force_checkpoint_extras(ib: IBData, state: State2D) -> dict:
    """Extra checkpoint entries of the body-force models (host arrays for
    ``Solver2D.save_state(extra=...)``): the (L, 2) feedback integral when it
    exists. The frozen cadence needs nothing else: at a step boundary its
    snapshot is retaken from the restored fields by the next
    ``begin_step_force`` and the force recomputed at the first call."""

    if ib is None or ib.feedback_integral is None:
        return {}
    return {FEEDBACK_INTEGRAL_CHECKPOINT_KEY: np.array(state.backend.to_numpy(ib.feedback_integral), dtype=float)}


def restore_body_force_extras(ib: IBData, state: State2D, extras: dict) -> bool:
    """Restore the entries written by ``body_force_checkpoint_extras`` from the
    dict ``Solver2D.load_state`` returns; True when the integral was restored
    (written in place into an existing buffer of matching shape)."""

    if ib is None or not extras or FEEDBACK_INTEGRAL_CHECKPOINT_KEY not in extras:
        return False
    arr = np.asarray(extras[FEEDBACK_INTEGRAL_CHECKPOINT_KEY], dtype=float)
    if arr.shape != (ib.points.shape[0], 2):
        raise ValueError(
            f"{FEEDBACK_INTEGRAL_CHECKPOINT_KEY} has shape {arr.shape}, the body has {ib.points.shape[0]} points"
        )
    integral = _feedback_integral(ib, state)
    integral[...] = state.backend.asarray(arr)
    return True


def forcing_solver_model(ib: IBData, state: State2D, model: str) -> tuple:
    """Dispatch of the non-IMM body-force models (see ``forcing_solver``)."""

    if model == "feedback":
        return forcing_feedback(ib, state)
    if model == "direct":
        return forcing_direct(ib, state)
    if model == "penalization":
        return forcing_penalization(ib, state)
    raise ValueError(f"unsupported body_force_model {model!r}; choices: {BODY_FORCE_MODELS}")


def forcing_solver(ib: IBData, state: State2D) -> tuple:
    """One forcing call: the body-force model of ``state.config.body_force_model``.

    ``"imm"`` (default) is the influence-matrix path below (N-S: ``forcing_
    solver_ns``); ``"feedback"`` /
    ``"direct"`` / ``"penalization"`` go to ``forcing_solver_model``. Every
    caller (post-step in ``Solver2D``, in-stage with ``coupled_flag=1`` in
    ``lddrk_step_2d``, the CUDA-graph body) passes through here, so all models
    see the same cadence. Returns ``(cl, cd)`` backend scalars: the summed
    force on the fluid, IMM sign convention.
    """

    cfg = state.config
    model = getattr(cfg, "body_force_model", "imm")
    if model != "imm":
        return forcing_solver_model(ib, state, model)
    if cfg.ns_flag == 1:
        return forcing_solver_ns(ib, state)
    normal_du = get_normal_du_dt(ib, state)
    normal_force = _solve_effect(ib, state, normal_du)
    _ensure_spread(ib, state)
    dev = _device_geometry(ib, state)
    normal_x = dev["normal_x"]
    normal_y = dev["normal_y"]
    force_x = normal_force * normal_x
    force_y = normal_force * normal_y
    spread_x = (ib.spread_t @ force_x).reshape(state.shape)
    spread_y = (ib.spread_t @ force_y).reshape(state.shape)
    state.u += cfg.dt * spread_x / state.rho
    state.v += cfg.dt * spread_y / state.rho
    update_conservative_variables(state)
    # Per-point Lagrangian force on the fluid (last call + step accumulation).
    record_point_force(ib, state, force_x, force_y)
    # Backend scalars (0-d): no per-step device sync.
    cd = force_x.sum()
    cl = force_y.sum()
    return cl, cd
