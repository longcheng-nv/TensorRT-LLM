"""High-order selective filtering of the conservative variables for the strict 2D path.

Background filter: one pass per direction (x, then y) of ``Q -= sigma * D(Q)``
on the region inside the frozen ``na`` rim. ``D`` is an explicit centred
filter of 7, 9 or 11 points (``filter_stencil_flag`` 1 / 2 / 3) whose width
shrinks towards the line ends (11 -> 9 -> 7 points); the three end points of
every line use non-centred stencils (``F03``/``F15``/``F24`` and their mirror
images ``F30``/``F51``/``F42``). With ``filter_metric_consistent`` the filter
acts on ``Q/J`` and the increment is scaled back by ``J``; the strength
``sigma`` follows :func:`filter_sigma_value`. The optional adaptive
discontinuity-capturing filter (``dc_filter.py``) follows the two passes.
"""

from __future__ import annotations

import numpy as np

from ..backend import infer_backend
from .dc_filter import apply_dc_filter_xy
from .fluxes import update_fluxes, update_conservative_variables, update_primitive_variables
from .state import State2D

F03 = np.array([0.320882352941, -0.465, 0.179117647059, -0.035])
F30 = np.array([-0.035, 0.179117647059, -0.465, 0.320882352941])
F15 = np.array([-0.085777408970, 0.277628171524, -0.356848072173, 0.223119093072, -0.057347064865, -0.000747264596, -0.000027453993])
F24 = np.array([0.032649010764, -0.143339502575, 0.273321177980, -0.294622121167, 0.186711738069, -0.062038376258, 0.007318073189])
F42 = np.array([0.007318073189, -0.062038376258, 0.186711738069, -0.294622121167, 0.273321177980, -0.143339502575, 0.032649010764])
F51 = np.array([-0.000027453993, -0.000747264596, -0.057347064865, 0.223119093072, -0.356848072173, 0.277628171524, -0.085777408970])
F33 = np.array([-0.0238530481912, 0.1063035787698, -0.2261469518087, 0.2873928424602, -0.2261469518087, 0.1063035787698, -0.0238530481912])
F44 = np.array([0.008228661760, -0.04521111936, 0.120007591680, -0.204788880640, 0.243527493120, -0.204788880640, 0.120007591680, -0.04521111936, 0.008228661760])
F55 = np.array([-0.002999540835, 0.018721609157, -0.059227575576, 0.123755948787, -0.187772883589, 0.215044884112, -0.187772883589, 0.123755948787, -0.059227575576, 0.018721609157, -0.002999540835])
FILTER_NPX = 7
FILTER_NPY = 8


def revise_conservative_variables(state: State2D) -> None:
    """Rebuild the conservative variables ``Q`` from the current primitive variables."""

    update_conservative_variables(state)


def basic_filter(line: np.ndarray, stencil_flag: int) -> np.ndarray:
    """Filter increment ``D(line)`` of a whole 1-D line (point-by-point reference loop).

    Both line ends are domain boundaries: the three end points on each side
    use the non-centred stencils and the interior the centred stencil of
    ``stencil_flag`` (1 / 2 / 3 = 7 / 9 / 11 points; the 9- and 11-point
    stencils narrow step by step to 7 points next to the end stencils).
    """

    n = line.shape[0]
    if n < 11:
        raise ValueError("filter line is too short for the high-order filter")
    out = np.zeros_like(line)
    for i in range(n):
        if i == 0:
            out[i] = np.dot(F03, line[i : i + 4])
        elif i == 1:
            out[i] = np.dot(F15, line[i - 1 : i + 6])
        elif i == 2:
            out[i] = np.dot(F24, line[i - 2 : i + 5])
        elif i == n - 3:
            out[i] = np.dot(F42, line[i - 4 : i + 3])
        elif i == n - 2:
            out[i] = np.dot(F51, line[i - 5 : i + 2])
        elif i == n - 1:
            out[i] = np.dot(F30, line[i - 3 : i + 1])
        elif stencil_flag == 1:
            out[i] = np.dot(F33, line[i - 3 : i + 4])
        elif stencil_flag == 2:
            if i in {3, n - 4}:
                out[i] = np.dot(F33, line[i - 3 : i + 4])
            else:
                out[i] = np.dot(F44, line[i - 4 : i + 5])
        else:
            if i in {3, n - 4}:
                out[i] = np.dot(F33, line[i - 3 : i + 4])
            elif i in {4, n - 5}:
                out[i] = np.dot(F44, line[i - 4 : i + 5])
            else:
                out[i] = np.dot(F55, line[i - 5 : i + 6])
    return out


def basic_filter_axis(field: np.ndarray, stencil_flag: int, axis: int) -> np.ndarray:
    """Vectorized equivalent of applying :func:`basic_filter` along one array axis."""

    moved = np.moveaxis(field, axis, -1)
    out = np.zeros_like(moved)
    n = moved.shape[-1]
    if n < 11:
        raise ValueError("filter line is too short for the high-order filter")

    out[..., 0] = sum(coeff * moved[..., j] for j, coeff in enumerate(F03))
    out[..., 1] = sum(coeff * moved[..., j] for j, coeff in enumerate(F15))
    out[..., 2] = sum(coeff * moved[..., j] for j, coeff in enumerate(F24))
    out[..., n - 3] = sum(coeff * moved[..., n - 7 + j] for j, coeff in enumerate(F42))
    out[..., n - 2] = sum(coeff * moved[..., n - 7 + j] for j, coeff in enumerate(F51))
    out[..., n - 1] = sum(coeff * moved[..., n - 4 + j] for j, coeff in enumerate(F30))

    if stencil_flag == 1:
        out[..., 3 : n - 3] = sum(coeff * moved[..., j : n - 6 + j] for j, coeff in enumerate(F33))
    elif stencil_flag == 2:
        out[..., 3] = sum(coeff * moved[..., j] for j, coeff in enumerate(F33))
        out[..., n - 4] = sum(coeff * moved[..., n - 7 + j] for j, coeff in enumerate(F33))
        out[..., 4 : n - 4] = sum(coeff * moved[..., j : n - 8 + j] for j, coeff in enumerate(F44))
    else:
        out[..., 3] = sum(coeff * moved[..., j] for j, coeff in enumerate(F33))
        out[..., n - 4] = sum(coeff * moved[..., n - 7 + j] for j, coeff in enumerate(F33))
        out[..., 4] = sum(coeff * moved[..., j] for j, coeff in enumerate(F44))
        out[..., n - 5] = sum(coeff * moved[..., n - 9 + j] for j, coeff in enumerate(F44))
        out[..., 5 : n - 5] = sum(coeff * moved[..., j : n - 10 + j] for j, coeff in enumerate(F55))
    return np.moveaxis(out, -1, axis)


def basic_filter_ranged(line: np.ndarray, stencil_flag: int, m1: int, m2: int, n1: int, n2: int) -> np.ndarray:
    """Filter increment over the inclusive index range ``m1..m2`` of a line stored over ``n1..n2``.

    Indices are integer labels: ``line[k]`` holds index ``n1 + k``. A range
    end that coincides with the stored end (``m1 == n1`` / ``m2 == n2``) is a
    domain boundary and gets the non-centred end stencils; otherwise the
    stored points beyond the range act as ghost cells and the centred stencil
    runs up to that end of the range.
    """

    out = np.zeros(m2 - m1 + 1, dtype=line.dtype)

    def f(index: int) -> float:
        return float(line[index - n1])

    def dot(index: int, coeffs: np.ndarray, first_offset: int) -> float:
        return float(sum(coeff * f(index + first_offset + j) for j, coeff in enumerate(coeffs)))

    for pos, i in enumerate(range(m1, m2 + 1)):
        if m1 == n1 and m2 == n2:
            out[pos] = _basic_filter_full_index(i, m1, m2, stencil_flag, dot)
        elif m1 != n1 and m2 == n2:
            out[pos] = _basic_filter_right_boundary_index(i, m1, m2, stencil_flag, dot)
        elif m1 == n1 and m2 != n2:
            out[pos] = _basic_filter_left_boundary_index(i, m1, m2, stencil_flag, dot)
        else:
            out[pos] = _basic_filter_center_index(i, stencil_flag, dot)
    return out


def _basic_filter_full_index(i: int, m1: int, m2: int, stencil_flag: int, dot) -> float:
    if i == m1:
        return dot(i, F03, 0)
    if i == m1 + 1:
        return dot(i, F15, -1)
    if i == m1 + 2:
        return dot(i, F24, -2)
    if i == m2 - 2:
        return dot(i, F42, -4)
    if i == m2 - 1:
        return dot(i, F51, -5)
    if i == m2:
        return dot(i, F30, -3)
    if stencil_flag == 1:
        return dot(i, F33, -3)
    if stencil_flag == 2:
        if i in {m1 + 3, m2 - 3}:
            return dot(i, F33, -3)
        return dot(i, F44, -4)
    if i in {m1 + 3, m2 - 3}:
        return dot(i, F33, -3)
    if i in {m1 + 4, m2 - 4}:
        return dot(i, F44, -4)
    return dot(i, F55, -5)


def _basic_filter_right_boundary_index(i: int, m1: int, m2: int, stencil_flag: int, dot) -> float:
    if stencil_flag == 1:
        if i == m2 - 2:
            return dot(i, F42, -4)
        if i == m2 - 1:
            return dot(i, F51, -5)
        if i == m2:
            return dot(i, F30, -3)
        return dot(i, F33, -3)
    if stencil_flag == 2:
        if i == m2 - 3:
            return dot(i, F33, -3)
        if i == m2 - 2:
            return dot(i, F42, -4)
        if i == m2 - 1:
            return dot(i, F51, -5)
        if i == m2:
            return dot(i, F30, -3)
        return dot(i, F44, -4)
    if i == m2 - 4:
        return dot(i, F44, -4)
    if i == m2 - 3:
        return dot(i, F33, -3)
    if i == m2 - 2:
        return dot(i, F42, -4)
    if i == m2 - 1:
        return dot(i, F51, -5)
    if i == m2:
        return dot(i, F30, -3)
    return dot(i, F55, -5)


def _basic_filter_left_boundary_index(i: int, m1: int, m2: int, stencil_flag: int, dot) -> float:
    if i == m1:
        return dot(i, F03, 0)
    if i == m1 + 1:
        return dot(i, F15, -1)
    if i == m1 + 2:
        return dot(i, F24, -2)
    if stencil_flag == 1:
        return dot(i, F33, -3)
    if stencil_flag == 2:
        if i == m1 + 3:
            return dot(i, F33, -3)
        return dot(i, F44, -4)
    if i == m1 + 3:
        return dot(i, F33, -3)
    if i == m1 + 4:
        return dot(i, F44, -4)
    return dot(i, F55, -5)


def _basic_filter_center_index(i: int, stencil_flag: int, dot) -> float:
    if stencil_flag == 1:
        return dot(i, F33, -3)
    if stencil_flag == 2:
        return dot(i, F44, -4)
    return dot(i, F55, -5)


def basic_filter_axis_blocked(field: np.ndarray, stencil_flag: int, axis: int, parts: int, na: int) -> np.ndarray:
    """Filter increment along ``axis`` computed as ``parts`` virtual sub-blocks with ghost cells.

    Each sub-block is handled like a block of a domain decomposition with
    ``na`` ghost cells: its edges inside the domain read the neighbouring
    values and use the centred stencil, and only the two domain ends get the
    end stencils. ``parts=1`` treats the whole line as one block.
    """

    backend = infer_backend(field)
    moved = backend.moveaxis(field, axis, -1)
    out = backend.zeros_like(moved)
    n_total = moved.shape[-1]
    for start, stop in _filter_chunks(n_total, parts, na, stencil_flag):
        local_n = stop - start
        n1 = 1 if start == 0 else -(na - 1)
        n2 = local_n if stop == n_total else local_n + na
        _apply_filter_chunk(moved, out, start, local_n, n1, n2, stencil_flag, backend)
    return backend.moveaxis(out, -1, axis)


def _apply_filter_chunk(moved: np.ndarray, out: np.ndarray, start: int, local_n: int, n1: int, n2: int, stencil_flag: int, backend) -> None:
    full_left = n1 == 1
    full_right = n2 == local_n

    def apply_range(first: int, last: int, coeffs: np.ndarray, first_offset: int) -> None:
        if first > last:
            return
        dest = slice(start + first - 1, start + last)
        acc = backend.zeros_like(moved[..., dest])
        for j, coeff in enumerate(coeffs):
            src = slice(start + first + first_offset + j - 1, start + last + first_offset + j)
            acc += float(coeff) * moved[..., src]
        out[..., dest] = acc

    def apply_one(index: int, coeffs: np.ndarray, first_offset: int) -> None:
        if 1 <= index <= local_n:
            apply_range(index, index, coeffs, first_offset)

    if stencil_flag == 1:
        default_coeffs, default_offset = F33, -3
        left_specials = ((1, F03, 0), (2, F15, -1), (3, F24, -2)) if full_left else ()
        right_specials = ((local_n - 2, F42, -4), (local_n - 1, F51, -5), (local_n, F30, -3)) if full_right else ()
        default_start = 4 if full_left else 1
        default_stop = local_n - 3 if full_right else local_n
    elif stencil_flag == 2:
        default_coeffs, default_offset = F44, -4
        left_specials = ((1, F03, 0), (2, F15, -1), (3, F24, -2), (4, F33, -3)) if full_left else ()
        right_specials = ((local_n - 3, F33, -3), (local_n - 2, F42, -4), (local_n - 1, F51, -5), (local_n, F30, -3)) if full_right else ()
        default_start = 5 if full_left else 1
        default_stop = local_n - 4 if full_right else local_n
    else:
        default_coeffs, default_offset = F55, -5
        left_specials = ((1, F03, 0), (2, F15, -1), (3, F24, -2), (4, F33, -3), (5, F44, -4)) if full_left else ()
        right_specials = ((local_n - 4, F44, -4), (local_n - 3, F33, -3), (local_n - 2, F42, -4), (local_n - 1, F51, -5), (local_n, F30, -3)) if full_right else ()
        default_start = 6 if full_left else 1
        default_stop = local_n - 5 if full_right else local_n

    apply_range(default_start, default_stop, default_coeffs, default_offset)
    for index, coeffs, first_offset in (*left_specials, *right_specials):
        apply_one(index, coeffs, first_offset)


def _filter_chunks(n_total: int, parts: int, na: int, stencil_flag: int) -> list[tuple[int, int]]:
    min_len = {1: 7, 2: 11, 3: 13}[stencil_flag]
    parts = max(1, min(parts, n_total // max(min_len, 2 * na + 3)))
    if parts <= 1:
        return [(0, n_total)]
    edges = np.linspace(0, n_total, parts + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(parts) if edges[i + 1] > edges[i]]


def filter_sigma_value(cfg, time: float) -> float:
    """Filter damping schedule sigma_d(t).

    ``t <= filter_start_time`` (T0): ``filter_sigma``. Afterwards,
    ``filter_schedule="ramp"`` gives
    ``max(filter_sigma_floor, filter_sigma*exp(-((T0-t)/T0)^2))``, a smooth
    decay from ``filter_sigma`` towards the floor, and
    ``filter_schedule="step"`` gives the floor ``filter_sigma_floor``
    directly. The schedule is a deterministic function of ``t``.
    """

    if time <= cfg.filter_start_time:
        return cfg.filter_sigma
    floor = getattr(cfg, "filter_sigma_floor", 0.3)
    if getattr(cfg, "filter_schedule", "ramp") == "step":
        return floor
    return max(
        floor, cfg.filter_sigma * np.exp(-((cfg.filter_start_time - time) / cfg.filter_start_time) ** 2)
    )


def filter_conservative(state: State2D, time: float, axis: int, sigma=None) -> None:
    """One background-filter pass along ``axis`` (0 = x, 1 = y) on all conservative variables.

    Applies ``Q -= sigma * D(Q)`` on the region inside the frozen ``na`` rim
    (``D`` of ``Q/J``, scaled back by ``J``, in the metric-consistent form)
    and then rebuilds the primitives and fluxes. ``sigma`` optionally
    overrides the time-scheduled damping strength; the CUDA-graph stepper
    passes a 0-d device tensor here so the captured graph reads the per-step
    value from a buffer instead of a baked constant.
    """

    cfg = state.config
    if sigma is None:
        sigma = filter_sigma_value(cfg, time)
    y_slice = slice(cfg.na, cfg.ny - cfg.na)
    x_slice = slice(cfg.na, cfg.nx - cfg.na)
    if axis == 0:
        array_axis = -1
    elif axis == 1:
        array_axis = -2
    else:
        raise ValueError("axis must be 0 for x-filter or 1 for y-filter")
    # Metric-consistent form (``filter_metric_consistent``). Filtering the
    # Jacobian-weighted Q = J*U directly turns every kink of J (block
    # junctions, PML entrance, smoothing anchors) into a permanent spurious
    # source (a uniform stream is not a fixed point: 3e-4 in p on an abrupt
    # 1.02 stretch). Filtering U = Q/J and scaling the increment back by J
    # preserves any uniform state exactly and is bit-identical to the J*Q
    # form on uniform meshes (J == 1, exact division/multiplication).
    metric = getattr(cfg, "filter_metric_consistent", True) and not _unit_metrics(state)
    source = state.q_stack / state.mesh.jacobian if metric else state.q_stack
    # Filter the stacked conservative tensor (5, ny, nx) so one pass covers
    # all five variables; the per-variable arithmetic equals filtering each
    # variable on its own (negative array axes select the x/y lines).
    delta = basic_filter_axis_blocked(source, cfg.filter_stencil_flag, axis=array_axis, parts=1, na=cfg.na)
    if metric:
        delta = delta * state.mesh.jacobian
    state.q_stack[:, y_slice, x_slice] -= sigma * delta[:, y_slice, x_slice]
    update_primitive_variables(state)
    update_fluxes(state)


def _unit_metrics(state: State2D) -> bool:
    """True when the mesh Jacobian is identically one (filter forms coincide)."""

    ws = state.workspace
    cached = getattr(ws, "unit_metrics", None) if ws is not None else None
    if cached is None:
        jac = state.mesh.jacobian
        cached = bool((jac == 1.0).all())
        if ws is not None:
            ws.unit_metrics = cached
    return cached


def maybe_filter_after_step(state: State2D, iteration: int, time: float) -> None:
    """Post-step background filter when ``filter_enabled`` and ``iteration`` is a multiple of ``filter_interval``.

    ``Q`` is rebuilt from the primitives first, then the x/y passes (and the
    optional discontinuity-capturing filter) run via :func:`apply_filter_xy`.
    """

    cfg = state.config
    if not cfg.filter_enabled:
        return
    if iteration % cfg.filter_interval != 0:
        return
    revise_conservative_variables(state)
    apply_filter_xy(state, time)


def maybe_filter_inside_stage(state: State2D, time: float, sigma=None) -> None:
    """In-stage background filter of the LDDRK stage loop (``filter_enabled`` and ``coupled_filter_enabled``)."""

    cfg = state.config
    if not (cfg.filter_enabled and cfg.coupled_filter_enabled):
        return
    apply_filter_xy(state, time, sigma=sigma)


def apply_filter_xy(state: State2D, time: float, sigma=None) -> None:
    filter_conservative(state, time, axis=0, sigma=sigma)
    filter_conservative(state, time, axis=1, sigma=sigma)
    # Thesis 3.2.3 (Table 5 step b): the adaptive discontinuity-capturing
    # filter follows the two background passes -- post-step and in the
    # coupled in-stage filter alike -- when dc_filter_flag == 1. Opt-in; the
    # default path is untouched.
    if state.config.dc_filter_flag == 1:
        apply_dc_filter_xy(state)
