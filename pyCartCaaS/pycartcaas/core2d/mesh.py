"""Meshes and coordinate metrics of the strict 2D (Core2D) solver path.

The module builds the uniform Cartesian mesh, the segmented geometric ("stretched")
mesh with its optional smoothing bases, the block-stretched axis with a constant-spacing
PML and the analytic quartic stretched axis of thesis 3.2.2 ((3.1)-(3.5)), together with
their metrics ``jacobian``, ``xi_x`` and ``eta_y``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from ..backend import Backend
from .config import CaseConfig2D
from ..stencil import drp7


@dataclass(frozen=True)
class MeshSize2D:
    n1: int
    n2: int
    n3: int
    start_end: np.ndarray
    cut_points: np.ndarray
    delta_xyz: float


@dataclass(frozen=True)
class Mesh2D:
    """Single-rank 2D mesh and coordinate metrics.

    Holds the one-dimensional node coordinates ``x``/``y`` and spacings
    ``delta_x``/``delta_y``, the one-dimensional metric terms
    ``xi_x = dxi/dx`` and ``eta_y = deta/dy`` and the Jacobian ``jacobian``
    (shape ``(ny, nx)``). The fields are explicit even for the uniform
    Cartesian default.
    """

    x: np.ndarray
    y: np.ndarray
    delta_x: np.ndarray
    delta_y: np.ndarray
    jacobian: np.ndarray
    xi_x: np.ndarray
    eta_y: np.ndarray

    @classmethod
    def uniform_cartesian(cls, config: CaseConfig2D) -> "Mesh2D":
        x0 = -0.5 * config.length_x - config.npml * config.dx
        y0 = -0.5 * config.length_y - config.npml * config.dy
        x = x0 + (np.arange(config.nx) + 0.5) * config.dx
        y = y0 + (np.arange(config.ny) + 0.5) * config.dy
        delta_x = np.full(config.nx, config.dx)
        delta_y = np.full(config.ny, config.dy)
        shape = (config.ny, config.nx)
        # Metrics of the affine map x = x_xi*xi, y = y_eta*eta whose
        # computational spacing is the single scalar ``config.delta`` on BOTH
        # axes (every DRP7 call, dt and the IB kernel use it): jacobian =
        # x_xi*y_eta, xi_x = 1/x_xi, eta_y = 1/y_eta with x_xi = dx/delta.
        # Unit metrics on dx != dy would differentiate the axis whose spacing
        # exceeds delta = min(dx, dy) with the wrong spacing (y-derivatives
        # 7.7% too large on the default 216x152 case).
        # When dx == dy, ``config.delta`` is ``dx`` itself and all three ratios
        # are exactly 1.0.
        x_xi, y_eta, xi_x, eta_y = uniform_metric_ratios(config)
        return cls(
            x=x,
            y=y,
            delta_x=delta_x,
            delta_y=delta_y,
            jacobian=np.full(shape, x_xi * y_eta),
            xi_x=np.full(config.nx, xi_x),
            eta_y=np.full(config.ny, eta_y),
        )

    @classmethod
    def from_stretched(cls, config: CaseConfig2D) -> "Mesh2D":
        size = get_mesh_size_2d(config)
        x, dx = mesh_axis_2d(size.n1, config.npml, size.start_end[0], size.cut_points[0], size.delta_xyz, config.q0[0])
        y, dy = mesh_axis_2d(size.n2, config.npml, size.start_end[1], size.cut_points[1], size.delta_xyz, config.q0[1])
        if config.mesh_smoothing_enabled:
            x, dx = smooth_axis(
                x, size.n1, config.npml, size.start_end[0], size.cut_points[0], size.delta_xyz, config.q0[0],
                config.l_ref[0], config.uniform_grid_ratio[0], config.mesh_smoothing_basis_flag,
                delta=dx,
            )
            y, dy = smooth_axis(
                y, size.n2, config.npml, size.start_end[1], size.cut_points[1], size.delta_xyz, config.q0[1],
                config.l_ref[1], config.uniform_grid_ratio[1], config.mesh_smoothing_basis_flag,
                delta=dy,
            )
        context = (
            f"Mesh2D.from_stretched(q0={config.q0!r}, mesh_smoothing_enabled="
            f"{config.mesh_smoothing_enabled}, basis_flag={config.mesh_smoothing_basis_flag})"
        )
        check_monotone_axis(x, "x", context)
        check_monotone_axis(y, "y", context)
        jacobian, xi_x, eta_y = transform_coordinate_2d(x, y, size.delta_xyz)
        return cls(x=x, y=y, delta_x=dx, delta_y=dy, jacobian=jacobian, xi_x=xi_x, eta_y=eta_y)

    @property
    def shape(self) -> tuple[int, int]:
        return self.jacobian.shape

    @classmethod
    def from_arrays(
        cls,
        *,
        x: np.ndarray,
        y: np.ndarray,
        jacobian: np.ndarray,
        xi_x: np.ndarray,
        eta_y: np.ndarray,
    ) -> "Mesh2D":
        delta_x = np.gradient(x)
        delta_y = np.gradient(y)
        return cls(
            x=np.asarray(x, dtype=float),
            y=np.asarray(y, dtype=float),
            delta_x=np.asarray(delta_x, dtype=float),
            delta_y=np.asarray(delta_y, dtype=float),
            jacobian=np.asarray(jacobian, dtype=float),
            xi_x=np.asarray(xi_x, dtype=float),
            eta_y=np.asarray(eta_y, dtype=float),
        )

    def to_backend(self, backend: Backend) -> "Mesh2D":
        """Return a mesh whose metric arrays live on ``backend`` (no-op for numpy).

        The mesh generation itself stays on NumPy host math; only the persistent
        metric arrays consumed every step (``jacobian``/``xi_x``/``eta_y`` and
        the coordinates) are moved so the per-step field kernels are backend
        consistent.
        """

        if not backend.is_torch:
            return self
        return replace(
            self,
            x=backend.asarray(self.x),
            y=backend.asarray(self.y),
            delta_x=backend.asarray(self.delta_x),
            delta_y=backend.asarray(self.delta_y),
            jacobian=backend.asarray(self.jacobian),
            xi_x=backend.asarray(self.xi_x),
            eta_y=backend.asarray(self.eta_y),
        )


def uniform_metric_ratios(config: CaseConfig2D) -> tuple[float, float, float, float]:
    """Return ``(x_xi, y_eta, xi_x, eta_y)`` of the uniform Cartesian mesh.

    ``x_xi = dx/delta``, ``y_eta = dy/delta``, ``xi_x = delta/dx``,
    ``eta_y = delta/dy`` with ``delta = config.delta`` (the one computational
    spacing shared by every operator). Each ratio is formed directly from the
    two spacings (not by inverting the other) so a matching pair is exactly
    ``1.0``.
    """

    delta = config.delta
    return config.dx / delta, config.dy / delta, delta / config.dx, delta / config.dy


def check_monotone_axis(axis: np.ndarray, name: str, context: str) -> None:
    """Raise ``ValueError`` unless ``axis`` is strictly increasing.

    A non-monotone axis gives a negative ``x_xi``/``jacobian`` through
    :func:`transform_coordinate_2d` and the solver then runs silently on an
    inverted metric, so every mesh constructor checks this up front.
    """

    spacing = np.diff(np.asarray(axis, dtype=float))
    bad = np.flatnonzero(spacing <= 0.0)
    if bad.size == 0:
        return
    i = int(bad[0])
    raise ValueError(
        f"{context}: the {name}-axis is not strictly increasing ({bad.size} spacing(s) <= 0; "
        f"first at nodes {i}->{i + 1}: {float(axis[i])!r} -> {float(axis[i + 1])!r}). "
        "A geometric stretch (mesh_smoothing_enabled=False) is always monotone; the smoothing "
        "bases 3/4 are exp-weighted polynomials whose slope can change sign over a long, weakly "
        "stretched region (small q0) - use basis 1/2, a larger q0 or a shorter stretched zone."
    )


def get_mesh_size_2d(config: CaseConfig2D) -> MeshSize2D:
    """Size the segmented geometric mesh of a 2D single-rank case.

    Per axis, ``start_end`` holds the 1-based indices of the first and last
    node of the uniform block and the node count, and ``cut_points`` the
    coordinates of the lower domain end, the two block edges and the upper
    domain end (centred on the block); the stretched segments grow
    geometrically by ``config.q0`` from the block spacing ``delta_xyz``.
    """

    # The computational spacing is the smallest surface-segment length of the
    # body; the built-in cylinder has uniform segments, so it is the
    # closed-form circle cell size 2*pi*R/N (also used by
    # ``CaseConfig2D.delta`` in stretched mode).
    cell_s = 2.0 * math.pi * config.cylinder_radius / config.cylinder_points
    delta = cell_s
    l_ref = np.asarray(config.l_ref, dtype=float)
    uniform_ratio = np.asarray(config.uniform_grid_ratio, dtype=float)
    solid_pos = np.asarray(config.solid_relative_position, dtype=float)
    length = np.array([config.length_x, config.length_y, 0.0], dtype=float)
    # An axis along which the body has no extent (l_ref <= 1e-18, e.g. the
    # thickness direction of a flat plate) sizes its uniform block from the
    # largest l_ref; the 2D model then forces the z-length to zero. Axes with
    # l_ref > 0 use l_ref*uniform_grid_ratio.
    uniform_length = np.where(l_ref <= 1.0e-18, np.max(l_ref) * uniform_ratio, l_ref * uniform_ratio)
    uniform_length[2] = 0.0
    l_values = solid_pos - l_ref / 2.0 - uniform_length
    l_values[2] = 0.0
    cut_points = np.zeros((3, 4), dtype=float)
    start_end = np.ones((3, 3), dtype=int)
    for axis in range(3):
        cut_points[axis, 0] = -solid_pos[axis]
        cut_points[axis, 1] = l_values[axis] - solid_pos[axis]
        cut_points[axis, 2] = cut_points[axis, 1] + delta * math.ceil(
            (l_ref[axis] + 2.0 * uniform_length[axis]) / delta
        )
        cut_points[axis, 3] = length[axis] - solid_pos[axis]

    for axis in (1, 0):
        q_left, q_right = config.q0[axis]
        if q_left == 1.0:
            start_end[axis, 0] = 1 + math.ceil(l_values[axis] / delta)
        else:
            start_end[axis, 0] = math.ceil(
                1.0 + math.log(1.0 - l_values[axis] * (1.0 - q_left) / (q_left * delta)) / math.log(q_left)
            )
        start_end[axis, 1] = math.ceil((l_ref[axis] + 2.0 * uniform_length[axis]) / delta) + start_end[axis, 0]
        if q_right == 1.0:
            start_end[axis, 2] = start_end[axis, 1] + math.ceil((cut_points[axis, 3] - cut_points[axis, 2]) / delta)
        else:
            start_end[axis, 2] = (
                math.ceil(
                    math.log(1.0 - (cut_points[axis, 3] - cut_points[axis, 2]) * (1.0 - q_right) / (q_right * delta))
                    / math.log(q_right)
                )
                + start_end[axis, 1]
            )
        start_end[axis, 2] = math.ceil((start_end[axis, 2] + 2 * config.npml)) - 2 * config.npml
        if q_left == 1.0:
            cut_points[axis, 1] = cut_points[axis, 0] + (start_end[axis, 0] - 1) * delta
        else:
            cut_points[axis, 1] = cut_points[axis, 0] + (
                (1.0 - q_left ** (start_end[axis, 0] - 1)) * q_left * delta / (1.0 - q_left)
            )
        cut_points[axis, 2] = cut_points[axis, 1] + delta * (start_end[axis, 1] - start_end[axis, 0])
        if q_right == 1.0:
            cut_points[axis, 3] = cut_points[axis, 2] + (start_end[axis, 2] - start_end[axis, 1]) * delta
        else:
            cut_points[axis, 3] = cut_points[axis, 2] + (
                (1.0 - q_right ** (start_end[axis, 2] - start_end[axis, 1])) * q_right * delta / (1.0 - q_right)
            )

    start_end[2, :] = 1
    cut_points[2, :] = 0.0
    for axis in range(3):
        center = 0.5 * (cut_points[axis, 1] + cut_points[axis, 2])
        cut_points[axis, :] -= center
    return MeshSize2D(
        n1=int(start_end[0, 2]),
        n2=int(start_end[1, 2]),
        n3=1,
        start_end=start_end,
        cut_points=cut_points,
        delta_xyz=float(delta),
    )


def mesh_axis_2d(
    n: int,
    npml: int,
    start_end: np.ndarray,
    cut_points: np.ndarray,
    delta_xyz: float,
    q_pair: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Node coordinates and cell spacings of one segmented geometric x/y axis.

    The cells of the uniform block (nodes ``start_end[0] .. start_end[1]``,
    1-based) have spacing ``delta_xyz``; outward of it the spacing grows
    geometrically by ``q_pair`` (left, right), and the ``npml`` cells on each
    side keep the end spacing. Returns ``(mesh, delta)`` over the
    ``n + 2*npml`` nodes.
    """

    delta = np.zeros(n + 2 * npml, dtype=float)
    mesh = np.zeros(n + 2 * npml, dtype=float)
    offset = npml
    mesh[offset] = cut_points[0]
    q_left, q_right = q_pair
    for one_based_i in range(1, n + 1):
        idx = offset + one_based_i - 1
        if one_based_i < start_end[0]:
            delta[idx] = delta_xyz * q_left ** (start_end[0] - one_based_i)
        elif one_based_i < start_end[1]:
            delta[idx] = delta_xyz
        else:
            delta[idx] = delta_xyz * q_right ** (one_based_i - start_end[1] + 1)
    delta[:offset] = delta[offset]
    delta[offset + n :] = delta[offset + n - 1]
    for idx in range(offset, mesh.size - 1):
        mesh[idx + 1] = mesh[idx] + delta[idx]
    for idx in range(offset, 0, -1):
        mesh[idx - 1] = mesh[idx] - delta[idx - 1]
    return mesh, delta


def transform_coordinate_2d(x: np.ndarray, y: np.ndarray, delta_xyz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coordinate metrics of a 2D mesh from its node axes.

    ``x_xi``/``y_eta`` are the DRP7 derivatives of the node coordinates with
    respect to the computational coordinate (spacing ``delta_xyz``) over the
    FULL axis including the PML frame, with the one-sided DRP closures at the
    outer ends; ``jacobian[j, i] = x_xi[i]*y_eta[j]`` (laid out as
    ``(ny, nx)``), ``xi_x = 1/x_xi``, ``eta_y = 1/y_eta``. Returns
    ``(jacobian, xi_x, eta_y)``.
    """

    x_xi = drp7(x, delta_xyz)
    y_eta = drp7(y, delta_xyz)
    xi_x = 1.0 / x_xi
    eta_y = 1.0 / y_eta
    jacobian = np.outer(y_eta, x_xi)
    return jacobian, xi_x, eta_y


@dataclass(frozen=True)
class BlockStretchedAxisInfo:
    """Bookkeeping for an axis built by :func:`build_block_stretched_axis`."""

    block_lo: float
    block_hi: float
    block_lo_adjustment: float
    block_hi_adjustment: float
    snap_mode: str
    n_uniform_cells: int
    n_stretch_lo: int
    n_stretch_hi: int
    npml: int
    n_physical: int
    n_total: int
    physical_lo: float
    physical_hi: float
    spacing_min: float
    spacing_max: float
    max_spacing_ratio: float
    pml_spacing_lo: float
    pml_spacing_hi: float


def _geometric_offsets(span: float, dx: float, ratio: float) -> np.ndarray:
    """Cumulative offsets ``dx*ratio, dx*ratio^2, ...`` until ``span`` is covered.

    Mirrors the ``while pos < bound: d *= ratio; pos += d`` idiom: the last
    offset is the first one reaching or passing ``span`` (none when
    ``span <= 0``).
    """

    offsets: list[float] = []
    pos = 0.0
    k = 0
    while pos < span:
        k += 1
        pos += dx * ratio**k
        offsets.append(pos)
    return np.asarray(offsets, dtype=float)


def build_block_stretched_axis(
    uni_lo: float,
    uni_hi: float,
    dom_lo: float,
    dom_hi: float,
    dx: float,
    ratio: float,
    npml: int,
    *,
    snap: bool | str = True,
) -> tuple[np.ndarray, BlockStretchedAxisInfo]:
    """Node coordinates of a uniform block with geometric stretching and a PML frame.

    Layout (physical nodes first, then the PML):

    * a uniform block ``[block_lo, block_hi]`` at spacing ``dx``. The block
      length must be an integer multiple of ``dx``; the cell count is
      ``round((uni_hi - uni_lo)/dx)`` and a misfit is handled by ``snap``:
      ``True`` (default, alias ``"hi"``) keeps ``uni_lo`` and moves ``uni_hi``
      to ``uni_lo + n*dx``; ``"symmetric"`` moves both ends by half the misfit
      so a block symmetric about 0 stays symmetric; ``False`` raises
      ``ValueError``. The moves are reported in ``info.block_lo_adjustment`` /
      ``info.block_hi_adjustment`` (0.0 when the length already fits);
    * geometric stretching with per-cell ratio ``ratio`` outward from the LAST
      GENERATED NODE on each side (never from the nominal block edge) until
      ``dom_lo``/``dom_hi`` are reached or passed;
    * ``npml`` PML nodes per side at the constant spacing of the adjacent
      physical cell.

    Restarting the stretch from the nominal edge after rounding the cell count
    would produce a one-cell spacing dislocation (consecutive ratios such as
    1.34 then 0.76) and an asymmetric block, so the function also verifies
    that every consecutive spacing ratio lies in ``[1/ratio - tol, ratio +
    tol]`` with ``tol`` = 1e-12 widened only by the floating-point resolution
    ``8*eps*|x|/spacing`` of the node positions (relevant when ``|x|/dx``
    exceeds ~1e3).

    Returns ``(x, info)``.
    """

    if dx <= 0.0:
        raise ValueError("dx must be positive")
    if ratio < 1.0:
        raise ValueError("ratio must be >= 1 (spacing grows away from the uniform block)")
    if npml < 0:
        raise ValueError("npml must be non-negative")
    if not uni_hi > uni_lo:
        raise ValueError("uni_hi must exceed uni_lo")
    if snap is True:
        snap_mode = "hi"
    elif snap is False:
        snap_mode = "none"
    elif snap in ("hi", "symmetric"):
        snap_mode = str(snap)
    else:
        raise ValueError(f"snap must be True, False, 'hi' or 'symmetric', got {snap!r}")
    n_cells_real = (uni_hi - uni_lo) / dx
    n_cells = int(round(n_cells_real))
    if n_cells < 1:
        raise ValueError(f"the uniform block [{uni_lo}, {uni_hi}] is shorter than dx={dx}")
    misfit = (uni_hi - uni_lo) - n_cells * dx
    if snap_mode == "none" and abs(n_cells_real - n_cells) > 1.0e-9 * max(1.0, abs(n_cells_real)):
        raise ValueError(
            f"the uniform block length {uni_hi - uni_lo!r} is not an integer multiple of dx={dx!r} "
            f"({n_cells_real!r} cells); pass snap=True to move uni_hi to {uni_lo + n_cells * dx!r} "
            "or snap='symmetric' to move both ends"
        )
    block_lo = uni_lo + 0.5 * misfit if snap_mode == "symmetric" else uni_lo
    block_hi = block_lo + n_cells * dx
    if block_lo < dom_lo or block_hi > dom_hi:
        raise ValueError(
            f"the uniform block [{block_lo}, {block_hi}] must lie inside the domain [{dom_lo}, {dom_hi}]"
        )

    nodes = block_lo + dx * np.arange(n_cells + 1, dtype=float)
    hi_offsets = _geometric_offsets(dom_hi - nodes[-1], dx, ratio)
    lo_offsets = _geometric_offsets(nodes[0] - dom_lo, dx, ratio)
    physical = np.concatenate([nodes[0] - lo_offsets[::-1], nodes, nodes[-1] + hi_offsets])
    d_lo = physical[1] - physical[0]
    d_hi = physical[-1] - physical[-2]
    x = np.concatenate(
        [
            physical[0] - d_lo * np.arange(npml, 0, -1, dtype=float),
            physical,
            physical[-1] + d_hi * np.arange(1, npml + 1, dtype=float),
        ]
    )

    spacing = np.diff(x)
    check_monotone_axis(x, "block-stretched", "build_block_stretched_axis")
    ratios = spacing[1:] / spacing[:-1]
    eps = np.finfo(float).eps
    magnitude = np.maximum(np.maximum(np.abs(x[:-2]), np.abs(x[1:-1])), np.abs(x[2:]))
    tol = np.maximum(1.0e-12, 8.0 * eps * magnitude / np.minimum(spacing[1:], spacing[:-1]))
    violated = np.flatnonzero((ratios < 1.0 / ratio - tol) | (ratios > ratio + tol))
    if violated.size:
        i = int(violated[0])
        raise AssertionError(
            f"build_block_stretched_axis: consecutive spacing ratio {ratios[i]!r} at nodes "
            f"{i}..{i + 2} is outside [1/{ratio} - tol, {ratio} + tol] (internal invariant)"
        )
    max_ratio = float(np.max(np.maximum(ratios, 1.0 / ratios))) if ratios.size else 1.0
    info = BlockStretchedAxisInfo(
        block_lo=float(block_lo),
        block_hi=float(block_hi),
        block_lo_adjustment=float(block_lo - uni_lo),
        block_hi_adjustment=float(block_hi - uni_hi),
        snap_mode=snap_mode,
        n_uniform_cells=n_cells,
        n_stretch_lo=int(lo_offsets.size),
        n_stretch_hi=int(hi_offsets.size),
        npml=int(npml),
        n_physical=int(physical.size),
        n_total=int(x.size),
        physical_lo=float(physical[0]),
        physical_hi=float(physical[-1]),
        spacing_min=float(np.min(spacing)),
        spacing_max=float(np.max(spacing)),
        max_spacing_ratio=max_ratio,
        pml_spacing_lo=float(d_lo),
        pml_spacing_hi=float(d_hi),
    )
    return x, info


def block_stretched_mesh_2d(x_axis: np.ndarray, y_axis: np.ndarray, dx: float) -> Mesh2D:
    """``Mesh2D`` for two node axes (e.g. from :func:`build_block_stretched_axis`).

    ``dx`` is the computational spacing (the uniform-block spacing, which the
    case must also state as ``CaseConfig2D.delta_override``); the metrics come
    from :func:`transform_coordinate_2d` and the per-node spacings from
    ``Mesh2D.from_arrays`` (``np.gradient``).
    """

    x = np.asarray(x_axis, dtype=float)
    y = np.asarray(y_axis, dtype=float)
    check_monotone_axis(x, "x", "block_stretched_mesh_2d")
    check_monotone_axis(y, "y", "block_stretched_mesh_2d")
    jacobian, xi_x, eta_y = transform_coordinate_2d(x, y, dx)
    return Mesh2D.from_arrays(x=x, y=y, jacobian=jacobian, xi_x=xi_x, eta_y=eta_y)


def func_x(mu: np.ndarray, x1: float, c0: float, mu1: float, length: float, a: float, b: float) -> np.ndarray:
    temp = np.log((np.exp(a * (mu + b)) + 1.0) / (np.exp(a * (mu1 + b)) + 1.0))
    return x1 + c0 * (mu - mu1) + length * temp / a


def smooth_axis(
    mesh: np.ndarray,
    n: int,
    npml: int,
    start_end: np.ndarray,
    cut_points: np.ndarray,
    delta_xyz: float,
    q_pair: tuple[float, float],
    l_ref: float,
    uniform_grid_ratio: float,
    basis_flag: int,
    delta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth the stretched segments of one 2D axis with basis ``basis_flag``.

    Each stretched side becomes a smooth function of the computational
    coordinate ``mu``: basis 1 a logistic slope ramp (:func:`func_x`), basis 2
    the quartic ``a mu^4 + b mu^3 + k1 mu + x1``, basis 3
    ``(a mu^2 + b mu + c) exp(mu) + d`` and basis 4
    ``(a mu^3 + b mu^2 + c mu + d) exp(mu) + e``.

    ``delta`` is the per-cell spacing array returned by :func:`mesh_axis_2d`
    for ``mesh``; when given, the far-end spacings are read from it,
    otherwise they are rebuilt from the geometric formula (identical values).
    """

    if q_pair == (1.0, 1.0):
        return mesh, np.gradient(mesh)
    uniform_length = l_ref * uniform_grid_ratio
    m0 = int(math.ceil(0.1 * uniform_length / delta_xyz))
    if basis_flag == 1 and m0 <= 0:
        return mesh, np.gradient(mesh)

    x1_left = -cut_points[1]
    x1_right = cut_points[2]
    x2_left = -cut_points[0]
    x2_right = cut_points[3]
    n_left = int(start_end[0])
    n_right = int(start_end[2] - start_end[1] + 1)
    if n_left <= 1 or n_right <= 1:
        return mesh, np.gradient(mesh)

    delta_x1_left = delta_xyz
    delta_x1_right = delta_xyz
    # The far-end spacings are those of the geometric mesh (the PML cells
    # repeat them): delta[0] == delta_xyz * q_left**(start_end[0] - 1) on the
    # left and delta[-1] == delta_xyz * q_right**(n - start_end[1] + 1) on the
    # right (note the exponents differ by one between the two sides).
    if delta is not None:
        delta_x2_left = float(delta[0])
        delta_x2_right = float(delta[-1])
    else:
        delta_x2_left = delta_xyz * q_pair[0] ** (n_left - 1)
        delta_x2_right = delta_xyz * q_pair[1] ** n_right
    if basis_flag == 1:
        # Logistic basis only: revise the end slope so the ramp spans the
        # stretched zone exactly (basis 3 uses the geometric far-end spacing
        # as its end slope k2; bases 2/4 do not consume k2).
        delta_x2_left = (x2_left - x1_left) * 2.0 / (n_left - 1) - delta_x1_left
        delta_x2_right = (x2_right - x1_right) * 2.0 / (n_right - 1) - delta_x1_right
    sx1 = -10.0
    sx2 = 10.0

    def make_segment(
        side_n: int, x1: float, x2: float, k1: float, k2: float, allow_negative: bool
    ) -> np.ndarray:
        # ``x1``/``x2`` are the junction and far-end coordinates of THIS side,
        # passed explicitly: the cut points are centred on the block
        # (cut_points[1] == -cut_points[2]), so the side cannot be inferred
        # from ``x1``, and the two far ends generally differ.
        start = -m0 if allow_negative else 0
        indices = np.arange(start, side_n + npml, dtype=float)
        mu = indices * delta_xyz
        mu1 = 0.0
        mu2 = delta_xyz * (side_n - 1)
        kk1 = k1 / delta_xyz
        kk2 = k2 / delta_xyz
        if basis_flag == 1:
            length = kk2 - kk1
            a = (sx2 - sx1) / (mu2 - mu1)
            b = (sx1 * mu2 - sx2 * mu1) / (sx2 - sx1)
            values = func_x(mu, x1, kk1, mu1, length, a, b)
            return values - values[0]
        if basis_flag == 2:
            # Revised end slope k2 = 4 (x2 - x1 - k1 mu2)/mu2 + k1: the cubic
            # coefficient b vanishes.
            kk2 = 4.0 * (x2 - x1 - kk1 * mu2) / mu2 + kk1
            a = ((kk2 - kk1) * mu2 - 3.0 * (x2 - x1 - kk1 * mu2)) / mu2**4
            b = (4.0 * (x2 - x1 - kk1 * mu2) - (kk2 - kk1) * mu2) / mu2**3
            return a * mu**4 + b * mu**3 + kk1 * mu + x1
        if basis_flag == 3:
            # x = (a mu^2 + b mu + c) exp(mu) + d with x(0) = x1, x'(0) = k1
            # (= 1), x(mu2) = x2 and x'(mu2) = k2 (mu2 = ``miu2``). Solving the
            # four conditions gives q_val ending in ``+ mu2 + 1`` (equivalently
            # (mu2+2)*(x2-x1)*exp(-mu2)/mu2 - k2*exp(-mu2) - 1); with the
            # opposite sign x(mu2) misses x2 by O(10) lengths and the axis folds
            # back on itself (negative Jacobian) for every q0 - see
            # tests/test_core2d_mesh_audit.py.
            span = x2 - x1
            exp_m = np.exp(-mu2)
            p_val = (mu2 + 2.0) * (1.0 - exp_m - mu2) / mu2 + mu2
            q_val = (mu2 + 2.0) * (span * exp_m - mu2) / mu2 - kk2 * exp_m + mu2 + 1.0
            c = q_val / p_val
            a = (mu2 * q_val / p_val + kk2 * exp_m - mu2 - 1.0) / (mu2**2 + 2.0 * mu2)
            b = 1.0 - c
            d = x1 - c
            return (a * mu**2 + b * mu + c) * np.exp(mu) + d
        if basis_flag == 4:
            p_val = 2.0 * (1.0 - mu2 - np.exp(-mu2)) + mu2**2 - mu2**3 / 3.0
            q_val = x2 * np.exp(-mu2) - kk1 * mu2 - x1 * np.exp(-mu2) - 2.0 * kk1 * (1.0 - mu2 - np.exp(-mu2)) - kk1 * mu2**3 / 6.0
            b = q_val / p_val
            a = (kk1 - 2.0 * b) / 6.0
            d = 2.0 * b + 2.0 * kk1
            c = kk1 - d
            e = x1 - d
            return (a * mu**3 + b * mu**2 + c * mu + d) * np.exp(mu) + e
        raise NotImplementedError(f"mesh smoothing basis {basis_flag} is not implemented")

    smoothed = mesh.copy()
    offset = npml
    if q_pair[0] != 1.0:
        segment = make_segment(n_left, x1_left, x2_left, delta_x1_left, delta_x2_left, basis_flag == 1)
        anchor = offset + int(start_end[0]) - 1
        if basis_flag == 1:
            reference = mesh[anchor + m0]
            indices = range(-m0, n_left + npml)
            for local_i, value in zip(indices, segment, strict=False):
                idx = anchor - local_i
                if 0 <= idx < smoothed.size:
                    smoothed[idx] = reference - value
        else:
            for local_i, value in zip(range(0, n_left + npml), segment, strict=False):
                idx = anchor - local_i
                if 0 <= idx < smoothed.size:
                    smoothed[idx] = -value
    if q_pair[1] != 1.0:
        segment = make_segment(n_right, x1_right, x2_right, delta_x1_right, delta_x2_right, basis_flag == 1)
        anchor = offset + int(start_end[1]) - 1
        if basis_flag == 1:
            reference = mesh[anchor - m0]
            indices = range(-m0, n_right + npml)
            for local_i, value in zip(indices, segment, strict=False):
                idx = anchor + local_i
                if 0 <= idx < smoothed.size:
                    smoothed[idx] = reference + value
        else:
            for local_i, value in zip(range(0, n_right + npml), segment, strict=False):
                idx = anchor + local_i
                if 0 <= idx < smoothed.size:
                    smoothed[idx] = value
    return smoothed, np.gradient(smoothed)


# ---------------------------------------------------------------------------
# Thesis 3.2.2 analytic ("解析") stretched axis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalyticStretchedAxisInfo:
    """Bookkeeping for an axis built by :func:`build_analytic_stretched_axis`.

    The quartic coefficients ``a1``/``a2`` and the slopes ``k2`` are given per
    side in the side-local frame of thesis Fig. 27: ``xi >= 0`` pointing AWAY
    from the uniform block, ``x`` measured as the offset from the block edge
    (for the lower side this is the mirrored frame ``x' = -x``, as in the
    lower segment of :func:`smooth_axis`). Both end-slope estimates are
    reported whatever ``k2_mode`` selected: ``k2_geometric_*`` is the
    thesis-text estimate ``q0**N`` (last geometric spacing over ``dx``) and
    ``k2_revised_*`` the revised end slope ``4 (x2 - x1 - k1 xi0)/xi0 + k1``;
    ``k2_*`` is the one used. ``metric_min``/``metric_max`` are the extremes
    of the analytic ``dx/dxi`` over ALL returned nodes (PML included).
    ``d2x_at_xi0_*`` is the analytic ``|x''(xi0)| = |12 a1 xi0^2 + 6 a2 xi0|``
    at the outer physical node and ``pml_d2x_jump_*`` the jump of ``x''``
    into the PML: equal to it for the constant-spacing continuations
    (``"tangent"``/``"chord"``, whose ``x''`` is zero) and ``0.0`` for the
    ``"polynomial"`` continuation (the quartic carries on through the PML).
    ``pml_spacing_*`` is the spacing of the PML cell adjacent to the outer
    physical node (the common spacing for the constant modes). ``geometric``
    is the info of the geometric reference axis.
    """

    k2_mode: str
    pml_spacing_mode: str
    block_lo: float
    block_hi: float
    n_uniform_cells: int
    n_stretch_lo: int
    n_stretch_hi: int
    npml: int
    n_physical: int
    n_total: int
    xi0_lo: float
    xi0_hi: float
    k2_lo: float
    k2_hi: float
    k2_geometric_lo: float
    k2_geometric_hi: float
    k2_revised_lo: float
    k2_revised_hi: float
    a1_lo: float
    a2_lo: float
    a1_hi: float
    a2_hi: float
    physical_lo: float
    physical_hi: float
    spacing_min: float
    spacing_max: float
    max_spacing_ratio: float
    metric_min: float
    metric_max: float
    pml_spacing_lo: float
    pml_spacing_hi: float
    d2x_at_xi0_lo: float
    d2x_at_xi0_hi: float
    pml_d2x_jump_lo: float
    pml_d2x_jump_hi: float
    geometric: BlockStretchedAxisInfo


def quartic_stretch_coefficients(span: float, xi0: float, k1: float, k2: float) -> tuple[float, float]:
    """Thesis (3.5): ``a1``, ``a2`` of the side-local quartic offset.

    ``offset(xi) = a1 xi^4 + a2 xi^3 + k1 xi`` (``a3 = 0``, ``a4 = k1``,
    ``a5 = x1`` dropped by working with offsets) satisfies the five
    constraints (3.2)-(3.4): ``offset(0) = 0``, ``offset(xi0) = span``,
    ``offset'(0) = k1``, ``offset'(xi0) = k2``, ``offset''(0) = 0`` with
    ``span = |x2 - x1|``::

        a1 = ((k2 - k1) xi0 - 3 (span - k1 xi0)) / xi0^4
        a2 = (-(k2 - k1) xi0 + 4 (span - k1 xi0)) / xi0^3
    """

    if xi0 <= 0.0:
        raise ValueError("xi0 must be positive")
    s = span - k1 * xi0
    a1 = ((k2 - k1) * xi0 - 3.0 * s) / xi0**4
    a2 = (-(k2 - k1) * xi0 + 4.0 * s) / xi0**3
    return float(a1), float(a2)


def revised_end_slope(span: float, xi0: float, k1: float = 1.0) -> float:
    """Revised end slope ``k2 = 4 (x2 - x1 - k1 xi0)/xi0 + k1`` (``span = x2 - x1``).

    Substituted into (3.5) it makes the cubic coefficient ``a2`` vanish
    identically, so the segment is ``x = a1 xi^4 + k1 xi + x1`` with
    ``a1 = (span - k1 xi0)/xi0^4 >= 0`` (a geometric span is never shorter
    than ``k1 xi0``) and its slope ``k1 + 4 a1 xi^3 >= k1`` everywhere.
    """

    if xi0 <= 0.0:
        raise ValueError("xi0 must be positive")
    return float(4.0 * (span - k1 * xi0) / xi0 + k1)


def _analytic_side(
    n: int, x1: float, x2: float, sign: float, dx: float, q0: float, k2_mode: str, n_extra: int
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Quartic nodes/metric of ONE stretched side (``sign`` +1 upper, -1 lower).

    Returns the ``n + n_extra`` nodes beyond the block edge (ordered away
    from the block; the ``n_extra`` extra nodes continue the polynomial past
    the outer physical node ``x2`` for the ``"polynomial"`` PML rule), their
    analytic ``dx/dxi`` and the side bookkeeping. A side with ``n == 0``
    (block touching the domain boundary) has no stretched segment and
    returns empty arrays.
    """

    k1 = 1.0
    k2_geo = float(q0) ** n
    if n == 0:
        empty = np.empty(0, dtype=float)
        return empty, empty, dict(
            xi0=0.0, k2=1.0, k2_geometric=k2_geo, k2_revised=1.0, a1=0.0, a2=0.0, d2x_end=0.0
        )
    xi0 = n * dx
    span = sign * (x2 - x1)
    if span <= 0.0:
        raise ValueError("the outer node must lie beyond the block edge")
    k2_revised = revised_end_slope(span, xi0, k1)
    k2 = k2_geo if k2_mode == "geometric" else k2_revised
    a1, a2 = quartic_stretch_coefficients(span, xi0, k1, k2)
    xi = dx * np.arange(1, n + n_extra + 1, dtype=float)
    offset = a1 * xi**4 + a2 * xi**3 + k1 * xi
    metric = 4.0 * a1 * xi**3 + 3.0 * a2 * xi**2 + k1
    nodes = x1 + sign * offset
    # The end conditions (3.2)/(3.3) hold to round-off through the polynomial;
    # set them exactly so the outer physical node is bit-identical to the
    # geometric axis and the end slope matches k2 without a 1-ulp step.
    nodes[n - 1] = x2
    metric[n - 1] = k2
    d2x_end = 12.0 * a1 * xi0**2 + 6.0 * a2 * xi0
    return nodes, metric, dict(
        xi0=float(xi0), k2=float(k2), k2_geometric=k2_geo, k2_revised=k2_revised, a1=a1, a2=a2,
        d2x_end=float(d2x_end),
    )


def build_analytic_stretched_axis(
    uni_lo: float,
    uni_hi: float,
    dom_lo: float,
    dom_hi: float,
    dx: float,
    q0: float,
    npml: int,
    *,
    k2_mode: str = "revised",
    pml_spacing: str | None = None,
    snap: bool | str = True,
    min_metric: float | None = 1.0,
) -> tuple[np.ndarray, np.ndarray, AnalyticStretchedAxisInfo]:
    """Thesis 3.2.2 analytic ("解析") stretched axis with its analytic metric.

    Procedure as the thesis describes (p. 62): a geometric reference axis is
    built first (:func:`build_block_stretched_axis`, same uniform block,
    per-side stretched cell counts ``N_lo``/``N_hi`` and outer physical nodes
    ``x2 = physical_lo/physical_hi``), then each stretched segment is
    replaced by the quartic mapping (3.1) on ``xi_j = j dx``, ``j = 0..N``::

        x(xi) = a1 xi^4 + a2 xi^3 + a3 xi^2 + a4 xi + a5                 (3.1)
        x(0) = x1 (block edge),  x(xi0) = x2 (outer node),  xi0 = N dx    (3.2)
        x'(0) = k1 = 1 (dx = dxi at the junction),  x'(xi0) = k2         (3.3)
        x''(0) = 0 (second-order smooth junction for the N-S terms)      (3.4)
        a1 = ((k2-k1) xi0 - 3 (x2-x1-k1 xi0)) / xi0^4,
        a2 = (-(k2-k1) xi0 + 4 (x2-x1-k1 xi0)) / xi0^3,
        a3 = 0,  a4 = k1,  a5 = x1                                       (3.5)

    **End slope** ``k2_mode``:

    * ``"revised"`` (default): the revised end slope
      ``k2 = 4 (x2-x1-k1 xi0)/xi0 + k1`` (:func:`revised_end_slope`), which
      makes ``a2 == 0`` so the segment is ``x1 + k1 xi + a1 xi^4`` with
      ``a1 >= 0`` and a slope ``>= k1`` everywhere (basis 2 of
      :func:`smooth_axis`, whose physical nodes this mode reproduces to
      round-off). The thesis FIGURE 28 mesh follows this quartic: a
      tick-calibrated digitisation of panel (a) matches it to rms 0.02 in
      ``x`` (about one pixel) and the thesis-text quartic only to 0.13; it is
      also the only mode that keeps ``dx/dxi >= 1`` on the thesis DNC meshes
      (below).
    * ``"geometric"``: the thesis TEXT estimate ``k2 = (dx/dxi)|_{xi0}`` read
      from the geometric mesh, i.e. the last geometric cell spacing of that
      side over ``dx`` = ``q0**N``. For weak stretches (``k2`` of a few) its
      slope profile is smoothstep-like with ``a2 > 0``, ``a1 < 0``; for long
      stretched zones ``a2`` turns negative and the slope dips below 1 (cells
      FINER than ``dx``: thesis Table 9-11 meshes, domain [-100, 100],
      ``q0 = 1.008``: min ``dx/dxi`` 0.99 at ``dx = 0.017`` and 0.62-0.67 at
      ``dx = 0.01``; the revised mode gives exactly 1.0 there), which the
      ``min_metric`` guard rejects. The thesis-text estimate is therefore
      usable only for short/weak stretches; the D1-D3 benchmark meshes must
      use ``"revised"``.

    Relation between the two estimates: for a weak stretch ``k2_revised ~=
    2 k2_geometric - 1 > k2_geometric`` (Fig. 28: 4.47 vs 3.11 on the block
    [-1.5, 1.5], so the revised segment ends STEEPER than the geometric mesh
    it replaces and carries a larger ``x''(xi0)``); the two cross near
    ``k2_geometric ~ 36`` (root of ``4 (k - 1)/ln k - 3 = k``, the ``q0 -> 1``
    limit; 36-37 at ``q0 = 1.01``) and beyond it the revised slope is the
    SMALLER and smoother one (thesis DNC mesh ``dx = 0.01``, ``q0 = 1.008``,
    block [-2, 2], domain [-100, 100]: 69 vs 79, ``x''(xi0)`` 37 vs 48). The
    lower side is built in the mirrored frame (``x`` decreasing away from the
    block).

    **PML continuation** ``pml_spacing`` (``npml`` nodes per side). ``None``
    (default) resolves to ``"polynomial"`` for ``k2_mode="revised"`` and to
    ``"tangent"`` for ``k2_mode="geometric"``:

    * ``"polynomial"``: the quartic is evaluated on the PML nodes too,
      ``xi_j = j dx`` for ``j = N+1 .. N+npml``, as smoothing basis 2 does
      (with ``k2_mode="revised"`` this function reproduces EVERY node of
      ``Mesh2D.from_stretched(mesh_smoothing_basis_flag=2)``, PML included,
      to 4e-15), so the mapping is a single polynomial from the block edge
      to the outer PML node and the analytic metric has NO junction defect
      there (``info.pml_d2x_jump_* == 0``). The PML spacing
      then keeps growing along the layer (slope ``k1 + 4 a1 xi^3``);
      ``core2d/pml.py`` builds its damping profile from the node
      coordinates, so a non-uniform PML is supported (``Mesh2D.from_stretched``
      with smoothing produces one as well). With the thesis-text ``k2``
      (``a1 < 0``) the slope turns DOWN past ``xi0`` and can fall below 1
      inside the PML (0.994 at the outer PML node of the dx 0.1 / q0 1.05 /
      npml 8 test fixture), which is why that mode defaults to ``"tangent"``.
    * ``"tangent"``: constant spacing ``k2 dx`` (the quartic's end slope), C1
      at the junction: ``x''`` jumps from ``12 a1 xi0^2 + 6 a2 xi0`` to zero;
      the analytic metric is continuous (``k2`` at the outer physical node
      and on every PML node).
    * ``"chord"``: constant spacing of the adjacent physical cell
      ``x(xi0) - x(xi0 - dx)`` (the rule of the geometric
      :func:`build_block_stretched_axis`), which differs from ``k2 dx``
      by ``x''(xi0) dx^2/2`` so the PML metric sits ``O(x''(xi0) dx)`` below
      ``k2``: a one-node metric blip at the junction.

    A side without a stretched segment (block touching the domain boundary)
    gets exactly ``dx`` in all three modes. With the ``J*Q`` filter form
    (``filter_metric_consistent=False``) every metric kink is a weak
    spurious source. Measured body-free uniform-stream residuals
    max|p - p_inf| after 20 steps (Ma 0.3, CFL 0.5, sigma 0.2 every step) on
    a block [-1, 1] / domain [-3, 3] / dx 0.1 / q0 1.05 / npml 8 mesh:
    geometric nodes with their DRP7 metric 1.0e-3; revised ``k2``: polynomial
    PML 3.9e-5 (DRP7 metric of the same nodes 2.6e-5), tangent 1.0e-2, chord
    2.0e-2; thesis-text ``k2``: tangent 5.6e-4, chord 1.3e-3 (polynomial
    folds back for ``npml >= 16``). Over ten configurations (q0 1.01-1.05,
    dx 0.04-0.1, symmetric and asymmetric blocks, npml 8-24, 5-60 steps) the
    revised-``k2`` polynomial axis stays 25-570x below the geometric mesh,
    a constant-spacing PML behind the revised ``k2`` is 5-10x WORSE than the
    geometric mesh (``x''(xi0)`` of 1.4-5.3 at a C1 junction) and the
    thesis-text ``k2`` with the tangent PML lies at 0.3-1.7x the geometric
    value (no robust gain) - so never pair ``k2_mode="revised"`` with a
    constant-spacing PML, and prefer the DRP7 metric of the same nodes
    (:func:`block_stretched_mesh_2d`) when the thesis-text ``k2`` must be
    run with that filter form. The default metric-consistent filter keeps
    the uniform stream to round-off on every mesh
    (``tests/test_thesis_mesh.py``).

    The returned metric ``dxdxi`` is ANALYTIC per node: 1 in the block,
    ``4 a1 xi^3 + 3 a2 xi^2 + k1`` on the stretched segments (and, for
    ``"polynomial"``, on the PML nodes) and the constant PML slope
    ``(PML spacing)/dx`` for the constant modes, so the Jacobian carries no
    differentiation error. Smoothness: ``x''(0) = 0``
    makes the block junction C2 (the geometric axis is C0 there, with a slope
    jump of the Jacobian).

    Checks: nodes strictly increasing and ``dxdxi > 0`` everywhere (else
    ``ValueError``), and unless ``min_metric`` is ``None`` the analytic
    metric must stay ``>= min_metric`` (default 1.0, with a 1e-12 round-off
    allowance) on every node: a metric below 1 means a physical cell finer
    than ``dx`` while the solver's time step ``dt = cfl dx/(1 + Ma)`` and the
    IB kernel assume ``dx`` is the finest spacing. Returns ``(x, dxdxi,
    info)``.
    """

    if k2_mode not in ("geometric", "revised"):
        raise ValueError(f"k2_mode must be 'revised' (default) or 'geometric' (thesis text), got {k2_mode!r}")
    if pml_spacing is None:
        pml_spacing = "polynomial" if k2_mode == "revised" else "tangent"
    if pml_spacing not in ("polynomial", "tangent", "chord"):
        raise ValueError(f"pml_spacing must be 'polynomial', 'tangent' or 'chord', got {pml_spacing!r}")
    x_geo, geo = build_block_stretched_axis(uni_lo, uni_hi, dom_lo, dom_hi, dx, q0, npml, snap=snap)
    n_lo, n_hi, n_cells = geo.n_stretch_lo, geo.n_stretch_hi, geo.n_uniform_cells
    block = x_geo[npml + n_lo : npml + n_lo + n_cells + 1]
    n_extra = npml if pml_spacing == "polynomial" else 0
    lo_all, lo_metric_all, lo = _analytic_side(n_lo, geo.block_lo, geo.physical_lo, -1.0, dx, q0, k2_mode, n_extra)
    hi_all, hi_metric_all, hi = _analytic_side(n_hi, geo.block_hi, geo.physical_hi, +1.0, dx, q0, k2_mode, n_extra)
    physical = np.concatenate([lo_all[:n_lo][::-1], block, hi_all[:n_hi]])
    metric_physical = np.concatenate(
        [lo_metric_all[:n_lo][::-1], np.ones(block.size, dtype=float), hi_metric_all[:n_hi]]
    )

    def constant_pml(side_n: int, slope: float, edge: float, direction: float) -> tuple[np.ndarray, np.ndarray]:
        d = slope * dx
        offs = d * np.arange(1, npml + 1, dtype=float)
        return edge + direction * offs, np.full(npml, slope, dtype=float)

    if pml_spacing == "tangent":
        slope_lo, slope_hi = lo["k2"], hi["k2"]
    elif pml_spacing == "chord":
        slope_lo = 1.0 if n_lo == 0 else float(physical[1] - physical[0]) / dx
        slope_hi = 1.0 if n_hi == 0 else float(physical[-1] - physical[-2]) / dx
    else:
        slope_lo = slope_hi = 1.0  # used only for a side without a stretched segment
    # d_lo/d_hi: the PML cell adjacent to the outer physical node (exact constant for the constant modes)
    if pml_spacing == "polynomial" and n_lo > 0:
        pml_lo_nodes, pml_lo_metric = lo_all[n_lo:], lo_metric_all[n_lo:]
        d_lo = float(physical[0] - pml_lo_nodes[0]) if npml > 0 else 0.0
    else:
        pml_lo_nodes, pml_lo_metric = constant_pml(n_lo, slope_lo, physical[0], -1.0)
        d_lo = slope_lo * dx if npml > 0 else 0.0
    if pml_spacing == "polynomial" and n_hi > 0:
        pml_hi_nodes, pml_hi_metric = hi_all[n_hi:], hi_metric_all[n_hi:]
        d_hi = float(pml_hi_nodes[0] - physical[-1]) if npml > 0 else 0.0
    else:
        pml_hi_nodes, pml_hi_metric = constant_pml(n_hi, slope_hi, physical[-1], +1.0)
        d_hi = slope_hi * dx if npml > 0 else 0.0
    x = np.concatenate([pml_lo_nodes[::-1], physical, pml_hi_nodes])
    dxdxi = np.concatenate([pml_lo_metric[::-1], metric_physical, pml_hi_metric])
    context = (
        f"build_analytic_stretched_axis(q0={q0!r}, dx={dx!r}, k2_mode={k2_mode!r}, pml_spacing={pml_spacing!r})"
    )
    remedy = (
        "reduce q0, shorten the stretched zone or use k2_mode='revised' (a2 = 0: slope k1 + 4 a1 xi^3 >= 1, "
        "always monotone)"
    )
    try:
        check_monotone_axis(x, "analytic-stretched", context)
    except ValueError as exc:
        raise ValueError(
            f"{exc} The thesis quartic (3.1) folds back for these parameters (k2 lo/hi = "
            f"{lo['k2']!r}/{hi['k2']!r}, N lo/hi = {n_lo}/{n_hi}); {remedy}."
        ) from None
    bad = np.flatnonzero(dxdxi <= 0.0)
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"{context}: the analytic metric dx/dxi is not positive everywhere ({bad.size} node(s) <= 0; "
            f"first at node {i}: {float(dxdxi[i])!r}) - the quartic slope 4 a1 xi^3 + 3 a2 xi^2 + k1 "
            f"changes sign; {remedy}."
        )
    metric_min = float(np.min(dxdxi))
    metric_max = float(np.max(dxdxi))
    if min_metric is not None and metric_min < float(min_metric) - 1.0e-12:
        i = int(np.argmin(dxdxi))
        raise ValueError(
            f"{context}: the analytic metric dx/dxi drops to {metric_min!r} < {float(min_metric)!r} at node {i} "
            f"(x = {float(x[i])!r}): the physical cells there are finer than the computational spacing dx, "
            "which the solver's dt = cfl*dx/(1+Ma) and the IB kernel assume to be the finest spacing. "
            + (
                "The thesis-text estimate k2 = q0**N (k2_mode='geometric') gives a2 < 0 over a long stretched "
                f"zone (N lo/hi = {n_lo}/{n_hi}, k2 lo/hi = {lo['k2']:.4g}/{hi['k2']:.4g}, a2 lo/hi = "
                f"{lo['a2']:.3g}/{hi['a2']:.3g}); use k2_mode='revised' (slope >= 1 everywhere), "
                if k2_mode == "geometric"
                else ""
            )
            + "or pass min_metric=None (or a smaller bound) to accept the mesh deliberately."
        )
    spacing = np.diff(x)
    ratios = spacing[1:] / spacing[:-1]
    max_ratio = float(np.max(np.maximum(ratios, 1.0 / ratios))) if ratios.size else 1.0
    jump_lo = 0.0 if (pml_spacing == "polynomial" or n_lo == 0) else abs(lo["d2x_end"])
    jump_hi = 0.0 if (pml_spacing == "polynomial" or n_hi == 0) else abs(hi["d2x_end"])
    info = AnalyticStretchedAxisInfo(
        k2_mode=k2_mode,
        pml_spacing_mode=pml_spacing,
        block_lo=geo.block_lo,
        block_hi=geo.block_hi,
        n_uniform_cells=n_cells,
        n_stretch_lo=n_lo,
        n_stretch_hi=n_hi,
        npml=int(npml),
        n_physical=int(physical.size),
        n_total=int(x.size),
        xi0_lo=lo["xi0"],
        xi0_hi=hi["xi0"],
        k2_lo=lo["k2"],
        k2_hi=hi["k2"],
        k2_geometric_lo=lo["k2_geometric"],
        k2_geometric_hi=hi["k2_geometric"],
        k2_revised_lo=lo["k2_revised"],
        k2_revised_hi=hi["k2_revised"],
        a1_lo=lo["a1"],
        a2_lo=lo["a2"],
        a1_hi=hi["a1"],
        a2_hi=hi["a2"],
        physical_lo=float(physical[0]),
        physical_hi=float(physical[-1]),
        spacing_min=float(np.min(spacing)),
        spacing_max=float(np.max(spacing)),
        max_spacing_ratio=max_ratio,
        metric_min=metric_min,
        metric_max=metric_max,
        pml_spacing_lo=float(d_lo),
        pml_spacing_hi=float(d_hi),
        d2x_at_xi0_lo=abs(lo["d2x_end"]),
        d2x_at_xi0_hi=abs(hi["d2x_end"]),
        pml_d2x_jump_lo=jump_lo,
        pml_d2x_jump_hi=jump_hi,
        geometric=geo,
    )
    return x, dxdxi, info


def analytic_mesh_2d(x: np.ndarray, dxdxi: np.ndarray, y: np.ndarray, dydeta: np.ndarray) -> Mesh2D:
    """``Mesh2D`` from two node axes with ANALYTIC metrics (thesis 3.2.2).

    ``dxdxi``/``dydeta`` are the per-node ``dx/dxi``/``dy/deta`` returned by
    :func:`build_analytic_stretched_axis` (any positive per-node metric works).
    Same layout as :func:`transform_coordinate_2d`: ``jacobian = outer(dydeta,
    dxdxi)`` of shape ``(ny, nx)`` (``jacobian[j, i] = dydeta[j]*dxdxi[i]``),
    ``xi_x = 1/dxdxi``, ``eta_y = 1/dydeta``; ``delta_x``/``delta_y`` are the
    ``np.gradient`` spacings of ``Mesh2D.from_arrays``. The DRP7-differentiated
    metrics of the same nodes remain available through
    :func:`block_stretched_mesh_2d` / :func:`transform_coordinate_2d` (what
    ``Mesh2D.from_stretched`` uses for its smoothed mesh); the caller chooses
    which Jacobian the solver runs with. The two agree to round-off inside the
    quartic segments (DRP7 is exact for a quartic) and a pressure pulse
    propagated with either metric on the same nodes differs by ~1e-5 of its
    amplitude (``tests/test_thesis_mesh.py``).
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dxdxi = np.asarray(dxdxi, dtype=float)
    dydeta = np.asarray(dydeta, dtype=float)
    if x.ndim != 1 or dxdxi.shape != x.shape:
        raise ValueError(f"dxdxi must be a 1-D array matching x ({x.shape}), got {dxdxi.shape}")
    if y.ndim != 1 or dydeta.shape != y.shape:
        raise ValueError(f"dydeta must be a 1-D array matching y ({y.shape}), got {dydeta.shape}")
    check_monotone_axis(x, "x", "analytic_mesh_2d")
    check_monotone_axis(y, "y", "analytic_mesh_2d")
    for name, metric in (("dxdxi", dxdxi), ("dydeta", dydeta)):
        bad = np.flatnonzero(metric <= 0.0)
        if bad.size:
            raise ValueError(
                f"analytic_mesh_2d: {name} must be positive everywhere ({bad.size} node(s) <= 0; "
                f"first at node {int(bad[0])}: {float(metric[bad[0]])!r})"
            )
    jacobian = np.outer(dydeta, dxdxi)
    xi_x = 1.0 / dxdxi
    eta_y = 1.0 / dydeta
    return Mesh2D.from_arrays(x=x, y=y, jacobian=jacobian, xi_x=xi_x, eta_y=eta_y)
