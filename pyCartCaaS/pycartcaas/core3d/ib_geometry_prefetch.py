"""Bounded single-worker CPU pose preparation; no device/distributed imports.

The worker receives only an immutable snapshot and returns local geometry/CSR.
It never activates an IB pose, constructs its Gram/factor, updates counters or
touches a field. Errors stay in futures until the matching main-thread apply.
"""
from __future__ import annotations
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import numpy as np

from .ib import build_delta_operators, rotation_matrix


@dataclass(frozen=True)
class PoseInputs:
    points: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    axes: tuple
    center: np.ndarray
    omega: np.ndarray
    translation: np.ndarray
    distribution_flag: int
    periodic_axes: tuple
    owned_ranges: tuple
    rank: int
    owned_z_start: int
    local_shape: tuple
    # Root-only exact-solver preparation, or None: (ns_flag, dense_limit, block_size,
    # max_block_bytes, mirror). The same pure NumPy/SciPy steps the root otherwise runs on
    # its main thread (Gram, diagonal check, Morton order, principal geometry blocks).
    root_prepare: tuple | None = None
    # Opt-in with gpu_projection: a nonroot rank whose slab cannot hold any support cell
    # skips the global delta operators it never uses (see _lite_pose).
    lite_without_support: bool = False


def _root_preparation(operators, normals, ns_flag, dense_limit, block_size, max_block_bytes, mirror):
    """Root influence matrix and spatial-block preconditioner inputs of one pose (CPU only)."""
    from scipy import sparse
    count = operators.interpolation.shape[0]
    if count > dense_limit:
        from .ib_root_gpu_blocks import block_layout
        block_layout(count, block_size, max_block_bytes, mirror=mirror)
    gram = operators.gram
    matrix = gram if ns_flag else sum(sparse.diags(normals[:, i]) @ gram @ sparse.diags(normals[:, i]) for i in range(3)).tocsr()
    matrix.eliminate_zeros()
    if np.any(matrix.diagonal() <= 0):
        raise ValueError("The influence matrix has a nonpositive diagonal")
    blocks = None
    if ns_flag and count > dense_limit:
        from .ib_root_gpu import _morton_order
        from .ib_root_gpu_blocks import interpolation_csr, principal_blocks_from_matrix
        interpolation = interpolation_csr(operators.interpolation)
        order = _morton_order(interpolation @ operators.active_coordinates)
        blocks = (interpolation, principal_blocks_from_matrix(matrix, order, block_size=block_size,
                                                              max_block_bytes=max_block_bytes))
    return {"matrix": matrix, "blocks": blocks}


def _support_z_bounds(points, axis, distribution_flag):
    """Lowest/highest z cell any marker's delta window keeps: build_delta_operators' z axis
    arithmetic exactly, so every active cell lies inside (a conservative bound)."""
    from .ib import _SUPPORT
    from ..core2d.ib import distribution_1d
    support = _SUPPORT[distribution_flag]
    h = float(np.diff(axis)[0])
    width = math.ceil(2*support)+1
    coordinate = (points[:,2]-axis[0])/h
    ind = np.ceil(coordinate-support).astype(np.int64)[:,None]+np.arange(width,dtype=np.int64)[None,:]
    keep = distribution_1d(np.abs(ind-coordinate[:,None]),distribution_flag) > 1e-15
    kept = ind[keep]
    return (int(kept.min()), int(kept.max())) if kept.size else None


def _lite_pose(inputs, points, normals, velocity):
    """Pose of a nonroot rank owning no support cell: everything its apply reads (marker
    geometry, empty local support, cell/surface volumes), none of the global operators."""
    from scipy import sparse
    spacing = [float(np.diff(np.asarray(axis, dtype=np.float64))[0]) for axis in inputs.axes]
    cell_volume = float(np.prod(spacing))
    operators = LiteOperators(cell_volume, np.asarray(inputs.areas, dtype=np.float64)*np.cbrt(cell_volume))
    count = len(points)
    empty_columns = sparse.csr_matrix((count, 0))
    empty = np.empty(0, dtype=np.int64)
    return dict(points=points, normals=normals, wall_velocity=velocity, operators=operators,
        interpolation=None, spreading=None, _rank_positions=None, _local_positions=empty.astype(np.intp),
        local_interpolation=empty_columns, _local_transpose=empty_columns.T.tocsr(),
        local_active_indices=empty, _local_zyx=(empty, empty, empty), _root_prepared=None)


@dataclass(frozen=True)
class LiteOperators:
    """The two operator constants a support-free nonroot rank reads (same values as the
    full DeltaOperators3D: cell volume prod(h), surface volumes area*cbrt(cell volume))."""
    cell_volume: float
    surface_volumes: np.ndarray
    active_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))


def prepare_pose(inputs, time, geometry=None):
    if not math.isfinite(time):
        raise ValueError("Boundary time must be finite")
    if geometry is None:
        rotation = rotation_matrix(inputs.omega, time)
        radius = (inputs.points - inputs.center) @ rotation.T
        center = inputs.center + inputs.translation * time
        points = radius + center
        normals = inputs.normals @ rotation.T
        velocity = np.cross(inputs.omega, radius) + inputs.translation
    else:
        points, normals, velocity = geometry
    if inputs.lite_without_support and inputs.root_prepare is None and 'z' not in inputs.periodic_axes:
        bounds = _support_z_bounds(points, np.asarray(inputs.axes[2], dtype=np.float64), inputs.distribution_flag)
        stop = inputs.owned_z_start + inputs.local_shape[0]
        if bounds is not None and (bounds[1] < inputs.owned_z_start or bounds[0] >= stop):
            return _lite_pose(inputs, points, normals, velocity)
    operators = build_delta_operators(points, inputs.axes, inputs.areas,
        distribution_flag=inputs.distribution_flag, periodic_axes=inputs.periodic_axes)
    plane = operators.shape[1] * operators.shape[2]
    # Active global cells are sorted/unique. Every owned z slab is therefore
    # one contiguous compact-column interval: two binary searches per rank
    # give exactly the ascending column positions a full boolean scan selects.
    rank_positions = []
    for start, stop in inputs.owned_ranges:
        first, last = np.searchsorted(operators.active_indices, (start*plane, stop*plane))
        rank_positions.append(np.arange(first, last, dtype=np.intp))
    positions = rank_positions[inputs.rank]
    if len(positions) == operators.interpolation.shape[1]:
        # This rank owns every support cell: selecting all columns in order reproduces the
        # interpolation (same arrays), and its transpose is the operators' cached transpose.
        local_interpolation = operators.interpolation
        local_transpose = operators.interpolation_transpose
    else:
        local_interpolation = operators.interpolation[:, positions].tocsr()
        local_transpose = local_interpolation.T.tocsr()
    active = operators.active_indices[positions] - inputs.owned_z_start*plane
    root = None if inputs.root_prepare is None else _root_preparation(operators, normals, *inputs.root_prepare)
    return dict(points=points, normals=normals, wall_velocity=velocity, operators=operators,
        interpolation=operators.interpolation, spreading=operators.spreading,
        _rank_positions=rank_positions, _local_positions=positions,
        local_interpolation=local_interpolation,
        _local_transpose=local_transpose,
        local_active_indices=active, _local_zyx=np.unravel_index(active, inputs.local_shape),
        _root_prepared=root)


class GeometryPrefetch:
    """At most two submitted poses, including obsolete still-running work.

    This object is owned/called by the main thread. Worker tasks hold only the
    immutable inputs, never the solver/IB instance or this queue. Consequently
    a weakref finalizer can close it without a self-retaining future cycle.
    """
    def __init__(self, inputs, builder=prepare_pose, workers=1):
        if workers not in (1, 2):
            raise ValueError("IB prefetch supports one or two workers (the two stage poses)")
        self.inputs, self.builder, self.workers = inputs, builder, workers
        self._executor = None
        self._futures = OrderedDict()
        self._desired = ()
        self.closed = False
        self.submitted_poses = 0
        self.collected_poses = 0

    @property
    def pending_times(self): return tuple(self._futures)

    def _fill(self):
        for time, future in list(self._futures.items()):
            if time not in self._desired and (future.cancel() or future.done()):
                del self._futures[time]
        for time in self._desired:
            if time not in self._futures and len(self._futures) < 2:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="ib-geometry")
                self._futures[time] = self._executor.submit(self.builder, self.inputs, time)
                self.submitted_poses += 1

    def prepare(self, times):
        if self.closed: raise RuntimeError("IB geometry prefetch is closed")
        values = tuple(dict.fromkeys(float(t) for t in times))
        if len(values) > 2 or any(not math.isfinite(t) for t in values):
            raise ValueError("IB prefetch requires at most two finite stage times")
        self._desired = values
        self._fill()

    def take(self, time):
        if self.closed: raise RuntimeError("IB geometry prefetch is closed")
        if time not in self._desired: return None
        self._fill()
        # Repeated prepare/rollback calls may leave an obsolete running pose.
        # Keep it within the two-task bound until done, then admit the request.
        while time not in self._futures:
            stale = next(f for t, f in self._futures.items() if t not in self._desired)
            try: stale.result()
            except Exception: pass  # Not a requested/applied pose; never activated.
            self._fill()
        future = self._futures[time]
        try: return future.result()
        finally:
            del self._futures[time]
            self.collected_poses += 1
            self._desired = tuple(t for t in self._desired if t != time)
            self._fill()

    def close(self, wait=True):
        if self.closed: return
        self.closed = True
        self._desired = ()
        for future in self._futures.values(): future.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=wait, cancel_futures=True)
        self._futures.clear()


__all__ = ["PoseInputs", "GeometryPrefetch", "prepare_pose"]
