"""Exact compact-support IB projection for distributed owned z slabs.

No global Eulerian field is allocated or collected. Each rank holds only its
owned slab and the replicated surface/compact-support geometry. Four values
(rho and three momenta) per *active support cell* are sent to the group's root.
Only that root owns a sparse geometry Gram/LU and solves the original reference
influence system. It broadcasts marker impulses; each rank spreads only to its
owned cells and adds the exact kinetic-energy change locally.

The default uses the existing root CPU sparse, matrix-free exact-density
solver. Explicit ``linear_solver='root_gpu'`` instead uses a root-only bounded
small dense Cholesky or large sparse PCG with spatial block preconditioning;
the same original density-weighted operator determines accepted solutions.
No surface-squared matrix is replicated across GPUs. Communication remains
O(active-support + marker-count), not a volume collective. Moving geometry
uses two cached poses. No regularization/fallback follows a failed solve.
"""
from __future__ import annotations

import hashlib
import json
import math
import weakref
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .ib import ImmersedBoundary3D, build_delta_operators
from .nvtx import nvtx_range


class _PredictorBad(Exception):
    """Async IB-7a: the deferred predictor check failed (the original returns before projecting)."""


@dataclass
class _GPUStage:
    q: object
    early: dict | None
    cache: dict | None = None
    active: object = None
    values: object = None
    point_scaled: object = None
    local_dm: object = None
    payload: str | None = None
    error: str = ""


class DistributedImmersedBoundary3D(ImmersedBoundary3D):
    """Project ``q[5,nz_owned,ny,nx]`` collectively, without field replication.

    ``owned_z_start`` and ``owned_z_stop`` are global cell-index bounds, not
    coordinates. The ranges must partition the complete global z axis exactly.
    ``root`` is a rank *within* ``process_group``. All ranks call ``apply`` at
    the same stage time and with the same dt. Gloo uses CPU communication;
    NCCL uses the current CUDA device (set it before constructing this class).

    Float64 NumPy/Torch CPU states and float64 Torch CUDA states are supported.
    A noncontiguous owned view is safe: only compact, explicitly indexed cells
    are read/written. Halo exchange remains the fluid solver's responsibility.
    Returned diagnostics and marker forces are global and identical on every
    rank; the solver must not sum the returned loads again.

    ``density_mode`` and the projection equations are inherited unchanged.
    ``linear_solver=direct/cg`` uses the reference root CPU sparse solve.
    Explicit ``root_gpu`` requires exact density; at most2048 markers it uses
    root-only exact Cholesky, otherwise sparse matrix-free PCG with Morton
    principal-block Cholesky. Limits are explicit constructor arguments. Only
    root constructs a GPU helper; numerical failure never selects another path.
    """

    def __init__(self, mesh, axes, *, owned_z_start, owned_z_stop,
                 process_group=None, root=0, max_compact_exchange_bytes=512 * 1024**2,
                 density_mode="exact", root_gpu_dense_limit=2048,
                 root_gpu_block_size=256, root_gpu_max_block_bytes=512*1024**2,
                 root_gpu_graph_batch_size=0, root_gpu_coalesced_blocks=False,
                 geometry_prefetch=False, geometry_prefetch_workers=1, gpu_projection=False, **kwargs):
        import torch
        import torch.distributed as dist
        self._torch, self._dist = torch, dist
        self.process_group = process_group
        self._distributed = dist.is_available() and dist.is_initialized()
        if process_group is not None and not self._distributed:
            raise ValueError("process_group requires initialized torch.distributed")
        self.rank = dist.get_rank(process_group) if self._distributed else 0
        self.world_size = dist.get_world_size(process_group) if self._distributed else 1
        if self.rank < 0:
            raise ValueError("This process is not a member of process_group")
        valid_root = isinstance(root, int) and 0 <= root < self.world_size
        self.root = root if valid_root else 0
        self._backend = str(dist.get_backend(process_group)) if self._distributed else "gloo"
        if self._backend not in ("gloo", "nccl"):
            raise ValueError("Distributed IB supports Gloo CPU or NCCL CUDA collectives")
        self._comm_device = torch.device("cuda", torch.cuda.current_device()) if self._backend == "nccl" else torch.device("cpu")
        # All control collectives retain their original order and type. Device
        # fill avoids a fresh host-created CUDA tensor at every success check.
        self._error_control = torch.empty(1, dtype=torch.int64, device=self._comm_device)
        self._text_length = torch.empty(1, dtype=torch.int64, device=self._comm_device)
        self._text_bytes = torch.empty(0, dtype=torch.uint8, device=self._comm_device)
        self._text_host = None
        self._stage_control = torch.empty(2, dtype=torch.float64, device=self._comm_device)
        self._stage_scalars = tuple(self._stage_control.unbind())
        self._stage_receives = [torch.empty_like(self._stage_control) for _ in range(self.world_size)] if self._distributed else []
        self.geometry_prefetch = geometry_prefetch
        # Opt-in device-resident apply (NCCL root_gpu exact only): support state, root
        # projection, spreading and scatter stay on the GPU; see _apply_gpu.
        self.gpu_projection = gpu_projection
        self._gpu_pose = None
        self._lazy_point_force = None
        self._closed = False
        self._geometry_prefetch = None
        self._prefetch_finalizer = None
        requested_solver = kwargs.get("linear_solver","direct")
        self._uses_root_gpu = requested_solver=="root_gpu"
        self._root_gpu_device = kwargs.get("solve_device")
        self._root_gpu_solver = None
        self.root_gpu_dense_limit = root_gpu_dense_limit
        self.root_gpu_block_size = root_gpu_block_size
        self.root_gpu_max_block_bytes = root_gpu_max_block_bytes
        self.root_gpu_graph_batch_size = root_gpu_graph_batch_size
        self.root_gpu_coalesced_blocks = root_gpu_coalesced_blocks
        axes = tuple(np.asarray(axis, dtype=np.float64) for axis in axes)
        local_error = "root must be a valid rank within the participating process group" if not valid_root else ""
        if local_error:
            pass
        elif len(axes) != 3 or any(axis.ndim != 1 for axis in axes):
            local_error = "axes must contain three one-dimensional global xyz arrays"
        elif (not isinstance(owned_z_start, (int, np.integer)) or
              not isinstance(owned_z_stop, (int, np.integer)) or
              not 0 <= owned_z_start < owned_z_stop <= len(axes[2])):
            local_error = "owned_z_start/stop must define a nonempty in-domain global z range"
        elif requested_solver not in ("direct", "cg", "root_gpu"):
            local_error = "distributed IB linear_solver must be direct, cg or root_gpu"
        elif type(geometry_prefetch) is not bool:
            local_error = "geometry_prefetch must be a bool"
        elif self._uses_root_gpu and density_mode!="exact":
            local_error = "root_gpu requires density_mode=exact; no approximate-density fallback"
        elif self._uses_root_gpu and self._root_gpu_device is not None and not str(self._root_gpu_device).startswith("cuda"):
            local_error = "root_gpu solve_device must be a CUDA device"
        elif self._uses_root_gpu and self.rank==self.root and self._backend=="nccl" and self._root_gpu_device is not None and torch.device(self._root_gpu_device)!=self._comm_device:
            local_error = "NCCL root_gpu solve_device must match the root's current CUDA device"
        elif not self._uses_root_gpu and kwargs.get("solve_device") not in (None, "cpu"):
            local_error = "distributed IB solves on root CPU; solve_device must be None or cpu"
        elif (not isinstance(root_gpu_dense_limit,int) or root_gpu_dense_limit<0 or
              not isinstance(root_gpu_block_size,int) or root_gpu_block_size<1 or
              not isinstance(root_gpu_max_block_bytes,int) or root_gpu_max_block_bytes<1):
            local_error = "Invalid root GPU dense limit, block size or memory limit"
        elif type(root_gpu_graph_batch_size) is not int or root_gpu_graph_batch_size not in (0,8):
            local_error = "root_gpu_graph_batch_size must be0 or8"
        elif root_gpu_graph_batch_size and (not self._uses_root_gpu or kwargs.get('ns_flag',1)!=1):
            local_error = "root_gpu_graph_batch_size8 requires root_gpu exact NS"
        elif type(root_gpu_coalesced_blocks) is not bool:
            local_error = "root_gpu_coalesced_blocks must be a bool"
        elif root_gpu_coalesced_blocks and (not self._uses_root_gpu or kwargs.get('ns_flag',1)!=1 or root_gpu_graph_batch_size!=8):
            local_error = "root_gpu_coalesced_blocks requires root_gpu exact NS graph8"
        elif (not isinstance(max_compact_exchange_bytes, int) or max_compact_exchange_bytes < 1):
            local_error = "max_compact_exchange_bytes must be a positive integer"
        elif type(gpu_projection) is not bool:
            local_error = "gpu_projection must be a bool"
        elif gpu_projection and (self._backend != "nccl" or not self._uses_root_gpu or density_mode != "exact"):
            local_error = "gpu_projection requires NCCL CUDA states and the root_gpu exact-density solver"
        self._sync_error(local_error, "initialization")
        self.owned_z_start, self.owned_z_stop = int(owned_z_start), int(owned_z_stop)
        self.max_compact_exchange_bytes = max_compact_exchange_bytes
        interval = torch.tensor([self.owned_z_start, self.owned_z_stop, self.root], dtype=torch.int64, device=self._comm_device)
        if self._distributed:
            intervals = [torch.empty_like(interval) for _ in range(self.world_size)]
            dist.all_gather(intervals, interval, group=process_group)
            entries = [item.cpu().tolist() for item in intervals]
            if len({int(item[2]) for item in entries}) != 1:
                raise RuntimeError("Distributed IB root must agree on every rank")
            self._owned_ranges = [tuple(int(value) for value in item[:2]) for item in entries]
        else:
            self._owned_ranges = [(self.owned_z_start, self.owned_z_stop)]
        ordered = sorted(self._owned_ranges)
        if ordered[0][0] != 0 or ordered[-1][1] != len(axes[2]) or any(a[1] != b[0] for a, b in zip(ordered[:-1], ordered[1:])):
            raise ValueError("Owned z ranges must partition the global z axis exactly, without gaps or overlap")
        self.local_shape = (self.owned_z_stop - self.owned_z_start, len(axes[1]), len(axes[0]))
        if self._uses_root_gpu:
            # The reference constructor still owns geometry validation. GPU
            # execution is an explicit distributed override, not a fallback.
            kwargs = dict(kwargs,linear_solver="direct",solve_device=None)
        error = ""
        try:
            super().__init__(mesh, axes, density_mode=density_mode, **kwargs)
        except (ValueError, RuntimeError, MemoryError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._sync_error(error, "operator initialization")
        self.linear_solver = requested_solver
        if geometry_prefetch:
            # A worker cannot observe callers editing the rigid reference
            # inputs midway through a pose. This explicit opt-in seals copies.
            for name in ("reference_points", "reference_normals", "areas", "rotation_center", "omega", "translation_velocity"):
                value = getattr(self, name).copy(); value.flags.writeable = False
                setattr(self, name, value)
            axes_copy = tuple(axis.copy() for axis in self.axes)
            for axis in axes_copy: axis.flags.writeable = False
            self.axes = axes_copy
            from .ib_geometry_prefetch import GeometryPrefetch
            self._geometry_prefetch = GeometryPrefetch(self._pose_inputs(), builder=self._pose_builder(),
                                                       workers=int(geometry_prefetch_workers))
            self._prefetch_finalizer = weakref.finalize(self, self._geometry_prefetch.close, wait=False)
        # A geometry/parameter mismatch would silently produce different
        # interpolation columns. Verify identical replicated inputs once.
        digest = hashlib.sha256()
        for array in (*self.axes, self.reference_points, self.reference_normals, self.areas,
                      self.rotation_center, self.omega, self.translation_velocity):
            digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
            digest.update(str(array.shape).encode())
        if self.body_groups is not None:
            # Several rigid bodies: the marker assignment and every body's motion must agree too.
            digest.update(repr(self.body_names).encode())
            for indices, omega, center, translation in self.body_groups:
                digest.update(np.ascontiguousarray(indices, dtype=np.int64).tobytes())
                for array in (omega, center, translation):
                    digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
        digest.update(repr((self.ns_flag, self.distribution_flag, self.periodic_axes,
                            self.density_mode, self.tolerance, self.max_iterations, self.linear_solver,
                            self.root_gpu_dense_limit,self.root_gpu_block_size,self.root_gpu_max_block_bytes,
                            self.root_gpu_graph_batch_size,self.root_gpu_coalesced_blocks,self.geometry_prefetch,
                            self.gpu_projection)).encode())
        local_digest = digest.hexdigest()
        expected = self._broadcast_text(local_digest if self.rank == self.root else None, self.root)
        self._sync_error("replicated geometry/parameters differ across ranks" if local_digest != expected else "", "geometry agreement")

    def _global_rank(self, rank):
        if not self._distributed or self.process_group is None:
            return rank
        return self._dist.get_global_rank(self.process_group, rank)

    def _broadcast_text(self, text, owner):
        """Small UTF-8 metadata, never Python-object/full-field collectives."""
        if not self._distributed:
            return text or ""
        torch, dist = self._torch, self._dist
        payload = (text or "").encode("utf8") if self.rank == owner else b""
        count = self._text_length
        count.fill_(len(payload))
        dist.broadcast(count, src=self._global_rank(owner), group=self.process_group)
        size = int(count.item())
        if size == 0:
            return ""
        if self._text_bytes.numel() < size:
            self._text_bytes = torch.empty(size, dtype=torch.uint8, device=self._comm_device)
        data = self._text_bytes[:size]
        if self.rank == owner:
            source = np.frombuffer(payload, dtype=np.uint8)
            if self._comm_device.type == "cpu":
                data.numpy()[:] = source
            else:
                if self._text_host is None or self._text_host.numel() < size:
                    self._text_host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                host = self._text_host[:size]
                host.numpy()[:] = source
                data.copy_(host, non_blocking=True)
        dist.broadcast(data, src=self._global_rank(owner), group=self.process_group)
        return data.cpu().numpy().tobytes().decode("utf8")

    def _sync_error(self, error, phase):
        """Make local validation/geometry failures visible to every rank."""
        failed = self.rank if error else self.world_size
        if self._distributed:
            value = self._error_control
            value.fill_(failed)
            self._dist.all_reduce(value, op=self._dist.ReduceOp.MIN, group=self.process_group)
            failed = int(value.item())
        if failed != self.world_size:
            message = self._broadcast_text(error if self.rank == failed else None, failed)
            raise RuntimeError(f"Distributed IB {phase} failed on rank {failed}: {message}")

    def _device_root_preparation(self):
        """IB-9: the root builds the Gram, Morton order and principal blocks on the device
        for the large spatial-block strategy, using the pose normals for a normal constraint."""
        return bool(getattr(self, "gpu_projection", False) and self._uses_root_gpu
                    and len(self.reference_points) > self.root_gpu_dense_limit)

    def _pose_inputs(self):
        from .ib_geometry_prefetch import PoseInputs
        root_prepare = None
        if self.rank == self.root and self._uses_root_gpu and not self._device_root_preparation():
            root_prepare = (int(self.ns_flag), int(self.root_gpu_dense_limit), int(self.root_gpu_block_size),
                            int(self.root_gpu_max_block_bytes), bool(self.root_gpu_coalesced_blocks))
        return PoseInputs(self.reference_points, self.reference_normals, self.areas, self.axes,
            self.rotation_center, self.omega, self.translation_velocity, self.distribution_flag,
            self.periodic_axes, tuple(self._owned_ranges), self.rank, self.owned_z_start, self.local_shape,
            root_prepare, lite_without_support=bool(self.gpu_projection and self.rank != self.root),
            bodies=self.body_groups,local_spacing=self.local_spacing,
            local_normal_slab=bool(self.gpu_projection and self.rank != self.root and not self.ns_flag))

    def _prefetch_inputs_unchanged(self):
        source = self._geometry_prefetch.inputs
        arrays = ((source.points, self.reference_points), (source.normals, self.reference_normals),
            (source.areas, self.areas), (source.center, self.rotation_center), (source.omega, self.omega),
            (source.translation, self.translation_velocity), *zip(source.axes, self.axes))
        return (len(self.axes) == 3 and all(old is new and not old.flags.writeable for old, new in arrays)
            and source.bodies is self.body_groups
            and source.local_spacing == self.local_spacing
            and source.distribution_flag == self.distribution_flag and source.periodic_axes == self.periodic_axes
            and source.owned_ranges == tuple(self._owned_ranges) and source.rank == self.rank
            and source.owned_z_start == self.owned_z_start and source.local_shape == self.local_shape)

    def prepare_step(self, time, dt):
        """Opt-in pure CPU preparation of the two exact SSPRK3 stage poses.

        Additional pending CPU poses are bounded by two. The active two-pose
        cache, GPU helpers, counters and collectives are main-thread-only.
        Geometry failures are raised at the matching apply, as before.
        """
        if self._closed: raise RuntimeError("Distributed IB has been closed")
        if not self.geometry_prefetch: return
        if getattr(self.geometry, "__func__", None) is not ImmersedBoundary3D.geometry:
            raise ValueError("geometry_prefetch requires the standard immutable rigid geometry")
        if not math.isfinite(time) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("IB prefetch requires finite time and positive finite dt")
        if not self._prefetch_inputs_unchanged():
            self._geometry_prefetch.prepare(())
            return  # Report in apply's original collective geometry-error phase.
        times = (float(time + dt), float(time + .5*dt)) if self.moving else ()
        self._geometry_prefetch.prepare(t for t in times if t not in self._operator_cache)

    def close(self):
        """Release the optional CPU queue; idempotent and device independent."""
        self._closed = True
        if self._prefetch_finalizer is not None and self._prefetch_finalizer.alive:
            self._geometry_prefetch.close(wait=True)
            self._prefetch_finalizer.detach()

    @property
    def prefetch_stats(self):
        queue = self._geometry_prefetch
        return dict(enabled=self.geometry_prefetch, closed=self._closed,
            worker_started=queue is not None and queue._executor is not None,
            pending_poses=len(queue.pending_times) if queue is not None else 0,
            pending_times=list(queue.pending_times) if queue is not None else [],
            submitted_poses=queue.submitted_poses if queue is not None else 0,
            collected_poses=queue.collected_poses if queue is not None else 0,
            maximum_pending_poses=2, worker_backend="CPU_numpy_scipy_only")

    def _update_operators(self, time):
        if self._geometry_prefetch is not None and not self._prefetch_inputs_unchanged():
            raise ValueError("Immutable IB geometry prefetch inputs were replaced or unsealed")
        if self._operator_time is not None and (not self.moving or time == self._operator_time):
            return
        if time in self._operator_cache:
            entry = self._operator_cache.pop(time)
            self._operator_cache[time] = entry
            for name, value in entry.items():
                setattr(self, name, value)
            self._operator_time = time
            return
        with nvtx_range("ib:pose_take"):
            prepared = self._geometry_prefetch.take(time) if self._geometry_prefetch is not None else None
        if prepared is None:
            with nvtx_range("ib:pose_build"):
                prepared = self._pose_builder()(self._pose_inputs(), time, self.geometry(time))
        if "_device_part" in prepared:
            with nvtx_range("ib:pose_device"):
                prepared = self._finish_device_pose(prepared, time)
        with nvtx_range("ib:pose_commit"):
            self._commit_pose(time, prepared)

    def _device_pose_enabled(self):
        """IB-10 (opt-in PCC_IB_ROOT_FAST=...,devpose): the root's pose operators are assembled on its GPU
        (ib_pose_gpu); the prefetch worker only builds the per-axis part. Same arrays as the CPU pose."""
        from .ib_root_gpu_graph import fast_options
        return (self.ns_flag and self.local_spacing is None and "devpose" in fast_options() and self.rank == self.root and self._device_root_preparation()
                and not self.periodic_axes)

    def _pose_builder(self):
        if not self.ns_flag and not self.periodic_axes and self._device_root_preparation():
            from .ib_pose_gpu import prepare_normal_pose
            return prepare_normal_pose
        if self._device_pose_enabled():
            from .ib_pose_gpu import prepare_pose_part
            return prepare_pose_part
        from .ib_geometry_prefetch import prepare_pose
        return prepare_pose

    def _finish_device_pose(self, prepared, time):
        """IB-10: assemble the per-axis part on the root's GPU (the prebuild side stream, so it overlaps the fluid
        kernels; the compute stream waits for it). A pose outside IB-10's scope is built on the CPU instead."""
        import cupy as cp
        from .ib_pose_gpu import finish_device_pose
        from .ib_root_gpu_graph import ib_side_stream
        device = self._comm_device
        with cp.cuda.Device(device.index):
            side = getattr(self, "_prebuild_stream", None)
            if side is None:
                side = self._prebuild_stream = ib_side_stream(cp)
            try:
                with side:
                    full = finish_device_pose(cp, prepared, self._pose_inputs())
            finally:
                done = cp.cuda.Event()
                done.record(side)
                pointer = self._torch.cuda.current_stream(device).cuda_stream
                compute = cp.cuda.Stream.null if pointer == 0 else cp.cuda.ExternalStream(pointer)
                compute.wait_event(done)
        if full is None:
            from .ib_geometry_prefetch import prepare_pose
            full = prepare_pose(self._pose_inputs(), time,
                                (prepared["points"], prepared["normals"], prepared["wall_velocity"]))
        return full

    def _commit_pose(self, time, prepared):
        ops = prepared["operators"]
        markers, active = len(prepared["points"]), len(ops.active_indices)
        # Only root allocates the sparse Gram or a factorization. Every rank
        # may retain compact surface geometry, never a dense surface matrix.
        matrix = None
        root_prepared = prepared.get("_root_prepared")
        if self.rank == self.root and root_prepared is not None:
            # Built by the pose builder (prefetch worker or synchronous): same steps, same order.
            matrix = root_prepared["matrix"]
        elif self.rank == self.root:
            if self._uses_root_gpu and markers > self.root_gpu_dense_limit:
                # Reject an impossible explicit block/mirror budget before
                # constructing even the accurate host Gram used below.
                from .ib_root_gpu_blocks import block_layout
                block_layout(markers, self.root_gpu_block_size, self.root_gpu_max_block_bytes,
                             mirror=self.root_gpu_coalesced_blocks)
            if self._device_root_preparation():
                matrix = None   # IB-9: built (and its diagonal checked) on the device by _root_helper
            else:
                gram = ops.gram
                normals = prepared["normals"]
                matrix = gram if self.ns_flag else sum(sparse.diags(normals[:, i]) @ gram @ sparse.diags(normals[:, i]) for i in range(3)).tocsr()
                matrix.eliminate_zeros()
                if np.any(matrix.diagonal() <= 0):
                    raise ValueError("The influence matrix has a nonpositive diagonal")
        # Root stores four host active variables and at most four device
        # receive variables per active cell. Transfers are concurrent batched
        # P2P, never a padded P*max_local_support allocation.
        exchange_bytes = 8 * (8 * active + 3 * markers)
        if exchange_bytes > self.max_compact_exchange_bytes:
            raise MemoryError(f"Compact IB exchange requires {exchange_bytes} bytes; exceeds max_compact_exchange_bytes={self.max_compact_exchange_bytes}")
        # Commit only after every CPU preparation/guard succeeds. No worker
        # mutates the current geometry, factor cache or build diagnostics.
        for name, value in prepared.items(): setattr(self, name, value)
        self.matrix = matrix
        self._local_torch_indices = {}
        self.compact_exchange_bytes = exchange_bytes
        self._factor = None
        self._root_gpu_solver = None
        self._gpu_pose = None
        self._gram_nnz = None
        self._operator_time = time
        self.operator_builds += 1
        names = ("points", "normals", "wall_velocity", "operators", "interpolation", "spreading",
            "matrix", "_factor", "_root_gpu_solver", "_rank_positions", "_local_positions", "local_interpolation",
            "local_active_indices", "_local_zyx", "_local_torch_indices", "compact_exchange_bytes",
            "_root_prepared", "_gpu_pose", "_gram_nnz")
        names += ("_local_transpose",)
        self._operator_cache[time] = {name: getattr(self, name) for name in names}
        while len(self._operator_cache) > 2:
            self._operator_cache.popitem(last=False)

    def _solve_exact(self,rhs,rho):
        if not self._uses_root_gpu:
            return super()._solve_exact(rhs,rho)
        if self.rank!=self.root:
            raise RuntimeError("Root GPU influence solve was called on a nonroot rank")
        helper = self._root_helper()
        previous = helper.factorizations
        result = helper.solve(rhs,rho)
        self.factorizations += helper.factorizations-previous
        return result

    def _root_helper(self):
        """This pose's root GPU influence solver, constructed once per pose (cached with it)."""
        if self._root_gpu_solver is None:
            from .ib_root_gpu import RootGPUInfluenceSolve
            device = self._root_gpu_device
            if device is None:
                device = str(self._comm_device) if self._backend=="nccl" else f"cuda:{self._torch.cuda.current_device()}"
            precomputed = (getattr(self, "_root_prepared", None) or {}).get("blocks")
            if self.matrix is None and self._device_root_preparation():
                with nvtx_range("ib:device_prepare"):
                    precomputed = self._device_prepare(device)
            with nvtx_range("ib:solver_setup"):
                self._root_gpu_solver = RootGPUInfluenceSolve(self.operators,self.normals,self.ns_flag,device,
                    tolerance=self.tolerance,max_iterations=self.max_iterations,
                    small_dense_limit=self.root_gpu_dense_limit,block_size=self.root_gpu_block_size,
                    max_block_bytes=self.root_gpu_max_block_bytes,graph_batch_size=self.root_gpu_graph_batch_size,
                    coalesced_blocks=self.root_gpu_coalesced_blocks,
                    geometry_matrix=self.matrix if self.ns_flag else None,
                    normal_geometry_matrix=self.matrix if not self.ns_flag else None,
                    precomputed_blocks=precomputed)
            self.factorizations += self._root_gpu_solver.preconditioner_setups
            self._operator_cache[self._operator_time]["_root_gpu_solver"] = self._root_gpu_solver
        return self._root_gpu_solver

    def _device_prepare(self, device):
        """IB-9: device Gram/Morton/blocks for this pose (cached with it); host fallback on overflow."""
        import cupy as cp
        from .ib_gpu_kernels import device_root_preparation
        with cp.cuda.Device(int(str(device).split(":", 1)[1]) if ":" in str(device) else 0):
            I, prepared, nnz = device_root_preparation(cp, self.operators.interpolation,
                self.operators.active_coordinates, block_size=self.root_gpu_block_size,
                max_block_bytes=self.root_gpu_max_block_bytes, normals=None if self.ns_flag else self.normals)
        if prepared is None:
            # More Gram neighbours than the device kernel holds per row: the host construction.
            from .ib_geometry_prefetch import _root_preparation
            ops = self.operators
            if getattr(ops, "device_resident", False):
                from .ib import DeltaOperators3D
                ops = DeltaOperators3D(ops.interpolation.get(), None, ops.active_indices,
                                       ops.active_coordinates.get(), ops.cell_volume, ops.surface_volumes, ops.shape)
            host = _root_preparation(ops, self.normals, int(self.ns_flag), int(self.root_gpu_dense_limit),
                int(self.root_gpu_block_size), int(self.root_gpu_max_block_bytes), bool(self.root_gpu_coalesced_blocks))
            self.matrix = host["matrix"]
            nnz, prepared = self.matrix.nnz, host["blocks"]
        else:
            prepared = (I, prepared)
        self._gram_nnz = int(nnz)
        entry = self._operator_cache.get(self._operator_time)
        if entry is not None:
            entry["_gram_nnz"] = self._gram_nnz
            entry["matrix"] = self.matrix
        return prepared

    def support_clear_of_faces(self, layout, periodic_axes=()):
        """True if this rank's support cells avoid its three z face planes and the x/y rims
        (the cells the split DC face pass and the far-field rim reset write)."""
        z, y, x = self._local_zyx
        if not len(z):
            return True
        n, ny, nx = layout.local_nz, layout.ny, layout.nx
        ok = int(z.min()) >= 3 and int(z.max()) < n - 3
        if 'y' not in periodic_axes:
            ok = ok and int(y.min()) >= 3 and int(y.max()) < ny - 3
        if 'x' not in periodic_axes:
            ok = ok and int(x.min()) >= 3 and int(x.max()) < nx - 3
        return bool(ok)

    def _before_support_read(self):
        """Solver hook (ib_dc_overlap): finish the deferred DC face planes first if this rank's
        current-pose support is not clear of them. Local and non-collective."""
        hook = getattr(self, "_support_read_hook", None)
        if hook is not None and not self.support_clear_of_faces(hook[1], hook[2]):
            hook[0]()

    def _read_active(self, q):
        is_torch = isinstance(q, self._torch.Tensor)
        if is_torch:
            key = str(q.device)
            if key not in self._local_torch_indices:
                self._local_torch_indices[key] = tuple(self._torch.tensor(axis, device=q.device, dtype=self._torch.int64) for axis in self._local_zyx)
            indices = self._local_torch_indices[key]
            selected = q[:, indices[0], indices[1], indices[2]]
            active = selected.detach().cpu().numpy().astype(np.float64, copy=True)
            packed = selected[:4].T.contiguous().to(self._comm_device)
        else:
            indices = self._local_zyx
            active = np.asarray(q[:, indices[0], indices[1], indices[2]], dtype=np.float64).copy()
            packed = self._torch.as_tensor(active[:4].T.copy(), device=self._comm_device)
        return active, packed, indices

    def _gather_compact(self, packed):
        """Batched variable-length P2P: buffers contain support cells only."""
        values = None
        if self.rank == self.root:
            values = np.empty((4, len(self.operators.active_indices)), dtype=np.float64)
            values[:, self._local_positions] = packed.cpu().numpy().T
        if self._distributed:
            operations, receives = [], []
            if self.rank == self.root:
                for peer, positions in enumerate(self._rank_positions):
                    if peer == self.root or not len(positions):
                        continue
                    receive = self._torch.empty((len(positions), 4), dtype=self._torch.float64, device=self._comm_device)
                    operations.append(self._dist.P2POp(self._dist.irecv, receive, self._global_rank(peer), group=self.process_group))
                    receives.append((positions, receive))
            elif len(self._local_positions):
                operations.append(self._dist.P2POp(self._dist.isend, packed, self._global_rank(self.root), group=self.process_group))
            if operations:
                requests = self._dist.batch_isend_irecv(operations)
                for request in requests:
                    request.wait()
            for positions, receive in receives:
                values[:, positions] = receive.cpu().numpy().T
        return values

    def _root_projection(self, values, dt, time):
        rho, momentum = values[0], values[1:4].T
        I, ops = self.interpolation, self.operators
        rho_wall, momentum_wall = I @ rho, I @ momentum
        if self.density_mode == "exact":
            mismatch = self.wall_velocity - I @ (momentum / rho[:, None])
            solve = lambda rhs: self._solve_exact(rhs, rho)
        else:
            mismatch = rho_wall[:, None] * self.wall_velocity - momentum_wall
            solve = self._solve
        if self.ns_flag:
            point_scaled, residual, iterations = solve(mismatch)
        else:
            normal_scaled, residual, iterations = solve(np.einsum("ij,ij->i", mismatch, self.normals))
            point_scaled = normal_scaled[:, None] * self.normals
        dm = ops.interpolation_transpose @ point_scaled
        new_momentum = momentum + dm
        de = (np.sum(new_momentum**2, axis=1) - np.sum(momentum**2, axis=1)) / (2 * rho)
        momentum_trace, velocity_trace = (I @ new_momentum) / rho_wall[:, None], I @ (new_momentum / rho[:, None])
        trace = velocity_trace if self.density_mode == "exact" else momentum_trace
        slip = trace - self.wall_velocity
        normal_slip = np.einsum("ij,ij->i", slip, self.normals)
        measure = np.linalg.norm(slip, axis=1) if self.ns_flag else abs(normal_slip)
        point_impulse, grid_impulse = point_scaled * ops.cell_volume, dm * ops.cell_volume
        force = -grid_impulse.sum(axis=0) / dt
        center = self.rotation_center + self.translation_velocity * time
        torque = -np.cross(ops.active_coordinates - center, grid_impulse).sum(axis=0) / dt
        point_torque = -np.cross(self.points - center, point_impulse).sum(axis=0) / dt
        work = float(np.sum(de) * ops.cell_volume / dt)
        surface_work = float(np.sum(point_impulse * self.wall_velocity) / dt)
        dissipation = float(.5 * np.sum(dm**2 / rho[:, None]) * ops.cell_volume / dt)
        def trace_error(value):
            difference = value - self.wall_velocity
            return np.linalg.norm(difference, axis=1) if self.ns_flag else abs(np.einsum("ij,ij->i", difference, self.normals))
        diagnostic = {"time": float(time), "force": force.tolist(), "torque": torque.tolist(),
            "force_on_body": force.tolist(), "torque_on_body": torque.tolist(),
            "wall_slip_linf": float(measure.max()), "wall_slip_rms": float(np.sqrt(np.mean(measure**2))),
            "normal_slip_linf": float(abs(normal_slip).max()),
            "tangential_slip_linf": float(np.linalg.norm(slip - normal_slip[:, None] * self.normals, axis=1).max()),
            "solve_relative_residual": residual, "linear_relative_residual": residual, "linear_iterations": iterations,
            "wall_error_max": float(measure.max()), "work_rate": work, "surface_work_rate": surface_work,
            "projection_dissipation_rate": dissipation, "exact_energy_identity_error": abs(work - surface_work + dissipation),
            "momentum_trace_wall_error": float(trace_error(momentum_trace).max()),
            "velocity_trace_wall_error": float(trace_error(velocity_trace).max()),
            "force_balance_error": float(np.linalg.norm(grid_impulse.sum(axis=0) - point_impulse.sum(axis=0))),
            "torque_balance_error": float(np.linalg.norm(torque - point_torque)),
            "delta_partition_error": ops.partition_error, "lagrangian_points": len(self.points),
            "active_cells": len(ops.active_indices), "matrix_nnz": self.matrix.nnz,
            "linear_solver": "distributed_root_matrix_free_pcg_geometry_lu" if self.density_mode == "exact" else "distributed_root_" + self.linear_solver,
            "density_mode": self.density_mode, "operator_builds": self.operator_builds, "factorizations": self.factorizations,
            "forcing_energy_convention": "preserve_internal_energy", "distributed_world_size": self.world_size,
            "distributed_root": self.root, "flow_communication": "compact_active_support_only",
            "compact_exchange_peak_bytes": self.compact_exchange_bytes, "dense_surface_matrix_allocated": False,
            "compact_exchange_estimate_excludes": "local support state, geometry CSR/LU, and root PCG scratch arrays",
            "root_sparse_factor_nnz": (self._factor.L.nnz + self._factor.U.nnz) if self._factor is not None else 0}
        if self._uses_root_gpu:
            diagnostic.update(self._root_gpu_solver.last_info)
            diagnostic["linear_solver"] = "distributed_root_gpu_exact"
            diagnostic["dense_surface_matrix_allocated"] = self._root_gpu_solver.strategy=="small_dense"
            diagnostic["dense_surface_matrix_root_only"] = True
            diagnostic["root_gpu_allocated_ranks"] = [self.root]
        if self.body_groups is not None:
            diagnostic["body_names"] = list(self.body_names)
            diagnostic["body_force"], diagnostic["body_torque"] = self.body_loads(point_impulse, self.points, dt, time)
        return point_scaled, diagnostic

    # ------------------------------------------------------------------
    # Opt-in GPU-resident apply (gpu_projection=True)
    # ------------------------------------------------------------------
    # Same collectives in the same order, same equations and the same root solve. The support
    # state never leaves the GPU: the root forms the projection with CuPy, spreads with
    # deterministic CSR row products whose operation order is SciPy's (ib_gpu_kernels), and every
    # rank updates its owned support cells. Normal Gram preconditioning and independent group
    # solves can change PCG rounding. The original density-weighted residual is checked.

    @property
    def last_point_force(self):
        lazy = self.__dict__.get("_lazy_point_force")
        if lazy is not None:
            self._materialize_point_force()
        return self.__dict__.get("_last_point_force_value")

    @last_point_force.setter
    def last_point_force(self, value):
        self.__dict__["_lazy_point_force"] = None
        self.__dict__["_last_point_force_value"] = value

    @property
    def last_point_force_density(self):
        if self.__dict__.get("_lazy_point_force") is not None:
            self._materialize_point_force()
        return self.__dict__.get("_last_point_force_density_value")

    @last_point_force_density.setter
    def last_point_force_density(self, value):
        self.__dict__["_last_point_force_density_value"] = value

    def _materialize_point_force(self):
        impulses, cell_volume, dt, surface_volumes = self.__dict__["_lazy_point_force"]
        self.__dict__["_lazy_point_force"] = None
        force = impulses.cpu().numpy() * cell_volume / dt   # the host path's expression
        self.__dict__["_last_point_force_value"] = force
        self.__dict__["_last_point_force_density_value"] = force / surface_volumes[:, None]

    def _sync_device_error(self, bad, message, phase):
        """_sync_error for a device-side failure flag: one MIN all-reduce and one host read."""
        value = self._error_control
        value.fill_(self.world_size)
        if bad is not None:
            value.masked_fill_(bad.reshape(1), self.rank)
        if self._distributed:
            self._dist.all_reduce(value, op=self._dist.ReduceOp.MIN, group=self.process_group)
        failed = int(value.item())
        if failed != self.world_size:
            text = self._broadcast_text(message if self.rank == failed else None, failed)
            raise RuntimeError(f"Distributed IB {phase} failed on rank {failed}: {text}")

    def _gpu_pose_cache(self, device):
        """Per-pose device index/operator arrays, built on first use and cached with the pose."""
        cache = self._gpu_pose
        if cache is not None and cache["device"] == device:
            return cache
        torch = self._torch

        def upload(array):
            # Pinned, stream-ordered copy: never blocks the host behind queued fluid kernels.
            host = torch.from_numpy(np.ascontiguousarray(array, dtype=np.int64))
            return host.pin_memory().to(device, non_blocking=True)

        key = str(device)
        if key not in self._local_torch_indices:
            self._local_torch_indices[key] = tuple(upload(axis) for axis in self._local_zyx)
        cache = {"device": device, "zyx": self._local_torch_indices[key], "n_local": int(len(self._local_positions)),
                 "local_transpose": None, "root": None}
        if self.rank == self.root:
            cache["local_positions"] = upload(self._local_positions)
            cache["peer_positions"] = {peer: upload(positions)
                                       for peer, positions in enumerate(self._rank_positions)
                                       if peer != self.root and len(positions)}
        self._gpu_pose = cache
        entry = self._operator_cache.get(self._operator_time)
        if entry is not None:
            entry["_gpu_pose"] = cache
        return cache

    def _gpu_root_operators(self, cache, cp):
        """Root CSR operators and pose geometry on the device (borrowed from the pose solver)."""
        if cache["root"] is not None:
            return cache["root"]
        from .ib_gpu_kernels import DeviceCSR
        helper = self._root_helper()
        I = IT = None
        if helper.strategy != "small_dense" and helper.I.indices.dtype == cp.int32 and helper.I.indptr.dtype == cp.int32 \
                and helper.IT.indices.dtype == cp.int32 and helper.IT.indptr.dtype == cp.int32:
            # The solver's device CSR borrows the pose's canonical buffers (same stored entry order).
            I, IT = DeviceCSR.from_cupy(cp, helper.I), DeviceCSR.from_cupy(cp, helper.IT)
        if I is None:
            I = DeviceCSR.from_scipy(cp, self.interpolation)
            IT = DeviceCSR.from_scipy(cp, self.operators.interpolation_transpose)
        ops = self.operators
        root = {"I": I, "IT": IT, "wall_velocity": cp.asarray(np.ascontiguousarray(self.wall_velocity, dtype=np.float64)),
                "normals": cp.asarray(np.ascontiguousarray(self.normals, dtype=np.float64)),
                "points": cp.asarray(np.ascontiguousarray(self.points, dtype=np.float64)),
                "coordinates": (ops.active_coordinates if isinstance(ops.active_coordinates, cp.ndarray)   # IB-10
                                else cp.asarray(np.ascontiguousarray(ops.active_coordinates, dtype=np.float64))),
                # A pose constant (the host path re-derives it from the same CSR every apply).
                "partition_error": ops.partition_error}
        if self.body_groups is not None:
            # Marker indices of every body (pose independent; uploaded with the pose's arrays).
            root["body_markers"] = tuple(cp.asarray(np.ascontiguousarray(indices, dtype=np.int64))
                                         for indices, *_ in self.body_groups)
        cache["root"] = root
        return root

    def _device_body_scalars(self, cp, root, point_impulse, dt, time):
        """Per-body [force, torque] (6 values per body, torque about the body's own moving centre),
        on the device; the host path's body_loads expressions."""
        parts = []
        for markers, (indices, omega, center, translation) in zip(root["body_markers"], self.body_groups):
            moved = cp.asarray(center + translation * time)
            impulse = point_impulse[markers]
            parts.append(-impulse.sum(axis=0) / dt)
            parts.append(-cp.cross(root["points"][markers] - moved, impulse).sum(axis=0) / dt)
        return cp.concatenate(parts)

    def _with_body_scalars(self, cp, root, scalars, point_impulse, dt, time):
        """Insert the per-body loads before the trailing finite-impulse flag (multi-body only)."""
        if self.body_groups is None:
            return scalars
        body = self._device_body_scalars(cp, root, point_impulse, dt, time)
        return cp.concatenate([scalars[:-1], body, scalars[-1:]])

    def _add_body_diagnostic(self, diagnostic, host):
        """Per-body loads from the host copy of the projection scalars (multi-body only)."""
        if self.body_groups is None:
            return
        values = np.asarray(host[17:-1], dtype=np.float64).reshape(len(self.body_groups), 6)
        diagnostic["body_names"] = list(self.body_names)
        diagnostic["body_force"] = values[:, 0:3].tolist()
        diagnostic["body_torque"] = values[:, 3:6].tolist()

    def _prebuild_root_gpu(self, device):
        """IB-4 (root only): this pose's device operators, influence solver and graph execution,
        built on a nonblocking side stream so the host-to-device copies and block factorizations
        overlap the fluid kernels still queued on the compute stream. The compute stream then
        waits for the side stream; every later use is ordered after it. Same objects and values
        as the lazy construction in the root solve."""
        import cupy as cp
        from .ib_root_gpu_graph import ib_side_stream
        with nvtx_range("ib:pose_cache"):
            cache = self._gpu_pose_cache(device)
        helper = self._root_gpu_solver
        if cache["root"] is not None and (helper is None or helper.strategy == "small_dense"
                                          or not helper.graph_batch_size or helper._graph_execution is not None):
            return
        with cp.cuda.Device(device.index):
            side = getattr(self, "_prebuild_stream", None)
            if side is None:
                side = self._prebuild_stream = ib_side_stream(cp)
            try:
                with side:
                    with nvtx_range("ib:root_operators"):
                        self._gpu_root_operators(cache, cp)
                    helper = self._root_gpu_solver
                    if helper.strategy != "small_dense" and helper.graph_batch_size and helper._graph_execution is None:
                        from .ib_root_gpu_graph import GraphPCGExecution, fast_options
                        with nvtx_range("ib:graph_init"):
                            helper._graph_execution = GraphPCGExecution(helper, helper.graph_batch_size)
                        if "precapture" in fast_options():
                            # Opt-in: the first solve's warm-up and capture, here while the fluid kernels run.
                            with nvtx_range("ib:precapture"):
                                helper._graph_execution.capture()
            finally:
                # Also after a failure: whatever was already cached (copies enqueued on the side
                # stream) must be ordered before every later use on the compute stream.
                done = cp.cuda.Event()
                done.record(side)
                pointer = self._torch.cuda.current_stream(device).cuda_stream
                compute = cp.cuda.Stream.null if pointer == 0 else cp.cuda.ExternalStream(pointer)
                compute.wait_event(done)

    def _gather_compact_gpu(self, packed, cache):
        """_gather_compact with every buffer on the device (same batched P2P)."""
        torch, dist = self._torch, self._dist
        values = None
        if self.rank == self.root:
            # The root may own no support cells (packed is None): allocate on the comm device.
            values = torch.empty((4, len(self.operators.active_indices)), dtype=torch.float64, device=self._comm_device)
            if cache["n_local"]:
                values[:, cache["local_positions"]] = packed.T
        if self._distributed:
            operations, receives = [], []
            if self.rank == self.root:
                for peer, positions in enumerate(self._rank_positions):
                    if peer == self.root or not len(positions):
                        continue
                    receive = torch.empty((len(positions), 4), dtype=torch.float64, device=self._comm_device)
                    operations.append(dist.P2POp(dist.irecv, receive, self._global_rank(peer), group=self.process_group))
                    receives.append((peer, receive))
            elif cache["n_local"]:
                operations.append(dist.P2POp(dist.isend, packed, self._global_rank(self.root), group=self.process_group))
            if operations:
                for request in dist.batch_isend_irecv(operations):
                    request.wait()
            for peer, receive in receives:
                values[:, cache["peer_positions"][peer]] = receive.T
        return values

    def _root_projection_gpu(self, values, dt, time, cache):
        """_root_projection on the device: returns (C-ordered CuPy impulses, local dm or None, diagnostic)."""
        import cupy as cp
        ops = self.operators
        with cp.cuda.Device(values.device.index):
            root = self._gpu_root_operators(cache, cp)
            I, IT = root["I"], root["IT"]
            wall, normals = root["wall_velocity"], root["normals"]
            data = cp.from_dlpack(values)
            rho = cp.ascontiguousarray(data[0])
            momentum = cp.ascontiguousarray(data[1:4].T)
            # Exact density: mismatch = w - I(m/rho); the elementwise division is IEEE in both paths.
            mismatch = wall - I.apply(momentum / rho[:, None])
            helper = self._root_helper()
            previous = helper.factorizations
            if self.ns_flag:
                point_scaled, residual, iterations = helper.solve(mismatch, rho, device_output=True)
            else:
                # Euler: the normal RHS is NumPy's einsum of the (bitwise-equal) mismatch, exactly as
                # the host path; einsum's SIMD summation order is not reproducible in a device kernel.
                rhs = cp.asarray(np.einsum("ij,ij->i", cp.asnumpy(mismatch), self.normals))
                normal_scaled, residual, iterations = helper.solve(rhs, rho, device_output=True)
                point_scaled = cp.ascontiguousarray(normal_scaled[:, None] * normals)
            self.factorizations += helper.factorizations - previous
            dm = IT.apply(point_scaled)
            new_momentum = momentum + dm
            old2 = (momentum[:, 0] * momentum[:, 0] + momentum[:, 1] * momentum[:, 1]) + momentum[:, 2] * momentum[:, 2]
            new2 = (new_momentum[:, 0] * new_momentum[:, 0] + new_momentum[:, 1] * new_momentum[:, 1]) + new_momentum[:, 2] * new_momentum[:, 2]
            de = (new2 - old2) / (2 * rho)
            rho_wall = I.apply(rho)
            momentum_trace = I.apply(new_momentum) / rho_wall[:, None]
            velocity_trace = I.apply(new_momentum / rho[:, None])
            slip = velocity_trace - wall
            normal_slip = cp.sum(slip * normals, axis=1)
            measure = cp.linalg.norm(slip, axis=1) if self.ns_flag else cp.abs(normal_slip)
            point_impulse, grid_impulse = point_scaled * ops.cell_volume, dm * ops.cell_volume
            center = self.rotation_center + self.translation_velocity * time
            center_d = cp.asarray(center)
            force = -grid_impulse.sum(axis=0) / dt
            torque = -cp.cross(root["coordinates"] - center_d, grid_impulse).sum(axis=0) / dt
            point_torque = -cp.cross(root["points"] - center_d, point_impulse).sum(axis=0) / dt

            def trace_error(value):
                difference = value - wall
                return (cp.linalg.norm(difference, axis=1) if self.ns_flag
                        else cp.abs(cp.sum(difference * normals, axis=1))).max()

            scalars = cp.concatenate([force, torque, cp.stack([
                measure.max(), cp.sqrt(cp.mean(measure * measure)), cp.abs(normal_slip).max(),
                cp.linalg.norm(slip - normal_slip[:, None] * normals, axis=1).max(),
                cp.sum(de) * ops.cell_volume / dt, cp.sum(point_impulse * wall) / dt,
                .5 * cp.sum(dm * dm / rho[:, None]) * ops.cell_volume / dt,
                trace_error(momentum_trace), trace_error(velocity_trace),
                cp.linalg.norm(grid_impulse.sum(axis=0) - point_impulse.sum(axis=0)),
                cp.linalg.norm(torque - point_torque),
                cp.isfinite(point_scaled).all().astype(cp.float64)])])
            scalars = self._with_body_scalars(cp, root, scalars, point_impulse, dt, time)
            host = cp.asnumpy(scalars)
            local_dm = None
            if cache["n_local"]:
                # The host path recomputes this rank's rows as _local_transpose @ impulses: the same
                # rows of IT in the same entry order, hence the same values.
                local_dm = dm[cp.from_dlpack(cache["local_positions"])]
        if host[-1] != 1.0:
            raise FloatingPointError("nonfinite point impulse")
        force_h, torque_h = host[0:3], host[3:6]
        (slip_linf, slip_rms, normal_linf, tangential_linf, work, surface_work, dissipation,
         momentum_trace_error, velocity_trace_error, force_balance, torque_balance) = (float(v) for v in host[6:17])
        diagnostic = {"time": float(time), "force": force_h.tolist(), "torque": torque_h.tolist(),
            "force_on_body": force_h.tolist(), "torque_on_body": torque_h.tolist(),
            "wall_slip_linf": slip_linf, "wall_slip_rms": slip_rms,
            "normal_slip_linf": normal_linf, "tangential_slip_linf": tangential_linf,
            "solve_relative_residual": residual, "linear_relative_residual": residual, "linear_iterations": iterations,
            "wall_error_max": slip_linf, "work_rate": work, "surface_work_rate": surface_work,
            "projection_dissipation_rate": dissipation, "exact_energy_identity_error": abs(work - surface_work + dissipation),
            "momentum_trace_wall_error": momentum_trace_error, "velocity_trace_wall_error": velocity_trace_error,
            "force_balance_error": force_balance, "torque_balance_error": torque_balance,
            "delta_partition_error": root["partition_error"], "lagrangian_points": len(self.points),
            "active_cells": len(ops.active_indices),
            "matrix_nnz": self.matrix.nnz if self.matrix is not None else self._gram_nnz,
            "linear_solver": "distributed_root_gpu_exact",
            "density_mode": self.density_mode, "operator_builds": self.operator_builds, "factorizations": self.factorizations,
            "forcing_energy_convention": "preserve_internal_energy", "distributed_world_size": self.world_size,
            "distributed_root": self.root, "flow_communication": "compact_active_support_only",
            "compact_exchange_peak_bytes": self.compact_exchange_bytes, "dense_surface_matrix_allocated": False,
            "compact_exchange_estimate_excludes": "local support state, geometry CSR/LU, and root PCG scratch arrays",
            "root_sparse_factor_nnz": 0, "ib_projection_execution": "gpu_resident"}
        helper = self._root_gpu_solver
        diagnostic.update(helper.last_info)
        diagnostic["linear_solver"] = "distributed_root_gpu_exact"
        diagnostic["dense_surface_matrix_allocated"] = helper.strategy == "small_dense"
        diagnostic["dense_surface_matrix_root_only"] = True
        diagnostic["root_gpu_allocated_ranks"] = [self.root]
        self._add_body_diagnostic(diagnostic, host)
        return point_scaled, local_dm, diagnostic

    def _root_owns_all_support(self):
        positions = getattr(self, "_rank_positions", None)
        return positions is not None and all(not len(p) for peer, p in enumerate(positions) if peer != self.root)

    def _root_early(self, q, dt, time):
        """IB-7a (root owning every support cell): predictor check, projection and spreading of
        this rank's support before any collective; the scatter into q waits for the corrected-state
        validation. The values equal the gathered path (the gather is the identity here);
        validation and solve failures are only recorded and raised later in their original phases,
        and q is unchanged by a failed apply."""
        torch = self._torch
        cache = self._gpu_pose_cache(q.device)
        zyx = cache["zyx"]
        self._before_support_read()
        active = q[:, zyx[0], zyx[1], zyx[2]]
        predictor_bad = ~(torch.isfinite(active).all() & (active[0] > 0).all())
        outcome = {"predictor_bad": predictor_bad, "error": "", "payload": None,
                   "impulses": None, "corrected_bad": None, "scatter": None}
        if bool(predictor_bad):          # host wait on this rank's own stream only
            return outcome
        try:
            point_scaled, local_dm, diagnostic = self._root_projection_gpu(active[:4].contiguous(), dt, time, cache)
            outcome["payload"] = json.dumps(diagnostic, allow_nan=False, separators=(",", ":"))
        except Exception as exc:
            outcome["error"] = f"{type(exc).__name__}: {exc}"
            return outcome
        outcome["impulses"] = torch.from_dlpack(point_scaled)
        self._update_support(active, torch.from_dlpack(local_dm))
        outcome["corrected_bad"] = ~torch.isfinite(active).all()
        # Scattered only after the corrected-state validation passes (_apply_gpu_early), so a
        # failed apply leaves q unchanged exactly as the reference does.
        outcome["scatter"] = (q, zyx, active)
        return outcome

    def _async_root_projection(self):
        """Opt-in (PCC_IB_ROOT_FAST=...,async): IB-7a without intermediate host reads (graph NS strategy)."""
        from .ib_root_gpu_graph import fast_options
        return ("async" in fast_options() and self.ns_flag == 1 and bool(self.root_gpu_graph_batch_size)
                and len(self.reference_points) > self.root_gpu_dense_limit)

    def _root_early_async(self, q, dt, time):
        """_root_early without the host wait on the predictor check: the projection is enqueued at once and
        the predictor flag is read together with the solve's checks and the projection diagnostics in one
        host copy (_root_projection_gpu_async). A failed predictor still yields the unprojected outcome; every
        value, exception and phase is the original's."""
        torch = self._torch
        with nvtx_range("ib:support_read"):
            cache = self._gpu_pose_cache(q.device)
            zyx = cache["zyx"]
            self._before_support_read()
            active = q[:, zyx[0], zyx[1], zyx[2]]
            predictor_bad = ~(torch.isfinite(active).all() & (active[0] > 0).all())
        outcome = {"predictor_bad": predictor_bad, "error": "", "payload": None,
                   "impulses": None, "corrected_bad": None, "scatter": None}
        try:
            point_scaled, local_dm, diagnostic = self._root_projection_gpu_async(
                active[:4].contiguous(), dt, time, cache, predictor_bad)
            outcome["payload"] = json.dumps(diagnostic, allow_nan=False, separators=(",", ":"))
        except _PredictorBad:
            return outcome
        except Exception as exc:
            if bool(predictor_bad):      # the original never projected: same outcome (failure path only)
                return outcome
            outcome["error"] = f"{type(exc).__name__}: {exc}"
            return outcome
        outcome["impulses"] = torch.from_dlpack(point_scaled)
        with nvtx_range("ib:update_support"):
            self._update_support(active, torch.from_dlpack(local_dm))
            outcome["corrected_bad"] = ~torch.isfinite(active).all()
        outcome["scatter"] = (q, zyx, active)
        return outcome

    def _projection_tail_gpu(self, cp, root, momentum, rho, point_scaled, dt, time, cache):
        """_root_projection_gpu after the solve (same expressions): (dm, packed scalars, local dm or None)."""
        ops = self.operators
        I, IT = root["I"], root["IT"]
        wall, normals = root["wall_velocity"], root["normals"]
        dm = IT.apply(point_scaled)
        new_momentum = momentum + dm
        old2 = (momentum[:, 0] * momentum[:, 0] + momentum[:, 1] * momentum[:, 1]) + momentum[:, 2] * momentum[:, 2]
        new2 = (new_momentum[:, 0] * new_momentum[:, 0] + new_momentum[:, 1] * new_momentum[:, 1]) + new_momentum[:, 2] * new_momentum[:, 2]
        de = (new2 - old2) / (2 * rho)
        rho_wall = I.apply(rho)
        momentum_trace = I.apply(new_momentum) / rho_wall[:, None]
        velocity_trace = I.apply(new_momentum / rho[:, None])
        slip = velocity_trace - wall
        normal_slip = cp.sum(slip * normals, axis=1)
        measure = cp.linalg.norm(slip, axis=1) if self.ns_flag else cp.abs(normal_slip)
        point_impulse, grid_impulse = point_scaled * ops.cell_volume, dm * ops.cell_volume
        center = self.rotation_center + self.translation_velocity * time
        center_d = cp.asarray(center)
        force = -grid_impulse.sum(axis=0) / dt
        torque = -cp.cross(root["coordinates"] - center_d, grid_impulse).sum(axis=0) / dt
        point_torque = -cp.cross(root["points"] - center_d, point_impulse).sum(axis=0) / dt

        def trace_error(value):
            difference = value - wall
            return (cp.linalg.norm(difference, axis=1) if self.ns_flag
                    else cp.abs(cp.sum(difference * normals, axis=1))).max()

        scalars = cp.concatenate([force, torque, cp.stack([
            measure.max(), cp.sqrt(cp.mean(measure * measure)), cp.abs(normal_slip).max(),
            cp.linalg.norm(slip - normal_slip[:, None] * normals, axis=1).max(),
            cp.sum(de) * ops.cell_volume / dt, cp.sum(point_impulse * wall) / dt,
            .5 * cp.sum(dm * dm / rho[:, None]) * ops.cell_volume / dt,
            trace_error(momentum_trace), trace_error(velocity_trace),
            cp.linalg.norm(grid_impulse.sum(axis=0) - point_impulse.sum(axis=0)),
            cp.linalg.norm(torque - point_torque),
            cp.isfinite(point_scaled).all().astype(cp.float64)])])
        scalars = self._with_body_scalars(cp, root, scalars, point_impulse, dt, time)
        local_dm = dm[cp.from_dlpack(cache["local_positions"])] if cache["n_local"] else None
        return dm, scalars, local_dm

    def _root_projection_gpu_async(self, values, dt, time, cache, predictor_bad):
        """_root_projection_gpu with a single host read: [predictor bad, the solve's flags, the projection
        scalars]. Checks are evaluated in the original order (predictor, solve inputs, preconditioner
        parity, PCG, verification, finite impulse); a solve that needs more than the predicted batches
        continues with the original per-batch reads and the tail is recomputed from its solution."""
        import cupy as cp
        with cp.cuda.Device(values.device.index):
            with nvtx_range("ib:rhs"):
                root = self._gpu_root_operators(cache, cp)
                I = root["I"]
                wall = root["wall_velocity"]
                data = cp.from_dlpack(values)
                rho = cp.ascontiguousarray(data[0])
                momentum = cp.ascontiguousarray(data[1:4].T)
                mismatch = wall - I.apply(momentum / rho[:, None])
                helper = self._root_helper()
            previous = helper.factorizations
            with nvtx_range("ib:solve_enqueue"):
                pending = helper.solve_async(mismatch, rho)
            bad = cp.from_dlpack(predictor_bad.reshape(1).to(self._torch.float64))
            while True:
                with nvtx_range("ib:tail"):
                    dm, scalars, local_dm = self._projection_tail_gpu(cp, root, momentum, rho, pending.solution, dt, time, cache)
                    packed_device = cp.concatenate([bad, pending.flags, scalars])
                with nvtx_range("ib:host_read"):
                    packed = packed_device.get()
                if packed[0] != 0.0:
                    raise _PredictorBad()
                if pending.read(packed[1:1 + pending.size]):
                    break
                with nvtx_range("ib:resume"):
                    pending = pending.resume()
            point_scaled, residual, iterations = helper.finish_async(pending)
            self.factorizations += helper.factorizations - previous
            host = packed[1 + pending.size:]
        if host[-1] != 1.0:
            raise FloatingPointError("nonfinite point impulse")
        return point_scaled, local_dm, self._projection_diagnostic(host, residual, iterations, time, root)

    def _projection_diagnostic(self, host, residual, iterations, time, root):
        """_root_projection_gpu's diagnostic dict from the host scalars (same keys and values)."""
        ops = self.operators
        force_h, torque_h = host[0:3], host[3:6]
        (slip_linf, slip_rms, normal_linf, tangential_linf, work, surface_work, dissipation,
         momentum_trace_error, velocity_trace_error, force_balance, torque_balance) = (float(v) for v in host[6:17])
        diagnostic = {"time": float(time), "force": force_h.tolist(), "torque": torque_h.tolist(),
            "force_on_body": force_h.tolist(), "torque_on_body": torque_h.tolist(),
            "wall_slip_linf": slip_linf, "wall_slip_rms": slip_rms,
            "normal_slip_linf": normal_linf, "tangential_slip_linf": tangential_linf,
            "solve_relative_residual": residual, "linear_relative_residual": residual, "linear_iterations": iterations,
            "wall_error_max": slip_linf, "work_rate": work, "surface_work_rate": surface_work,
            "projection_dissipation_rate": dissipation, "exact_energy_identity_error": abs(work - surface_work + dissipation),
            "momentum_trace_wall_error": momentum_trace_error, "velocity_trace_wall_error": velocity_trace_error,
            "force_balance_error": force_balance, "torque_balance_error": torque_balance,
            "delta_partition_error": root["partition_error"], "lagrangian_points": len(self.points),
            "active_cells": len(ops.active_indices),
            "matrix_nnz": self.matrix.nnz if self.matrix is not None else self._gram_nnz,
            "linear_solver": "distributed_root_gpu_exact",
            "density_mode": self.density_mode, "operator_builds": self.operator_builds, "factorizations": self.factorizations,
            "forcing_energy_convention": "preserve_internal_energy", "distributed_world_size": self.world_size,
            "distributed_root": self.root, "flow_communication": "compact_active_support_only",
            "compact_exchange_peak_bytes": self.compact_exchange_bytes, "dense_surface_matrix_allocated": False,
            "compact_exchange_estimate_excludes": "local support state, geometry CSR/LU, and root PCG scratch arrays",
            "root_sparse_factor_nnz": 0, "ib_projection_execution": "gpu_resident"}
        helper = self._root_gpu_solver
        diagnostic.update(helper.last_info)
        diagnostic["linear_solver"] = "distributed_root_gpu_exact"
        diagnostic["dense_surface_matrix_allocated"] = helper.strategy == "small_dense"
        diagnostic["dense_surface_matrix_root_only"] = True
        diagnostic["root_gpu_allocated_ranks"] = [self.root]
        self._add_body_diagnostic(diagnostic, host)
        return diagnostic

    @staticmethod
    def _update_support(active, dm):
        """Momentum and kinetic-energy update of the support cells (the host path's arithmetic)."""
        m0, m1, m2 = active[1], active[2], active[3]
        n0, n1, n2 = m0 + dm[:, 0], m1 + dm[:, 1], m2 + dm[:, 2]
        # NumPy's row sum of three squares is ((a*a + b*b) + c*c); same order, separate roundings.
        delta = ((n0 * n0 + n1 * n1) + n2 * n2 - ((m0 * m0 + m1 * m1) + m2 * m2)) / (2 * active[0])
        active[4] += delta
        active[1], active[2], active[3] = n0, n1, n2

    def _finish_projection(self, q, indices, values, impulses, dt, diagnostic, deferred):
        volume, surface_volumes = self.operators.cell_volume, self.operators.surface_volumes
        if not self.gpu_projection:
            force = impulses * volume / dt
            force_density = force / surface_volumes[:, None]

        def commit():
            if values is not None:
                with nvtx_range("ib:scatter"):
                    q[(slice(None), *indices)] = values
            if self.gpu_projection:
                self._lazy_point_force = (impulses, volume, dt, surface_volumes)
            else:
                self.last_point_force = force
                self.last_point_force_density = force_density
            self.last_diagnostics = diagnostic

        if deferred is None:
            commit()
        else:
            deferred.append(commit)
        return diagnostic

    def _apply_gpu_early(self, early, dt, deferred):
        """The root's collective sequence after _root_early: the same collectives, in the same
        order and with the same outcomes as _apply_gpu (the gather is empty here)."""
        torch, dist = self._torch, self._dist
        with nvtx_range("ib:bcast_error"):
            error = self._broadcast_text(early["error"], self.root)
        if error:
            raise RuntimeError(f"Distributed IB root solve failed: {error}; no alternate force model or regularization applied")
        impulses = early["impulses"]
        if self._distributed:
            with nvtx_range("ib:bcast_impulses"):
                dist.broadcast(impulses, src=self._global_rank(self.root), group=self.process_group)
        with nvtx_range("ib:sync_corrected"):
            self._sync_device_error(early["corrected_bad"], "nonfinite corrected support state", "corrected state validation")
        q, zyx, active = early["scatter"]
        with nvtx_range("ib:bcast_payload"):
            diagnostic = json.loads(self._broadcast_text(early["payload"], self.root))
        return self._finish_projection(q, zyx, active, impulses, dt, diagnostic, deferred)

    def _gather_gpu_stage(self, q, early):
        torch = self._torch
        stage = _GPUStage(q, early)
        if early is not None:
            with nvtx_range("ib:sync_predictor"):
                self._sync_device_error(early["predictor_bad"], "nonfinite support state or nonpositive support density",
                                        "predictor validation")
            return stage
        with nvtx_range("ib:support_read"):
            cache = self._gpu_pose_cache(q.device)
            zyx, n_local = cache["zyx"], cache["n_local"]
            self._before_support_read()
            active = q[:, zyx[0], zyx[1], zyx[2]] if n_local else None          # (5, n_local) device copy
            bad = None
            if n_local:
                bad = ~(torch.isfinite(active).all() & (active[0] > 0).all())
        with nvtx_range("ib:sync_predictor"):
            self._sync_device_error(bad, "nonfinite support state or nonpositive support density", "predictor validation")
        with nvtx_range("ib:gather"):
            packed = active[:4].T.contiguous() if n_local else None
            values = self._gather_compact_gpu(packed, cache)
        stage.cache, stage.active, stage.values = cache, active, values
        return stage

    def _solve_gpu_stage(self, stage, dt, time):
        """Root-local after all participating support cells have arrived."""
        if self.rank != self.root or stage.early is not None:
            return
        try:
            with nvtx_range("ib:root_projection"):
                stage.point_scaled, stage.local_dm, diagnostic = self._root_projection_gpu(
                    stage.values, dt, time, stage.cache)
                stage.payload = json.dumps(diagnostic, allow_nan=False, separators=(",", ":"))
        except Exception as exc:
            stage.error = f"{type(exc).__name__}: {exc}"
        stage.values = None

    def _distribute_gpu_stage(self, stage, dt, deferred):
        if stage.early is not None:
            return self._apply_gpu_early(stage.early, dt, deferred)
        torch, dist = self._torch, self._dist
        q, cache, active = stage.q, stage.cache, stage.active
        zyx, n_local = cache["zyx"], cache["n_local"]
        local_dm, point_scaled, payload, error = stage.local_dm, stage.point_scaled, stage.payload, stage.error
        with nvtx_range("ib:bcast_error"):
            error = self._broadcast_text(error if self.rank == self.root else None, self.root)
        if error:
            raise RuntimeError(f"Distributed IB root solve failed: {error}; no alternate force model or regularization applied")
        if self.rank == self.root:
            impulses = torch.from_dlpack(point_scaled)
        else:
            impulses = torch.empty((len(self.points), 3), dtype=torch.float64, device=self._comm_device)
        if self._distributed:
            with nvtx_range("ib:bcast_impulses"):
                dist.broadcast(impulses, src=self._global_rank(self.root), group=self.process_group)
        bad = None
        if n_local:
            if local_dm is not None:
                dm = torch.from_dlpack(local_dm)
            else:
                import cupy as cp
                from .ib_gpu_kernels import DeviceCSR
                with cp.cuda.Device(q.device.index):
                    if cache["local_transpose"] is None:
                        transpose = self._local_transpose
                        borrow = isinstance(transpose.data, cp.ndarray)
                        cache["local_transpose"] = (DeviceCSR.from_cupy(cp, transpose) if borrow else
                                                    DeviceCSR.from_scipy(cp, transpose))
                    dm = torch.from_dlpack(cache["local_transpose"].apply(cp.from_dlpack(impulses)))
            self._update_support(active, dm)
            bad = ~torch.isfinite(active).all()
        with nvtx_range("ib:sync_corrected"):
            self._sync_device_error(bad, "nonfinite corrected support state", "corrected state validation")
        with nvtx_range("ib:bcast_payload"):
            diagnostic = json.loads(self._broadcast_text(payload, self.root))
        return self._finish_projection(q, zyx, active, impulses, dt, diagnostic, deferred)

    def _apply_gpu(self, q, dt, time, early=None, deferred=None):
        stage = self._gather_gpu_stage(q, early)
        self._solve_gpu_stage(stage, dt, time)
        return self._distribute_gpu_stage(stage, dt, deferred)

    def apply(self, q, dt, time):
        """Collectively correct only owned support cells and return global loads."""
        begun = self.begin_apply(q, dt, time)
        timer = getattr(self, "_section_timer", None)
        if timer is not None:
            timer.replace("ib_collective")
        return self.finish_apply(begun)

    def begin_apply(self, q, dt, time):
        """Local (collective-free) first part of apply: validation, the opt-in early pose update and
        device prebuild and, on a root owning all its support, the early projection (IB-4/IB-7a).
        Several boundaries with different roots call begin_apply for all of them before any
        finish_apply, so their root projections run concurrently on different ranks."""
        torch = self._torch
        error = ""
        is_torch = isinstance(q, torch.Tensor)
        if self._closed:
            error = "Distributed IB has been closed"
        elif not is_torch and not isinstance(q, np.ndarray):
            error = "owned q must be a NumPy array or Torch tensor"
        elif not math.isfinite(dt) or dt <= 0 or not math.isfinite(time):
            error = "dt must be positive finite and time must be finite"
        elif tuple(q.shape) != (5,) + self.local_shape:
            error = f"Expected owned q shape {(5,) + self.local_shape}, got {tuple(q.shape)}"
        elif (is_torch and q.dtype != torch.float64) or (not is_torch and np.asarray(q).dtype != np.float64):
            error = "Distributed reference IB requires float64 conservative states"
        elif not is_torch and not q.flags.writeable:
            error = "owned NumPy q must be writeable"
        elif is_torch and q.requires_grad:
            error = "in-place CFD projection requires a Torch state without autograd tracking"
        elif self._backend == "nccl" and (not is_torch or q.device != self._comm_device):
            error = "NCCL owned q must be on this rank's current CUDA device"
        early_geometry = None
        if self.gpu_projection and not error:
            # IB-4: the pose update and the root's device setup run before the first collective,
            # i.e. while this stage's fluid kernels still execute. A pose failure is reported in
            # the original geometry-update phase; a failed device prebuild is simply rebuilt (and
            # raised) by the root solve exactly as without it.
            try:
                with nvtx_range("ib:pose"):
                    self._update_operators(float(time))
            except (ValueError, RuntimeError, MemoryError) as exc:
                early_geometry = f"{type(exc).__name__}: {exc}"
            else:
                if self.rank == self.root:
                    try:
                        with nvtx_range("ib:prebuild"):
                            self._prebuild_root_gpu(q.device)
                    except Exception:
                        pass
        early = None
        if (self.gpu_projection and not error and early_geometry is None and self.rank == self.root
                and self._root_owns_all_support()):
            # IB-7a: the root projects its own support right after its own stage work, before the
            # collectives (which then exchange the stored outcome in the original order).
            with nvtx_range("ib:early_projection"):
                early = (self._root_early_async(q, dt, float(time)) if self._async_root_projection()
                         else self._root_early(q, dt, float(time)))
        return (q, dt, time, error, early_geometry, early, is_torch)

    def _validate_begun(self, begun):
        """Collective validation of the stage parameters and the prepared pose."""
        torch = self._torch
        q, dt, time, error, early_geometry, early, is_torch = begun
        with nvtx_range("ib:sync_validation"):
            self._sync_error(error, "state validation")
        if self._distributed:
            with nvtx_range("ib:stage_allgather"):
                stage, stages = self._stage_control, self._stage_receives
                self._stage_scalars[0].fill_(dt); self._stage_scalars[1].fill_(time)
                self._dist.all_gather(stages, stage, group=self.process_group)
                if any(not torch.equal(value, stages[0]) for value in stages[1:]):
                    raise RuntimeError("Distributed IB stage dt/time must be identical on every rank")
        if early_geometry is not None:
            error = early_geometry
        else:
            try:
                with nvtx_range("ib:pose"):
                    self._update_operators(float(time))
            except (ValueError, RuntimeError, MemoryError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        with nvtx_range("ib:sync_geometry"):
            self._sync_error(error, "geometry update")
    def gather_group_stage(self, begun):
        self._validate_begun(begun)
        q, _, _, _, _, early, _ = begun
        return self._gather_gpu_stage(q, early)

    def finish_apply(self, begun, *, deferred=None):
        """Validate, project and distribute one surface group."""
        self._validate_begun(begun)
        torch = self._torch
        q, dt, time, _, _, early, is_torch = begun
        if self.gpu_projection:
            return self._apply_gpu(q, dt, float(time), early=early, deferred=deferred)
        self._before_support_read()
        active, packed, indices = self._read_active(q)
        error = "nonfinite support state or nonpositive support density" if (not np.isfinite(active).all() or np.any(active[0] <= 0)) else ""
        self._sync_error(error, "predictor validation")
        values = self._gather_compact(packed)
        point_scaled, diagnostic, payload, error = None, None, None, ""
        if self.rank == self.root:
            try:
                point_scaled, diagnostic = self._root_projection(values, dt, float(time))
                if not np.isfinite(point_scaled).all():
                    raise FloatingPointError("nonfinite point impulse")
                # Serialize before broadcasting solve success: a nonfinite
                # diagnostic must not strand peers in the final collective.
                payload = json.dumps(diagnostic, allow_nan=False, separators=(",", ":"))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = self._broadcast_text(error if self.rank == self.root else None, self.root)
        if error:
            raise RuntimeError(f"Distributed IB root solve failed: {error}; no alternate force model or regularization applied")
        # SuperLU's multiple-RHS result can be Fortran-strided. Collectives
        # exchange storage order, so explicitly use row-major buffers on both
        # sender and receiver rather than permuting the three force columns.
        impulses = torch.as_tensor(np.ascontiguousarray(point_scaled), dtype=torch.float64, device=self._comm_device) if self.rank == self.root else torch.empty((len(self.points), 3), dtype=torch.float64, device=self._comm_device)
        if self._distributed:
            self._dist.broadcast(impulses, src=self._global_rank(self.root), group=self.process_group)
        point_scaled = impulses.cpu().numpy()
        dm = self._local_transpose @ point_scaled
        momentum = active[1:4].T
        new_momentum = momentum + dm
        active[4] += (np.sum(new_momentum**2, axis=1) - np.sum(momentum**2, axis=1)) / (2 * active[0])
        active[1:4] = new_momentum.T
        self._sync_error("nonfinite corrected support state" if not np.isfinite(active).all() else "", "corrected state validation")
        if is_torch:
            active = torch.as_tensor(active, dtype=q.dtype, device=q.device)
        diagnostic = json.loads(self._broadcast_text(payload, self.root))
        return self._finish_projection(q, indices, active, point_scaled, dt, diagnostic, deferred)


__all__ = ["DistributedImmersedBoundary3D"]
