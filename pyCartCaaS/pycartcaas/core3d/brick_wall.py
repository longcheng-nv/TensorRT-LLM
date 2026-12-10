"""Moving Spalding/normal IB with independent blade owners and sparse Cartesian cell exchange."""

from __future__ import annotations

from .cartesian_hosts import peer_is_remote
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from itertools import accumulate
from math import prod
import os
from numbers import Integral
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from .bodies import motion_list, swept_box
from .ib import body_group_pose, rigid_motion
from .ib_axis_device import wall_axis_part
from .ib_gpu_kernels import DeviceCSR, device_root_preparation
from .ib_root_gpu import RootGPUInfluenceSolve
from .ib_stencil_gpu import compact_stencil, coordinates


def _components(mesh, spacing):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    labels = np.empty(len(mesh.wall_points), np.int32)
    offset = 0
    for row in np.unique(mesh.wall_marker_ids):
        mask = mesh.wall_marker_ids == row
        points = mesh.wall_points[mask]
        pairs = cKDTree(points).query_pairs(
            3 * np.linalg.norm(spacing), output_type="ndarray"
        )
        graph = csr_matrix(
            (np.ones(len(pairs), np.uint8), pairs.T), shape=(len(points), len(points))
        )
        count, local = connected_components(graph, directed=False)
        labels[mask] = offset + local
        offset += count
    return labels


def _support_offsets(model):
    from .wall_model import EquilibriumWallModel

    if (
        type(model) is not EquilibriumWallModel
        or "probe_points" in vars(model)
        or "stress_points" in vars(model)
    ):
        return None
    return model.height, model.stress_offset


def _disjoint_support(mesh, axes, spacing, labels, motion, model):
    """Certify disjoint three-point normal/probe/stress supports at every rotation angle.

    Components of a row rotate rigidly together, preserving pair distances.
    Separated swept row boxes cover independent rotations between rows.
    Any inconclusive geometry keeps the collective per-pose overlap check.
    """
    from scipy.spatial import cKDTree

    if _support_offsets(model) is None or any(np.any(v) for _, _, v in motion):
        return False
    points, normals = mesh.wall_points, mesh.wall_normals
    if points.dtype != np.float64 or normals.dtype != np.float64:
        return False
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        return False
    if np.any((mesh.wall_marker_ids < 0) | (mesh.wall_marker_ids >= len(motion))):
        return False
    h = np.asarray(spacing)
    s = np.linalg.norm(normals, axis=1).max()
    width = 1.5 * np.linalg.norm(h)
    stress = width * s if model.stress_offset is None else abs(model.stress_offset)
    extent = max(abs(model.height), stress) * s
    # Regular-axis support uses the implicit axis[0] + k*h. Nonuniform axes
    # check each active physical centre to within 1e-8*h on the plateau.
    axis_error = []
    for axis, step in zip(axes, h):
        delta = np.diff(axis)
        if np.allclose(delta, delta[0], rtol=1e-10, atol=1e-13) and np.isclose(
            step, delta[0], rtol=1e-10, atol=1e-13
        ):
            error = np.max(np.abs(axis - (axis[0] + np.arange(len(axis)) * step)))
        else:
            error = 1e-8 * step
        axis_error.append(error)
    scale = max(
        1.0,
        *[np.abs(a).max() for a in axes],
        np.abs(points).max(),
        *[np.abs(c).max() for _, c, _ in motion],
        extent,
    )
    # Cover roundoff in swept_box near a coordinate-aligned rotation axis.
    reach = 2 * (extent + width + np.linalg.norm(axis_error) + 5e-7 * scale)
    if not np.isfinite(reach) or scale >= np.sqrt(np.finfo(np.float64).max / 12):
        return False

    def apart(box, other):
        gap = np.maximum(0.0, np.maximum(box[0] - other[1], other[0] - box[1]))
        return np.hypot.reduce(gap) > reach

    rows = []
    for row, (omega, center, _) in enumerate(motion):
        row_mask = mesh.wall_marker_ids == row
        row_points = points[row_mask]
        if not len(row_points):
            continue
        swept = swept_box(row_points, omega, center)
        if not all(apart(swept, previous) for previous in rows):
            return False
        rows.append(swept)
        components = []
        row_labels = labels[row_mask]
        for label in np.unique(row_labels):
            component = row_points[row_labels == label]
            box = (component.min(axis=0), component.max(axis=0))
            for other_box, other_tree in components:
                if not apart(box, other_box):
                    dist_to_other, _ = other_tree.query(
                        component, distance_upper_bound=reach
                    )
                    if np.any(np.isfinite(dist_to_other)):
                        return False
            components.append((box, cKDTree(component)))
    return True


def _rigid_neighbours(cp, points, groups, spacing):
    """A material neighbour graph containing every possible same-body normal coupling.

    A common three-point support cell bounds the marker displacement in each
    coordinate by 3*h. Rigid motion preserves the resulting Euclidean bound.
    Skip reuse when the all-time swept boxes cannot certify row separation.
    """
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    from .ib_normal_gpu import NORMAL_MATRIX_BUDGET

    if not len(points):
        return None
    boxes = []
    row, col = [], []
    reach = np.nextafter(3 * np.linalg.norm(spacing), np.inf) * (1 + 1e-12)
    for ids, omega, center, translation in groups:
        if not len(ids):
            continue
        lower, upper = swept_box(points[ids], omega, center)
        for lo, hi, shift in boxes:
            if not np.array_equal(translation, shift) or not np.any(
                np.maximum(lower - hi, lo - upper) > 3 * spacing * (1 + 1e-12)
            ):
                return None
        boxes.append((lower, upper, translation))
        pairs = cKDTree(points[ids]).query_pairs(reach, output_type="ndarray")
        a, b = ids[pairs[:, 0]], ids[pairs[:, 1]]
        row.extend((ids, a, b))
        col.extend((ids, b, a))
    n = len(points)
    if 4 * (n + 1) + 12 * sum(map(len, row)) > NORMAL_MATRIX_BUDGET:
        return None
    row, col = np.concatenate(row), np.concatenate(col)
    matrix = csr_matrix((np.ones(len(row), np.uint8), (row, col)), shape=(n, n))
    return cp.asarray(matrix.indptr, dtype=cp.int32), cp.asarray(
        matrix.indices, dtype=cp.int32
    )


@dataclass
class _Route:
    order: torch.Tensor
    inverse: torch.Tensor
    outgoing: list
    incoming: list
    indices: tuple
    write_order: torch.Tensor
    write_indices: tuple
    forward_peers: _PeerExchange | None
    return_peers: _PeerExchange | None
    nic_rows: tuple
    forward_keys: tuple = ()
    global_cells: torch.Tensor | None = None


def _exchange(values, send, receive, group):
    result = values.new_empty((sum(receive), *values.shape[1:]))
    dist.all_to_all_single(result, values.contiguous(), receive, send, group=group)
    return result


class _PeerExchange:
    """Offsets and global peer IDs for one fixed, potentially empty route."""

    def __init__(self, send, receive, rank, group):
        self.group = group
        outgoing = list(accumulate(send, initial=0))
        incoming = list(accumulate(receive, initial=0))
        self.rows = incoming[-1]
        self.self_source = slice(outgoing[rank], outgoing[rank + 1])
        self.self_target = slice(incoming[rank], incoming[rank + 1])
        self.packets = []
        self.local_ranks = {}
        for r, (tx, rx) in enumerate(zip(send, receive)):
            if r == rank or not (tx or rx):
                continue
            peer = r if group is None else dist.get_global_rank(group, r)
            self.local_ranks[peer] = r
            self.packets.append(
                (
                    peer,
                    slice(outgoing[r], outgoing[r + 1]) if tx else None,
                    slice(incoming[r], incoming[r + 1]) if rx else None,
                )
            )

    def __call__(self, values):
        if not self.packets:
            return values
        values = values.contiguous()
        result = values.new_empty((self.rows, *values.shape[1:]))
        if self.self_source.stop > self.self_source.start:
            result[self.self_target].copy_(values[self.self_source])
        ops = []
        for peer, tx, rx in self.packets:
            if tx is not None:
                ops.append(dist.P2POp(dist.isend, values[tx], peer, self.group))
            if rx is not None:
                ops.append(dist.P2POp(dist.irecv, result[rx], peer, self.group))
        for request in dist.batch_isend_irecv(ops):
            request.wait()
        return result


def _validate_blade_owners(owners, count, world, group, device, *, migrate_guess=False, packed_pose=False):
    """Agree on physical group ranks collectively before constructing any routes."""
    error = None
    values = [-1] * count
    if owners is not None:
        try:
            owners = tuple(owners)
            if len(owners) != count:
                raise ValueError(
                    f"expected {count} component owners, received {len(owners)}"
                )
            for component, rank in enumerate(owners):
                if (
                    isinstance(rank, bool)
                    or not isinstance(rank, Integral)
                    or not 0 <= rank < world
                ):
                    raise ValueError(
                        f"invalid physical group rank {rank!r} for component {component}"
                    )
            values = list(owners)
        except (TypeError, ValueError) as exc:
            error = str(exc)
    # MAX also gives the minimum via negation. The common shape is determined
    # by the authoritative connectivity, even for malformed rank-local inputs.
    packet = torch.tensor(
        [int(error is not None), *values, *(-int(v) for v in values),int(migrate_guess),-int(migrate_guess),
         int(packed_pose),-int(packed_pose)],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(packet, op=dist.ReduceOp.MAX, group=group)
    result = packet.tolist()
    if result[0]:
        errors = [None] * world
        dist.all_gather_object(errors, error, group=group)
        raise ValueError(
            "blade_owner_ranks: "
            + "; ".join(
                f"rank {r}: {message}" for r, message in enumerate(errors) if message
            )
        )
    if result[-2] != -result[-1]:
        if (result[-2] ^ -result[-1]) & 1024:
            raise ValueError("PCC_WALL_READ_PRECISION must agree across wall ranks")
        if (result[-2] ^ -result[-1]) & 512:
            raise ValueError("PCC_WALL_COUNT_FABRIC must agree across wall ranks")
        if (result[-2] ^ -result[-1]) & 256:
            raise ValueError("Prefetched wall-envelope validation must agree across ranks")
        if (result[-2] ^ -result[-1]) & 128:
            raise ValueError("PCC_WALL_PREFETCH_ROUTE=counts must agree across wall ranks")
        if (result[-2] ^ -result[-1]) & 64:
            raise ValueError("PCC_WALL_MIXED_COLLECTIVE=host must agree across wall ranks")
        raise ValueError("PCC_WALL_PACK_POSE_COUNTS must agree across wall ranks")
    if result[-4]!=-result[-3]:
        raise ValueError("PCC_WALL_MIGRATE_GUESS with an active initial guess must agree across wall ranks")
    if any(hi != -lo for hi, lo in zip(result[1 : 1 + count], result[1 + count : 1 + 2*count])):
        raise ValueError("blade_owner_ranks differs between process group ranks")
    return None if owners is None else tuple(int(v) for v in values)


class _WallPhaseTimer:
    """Independent current-stream intervals, including waits visible to this stream."""

    names = (
        "pose",
        "read",
        "projection",
        "projection_check",
        "return",
        "diagnostics",
        "scatter",
    )

    def __init__(self, names=None):
        if names is not None:
            self.names=names
        self.reset()

    def reset(self):
        self.pending = []
        self.total_ms = dict.fromkeys(self.names, 0.0)
        self.stages = 0

    def _collect(self):
        for events in self.pending:
            for name, start, stop in zip(self.names, events, events[1:]):
                self.total_ms[name] += start.elapsed_time(stop)
        self.stages += len(self.pending)
        self.pending.clear()

    def finish(self, events):
        self.pending.append(events)
        if len(self.pending) >= 64 and self.pending[-2][-1].query():
            # The previous stage has completed. Keep the latest one asynchronous.
            last = self.pending.pop()
            self._collect()
            self.pending.append(last)

    def summary(self):
        if self.pending:
            self.pending[-1][-1].synchronize()
            self._collect()
        return dict(
            clock="cuda_events_current_stream",
            stages=self.stages,
            total_ms=dict(self.total_ms),
        )


class RotorWallOwners:
    """Distribute rigidly disconnected blade surfaces independently of the fluid blocks.

    Every pose verifies that all read/write cells of different surface owners
    are disjoint unless rigid separation was certified at construction. All ranks
    take part, including fluid-only ranks. The caller supplies an initialized
    distributed process group and the current CUDA device.
    """

    normal_guess_history = None
    _route_control = None
    _compact_requests = False
    _device_requests = None
    _route_envelope = None
    _packed_pose = False
    _pair_queries = False
    _mixed_collective = None
    _compress_return = False
    _momentum_return = False
    _kinetic_return = False
    _read_history = None
    _defer_stage_verdict = False
    _flow_proof = None
    _next_halo = None
    _early_halo_requested = _trace_requested = _trace_active = False
    _pending_stage_verdict = None
    _stage_loads = None
    stage_load_reductions = 0

    def __init__(
        self,
        mesh,
        axes,
        spacing,
        layout,
        wall_model,
        tolerance,
        group=None,
        *,
        preconditioner_travel=0.0,
        local_owners=False,
        blade_owner_ranks=None,
        profile_wall_phases=False,
        prefetch_geometry=False,
        sparse_exchange=False,
        persistent_normal_pcg=False,
        certify_wall_support=False,
        normal_initial_guess=None,
    ):
        import cupy as cp

        self.cp = cp
        self.axes, self.spacing = axes, np.asarray(spacing)
        self.layout, self.group = layout, group
        self.normal_workspace = None
        self._trace_material_margin=float(os.getenv("PCC_WALL_TRACE_MATERIAL_MARGIN","0"))
        if not 0. <= self._trace_material_margin <= 1.:
            raise ValueError("Wall trace material padding must be in [0, 1] fine cells")
        self.trace_query_reuses=self.trace_query_builds=0
        if persistent_normal_pcg is True or persistent_normal_pcg == "graph":
            from .ib_normal_workspace import PersistentNormalPCG

            self.normal_workspace = PersistentNormalPCG()
        elif persistent_normal_pcg == "cooperative":
            from .ib_normal_cooperative import CooperativeNormalPCG

            self.normal_workspace = CooperativeNormalPCG()
        elif persistent_normal_pcg is not False:
            raise ValueError(
                "Expected False, True, 'graph' or 'cooperative' for persistent_normal_pcg"
            )
        self.sparse_exchange = sparse_exchange
        self._compact_requests = (prod(layout.shape_xyz) <= 2**31
                                  and os.getenv("PCC_WALL_REQUEST_BITS") == "32")
        self._device_requests = None
        if (sparse_exchange and prod(layout.shape_xyz) <= 2**31
                and os.getenv("PCC_WALL_GPU_DELTA_REQUESTS") == "1"):
            from .wall_gpu_requests import DeviceRequestHistory
            self._device_requests = DeviceRequestHistory(group)
        mode = normal_initial_guess if normal_initial_guess is not None else os.getenv("PCC_WALL_PCG_INITIAL_GUESS", "zero")
        self.normal_guess_history = None
        if mode != "zero":
            from .ib_guess_history import NormalGuessHistory
            self.normal_guess_history = NormalGuessHistory(mode)
        self.pipeline_return = sparse_exchange and os.getenv("PCC_WALL_PIPELINE_RETURN") == "1"
        self._early_halo_requested = self.pipeline_return and os.getenv("PCC_WALL_EARLY_HALO") == "1"
        self._trace_requested = self.pipeline_return and os.getenv("PCC_WALL_DISTRIBUTED_TRACES") == "1"
        wire_mode = os.getenv("PCC_WALL_VALUE_CODEC")
        self._kinetic_return = self.pipeline_return and wire_mode in ("kinetic", "kinetic-both")
        self._momentum_return = (self.pipeline_return and not self._kinetic_return
                                 and os.getenv("PCC_WALL_MOMENTUM_RETURN") == "1")
        self._compress_return = self.pipeline_return and wire_mode in ("return", "both")
        self._read_history = None
        if (self.pipeline_return and wire_mode in ("both","kinetic-both")
                and prod(layout.shape_xyz) <= 2**31):
            from .wall_value_codec import WallReadHistory
            self._read_history = WallReadHistory()
        self.combined_stage_verdicts = 0
        self.nic_bytes = dict(read=0, returned=0, full_return=0)
        if self._trace_requested:
            self.nic_bytes.update(trace_read=0,trace_return=0,trace_verify=0,trace_setup=0,trace_stages=0)
        if self._compress_return or self._kinetic_return:
            self.nic_bytes.update(return_codec_raw=0, return_codec_wire=0)
        if self._kinetic_return:
            self.nic_bytes["return_energy_sidecars"] = 0
        if self._read_history is not None:
            self.nic_bytes.update(read_codec_raw=0, read_codec_wire=0)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._wall_phase_timer = _WallPhaseTimer() if profile_wall_phases else None
        self._trace_phase_timer = (_WallPhaseTimer(("pose","trace_plan","pack",
            "forward","surface_solve","return","scatter","post_trace_and_exchange",
            "physical_check","diagnostics")) if profile_wall_phases and self._trace_requested else None)
        self.stage_scalar_observer = None
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self._host_diagnostics_group = None
        self._pose_counts_group = None
        self._pose_envelope_group = None
        host_envelope = (
            prefetch_geometry and self.pipeline_return and self._device_requests is None
            and not (self._early_halo_requested or self._trace_requested or self._kinetic_return
                     or self._momentum_return or self._compress_return or self._read_history is not None)
            and os.getenv("PCC_WALL_PREFETCH_ROUTE") == "envelope"
            and os.getenv("PCC_WALL_ROUTE_ENVELOPE","0") != "0"
            and (group is None or group is dist.group.WORLD) and dist.is_gloo_available()
        )
        host_pose_counts = (
            prefetch_geometry and sparse_exchange and self._device_requests is None
            and os.getenv("PCC_WALL_PREFETCH_ROUTE") == "counts"
            and os.getenv("PCC_WALL_ROUTE_ENVELOPE", "0") == "0" and not self._trace_requested
            and (group is None or group is dist.group.WORLD) and dist.is_gloo_available()
        )
        host_diagnostics = (
            self.pipeline_return and os.getenv("PCC_WALL_MIXED_COLLECTIVE") == "host"
            and (group is None or group is dist.group.WORLD) and dist.is_gloo_available()
        )
        if self.pipeline_return:
            reduction=os.getenv("PCC_WALL_MIXED_COLLECTIVE")
            if reduction=="1":
                from .wall_mixed_collective import WallMixedCollective
                self._mixed_collective=WallMixedCollective(group,self.world)
            elif reduction=="ranked":
                from .wall_ranked_collective import RankedWallCollective
                self._mixed_collective=RankedWallCollective(group,self.world)
        if self.rank != layout.rank or self.world != prod(layout.partitions):
            raise ValueError(
                "Wall owners and volume blocks must use the same process group"
            )
        self.wall_model, self.tolerance = wall_model, tolerance
        self._shear = (
            torch.compile(wall_model.wall_stress_torch, fullgraph=True, dynamic=True)
            if wall_model.config.compile_rhs
            else wall_model.wall_stress_torch
        )
        self._standard_shear = self._shear
        self.volume = float(np.prod(spacing))
        self.marker_count = len(mesh.wall_points)
        self.body_names = [b["name"] for b in motion_list(mesh)]
        motion = [
            (
                np.asarray(b["omega"]),
                np.asarray(b["rotation_center"]),
                np.asarray(b["translation_velocity"]),
            )
            for b in motion_list(mesh)
        ]
        self.centers = [(c, v) for _, c, v in motion]
        self.support_checks_skipped = 0
        self.route_support_certified = False
        label_payload = torch.empty(
            self.marker_count + int(certify_wall_support),
            device=self.device,
            dtype=torch.int32,
        )

        def label():
            if self.rank == 0:
                labels = _components(mesh, spacing)
                if certify_wall_support:
                    certified = _disjoint_support(
                        mesh, axes, spacing, labels, motion, wall_model
                    )
                    labels = np.append(labels, np.int32(certified))
                label_payload.copy_(torch.from_numpy(labels))

        self._checked(label, "blade connectivity")
        dist.broadcast(
            label_payload,
            0 if group is None else dist.get_global_rank(group, 0),
            group=group,
        )
        payload = label_payload.cpu().numpy()
        labels = payload[: self.marker_count]
        self.route_support_certified = bool(certify_wall_support and payload[-1])
        self._certified_offsets = None
        if self.route_support_certified:
            # Even an inconsistent rank-local model invalidates the common proof
            # on the next existing pose error reduction; all owners then verify.
            local_offsets = (
                wall_model.height,
                getattr(wall_model, "stress_offset", None),
            )
            desc = torch.tensor(
                [
                    local_offsets[0],
                    -1.0 if local_offsets[1] is None else local_offsets[1],
                ],
                dtype=torch.float64,
                device=self.device,
            )
            dist.broadcast(
                desc,
                0 if group is None else dist.get_global_rank(group, 0),
                group=group,
            )
            height, stress = desc.tolist()
            self._certified_offsets = (height, None if stress < 0 else stress)
        self.component_count = int(labels.max()) + 1
        self._migrate_guess=self.normal_guess_history is not None and os.getenv("PCC_WALL_MIGRATE_GUESS")=="1"
        self._packed_pose = (os.getenv("PCC_WALL_PACK_POSE_COUNTS") == "1" and self.sparse_exchange
                             and self._device_requests is None)
        self._pair_queries = (self._packed_pose and prefetch_geometry
                              and os.getenv("PCC_WALL_PAIR_ROUTES") in ("1","delta","runs")
                              and os.getenv("PCC_WALL_PREFETCH_ROUTE") not in ("1","counts")
                              and os.getenv("PCC_WALL_ROUTE_ENVELOPE", "0") == "0")
        self._pair_targets = ()
        self._pair_delta = (self._pair_queries and self._compact_requests
                            and os.getenv("PCC_WALL_PAIR_ROUTES") in ("delta","runs"))
        self._pair_runs = self._pair_delta and os.getenv("PCC_WALL_PAIR_ROUTES")=="runs"
        self.paired_pose_full_second_words = self.paired_pose_wire_second_words = 0
        self._paired_requests = {}
        self.paired_pose_rounds = 0
        self.packed_pose_rounds = 0
        bfp_read = (os.getenv("PCC_WALL_READ_PRECISION") == "bfp48" and self.pipeline_return
                    and self._read_history is None and not self._kinetic_return and not self._compress_return
                    and not self._trace_requested and not self._momentum_return and not self._early_halo_requested)
        host_counts = os.getenv("PCC_WALL_COUNT_FABRIC") == "host" and self.sparse_exchange
        self.blade_owner_ranks = _validate_blade_owners(
            blade_owner_ranks, self.component_count, self.world, group, self.device,migrate_guess=self._migrate_guess,
            packed_pose=(int(self._packed_pose)+int(self._pair_queries)+4*int(self._pair_delta)
                         +8*int(self._pair_queries and self._compact_requests)+16*int(self._pair_runs)
                         +64*int(host_diagnostics)+128*int(host_pose_counts)+256*int(host_envelope)+512*int(host_counts)+1024*int(bfp_read))
        )
        self._bfp_read_hosts = None
        if bfp_read:
            import socket
            names = [None]*self.world
            dist.all_gather_object(names, socket.gethostname(), group=group)
            if len(set(names))>1:
                self._bfp_read_hosts = tuple(names)
                self.nic_bytes.update(read_bfp48_raw=0,read_bfp48_wire=0,read_bfp48_escapes=0)
        self._host_counts = None
        if host_counts:
            from .wall_host_counts import HostWallCounts
            self._host_counts = HostWallCounts.discover(group)
        if host_pose_counts:
            self._pose_counts_group = dist.new_group(backend="gloo")
        if host_envelope:
            self._pose_envelope_group = dist.new_group(backend="gloo")
        if host_diagnostics:
            from .wall_host_collective import HostWallCollective
            self._host_diagnostics_group = dist.new_group(backend="gloo")
            self._mixed_collective = HostWallCollective(group, self._host_diagnostics_group)
        self.labels, self.mesh, self.motion = labels, mesh, motion
        self.local_owners = local_owners
        if not np.isfinite(preconditioner_travel) or preconditioner_travel < 0:
            raise ValueError(
                "Preconditioner reuse distance must be nonnegative in cell widths"
            )
        self.reuse_travel = preconditioner_travel * min(spacing)
        self._poses = OrderedDict()
        self.pose_builds = self.preconditioner_builds = self.repartitions = 0
        self._point_force = None
        self._pending = {}
        self._pool = None
        self._route_control = None
        self.prefetched_routes = 0
        self.prefetched_count_routes = 0
        self.paired_stencil_builds=0
        self._pose_stencil_pair=None
        if prefetch_geometry:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="blade-pose"
            )
            self._geometry_stream = torch.cuda.Stream(device=self.device)
            if (sparse_exchange and (group is None or group is dist.group.WORLD)
                    and os.getenv("PCC_WALL_PREFETCH_ROUTE") == "1" and dist.is_gloo_available()):
                from .wall_route_control import HostRouteControl
                # Gloo handles IDs only. Concurrent flow and wall state traffic
                # keep their original NCCL communicator ordering.
                ctrl = dist.new_group(backend="gloo")
                if os.getenv("PCC_WALL_REQUEST_DELTA") == "1" and prod(layout.shape_xyz) <= 2**31:
                    from .wall_request_delta import DeltaHostRouteControl
                    self._route_control = DeltaHostRouteControl(prod(layout.shape_xyz), ctrl)
                else:
                    self._route_control = HostRouteControl(prod(layout.shape_xyz), ctrl)
        self.last_diagnostics = {}
        self._constant_speed = None
        self._owner_epoch = 0
        self._owner_period = np.inf
        self.assignments = None
        margin = os.getenv("PCC_WALL_ROUTE_ENVELOPE", "0")
        if (margin != "0" and self.pipeline_return and self._route_control is None
                and self._device_requests is None and not self._early_halo_requested
                and not self._trace_requested and not self._kinetic_return and not self._momentum_return
                and not self._compress_return and self._read_history is None):
            from .wall_route_envelope import WallRouteEnvelope
            self._route_envelope = WallRouteEnvelope(float(margin))
        samples = []
        speed_bound = 0.0
        for component in range(self.component_count):
            ids = np.flatnonzero(labels == component)
            row = int(mesh.wall_marker_ids[ids[0]])
            selected = ids[np.linspace(0, len(ids) - 1, min(512, len(ids)), dtype=int)]
            samples.append(
                (mesh.wall_points[selected], mesh.wall_normals[selected], row)
            )
            omega, center, translation = motion[row]
            speed_bound = max(
                speed_bound,
                float(
                    np.linalg.norm(
                        np.cross(omega, mesh.wall_points[ids] - center), axis=1
                    ).max()
                )
                + float(np.linalg.norm(translation)),
            )
        self.samples = samples
        if os.getenv("PCC_WALL_TRAVEL_BOUND") == "1":
            # Rigid rotation preserves |omega x radius|. Adding the translation
            # speed bounds the path length of every material marker between poses.
            magnitude=max(1.,float(np.abs(mesh.wall_points).max()),
                          *(float(np.abs(c).max()) for _,c,_ in motion))
            max_omega=max(float(np.linalg.norm(w)) for w,_,_ in motion)
            max_translation=max(float(np.linalg.norm(v)) for _,_,v in motion)
            self._travel_bound=(speed_bound,magnitude,max_omega,max_translation)
            self.travel_certificates=0
        if self.blade_owner_ranks is None and local_owners and speed_bound:
            self._owner_period = 32 * min(spacing) / speed_bound
        self._assign(0.0)
        if all(not np.any(v) for _, _, v in motion):
            self._constant_speed = self.maximum_wall_speed(0.0)

    def _assign(self, time):
        from scipy.optimize import linear_sum_assignment

        counts = np.bincount(self.labels)
        owners = np.empty(len(counts), np.int64)
        block = prod(self.layout.ranks_per_node_xyz)
        if self.blade_owner_ranks is not None:
            owners[:] = self.blade_owner_ranks
        elif self.local_owners:
            # Assign one blade per slot before assigning any rank a second blade.
            # Prefer volume locality and node-local NVLink transfers within that limit.
            slots = np.arange(
                self.world * ((len(counts) + self.world - 1) // self.world)
            )
            ranks = slots % self.world
            cost = np.empty((len(counts), len(slots)))
            for i, (pts, normals, row) in enumerate(self.samples):
                moved = rigid_motion(pts, normals, *self.motion[row], time)[0]
                parts = []
                for j, axis in enumerate(self.axes):
                    cuts = np.asarray(self.layout.cuts(j)[1:-1], dtype=int)
                    edges = (axis[cuts - 1] + axis[cuts]) * 0.5
                    parts.append(np.searchsorted(edges, moved[:, j], side="right"))
                rank = self.layout.rank_at(parts)
                rank_share = np.bincount(rank, minlength=self.world) / len(pts)
                physical=getattr(self.layout,"physical_host_ids",None)
                if physical is None:
                    node_share=rank_share.reshape(-1,block).sum(axis=1)[ranks//block]
                else:
                    nodes=np.asarray(physical)
                    node_share=np.bincount(nodes,weights=rank_share)[nodes[ranks]]
                cost[i] = (
                    4 * (slots // self.world)
                    - 0.8 * node_share
                    - 0.2 * rank_share[ranks]
                )
            rows, columns = linear_sum_assignment(cost)
            owners[rows] = ranks[columns]
        else:
            loads = np.zeros(self.world, np.int64)
            for i in np.argsort(-counts, kind="stable"):
                owners[i] = np.argmin(loads)
                loads[owners[i]] += counts[i]
        # A single map is authoritative even when CPU math libraries differ across nodes.
        owner_tensor = torch.as_tensor(owners, device=self.device)
        dist.broadcast(
            owner_tensor,
            0 if self.group is None else dist.get_global_rank(self.group, 0),
            group=self.group,
        )
        owners = owner_tensor.cpu().numpy()
        if np.array_equal(self.assignments, owners):
            return
        previous_owners=self.assignments
        marker_indices=np.flatnonzero(owners[self.labels] == self.rank)
        if self.normal_guess_history is not None:
            exchanged=False
            if previous_owners is not None and getattr(self,"_migrate_guess",False):
                from .wall_guess_migration import exchange_history
                exchanged=exchange_history(self.normal_guess_history,self.labels,previous_owners,owners,
                                           self.rank,self.group,self.device)
            if not exchanged:
                self.normal_guess_history.remap_material(getattr(self,"marker_indices",None),marker_indices)
        self.repartitions += int(previous_owners is not None)
        self.assignments = owners
        self._trace_query_schedules = {}
        self._device_rigid_pose = None
        self._normal_graph_envelope = None
        self.surface_owner_count = len(np.unique(owners))
        self._pose_stencil_pair = None
        self._poses.clear()
        self.template = None
        self._factor_pose_time = None
        self.marker_indices = marker_indices
        self.points = self.mesh.wall_points[self.marker_indices]
        self.normals = self.mesh.wall_normals[self.marker_indices]
        self.areas = torch.as_tensor(
            self.mesh.wall_areas[self.marker_indices], device=self.device
        )
        row_ids = self.mesh.wall_marker_ids[self.marker_indices]
        self.groups = [
            (np.flatnonzero(row_ids == i), *body) for i, body in enumerate(self.motion)
        ]
        self.pattern = (
            self._checked(
                lambda: _rigid_neighbours(
                    self.cp, self.points, self.groups, self.spacing
                ),
                "rigid neighbour graph",
            )
            if self.reuse_travel
            else None
        )

    def maximum_wall_speed(self, time=0.0):
        if self._constant_speed is not None:
            return self._constant_speed
        v = body_group_pose(self.points, self.normals, self.groups, time)[2]
        # The Cartesian solver reduces this local CFL contribution across ranks.
        return float(np.linalg.norm(v, axis=1).max(initial=0.0))

    def _checked(
        self, func, phase, *, invalidate_certificate=False, on_local_done=None
    ):
        error = None
        try:
            result = func()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if on_local_done is not None:
            on_local_done()
        bad = torch.tensor(
            2 if error is not None else int(invalidate_certificate), device=self.device
        )
        dist.all_reduce(bad, op=dist.ReduceOp.MAX, group=self.group)
        status = bad.item()
        if status == 1:
            self.route_support_certified = False
        if status == 2:
            self._raise_collective_error(phase, error)
        return result

    def _raise_collective_error(self, phase, error):
        errors = [None] * self.world
        dist.all_gather_object(errors, error, group=self.group)
        raise RuntimeError(
            f"{phase}: "
            + "; ".join(f"rank {r}: {e}" for r, e in enumerate(errors) if e)
        )

    def _reuse_from_speed_bound(self,time):
        bound=getattr(self,"_travel_bound",None)
        previous=getattr(self,"_factor_pose_time",None)
        if bound is None or previous is None:
            return False
        speed,scale,omega,translation=bound
        t=max(abs(previous),abs(time))
        # Include roundoff in the two evaluated Rodrigues poses, even when
        # nearly equal large arguments would lose precision in their difference.
        margin=4096*np.finfo(np.float64).eps*(scale*(1.+omega*t)+translation*t)
        return (t*omega < 2.**18 and speed*abs(time-previous)+margin < self.reuse_travel)

    def _material_targets(self,time):
        cp=self.cp
        pose_mode=os.getenv("PCC_WALL_MATERIAL_POSE","0")
        use_device=False
        if pose_mode=="device":
            from .wall_model import EquilibriumWallModel
            use_device=type(self.wall_model) is EquilibriumWallModel
        if use_device:
            from .ib_rigid_device import DeviceRigidPose
            if getattr(self,"_device_rigid_pose",None) is None:
                self._device_rigid_pose=DeviceRigidPose(cp,self.points,self.normals,self.groups)
            targets,normals,velocity=self._device_rigid_pose.evaluate(
                time,self.spacing,self.wall_model.height,self.wall_model.stress_offset)
            pts=targets[0]
        else:
            pose_fn=body_group_pose
            if pose_mode in ("slices","device"):
                from .ib_wall_stencils import sliced_pose
                pose_fn=sliced_pose
            pts,normals,velocity=pose_fn(self.points,self.normals,self.groups,time)
            width=(1.5*(np.abs(normals)@self.spacing))[:,None]
            targets=[pts,self.wall_model.probe_points(pts,normals),
                     self.wall_model.stress_points(pts,normals,width)]
        return use_device,pts,normals,velocity,targets

    def _operators(self, time):
        cp = self.cp
        if not len(self.points):
            return None, torch.empty(0, device=self.device, dtype=torch.int64)
        stencil_mode=os.getenv("PCC_WALL_BATCH_STENCILS")
        pair=getattr(self,"_pose_stencil_pair",None)
        if pair is None:
            inputs,grouped=self._material_targets(time),None
        else:
            inputs,grouped=pair.material(self,time,stencil_mode)
        use_device,pts,normals,velocity,targets=inputs
        matrices, ids, xyz = [], [], []
        normal_part = None
        trace_boxes = [] if self._trace_requested and (os.getenv("PCC_WALL_TRACE_BOXES") == "1"
                     or getattr(self,"_trace_material_margin",0.)) else None
        if grouped is None and stencil_mode in ("1","coordinates"):
            from .ib_wall_stencils import compact_wall_roles
            grouped = compact_wall_roles(cp, targets, self.axes, self.spacing,
                                         with_coordinates=stencil_mode=="coordinates")
        if grouped is not None:
            parts, matrices, role_map, union, xyz = grouped
            normal_part = parts[0]
            if trace_boxes is not None:
                from .ib_rigid_pattern import support_bounds
                trace_boxes.extend(support_bounds(cp, part) for part in parts)
            if xyz is None:
                xyz = [coordinates(cp, union[role_map[i]], parts[i]) if i != 1 else None
                       for i in range(3)]
        else:
            for target in targets:
                part = wall_axis_part(cp, target, self.axes, self.spacing)
                if normal_part is None:
                    normal_part = part
                if trace_boxes is not None:
                    from .ib_rigid_pattern import support_bounds
                    trace_boxes.append(support_bounds(cp, part))
                stencil = compact_stencil(cp, part)
                if stencil is None:
                    raise ValueError("Blade support exceeds the compact stencil workspace")
                matrix, cells = stencil
                matrices.append(matrix)
                ids.append(cells)
                xyz.append(coordinates(cp, cells, part))
        self.pose_builds += 1
        # A previous SPD factor accelerates the solve only. Every pose has fresh
        # I, I.T and normals, and the stage matrix always uses the current density.
        I = matrices[0]
        boxes = None
        box_assembly=os.getenv("PCC_WALL_GRAM_ASSEMBLY")=="box"
        graph_margin=os.getenv("PCC_WALL_NORMAL_GRAPH_MARGIN","0")
        padded_graph=(graph_margin!="0" and self.pattern is not None and len(pts)>=4096)
        if box_assembly or padded_graph:
            from .ib_rigid_pattern import support_bounds
            boxes = trace_boxes[0] if trace_boxes is not None else support_bounds(cp, normal_part)
        travel=np.inf
        if self.template is not None and self._reuse_from_speed_bound(time):
            self.travel_certificates+=1
            travel=0.
        elif self.template is not None:
            anchor=self.template[1]
            if use_device:
                travel=float(cp.max(cp.linalg.norm(pts-cp.asarray(anchor),axis=1)))
            else:
                if hasattr(anchor,"__cuda_array_interface__"):
                    anchor=cp.asnumpy(anchor)
                travel=np.max(np.linalg.norm(pts-anchor,axis=1))
        host_normals=cp.asnumpy(normals) if use_device else normals
        if self.pattern is None or travel > self.reuse_travel:
            checked, blocks, _ = device_root_preparation(
                cp, I, xyz[0], block_size=32, max_block_bytes=512 << 20, normals=normals
            )
            if blocks is None:
                raise ValueError("Blade surface exceeds the supported Gram row degree")
            helper = RootGPUInfluenceSolve(
                SimpleNamespace(interpolation=I),
                host_normals,
                0,
                str(self.device),
                tolerance=self.tolerance,
                small_dense_limit=0,
                block_size=32,
                precomputed_blocks=(checked, blocks),
            )
            self.preconditioner_builds += 1
            if self.pattern is not None:
                self.template = helper, pts
                self._factor_pose_time=time
        else:
            helper = copy(self.template[0])
            helper.operators = SimpleNamespace(interpolation=I)
            helper.normals, helper.gpu_normals = host_normals, cp.asarray(normals)
            helper.I, helper.IT = I, I.T.tocsr()
            helper.active_count = I.shape[1]
            from .ib_rigid_pattern import current_pattern

            if not padded_graph:
                helper.normal_pattern = current_pattern(cp, self.pattern, normal_part, boxes)
            helper.last_info = {}
        helper.exact_sparse_pattern=None
        if padded_graph:
            from .ib_normal_envelope import NormalGraphEnvelope
            from .ib_rigid_pattern import current_pattern
            envelope=getattr(self,"_normal_graph_envelope",None)
            if envelope is None or envelope.margin!=float(graph_margin):
                self._normal_graph_envelope=envelope=NormalGraphEnvelope(float(graph_margin))
            material=self.pattern
            helper.normal_pattern,padded=envelope.select(cp,material,pts,self.axes,self.spacing,boxes)
            if padded:
                count=len(pts)
                helper.exact_sparse_pattern=lambda:current_pattern(cp,material,{"count":count},boxes)
        helper.normal_support_boxes = boxes if box_assembly else None
        helper.normal_overlap_cache = box_assembly and boxes is not None and os.getenv("PCC_WALL_GRAM_TILE")=="overlap"
        helper.normal_overlap_descriptors = None
        helper.normal_row_cache = box_assembly and boxes is not None and os.getenv("PCC_WALL_GRAM_TILE") in ("weighted","symmetric")
        helper.normal_mirror = None
        if helper.normal_row_cache and os.getenv("PCC_WALL_GRAM_TILE") == "symmetric" and helper.normal_pattern is not None:
            from .ib_gram_tile import opposite_slots
            helper.normal_mirror = opposite_slots(cp,helper.normal_pattern)
        helper.normal_pcg_workspace = self.normal_workspace
        if grouped is None:
            union = cp.unique(cp.concatenate(ids))
            role_map = [cp.searchsorted(union, v) for v in ids]
        normal, probe, stress = role_map
        pose = SimpleNamespace(
            helper=helper,
            trace_boxes=trace_boxes,
            normal=normal,
            probe=probe,
            stress=stress,
            normal_xyz=xyz[0],
            stress_xyz=xyz[2],
            points=cp.asarray(pts),
            velocity=cp.asarray(velocity),
            I=DeviceCSR.from_cupy(cp, helper.I),
            IT=DeviceCSR.from_cupy(cp, helper.IT),
            probe_I=matrices[1],
            stress_IT=matrices[2].T.tocsr(),
        )
        if self._route_envelope is not None or (self._trace_requested and getattr(self,"_trace_material_margin",0.)):
            pose.envelope_targets = targets
        return pose, torch.from_dlpack(union)

    def _request_layout(self, ids, pose):
        writable=None
        if self.sparse_exchange:
            writable = torch.zeros_like(ids, dtype=torch.bool)
            if pose is not None:
                writable[torch.from_dlpack(pose.normal)] = True
                writable[torch.from_dlpack(pose.stress)] = True
        if os.getenv("PCC_WALL_ROUTE_ORDER")=="partition":
            from .wall_route_partition import partition_requests
            result=partition_requests(self.cp,self.layout,ids,writable)
            if result is not None:
                return result
        owners = self.layout.owners(ids)
        order = torch.argsort(owners, stable=True)
        out = torch.bincount(owners, minlength=self.world)
        query = ids[order]
        tx_write = None
        if writable is not None:
            tx_write = writable[order]
            # IDs are nonnegative. The complement carries the read-only tag.
            query = torch.where(tx_write, query, ~query)
        return order, out, query, tx_write, None

    def _route(self, ids, pose, control=None, *, envelope=False, prepared=None, queried=None):
        def request_layout():
            return self._request_layout(ids, pose)
        if prepared is not None:
            request, send, receive, write_send, write_recv = prepared
            order, out, query, tx_write, inverse = request
        elif control is None:
            order, out, query, tx_write, inverse = request_layout()
        else:
            (order, out, query, tx_write, inverse), _ = control.checked(request_layout, "wall route requests")
        if queried is not None:
            if prepared is None or control is not None:
                raise ValueError("Pre-exchanged wall IDs require their original peer counts")
            requested = queried
        elif control is None and self._device_requests is not None:
            send, receive, requested = self._device_requests.exchange(query, out)
        elif control is None:
            if prepared is None:
                from .wall_host_counts import transpose
                inc = transpose(self, out)
                send, receive = torch.stack((out, inc)).tolist()
            payload = query.to(torch.int32) if self._compact_requests else query
            requested = _exchange(payload, send, receive, self.group).to(torch.int64)
        elif hasattr(control, "exchange_requests"):
            send, receive, requested = control.exchange_requests(query, out)
        else:
            send, receive = control.counts(out)
            requested = control.query(query, send, receive)
        if self.sparse_exchange:
            rx_write = requested >= 0
            requested = torch.where(rx_write, requested, ~requested)

        def verify():
            if torch.unique(requested).numel() != requested.numel():
                raise ValueError(
                    "Two surface owners share a normal, probe or stress cell at this pose"
                )

        if control is not None:
            # The concrete owned cells give an independent check for each
            # prefetched pose, including when the rigid support proof expires.
            control.checked(verify, "independent wall support")
        elif envelope:
            unique = torch.unique(requested).numel() == requested.numel()
            admissible = ids.new_tensor(int(unique), dtype=torch.int32)
            dist.all_reduce(admissible, op=dist.ReduceOp.MIN, group=self.group)
            if not admissible.item():
                return None
        elif self.route_support_certified:
            self.support_checks_skipped += 1
        else:
            self._checked(verify, "independent wall support")
        indices = self.layout.local_indices(requested)
        write_order, write_indices = order, indices
        if prepared is None:
            write_send = send
        forward_peers = return_peers = None
        if self.sparse_exchange:

            def select_counts(mask, counts):
                ends = ids.new_tensor(list(accumulate(counts, initial=0)))
                prefix = torch.cat(
                    (ids.new_zeros(1), mask.cumsum(0, dtype=torch.int64))
                )
                return prefix[ends].diff()

            if prepared is None:
                write_send, write_recv = torch.stack(
                    (select_counts(tx_write, send), select_counts(rx_write, receive))
                ).tolist()
            write_order = order[tx_write]
            write_indices = self.layout.local_indices(requested[rx_write])
            forward_peers = _PeerExchange(receive, send, self.rank, self.group)
            return_peers = _PeerExchange(write_send, write_recv, self.rank, self.group)
        ranks_per_block = prod(self.layout.ranks_per_node_xyz)
        host_ids = getattr(self.layout, "physical_host_ids", None)
        remote = [i for i in range(self.world)
                  if peer_is_remote(i, self.rank, ranks_per_block, host_ids)]
        nic_rows = tuple(
            sum(counts[i] for i in remote) for counts in (receive, write_send, send)
        )
        forward_keys = ()
        if self._read_history is not None:
            from .wall_gpu_requests import peer_keys
            forward_keys = (peer_keys(requested, ids.new_tensor(receive)),
                            peer_keys(ids[order], ids.new_tensor(send)))
        return _Route(
            order,
            torch.argsort(order) if inverse is None else inverse,
            send,
            receive,
            indices,
            write_order,
            write_indices,
            forward_peers,
            return_peers,
            nic_rows, forward_keys,
            ids if self._early_halo_requested or self._trace_requested else None,
        )

    def _build_async(self, time):
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            torch.cuda.stream(self._geometry_stream),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(self._geometry_stream.cuda_stream),
        ):
            pose = self._operators(time)
            event = torch.cuda.Event()
            event.record(self._geometry_stream)
        return pose, event

    def _build_envelope_async(self, time, frozen):
        from .wall_model import geometry_prefetch_is_pure
        from .wall_prefetch_envelope import prepare
        with (torch.cuda.device(self.device), torch.cuda.stream(self._geometry_stream),
              self.cp.cuda.Device(self.device.index), self.cp.cuda.ExternalStream(self._geometry_stream.cuda_stream)):
            def invalid():
                return self.route_support_certified and (
                    not geometry_prefetch_is_pure(self) or _support_offsets(self.wall_model) != self._certified_offsets)
            result = prepare(self,time,frozen,self._pose_envelope_group,invalid)
            result.ready = self._geometry_stream.record_event()
            return result

    def _build_counts_async(self, time):
        from .wall_prefetch_counts import prepare_counts
        from .wall_model import geometry_prefetch_is_pure

        with (torch.cuda.device(self.device), torch.cuda.stream(self._geometry_stream),
              self.cp.cuda.Device(self.device.index), self.cp.cuda.ExternalStream(self._geometry_stream.cuda_stream)):
            # Retain exact per-pose verification when custom probe/stress functions
            # or stage callbacks can change the support after preparation.
            def invalid():
                return self.route_support_certified and (
                    not geometry_prefetch_is_pure(self) or _support_offsets(self.wall_model) != self._certified_offsets
                )
            result = prepare_counts(self, time, self._pose_counts_group, invalid)
            result.ready = torch.cuda.Event()
            result.ready.record(self._geometry_stream)
            return result

    def _build_routed_async(self, time):
        from .wall_route_control import RoutedPose
        ctrl = self._route_control
        with (torch.cuda.device(self.device), torch.cuda.stream(self._geometry_stream),
              self.cp.cuda.Device(self.device.index), self.cp.cuda.ExternalStream(self._geometry_stream.cuda_stream)):
            try:
                result, invalid = ctrl.checked(lambda: self._operators(time), "wall pose",
                    self.route_support_certified and _support_offsets(self.wall_model) != self._certified_offsets)
                if invalid:
                    self.route_support_certified = False
                pose, ids = result
                route, _ = ctrl.checked(lambda: self._route(ids, pose, ctrl), "wall route")
                if self._trace_active:
                    from .wall_trace_exchange import TracePlan
                    route.volume_traces, _ = ctrl.checked(
                        lambda: TracePlan(self, pose, route, time, ctrl), "prefetch volume traces"
                    )
                ready = torch.cuda.Event()
                ready.record(self._geometry_stream)
                return RoutedPose(pose, route, ready)
            except Exception as exc:
                return RoutedPose(error=exc)

    def _take(self, time):
        future = self._pending.pop(time, None)
        if future is None:
            return self._operators(time)
        pose, event = future.result()
        torch.cuda.current_stream(self.device).wait_event(event)
        return pose

    def prepare_step(self, time, dt):
        if self._pool is None:
            return
        if self._pair_queries:
            self._paired_requests.clear()
            self._pair_targets = ()
        # Clear work from a previous abandoned attempt before a material reassignment.
        if self._pending:
            for future in self._pending.values():
                future.result()
            self._pending.clear()
        epoch = int((time + dt) / self._owner_period)
        if epoch > self._owner_epoch:
            self._assign(time + dt)
            self._owner_epoch = epoch
        self._geometry_stream.wait_stream(torch.cuda.current_stream(self.device))
        build = self._build_async if self._route_control is None else self._build_routed_async
        if getattr(self, "_pose_counts_group", None) is not None:
            build = self._build_counts_async
        arguments = ()
        if getattr(self, "_pose_envelope_group", None) is not None:
            envelope = self._route_envelope
            arguments = ((envelope.keys,envelope.route,envelope.lookup),)
            build = self._build_envelope_async
        targets=(time+dt,time+0.5*dt)
        self._pose_stencil_pair=None
        if (os.getenv("PCC_WALL_PAIR_STENCILS")=="1" and targets[0]!=targets[1]
                and os.getenv("PCC_WALL_BATCH_STENCILS") in ("1","coordinates")
                and len(self.points) and all(target not in self._poses for target in targets)):
            from .wall_stencil_pair import WallStencilPair
            from .wall_model import geometry_prefetch_is_pure
            if geometry_prefetch_is_pure(self):
                self._pose_stencil_pair=WallStencilPair(targets)
        for target in targets:
            if target not in self._poses and target not in self._pending:
                self._pending[target] = self._pool.submit(build, target, *arguments)
        if self._pair_queries:
            pair = (time + dt, time + 0.5 * dt)
            if pair[0] != pair[1] and all(t in self._pending for t in pair):
                self._pair_targets = pair

    def _pose(self, time):
        epoch = int(time / self._owner_period)
        if epoch > self._owner_epoch:
            self._assign(time)
            self._owner_epoch = epoch
        if time not in self._poses:
            if len(self._poses) == 2:
                self._poses.popitem(last=False)
            pair = getattr(self, "_pair_targets", ())
            if pair and time == pair[0]:
                from .wall_pair_routes import exchange
                invalid = self.route_support_certified and _support_offsets(self.wall_model) != self._certified_offsets
                self._paired_requests = exchange(self, pair, invalid)
                self._pair_targets = ()
                self.paired_pose_rounds += 1
            if time in getattr(self, "_paired_requests", {}):
                self._poses[time] = self._paired_requests.pop(time).route(self)
            elif getattr(self, "_pose_envelope_group", None) is not None and time in self._pending:
                from .wall_prefetch_envelope import finish
                self._poses[time] = finish(self, self._pending.pop(time).result())
            elif getattr(self, "_pose_counts_group", None) is not None and time in self._pending:
                from .wall_prefetch_counts import finish_counts
                self._poses[time] = finish_counts(self, self._pending.pop(time).result())
            elif self._route_control is not None and time in self._pending:
                prepared = self._pending.pop(time).result()
                if prepared.error is not None:
                    raise prepared.error
                stream = torch.cuda.current_stream(self.device)
                stream.wait_event(prepared.ready)
                route = prepared.route
                for tensor in (route.order, route.inverse, route.write_order, *route.indices, *route.write_indices, *route.forward_keys):
                    tensor.record_stream(stream)
                self._poses[time] = prepared.pose, prepared.route
                self.prefetched_routes += 1
            elif self._packed_pose and self._route_envelope is None and self._device_requests is None and self._route_control is None:
                from .wall_pose_counts import prepare
                invalidate = self.route_support_certified and _support_offsets(self.wall_model) != self._certified_offsets
                pose, ids, prepared = prepare(self, time, invalidate)
                self._poses[time] = pose, self._route(ids, pose, prepared=prepared)
                self.packed_pose_rounds += 1
            else:
                pose, ids = self._checked(
                    lambda: self._take(time),
                    "wall pose",
                    invalidate_certificate=self.route_support_certified
                    and _support_offsets(self.wall_model) != self._certified_offsets,
                )
                if self._route_envelope is None:
                    self._poses[time] = pose, self._route(ids, pose)
                else:
                    self._poses[time] = self._route_envelope.select(self, pose, ids)
        self._poses.move_to_end(time)
        return self._poses[time]

    def _project(self, data, p, dt, time, weight):
        cp = self.cp
        rows = len(self.body_names)
        # Sums store total grid force/torque, shear-only force/torque, work,
        # wall statistics, per-body marker loads, and a signed force-balance residual.
        sums = cp.zeros(23 + 6 * rows, cp.float64)
        maxima = cp.zeros(5, cp.float64)
        minimum = cp.asarray([cp.inf])
        if p is None:
            return data[:, 1:].contiguous(), sums, maxima, minimum, None
        q = cp.from_dlpack(data)
        gamma = self.wall_model.config.gamma
        point_ops = None
        if (os.getenv("PCC_WALL_FUSE_POINTS") == "1" and q.flags.c_contiguous
                and all(v.dtype == cp.int64 and v.flags.c_contiguous for v in (p.probe,p.normal,p.stress))):
            from . import wall_point_kernels as point_ops
        spalding = os.getenv("PCC_WALL_PROBE_SPALDING")
        use_spalding = spalding in ("1", "4", "8", "16", "32") and point_ops is not None
        shared_check = use_spalding and os.getenv("PCC_WALL_PROBE_SPALDING_CHECK") == "shared"
        fused = None
        if shared_check:
            from .wall_probe_spalding import compute
            tentative, status = point_ops.probe_and_status(cp,q,p.probe,gamma)
            fused = compute(self, p, tentative, dt, weight, int(spalding), status=status)
        fields = point_ops.probe_values(cp,q,p.probe,gamma) if point_ops and fused is None else None
        if fields is None and fused is None:
            probe = q[p.probe]
            rho = probe[:, 0]
            vel = probe[:, 1:4] / rho[:, None]
            pressure = (gamma - 1) * (
                probe[:, 4] - 0.5 * cp.sum(probe[:, 1:4] * vel, axis=1)
            )
            if not bool(cp.isfinite(probe).all() & (rho > 0).all() & (pressure > 0).all()):
                raise FloatingPointError("Nonphysical wall probe predictor")
            fields = cp.column_stack((rho, vel, gamma * pressure / rho))
        normals = p.helper.gpu_normals
        if use_spalding and not shared_check:
            from .wall_probe_spalding import compute
            fused = compute(self, p, fields, dt, weight, int(spalding))
        if fused is None:
            sampled = torch.from_dlpack(p.probe_I @ fields)
            tau, tangent, u_tau, yplus, speed = self._shear(
                sampled[:, 0], sampled[:, 1:4], sampled[:, 4], torch.from_dlpack(normals),
                torch.from_dlpack(p.velocity),
            )
            shear = cp.from_dlpack(-(tau * self.areas * (dt * weight))[:, None] * tangent)
        else:
            shear, u_tau, tau, yplus, speed = fused
        spread_result = None
        if point_ops and os.getenv("PCC_WALL_STRESS_SPREAD") == "ordered":
            from .wall_shear_spread import spread
            self._stress_spread_attempts = getattr(self, "_stress_spread_attempts", 0) + 1
            spread_result = spread(cp, q, p, shear, self.volume)
            if spread_result is None:
                self._stress_spread_fallbacks = getattr(self, "_stress_spread_fallbacks", 0) + 1
        if spread_result is None:
            grid_shear = p.stress_IT @ shear
        else:
            grid_shear, de_s = spread_result
        if point_ops:
            if spread_result is None:
                de_s = point_ops.shear_energy(cp,q,p.stress,grid_shear,self.volume)
            rho,m,normal_energy,normal_velocity = point_ops.normal_inputs(cp,q,p.normal)
        else:
            delta = grid_shear / self.volume
            m = q[p.stress, 1:4]
            de_s = cp.sum((m + 0.5 * delta) * delta, axis=1) / q[p.stress, 0]
            q[p.stress, 4] += de_s
            q[p.stress, 1:4] = m + delta
            rho = cp.ascontiguousarray(q[p.normal, 0])
            m = cp.ascontiguousarray(q[p.normal, 1:4])
            normal_energy = q[p.normal, 4]
            normal_velocity = m / rho[:, None]
        dot_order=os.getenv("PCC_WALL_NORMAL_DOT")
        if dot_order in ("ordered","warp"):
            from .wall_point_kernels import normal_rhs
            rhs=normal_rhs(cp,p.I,normal_velocity,p.velocity,normals,dot_order=="warp")
        else:
            rhs = cp.sum(normals * (p.velocity - p.I.apply(normal_velocity)), axis=1)
        history = self.normal_guess_history
        guess = None if history is None else history.candidate(time)
        # Both possible initial guesses start from the same sheared predictor.
        # The energy update must not be accumulated twice on a retry.
        force_factor = False
        share_spread = (os.getenv("PCC_WALL_SHARE_SPREAD")=="1" and type(p.helper) is RootGPUInfluenceSolve
                        and p.helper.strategy!="small_dense" and not p.helper.graph_batch_size)
        while True:
            spread = [] if share_spread else None
            try:
                opts = {} if guess is None else {"initial_guess": guess}
                if spread is not None:
                    opts["normal_spread"] = spread
                if force_factor:
                    opts["force_factor"] = True
                lam, residual, it = p.helper.solve(rhs, rho, device_output=True, **opts)
            except RuntimeError as exc:
                if guess is None or not str(exc).startswith(("Root exact PCG lost", "Root exact PCG exceeded",
                                                             "Root original-operator PCG residual")):
                    raise
                history.cold_retries += 1
                guess = None
                continue
            point = lam[:, None] * normals
            dm = spread[0] if spread else p.IT.apply(point)
            if point_ops:
                de = point_ops.normal_update(cp,q,p.normal,rho,m,normal_energy,dm,normal_velocity)
                corrected_velocity = normal_velocity
            else:
                new_m = m + dm
                de = (cp.sum(new_m * new_m, axis=1) - cp.sum(m * m, axis=1)) / (2 * rho)
                q[p.normal, 1:4] = new_m
                q[p.normal, 4] = normal_energy + de
                corrected_velocity = new_m / rho[:, None]
            verified = None
            if point_ops and os.getenv("PCC_WALL_SLIP_CHECK") == "csr":
                from .wall_slip_check import check
                verified = check(self,p,q,corrected_velocity,self.tolerance)
            if verified is not None:
                slip_max, finite = verified
            else:
                slip = cp.abs(cp.sum((p.I.apply(corrected_velocity) - p.velocity) * normals, axis=1))
                if hasattr(p,"envelope_active_rows"):
                    from .wall_route_envelope import active_finite
                    finite_state=active_finite(cp,q,p)
                else:
                    finite_state=cp.isfinite(q).all()
                if point_ops:
                    slip_max,finite = cp.stack((slip.max(),finite_state)).get()
                    slip_max = float(slip_max)
                else:
                    slip_max = float(slip.max())
                    finite = bool(finite_state)
            if (np.isfinite(residual) and residual <= self.tolerance and np.isfinite(slip_max)
                    and slip_max <= self.tolerance and finite):
                break
            if guess is not None and p.helper.last_info.get("root_gpu_guess_used", False):
                history.cold_retries += 1
                guess = None
                continue
            workspace = getattr(p.helper,"normal_pcg_workspace",None)
            if (not force_factor and (getattr(workspace,"factor_contraction",False) or getattr(workspace,"direction_mode",0)
                    or getattr(workspace,"morton_layout",None) is not None or getattr(p.helper,"normal_mirror",None) is not None
                    or getattr(p.helper,"exact_sparse_pattern",None) is not None)
                    and not p.helper.last_info.get("root_gpu_symmetric_gram_fallback")
                    and not p.helper.last_info.get("root_gpu_factor_product_fallback")
                    and not p.helper.last_info.get("root_gpu_direction_fallback")
                    and not p.helper.last_info.get("root_gpu_morton_fallback")
                    and not p.helper.last_info.get("root_gpu_graph_envelope_fallback")):
                # Re-evaluate the unchanged sheared predictor with the original
                # factor ordering if the independent wall-slip check is marginal.
                guess = None
                force_factor = True
                continue
            raise FloatingPointError(f"Wall constraint failed: residual={residual}, slip={slip_max}")
        if os.getenv("PCC_WALL_BATCH_REDUCTIONS") == "1":
            from .wall_reductions import reductions
            forces = reductions(self,p,time,dt,point,shear,grid_shear,dm,rho,de,de_s,u_tau,tau,yplus,speed,
                                slip_max,residual,it,sums,maxima,minimum)
            if history is not None:
                history.append(lam,p.helper.last_info,time)
            return data[:,1:],sums,maxima,minimum,forces
        impulse = point * self.volume
        grid = dm * self.volume
        total = impulse + shear
        # Both grid torques are reported about the first body's moving centre.
        shear_center = self.centers[0][0] + time * self.centers[0][1]
        sums[6:9] = -grid_shear.sum(axis=0) / dt
        sums[9:12] = (
            -cp.cross(p.stress_xyz - cp.asarray(shear_center), grid_shear).sum(axis=0)
            / dt
        )
        sums[:3] = sums[6:9] - grid.sum(axis=0) / dt
        sums[3:6] = (
            sums[9:12]
            - cp.cross(p.normal_xyz - cp.asarray(shear_center), grid).sum(axis=0) / dt
        )
        sums[12:16] = cp.stack(
            (
                de.sum() * self.volume / dt,
                cp.sum(impulse * p.velocity) / dt,
                0.5 * cp.sum(dm * dm / rho[:, None]) * self.volume / dt,
                de_s.sum() * self.volume / dt,
            )
        )
        sums[16:20] = cp.from_dlpack(
            torch.stack((u_tau.sum(), tau.sum(), yplus.sum(), speed.sum()))
        )
        sums[20:23] = grid_shear.sum(axis=0) - shear.sum(axis=0)
        for i, (indices, omega, center, translation) in enumerate(self.groups):
            if len(indices):
                sub = cp.asarray(indices)
                arm = cp.asarray(center + time * translation)
                j = 23 + 6 * i
                sums[j : j + 3] = -total[sub].sum(axis=0) / dt
                sums[j + 3 : j + 6] = (
                    -cp.cross(p.points[sub] - arm, total[sub]).sum(axis=0) / dt
                )
        maxima[:] = cp.asarray([slip_max, residual, it, 0.0, 0.0])
        if history is not None:
            history.append(lam, p.helper.last_info, time)
        maxima[3] = cp.from_dlpack(u_tau.max())
        maxima[4] = cp.from_dlpack(tau.max())
        minimum[0] = cp.from_dlpack(yplus.min())
        return (
            data[:, 1:],
            sums,
            maxima,
            minimum,
            total / dt,
        )

    def apply(self, q, dt, time, source_weight=1.0):
        cp = self.cp
        if (
            q.dtype != torch.float64
            or q.device != self.device
            or dt <= 0
            or source_weight < 0
        ):
            raise ValueError(
                "Expected owned FP64 CUDA flow and a positive time increment"
            )
        timer = getattr(self, "_section_timer", None)
        phase_timer = self._wall_phase_timer
        if phase_timer is not None:
            stream = torch.cuda.current_stream(self.device)
            events = []

            def mark():
                event = torch.cuda.Event(enable_timing=True)
                event.record(stream)
                events.append(event)
        else:
            mark = None

        def transfer(values, send, recv, peers):
            if timer:
                timer.push("ib_collective")
            try:
                return (
                    peers(values)
                    if peers is not None
                    else _exchange(values, send, recv, self.group)
                )
            finally:
                if timer:
                    timer.pop()

        with (
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            if mark:
                mark()
            if self._flow_proof is not None:
                self._flow_proof.begin(q)
            ahead = getattr(self, "_rhs_lookahead", None)
            if ahead is not None and getattr(ahead,"before_pose",False):
                try:
                    ahead.predict(q)
                except Exception as exc:
                    ahead.failed += 1
                    ahead.last_error = f"{type(exc).__name__}: {exc}"
                    ahead.clear()
            pose, route = self._pose(time)
            if self._trace_active:
                from .wall_trace_exchange import apply_traces
                trace_timer=getattr(self,"_trace_phase_timer",None)
                trace_mark=mark if trace_timer is not None else None
                if trace_mark:
                    trace_mark()
                result = apply_traces(self,q,pose,route,dt,time,source_weight,trace_mark)
                if trace_mark:
                    trace_mark()
                    trace_timer.finish(events)
                self.nic_bytes["trace_stages"]+=1
                return result
            if ahead is not None:
                try:
                    ahead.begin(q, route)
                except Exception as exc:
                    ahead.failed += 1
                    ahead.last_error = f"{type(exc).__name__}: {exc}"
                    # Complete the wall communication schedule. The next RHS
                    # entry re-evaluates this local tile on the ordinary path.
                    ahead.clear()
            if mark:
                mark()
            local = q[(slice(None), *route.indices)].T
            read_error = None
            if getattr(self,"_bfp_read_hosts",None) is not None:
                from .wall_block_float import exchange
                if timer:
                    timer.push("ib_collective")
                try:
                    received, raw, wire, escapes = exchange(route.forward_peers,local,self.rank,self._bfp_read_hosts)
                finally:
                    if timer:
                        timer.pop()
                self.nic_bytes["read_bfp48_raw"] += raw
                self.nic_bytes["read_bfp48_wire"] += wire
                self.nic_bytes["read_bfp48_escapes"] += escapes
            elif self._read_history is None:
                received = transfer(local, route.incoming, route.outgoing, route.forward_peers)
            else:
                from .wall_value_codec import exchange_wall_values
                local = local.contiguous()
                ledger = self._read_history
                send_keys, receive_keys = route.forward_keys
                send_base = ledger.predict(send_keys, ledger.sent, 5)
                receive_base = ledger.predict(receive_keys, ledger.received, 5)
                if timer:
                    timer.push("ib_collective")
                try:
                    received, read_error, raw, wire = exchange_wall_values(
                        route.forward_peers, local, send_base, receive_base,
                        prod(self.layout.ranks_per_node_xyz), self.rank, host_ids=getattr(self.layout,"physical_host_ids",None))
                finally:
                    if timer:
                        timer.pop()
                # Both arrays are private packet storage, immutable after this point.
                # The projection below explicitly gathers a separate material-order copy.
                ledger.sent, ledger.received = (send_keys, local), (receive_keys, received)
                self.nic_bytes["read_codec_raw"] += raw
                self.nic_bytes["read_codec_wire"] += wire
            compact = received[route.inverse].contiguous()
            if mark:
                mark()
            if self._kinetic_return:
                kinetic_send = compact[route.write_order].contiguous()
                kinetic_receive = q[(slice(None), *route.write_indices)].T.contiguous()
            elif self._compress_return:
                # The owner modifies compact in place. Retain the exact pre-shear
                # values in the same read/write request order as the return packet.
                stop = 4 if self._momentum_return else 5
                send_base = compact[route.write_order,1:stop]
                receive_base = q[(slice(1,stop), *route.write_indices)].T
            early = self._next_halo
            combined_return = early.start(q,self,route) if early is not None else None
            error = None
            if self.pipeline_return:
                # Both compact and the return packet are private until scatter.
                # Even a failed owner must send the agreed shape to its peers.
                try:
                    if read_error:
                        raise ValueError(read_error)
                    if hasattr(pose, "envelope_positions"):
                        result, sums, maxima, minimum, forces = self._route_envelope.project(
                            self, compact, pose, dt, time, source_weight
                        )
                    else:
                        result, sums, maxima, minimum, forces = self._project(
                            compact, pose, dt, time, source_weight
                        )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    result, forces = compact[:, 1:], None
                    sums = cp.zeros(23 + 6 * len(self.body_names), cp.float64)
                    maxima, minimum = cp.zeros(5, cp.float64), cp.asarray([cp.inf])
                if mark:
                    mark()
            else:
                result, sums, maxima, minimum, forces = self._checked(
                    lambda: self._project(compact, pose, dt, time, source_weight),
                    "wall correction",
                    on_local_done=mark,
                )
            if mark:
                mark()
            if self._momentum_return:
                result = result[:,:3]
            if combined_return is not None:
                # Finish enqueueing every preliminary halo phase before any
                # rank issues this wall return on the same communicator.
                early_error = early.join()
                error = error or early_error
                if timer:
                    timer.push("ib_collective")
                try:
                    updated = early.publish(combined_return,result)
                finally:
                    if timer:
                        timer.pop()
            elif self._kinetic_return:
                from .wall_energy_wire import exchange_kinetic_values
                if timer:
                    timer.push("ib_collective")
                try:
                    updated, raw, wire, escapes = exchange_kinetic_values(
                        route.return_peers, result[route.write_order], kinetic_send, kinetic_receive,
                        prod(self.layout.ranks_per_node_xyz),self.rank, host_ids=getattr(self.layout,"physical_host_ids",None))
                finally:
                    if timer:
                        timer.pop()
                self.nic_bytes["return_codec_raw"] += raw
                self.nic_bytes["return_codec_wire"] += wire
                self.nic_bytes["return_energy_sidecars"] += escapes
            elif self._compress_return:
                from .wall_value_codec import exchange_wall_values
                if timer:
                    timer.push("ib_collective")
                try:
                    updated, wire_error, raw, wire = exchange_wall_values(
                        route.return_peers, result[route.write_order], send_base, receive_base,
                        prod(self.layout.ranks_per_node_xyz), self.rank, host_ids=getattr(self.layout,"physical_host_ids",None))
                finally:
                    if timer:
                        timer.pop()
                error = error or wire_error
                self.nic_bytes["return_codec_raw"] += raw
                self.nic_bytes["return_codec_wire"] += wire
            else:
                updated = transfer(
                    result[route.write_order],
                    route.outgoing,
                    route.incoming,
                    route.return_peers,
                )
            if mark:
                mark()
            sum_t, max_t, min_t = [
                torch.from_dlpack(a) for a in (sums, maxima, minimum)
            ]
            if self.sparse_exchange:
                # Negating a finite FP64 minimum (or +inf on a fluid-only
                # rank) makes it an exact maximum on the same communicator.
                extrema_parts = (max_t, -min_t)
                if self.pipeline_return:
                    extrema_parts += (max_t.new_full((1,), float(error is not None)),)
                extrema = torch.cat(extrema_parts)
                sums_ready = self._begin_wall_sum(sum_t)
                if self._defer_stage_verdict:
                    if self._pending_stage_verdict is not None:
                        raise RuntimeError("A wall stage still has an outstanding validation")
                    # This is a private RK register. The distributed state check
                    # that follows the physical rim update completes the MAX.
                    # A failed stage cannot publish its impulse or accepted state.
                    diagnostic = {}
                    self._pending_stage_verdict = (sum_t, extrema, sums_ready, error,
                                                   forces, route.nic_rows, diagnostic)
                    if mark:
                        mark()
                    self._scatter_update(q, route, updated)
                    if mark:
                        mark()
                        phase_timer.finish(events)
                    return diagnostic
                combined = self._collect_wall_diagnostics(sum_t,extrema,sums_ready)
                if self.pipeline_return:
                    if combined[-1]:
                        self._raise_collective_error("wall correction", error)
                    combined = combined[:-1]
                combined[-1] = -combined[-1]
            else:
                dist.all_reduce(sum_t, group=self.group)
                dist.all_reduce(max_t, op=dist.ReduceOp.MAX, group=self.group)
                dist.all_reduce(min_t, op=dist.ReduceOp.MIN, group=self.group)
                combined = torch.cat((sum_t, max_t, min_t)).cpu().numpy()
            if mark:
                mark()
            self._scatter_update(q, route, updated)
            if mark:
                mark()
                phase_timer.finish(events)
        return self._finish_projection(combined, len(sums), forces, route.nic_rows)

    def _scatter_update(self, q, route, updated):
        # Both ordinary and deferred verdicts publish through this point.
        # Complete even a rejected speculative tile before touching the shared Q.
        ahead=getattr(self,"_rhs_lookahead",None)
        if ahead is not None:
            ahead.join()
        if self._flow_proof is not None:
            self._flow_proof.before_write(route.write_indices)
        if self._momentum_return:
            from .wall_momentum_return import scatter_momentum
            scatter_momentum(q, route.write_indices, updated)
        else:
            q[(slice(1, 5), *route.write_indices)] = updated.T

    def _begin_wall_sum(self, sums):
        if self._stage_loads is not None:
            return None
        if self._mixed_collective is None:
            return dist.all_reduce(sums,group=self.group,async_op=True)
        return None

    def _collect_wall_diagnostics(self, sums, extrema, sums_ready, kickoff=None):
        if self._mixed_collective is not None:
            if kickoff is not None and getattr(self, "_host_diagnostics_group", None) is not None:
                return self._mixed_collective.result(sums, extrema, kickoff)
            return self._mixed_collective.result(sums,extrema)
        maxima_ready=dist.all_reduce(extrema,op=dist.ReduceOp.MAX,group=self.group,async_op=True)
        if kickoff is not None:
            kickoff()
        sums_ready.wait()
        maxima_ready.wait()
        return torch.cat((sums,extrema)).cpu().numpy()

    def finish_stage_validation(self, valid, *, provisional=False, kickoff=None, reference_faces=None, following_cfl=None):
        if self._stage_loads is not None:
            pending,self._pending_stage_verdict=self._pending_stage_verdict,None
            return self._stage_loads.finish(self,pending,valid,provisional)
        sums, extrema, sums_ready, error, forces, counts, diagnostic = self._pending_stage_verdict
        self._pending_stage_verdict = None
        # Negative minimum, projection failure and flow/PML validity occupy
        # independent lanes in a single MAX; the force SUM keeps its old shape.
        flow = valid.logical_not().reshape(1).to(dtype=extrema.dtype)
        if provisional:
            flow = 2.*flow
        packet = torch.cat((extrema, flow))
        if reference_faces is not None:
            face_check, stage_q = reference_faces
            masks = face_check.control_mask(stage_q, maximum=True)
            packet = torch.cat((packet,masks.to(dtype=packet.dtype)))
        if following_cfl is not None:
            rates,following=following_cfl
            packet=torch.cat((packet,rates))
        all_values = (self._collect_wall_diagnostics(sums,packet,sums_ready) if kickoff is None else
                      self._collect_wall_diagnostics(sums,packet,sums_ready,kickoff))
        if following_cfl is not None:
            following.append(all_values[-4:].copy())
            all_values=all_values[:-4]
        if reference_faces is not None:
            values, masks = all_values[:-masks.numel()], all_values[-masks.numel():]
            if values[-2] == 0. and values[-1] == 0.:
                face_check.remember(stage_q, masks)
            all_values = values
        if all_values[-2]:
            self._raise_collective_error("wall correction", error)
        combined = all_values[:-2]
        combined[-1] = -combined[-1]
        diagnostic.update(self._finish_projection(combined, sums.numel(), forces, counts))
        self.combined_stage_verdicts += 1
        self._retry_flow_verdict = all_values[-1] == 2.
        return not bool(all_values[-1])

    def _finish_projection(self, combined, n, forces, counts, *, notify=True):
        reads, writes, full = counts
        self.nic_bytes["read"] += 40 * reads
        self.nic_bytes["returned"] += (24 if self._momentum_return else 32) * writes
        self.nic_bytes["full_return"] += 32 * full
        s, m = combined[:n], combined[n:]
        rows = s[23:].reshape(-1, 6)
        stats = s[16:20] / self.marker_count
        diagnostic = dict(
            force=s[:3].tolist(),
            torque=s[3:6].tolist(),
            body_names=self.body_names,
            body_force=rows[:, :3].tolist(),
            body_torque=rows[:, 3:].tolist(),
            wall_error_max=m[0],
            normal_slip_linf=m[0],
            linear_relative_residual=m[1],
            linear_iterations=int(m[2]),
            work_rate=s[12],
            surface_work_rate=s[13],
            projection_dissipation_rate=s[14],
            density_mode="exact",
            linear_solver="cartesian_blade_owner_pcg",
            marker_count=self.marker_count,
            surface_owners=self.surface_owner_count,
            wall_model=dict(
                height=self.wall_model.height,
                shear_force_on_body=s[6:9].tolist(),
                shear_torque_on_body=s[9:12].tolist(),
                shear_grid_work_rate=s[15],
                force_balance_error=float(np.linalg.norm(s[20:23])),
                u_tau_mean=stats[0],
                u_tau_max=m[3],
                tau_w_mean=stats[1],
                probe_yplus_mean=stats[2],
                probe_yplus_min=m[5],
                probe_speed_mean=stats[3],
            ),
        )
        diagnostic.update(
            force_on_body=diagnostic["force"], torque_on_body=diagnostic["torque"]
        )
        self._point_force = forces
        self.last_diagnostics = diagnostic
        if notify and self.stage_scalar_observer is not None:
            self.stage_scalar_observer(diagnostic["normal_slip_linf"],
                                       diagnostic["linear_relative_residual"],
                                       diagnostic["linear_iterations"])
        return diagnostic

    def gather_point_forces(self):
        """Collectively return the most recent force on the fluid in original marker order."""
        force = torch.zeros(
            (self.marker_count, 3), device=self.device, dtype=torch.float64
        )
        if self._point_force is not None:
            force[self.marker_indices] = torch.from_dlpack(self._point_force)
        dist.all_reduce(force, group=self.group)
        return force.cpu().numpy()

    def diagnostics(self):
        return dict(self.last_diagnostics)

    def reset_wall_phase_timings(self):
        if self._wall_phase_timer is not None:
            self._wall_phase_timer.reset()
        if getattr(self,"_trace_phase_timer",None) is not None:
            self._trace_phase_timer.reset()

    def wall_phase_timings(self):
        """Resolve completed wall-stage timings on this rank; read outside timed loops."""
        if self._wall_phase_timer is not None:
            summary=self._wall_phase_timer.summary()
            if getattr(self,"_trace_phase_timer",None) is not None:
                summary["traces"]=self._trace_phase_timer.summary()
            return summary

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
            if self._pair_queries:
                self._paired_requests.clear()
                self._pair_targets = ()
            self._pending.clear()
        if self._route_control is not None and dist.is_initialized():
            dist.destroy_process_group(self._route_control.group)
            self._route_control = None
        if getattr(self, "_pose_counts_group", None) is not None and dist.is_initialized():
            dist.destroy_process_group(self._pose_counts_group)
            self._pose_counts_group = None
        if getattr(self, "_pose_envelope_group", None) is not None and dist.is_initialized():
            dist.destroy_process_group(self._pose_envelope_group)
            self._pose_envelope_group = None
        if getattr(self, "_host_diagnostics_group", None) is not None and dist.is_initialized():
            dist.destroy_process_group(self._host_diagnostics_group)
            self._host_diagnostics_group = None
        self._pose_stencil_pair=None
        self._poses.clear()
        self._trace_query_schedules = {}
        self._trace_material = self._normal_graph_envelope = self._device_rigid_pose = None
        self._route_envelope = None
        self.template = None
        self.normal_workspace = None
