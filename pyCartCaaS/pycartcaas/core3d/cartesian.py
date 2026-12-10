"""FP64 Cartesian-block execution for the axial-flow, compact Euler-PML WMLES path."""

from .cartesian_hosts import crosses_host
from dataclasses import asdict, dataclass
from concurrent.futures import Future
from functools import lru_cache
from math import prod
import os
import numpy as np
import torch
import torch.distributed as dist

from ..backend import get_backend
from .brick_halo import BrickExchange, PREDICTIVE_CODECS
from .config import CaseConfig3D
from .distributed import DistributedSolver3D, DistributedState3D
from .mesh import (
    cfl_spacings,
    mesh_axes,
    physical_axes,
    is_wall_mesh,
    prepare_mesh_metrics,
    wall_filter_pass,
    compile_wall_passes,
)
from .pml import PMLCoefficients, pml_enabled, reference_vector, transported_axes
from .pml_compact import CompactPMLAux, plan_boxes
from .solver import Solver3D, _torch_valid


@dataclass(frozen=True)
class _PatchConfig(CaseConfig3D):
    mesh_start: tuple = (0, 0, 0)
    parent_spacing: tuple = (1.0, 1.0, 1.0)

    def _check_mesh(self):
        # mesh describes the validated parent. Local counts include only this
        # block and real interface ghosts. metric_spacing uses mesh_start.
        pass

    @property
    def spacing(self):
        return self.parent_spacing


def _compact(config, bounds, like, *, storage_dtype=None):
    shape = (5, *(hi - lo for lo, hi in reversed(bounds)))
    start = tuple(a for a, b in bounds)
    boxes, size = plan_boxes(config, shape, starts_xyz=start)
    return CompactPMLAux(
        boxes,
        like.new_zeros(size,dtype=storage_dtype),
        shape,
        z_start=start[2],
        global_shape=(config.nz, config.ny, config.nx),
    )


def _intersect(*boxes):
    return tuple(
        (max(a for a, b in axes), min(b for a, b in axes)) for axes in zip(*boxes)
    )


def _local_slices(region, bounds):
    return (
        slice(None),
        *(
            slice(lo - a, hi - a)
            for (lo, hi), (a, b) in reversed(tuple(zip(region, bounds)))
        ),
    )


def _box_extent(box, bounds):
    result = list(bounds)
    j = box.direction
    result[j] = (bounds[j][0] + box.lo, bounds[j][0] + box.hi)
    return tuple(result)


def _aux_views(inner, outer, owned, padded, tile):
    pairs = []
    for j, row in enumerate(inner.boxes):
        for box in row:
            src = _box_extent(box, owned)
            for padded_box in outer.boxes[j]:
                dst = _box_extent(padded_box, padded)
                common = _intersect(src, dst, tile)
                if all(a < b for a, b in common):
                    pairs.append(
                        (
                            box,
                            _local_slices(common, src),
                            padded_box,
                            _local_slices(common, dst),
                        )
                    )
    return pairs


def _peel_side(core, width, direction):
    axis, side, _ = direction
    remaining, strip = list(core), list(core)
    lo, hi = core[axis]
    if side < 0:
        strip[axis], remaining[axis] = (lo, lo+width), (lo+width, hi)
    else:
        strip[axis], remaining[axis] = (hi-width, hi), (lo, hi-width)
    return tuple(remaining), tuple(strip)


def _stage_order(layout, width, sides, depth, primary_edges=False, direct_edges=False,
                 physical_tile_phase=None):
    """Favor tile work with more unfinished sweeps available to overlap."""
    padded = layout.padded_bounds(6)

    @lru_cache(maxsize=None)
    def best(core, remaining):
        if not remaining:
            return (0, 0, 0), ()
        winner = None
        for i, direction in enumerate(remaining):
            rest, strip = _peel_side(core, width, direction)
            score, order = best(rest, remaining[:i] + remaining[i+1:])
            gained = [0, 0, 0]
            z0, z1 = strip[2]
            for lo in range(z0, z1, depth):
                tile = (*strip[:2], (lo, min(lo+depth, z1)))
                ext = tuple((max(a,x-6), min(b,y+6)) for (a,b),(x,y) in zip(padded,tile))
                phase = (physical_tile_phase(ext) if physical_tile_phase is not None else
                         _tile_ready_stage(layout, ext, primary_edges=primary_edges, direct_edges=direct_edges))
                cells = prod(b-a for a,b in ext)
                gained[0] += (3-phase)*cells
                if phase < 2:
                    gained[phase+1] += cells
            total = tuple(x+y for x,y in zip(score,gained))
            if winner is None or total > winner[0]:
                winner = total, (direction, *order)
        return winner

    return best(layout.bounds, tuple(sides))[1]


def _split_shell(layout, width, *, remote_first=False, stage_depth=None, primary_edges=False,
                 direct_edges=False, physical_tile_phase=None):
    """A disjoint deep interior and up to six interface strips."""
    if width <= 0:
        return None
    core = list(layout.bounds)
    sides = []
    for j in range(3):
        lo, hi = core[j]
        active = [(j, side, layout.peer(j, side)) for side in (-1, 1)]
        active = [entry for entry in active if entry[2] is not None]
        if hi - lo - width * len(active) < 8:
            return None
        sides.extend(active)
    if stage_depth is not None:
        sides = _stage_order(layout, width, sides, stage_depth, primary_edges, direct_edges,
                             physical_tile_phase)
    elif remote_first:
        sides.sort(key=lambda entry: not crosses_host(layout,entry[2]))
    strips = []
    for direction in sides:
        core, strip = _peel_side(core, width, direction)
        strips.append(strip)
    return (tuple(core), *strips) if strips else None


def _tile_ready_stage(layout, extent, *, primary_edges=False, direct_edges=False):
    """Earliest completed round for every word read by a contiguous tile copy."""
    from .rhs_halo import _same_node_diagonal
    crossed = []
    stage = 0
    for axis, ((a, b), (lo, hi)) in enumerate(zip(extent, layout.bounds)):
        for side, needed in ((-1, a < lo), (1, b > hi)):
            if not needed:
                continue
            peer = layout.peer(axis, side)
            if peer is None:
                continue
            remote = crosses_host(layout,peer)
            if remote:
                stage = max(stage, 1 if primary_edges or direct_edges else axis+1)
            for prior, sign, prior_remote in crossed:
                if prior != axis and (remote or prior_remote
                                       or not _same_node_diagonal(layout, axis, side, prior, sign)):
                    # The later-axis sweep forwards this edge. Three-axis
                    # corners are initialized once and are never overwritten.
                    stage = max(stage, 1 if direct_edges else 2 if primary_edges else axis+1)
            crossed.append((axis, side, remote))
    return stage


def _tile_needs_only_node_halos(layout, extent):
    return _tile_ready_stage(layout, extent) == 0


def _rim_slices(shape, starts, global_shape, periodic):
    slices = []
    for j, (n, start, total) in enumerate(
        zip(reversed(shape[-3:]), starts, global_shape)
    ):
        if "xyz"[j] in periodic:
            continue
        for a, b in ((0, 3), (total - 3, total)):
            lo, hi = max(a, start), min(b, start + n)
            if lo < hi:
                idx = [slice(None)] * 4
                idx[3 - j] = slice(lo - start, hi - start)
                slices.append(tuple(idx))
    return slices


class CartesianSolver3D(DistributedSolver3D):
    """The existing RK, WALE and PML kernels, with XYZ-owned state and compact ghosts."""

    def __init__(
        self,
        config,
        layout,
        process_group=None,
        ib=None,
        *,
        compress_inter_node=False,
        rhs_tile_depth=None,
        sparse_brick_dc=False,
        overlap_brick_rhs=False,
        pressure_gated_dc=False,
        reuse_cfl_halo=False,
        owned_pressure_dc=False,
        operator_rhs_halo=False,
        trim_rhs_tiles=False,
    ):
        from .adaptive_filter import adaptive_filter_axis
        from .numerics_gpu import filter_axis
        from .pml import make_compiled_pml_rhs, pml_rhs

        if not (
            config.backend == "torch"
            and pml_enabled(config)
            and config.streamed_energy_rhs
            and config.compact_pml_aux
            and not transported_axes(config)
        ):
            raise ValueError(
                "Cartesian WMLES requires streamed energy-stable N-S and axial compact PML"
            )
        if not (
            config.ns_flag and config.low_memory_rk and config.persistent_rk_buffers
        ):
            raise ValueError(
                "Cartesian WMLES requires persistent low-memory RK on the viscous equations"
            )
        if config.body_force or config.viscous_bounds or config.channel_wall_planes:
            raise ValueError("The Cartesian rotor path requires free external flow")
        self.config = self.global_config = config
        self.layout, self.process_group, self.ib = layout, process_group, ib
        self.rank, self.world_size, self.device = (
            layout.rank,
            prod(layout.partitions),
            config.device,
        )
        self._cfl_spacing = cfl_spacings(config)
        backend = get_backend("torch", config.device)
        self.reference = backend.asarray(reference_vector(config)).reshape(5, 1, 1, 1)
        q = self.reference.expand(layout.owned_shape).clone()
        axes = (
            physical_axes(config)
            if config.mesh
            else tuple(
                o + (np.arange(n) + 0.5) * h
                for o, n, h in zip(
                    config.origin
                    or tuple(
                        -l / 2
                        for l in (config.length_x, config.length_y, config.length_z)
                    ),
                    layout.shape_xyz,
                    config.spacing,
                )
            )
        )
        self.global_axes = axes
        self.state = DistributedState3D(
            config, backend, q, *(a[lo:hi] for a, (lo, hi) in zip(axes, layout.bounds))
        )
        self.last_ib = {}
        self.last_dt = 0.0
        self.history = []
        codec_workspace = None
        if compress_inter_node in PREDICTIVE_CODECS:
            from .halo_nvcomp import NvcompWorkspace

            codec_workspace = NvcompWorkspace()
        self._public_halo = None
        self.operator_rhs_halo = operator_rhs_halo
        if operator_rhs_halo:
            from .rhs_halo import RhsHaloExchange

            self._volume_halo = RhsHaloExchange(
                layout,
                q,
                process_group,
                compress_inter_node=compress_inter_node,
                codec_workspace=codec_workspace,
                flow_config=config,
            )
        else:
            self._volume_halo = BrickExchange(
                layout,
                q,
                6,
                process_group,
                compress_inter_node=compress_inter_node,
                codec_workspace=codec_workspace,
            )
        self.reuse_cfl_halo = reuse_cfl_halo
        self._capture_step_cfl = False
        self._step_cfl_face = None
        self.reused_cfl_halos = 0
        filter_transport=os.getenv("PCC_FILTER_TRANSPORT")
        if (filter_transport in ("direct","direct-prefix") and q.dtype==torch.float64
                and compress_inter_node in (False,*PREDICTIVE_CODECS)):
            from .filter_direct_halo import DirectFilterExchange
            self._filter_halo=DirectFilterExchange(layout,q,process_group,compress_inter_node,codec_workspace,filter_transport)
        else:
            self._filter_halo = BrickExchange(
                layout, q, 3, process_group, compress_inter_node=compress_inter_node,
                codec_workspace=codec_workspace, filter_transport=filter_transport,
            )
        self._standard_filter_halo=self._filter_halo

        def patch(ext):
            dims = tuple(b - a for a, b in ext)
            values = asdict(config)
            values.update(
                nx=dims[0],
                ny=dims[1],
                nz=dims[2],
                mesh_start=tuple(a for a, b in ext),
                parent_spacing=config.spacing,
            )
            c = _PatchConfig(**values)
            if c.mesh:
                prepare_mesh_metrics(c, q)
            return c

        self.local_config = patch(layout.padded_bounds(6))
        self._filter_config = patch(layout.padded_bounds(3))
        padded = layout.padded_bounds(6)
        self.pml_coefficients = PMLCoefficients.build(
            config, backend, bounds_xyz=padded
        )
        self._sponge_max = float(
            self._reduce(
                q.new_tensor(self.pml_coefficients.source_rate), dist.ReduceOp.MAX
            )
        )
        aux_precision=os.getenv("PCC_CARTESIAN_PML_AUX_PRECISION","fp64")
        if aux_precision not in ("fp64","fp32"):
            raise ValueError("Cartesian PML auxiliary storage must be fp64 or fp32")
        self.state.pml_aux = _compact(config, layout.bounds, q,
                                      storage_dtype=torch.float32 if aux_precision=="fp32" else q.dtype)
        # Nine full preparation fields use signed 32-bit offsets in the CuTe kernel.
        # Large local domains reuse the existing six-cell halo in overlapping z tiles.
        nxp, nyp, nzp = (hi - lo for lo, hi in padded)
        if rhs_tile_depth is not None and (
            type(rhs_tile_depth) is not int or rhs_tile_depth < 6
        ):
            raise ValueError("RHS tile depth must be an integer of at least six")
        depth = rhs_tile_depth or nzp
        if 9 * nxp * nyp * nzp >= 2**31 and config.fused_energy_kernels:
            depth = min(depth, max(6, 64_000_000 // (nxp * nyp) - 12))
        self._rhs_tiles = []
        direct_pml = os.getenv("PCC_CARTESIAN_OWNED_PML", "0") == "1"
        self._owned_pml_plans = {}
        self._quiet_transverse_rhs = None
        quiet_geometry = None
        quiet_mode = os.getenv("PCC_RHS_TRANSVERSE_UNDERFLOW")
        if quiet_mode in ("1", "joint", "partition-only") and q.is_cuda and q.dtype == torch.float64 and trim_rhs_tiles:
            from .halo_guarded_source import guard_geometry
            from .quiet_transverse_rhs import QuietTransverseRHS
            ref = reference_vector(config)
            if not layout.periodic and np.isfinite(ref).all() and not np.any(ref.view(np.int64)[1:3]):
                quiet_geometry = guard_geometry(config, layout, os.getenv("PCC_RHS_EXACT_REGION"))
                self._quiet_transverse_rhs = QuietTransverseRHS(ref, q.device)
        self._rhs_graphs = {}
        self._reference_strided_tiles = set()
        self._owned_pml_calls = 0
        self._owned_pml_saved_words = 0
        self._pack_rhs_input = os.getenv("PCC_CUTE_PACK_INPUT", "0") == "1"
        self._packed_input_calls = 0
        self._packed_input_words = 0
        self._flow_rk_enabled = (
            os.getenv("PCC_RK_FLOW_EPILOGUE") == "1" and trim_rhs_tiles
            and config.compile_rhs and config.fused_energy_kernels
            and config.energy_kernel_backend == "cute_dsl" and q.is_cuda
            and q.dtype == torch.float64 and prod(q.shape) < 2**31
        )
        self._flow_rk_base = None
        self._flow_rk_stages = 0
        direct_rhs = (
            os.getenv("PCC_CARTESIAN_DIRECT_RHS", "0") == "1"
            and trim_rhs_tiles
            and (not config.fused_energy_kernels or config.energy_kernel_backend == "cute_dsl")
        )
        self._rhs_direct_z = []
        self._rhs_local_tiles = []
        self._early_rhs_groups = {}
        pipeline = getattr(self._volume_halo, "_face_pipeline", None)
        local_first = getattr(pipeline, "local_first", False)
        remote_first = getattr(pipeline, "remote_first_shell", False)
        self._rhs_multi_ready = getattr(pipeline, "multi_ready", False)
        primary_edges = getattr(pipeline, "primary_edges", False)
        direct_edges = getattr(pipeline, "direct_edges", False)
        physical_tile_phase = getattr(self._volume_halo, "physical_tile_phase", None)
        regions = (_split_shell(layout, 6, remote_first=remote_first, primary_edges=primary_edges,
                                direct_edges=direct_edges, physical_tile_phase=physical_tile_phase,
                                stage_depth=depth if self._rhs_multi_ready else None)
                   if overlap_brick_rhs else None)
        self._allow_async_halo = bool(regions)
        self._whole_brick_requested = False
        self._whole_brick_active = False
        selection = os.getenv("PCC_CARTESIAN_WHOLE_BRICKS", "off")
        if selection != "off":
            from .rhs_rank_policy import wants_whole
            self._whole_brick_requested = wants_whole(layout, selection)
            limit = int(os.getenv("PCC_CARTESIAN_WHOLE_MAX_CELLS", "32000000"))
            if limit <= 0:
                raise ValueError("Whole-brick RHS capacity must be positive")
            if (self._whole_brick_requested and regions and operator_rhs_halo and trim_rhs_tiles
                    and nxp*nyp*nzp <= limit):
                regions = None
                self._whole_brick_active = True
        self._wavefront = "off"
        requested = os.getenv("PCC_CARTESIAN_RHS_WAVEFRONT", "off")
        if requested != "off" and regions and operator_rhs_halo and pipeline is None:
            from . import rhs_wavefront
            choice = rhs_wavefront.scheme(layout, requested)
            native_regions = rhs_wavefront.regions(layout, 6, choice)
            if native_regions:
                regions = native_regions
                self._wavefront = choice
                self._rhs_multi_ready = True
        # Interior tiles already read q directly. An interface tile extends at
        # most six cells into a six-cell strip, including at edges and corners.
        skin = _split_shell(layout, 12) if regions and self._wavefront != "z-slab" else None
        self._rhs_copy_patches = (
            [
                (_local_slices(r, layout.bounds), _local_slices(r, padded))
                for r in skin[1:]
            ]
            if skin
            else None
        )
        self._rhs_copy_cells = (
            sum(prod(hi - lo for lo, hi in r) for r in skin[1:])
            if skin
            else prod(hi - lo for lo, hi in layout.bounds)
        )
        self._comm_pool = None
        if self._allow_async_halo:
            from concurrent.futures import ThreadPoolExecutor

            if q.device.type != "cuda":
                raise ValueError("Concurrent halo/RHS streams require a CUDA state")
            self._comm_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="cartesian-halo"
            )
            self._comm_stream = torch.cuda.Stream(device=q.device)
        blocks=enumerate(regions or (layout.bounds,))
        edge_cuts=os.getenv('PCC_CARTESIAN_REFERENCE_EDGE_CUTS')
        if regions and self._wavefront == "off" and edge_cuts and self._flow_rk_enabled and direct_pml and trim_rhs_tiles:
            from .reference_edge_tiles import partition
            blocks=partition(regions,layout.shape_xyz,config.absorbing_cells,edge_cuts,layout.periodic)
        quiet_partition = os.getenv("PCC_RHS_TRANSVERSE_PARTITION")
        exact_windows = None
        window_file = os.getenv("PCC_RHS_EXACT_SCAN_WINDOWS")
        if window_file and quiet_partition and quiet_geometry is not None and os.getenv("PCC_RHS_TRANSVERSE_INPUT") == "exact-fp64":
            from .quiet_scan_windows import load_windows
            exact_windows = load_windows(layout, quiet_partition, window_file)
        if quiet_geometry is not None and quiet_partition and self._wavefront == "off":
            from .quiet_transverse_rhs import partition_tiles
            overlap_native = bool(regions and not edge_cuts and os.getenv("PCC_RHS_TRANSVERSE_TILES") == "overlap-leaves")
            blocks = partition_tiles(blocks, layout, quiet_partition, overlap_native=overlap_native)
            if overlap_native:
                # Delayed leaves may read deep owned cells as well as halo faces.
                self._rhs_copy_patches = None
                self._rhs_copy_cells = prod(hi-lo for lo,hi in layout.bounds)
        for region_id, block in blocks:
            z0, z1 = block[2]
            for lo in range(z0, z1, depth):
                hi = min(z1, lo + depth)
                region = (*block[:2], (lo, hi))
                ext = tuple(
                    (max(a, x - 6), min(b, y + 6))
                    for (a, b), (x, y) in zip(padded, region)
                )
                phase = 3
                if local_first and regions and region_id != 0:
                    phase = (physical_tile_phase(ext) if physical_tile_phase is not None else
                             _tile_ready_stage(layout, ext, primary_edges=primary_edges, direct_edges=direct_edges))
                reads_owned = bool(regions and region_id == 0)
                if self._wavefront != "off":
                    phase = rhs_wavefront.native_phase(ext, layout.bounds)
                    reads_owned = phase == 0
                    early = 0 < phase < 3
                else:
                    early = phase < 3 if self._rhs_multi_ready else phase == 0
                self._rhs_local_tiles.append(early)
                if early:
                    self._early_rhs_groups.setdefault(phase, []).append(len(self._rhs_tiles))
                if ext == padded:
                    c, coef = self.local_config, self.pml_coefficients
                else:
                    c, coef = (
                        patch(ext),
                        PMLCoefficients.build(config, backend, bounds_xyz=ext),
                    )
                # Keep the full six-cell input halo for gradients, WALE and high
                # differences. The directional kernels and compact auxiliary RK
                # registers only produce the requested z interval.
                output_bounds = (*ext[:2], region[2]) if trim_rhs_tiles else ext
                z_output = (
                    _local_slices(output_bounds, ext)[1]
                    if output_bounds != ext
                    else None
                )
                a = _compact(config, output_bounds, q)
                # Stage 1 writes a separate target. Stages 2/3 use that register
                # for rollback values and update a in place. Axial PML reads
                # auxiliaries pointwise; only the owned intersections are exported.
                aux_stage = a.empty_like().zero_()
                owned_xy = None
                if ((self._flow_rk_enabled or direct_pml or os.getenv("PCC_CARTESIAN_RHS_OWNED_XY", "0") == "1")
                        and config.fused_energy_kernels and config.energy_kernel_backend == "cute_dsl"):
                    owned_xy = tuple(i - lo for (a0, a1), (lo, _) in zip(region[:2], ext[:2]) for i in (a0, a1))
                evaluate = (
                    make_compiled_pml_rhs(c, coef, owned_slice=z_output, owned_xy=owned_xy)
                    if config.compile_rhs
                    else lambda q,
                    a,
                    *,
                    out,
                    stage,
                    c=c,
                    coef=coef,
                    z=z_output: pml_rhs(
                        q, a, c, coef, owned_slice=z, out=out, stage=stage
                    )
                )
                if (os.getenv("PCC_CARTESIAN_RHS_GRAPH") == "1" and self._flow_rk_enabled
                        and (min(hi-lo for lo,hi in region)<=12
                             or 0<prod(hi-lo for lo,hi in ext)<=int(os.getenv("PCC_CARTESIAN_REFERENCE_GRAPH_MAX_CELLS","0")))
                        and owned_xy is not None
                        and getattr(evaluate, "owned_pml_available", lambda: False)()):
                    from .rhs_graph import CartesianRHSGraph
                    self._rhs_graphs[evaluate] = CartesianRHSGraph(c, coef)
                pairs = _aux_views(
                    self.state.pml_aux, a, layout.bounds, output_bounds, region
                )
                if (quiet_geometry is not None and quiet_mode != "partition-only" and self._flow_rk_enabled and coef.incident is None
                        and getattr(evaluate, "owned_pml_available", lambda: False)()):
                    from .quiet_transverse_rhs import outside_annuli
                    scan_tile = region_id <= 0 or os.getenv("PCC_RHS_TRANSVERSE_TILES") not in ("interior", "overlap-leaves")
                    if scan_tile and (exact_windows is None or region in exact_windows) and outside_annuli(quiet_geometry, ext) and prod(hi-lo for lo, hi in ext) >= 262144:
                        self._quiet_transverse_rhs.evaluators[evaluate] = _local_slices(region, ext)
                        if os.getenv("PCC_RHS_TRANSVERSE_UNDERFLOW") == "joint":
                            self._quiet_transverse_rhs.operator[evaluate] = c, coef
                if (direct_pml and pairs and owned_xy is not None and output_bounds[2] == region[2]
                        and getattr(evaluate, "owned_pml_available", lambda: False)()):
                    from .pml_owned_views import OwnedPMLPlan
                    plan = OwnedPMLPlan.build(self.state.pml_aux, a, pairs, owned_xy)
                    if plan is not None:
                        self._owned_pml_plans[evaluate] = plan
                        if os.getenv('PCC_CUTE_REFERENCE_STRIDED_SCAN')=='1':
                            from .reference_strided_input import eligible_plan
                            if eligible_plan(plan):
                                self._reference_strided_tiles.add(evaluate)
                early = (
                    _local_slices(ext, layout.bounds)
                    if reads_owned
                    else None
                )
                # A deep tile's input XY extent lies inside the owned brick.
                # With a full XY plane it can accumulate its three directions
                # in the final field buffer. Its otherwise discarded XY fringe
                # is overwritten by the disjoint shell owners after the join.
                self._rhs_direct_z.append(
                    _local_slices(region, layout.bounds)[1]
                    if direct_rhs and region_id == 0 and output_bounds[:2] == layout.bounds[:2]
                    and 5 * prod(layout.owned_shape[1:]) < 2**31
                    else None
                )
                self._rhs_tiles.append(
                    (
                        evaluate,
                        a,
                        aux_stage,
                        aux_stage,
                        pairs,
                        _local_slices(ext, padded),
                        _local_slices(region, output_bounds),
                        _local_slices(region, layout.bounds),
                        early,
                    )
                )
        largest = max(
            (prod(tile[1].owned_shape) for tile, z in zip(self._rhs_tiles, self._rhs_direct_z)
             if z is None), default=0,
        )
        self._rhs_storage = q.new_empty(largest)
        self._ready_rank_rhs = None
        self._adaptive_rank_rhs = None
        ready_mode = os.getenv("PCC_CARTESIAN_READY_RHS")
        if (ready_mode in ("1", "adaptive") and self._flow_rk_enabled and direct_pml and regions
                and len(self._rhs_tiles) == len(regions) and not layout.periodic
                and 9*nxp*nyp*nzp < 2**31
                and nxp*nyp*nzp <= int(os.getenv("PCC_CARTESIAN_READY_RHS_MAX_CELLS", "32000000"))):
            from .ready_rhs import ReadyRankRHS
            self._ready_rank_rhs = ReadyRankRHS(self)
            if ready_mode == "adaptive" and self._ready_rank_rhs.plan is not None and operator_rhs_halo:
                from .rhs_schedule_timing import AdaptiveRankRHS
                self._adaptive_rank_rhs = AdaptiveRankRHS()
        self._has_local_rhs_tiles = any(self._rhs_local_tiles)
        self._early_rhs_groups = dict(sorted(self._early_rhs_groups.items()))
        self._local_rhs_tiles_evaluated = 0
        self._rhs_evaluated_by_phase = [0, 0, 0]
        self._wall_rhs_ahead = None
        self._next_wall_halo = None
        if self._comm_pool is not None and os.getenv("PCC_WALL_RHS_LOOKAHEAD") in ("1","flow","flow-empty","flow-early","after-wall"):
            from .wall_rhs_lookahead import WallRhsLookahead

            self._wall_rhs_ahead = WallRhsLookahead(self,os.environ["PCC_WALL_RHS_LOOKAHEAD"])
        self._pml_rhs = self._pml_stage_rhs = self._rhs_tiles[0][0]
        self._rim = _rim_slices(
            q.shape,
            tuple(a for a, b in layout.bounds),
            layout.shape_xyz,
            config.periodic_axes,
        )
        self._aux_rim = []
        for row in self.state.pml_aux.boxes:
            for box in row:
                start = [a for a, b in layout.bounds]
                start[box.direction] += box.lo
                self._aux_rim.append(
                    (
                        box,
                        _rim_slices(
                            box.shape, start, layout.shape_xyz, config.periodic_axes
                        ),
                    )
                )
        c = self._filter_config

        def passes(dc):
            def make(j):
                name = "xyz"[j]
                periodic = name in config.periodic_axes
                if dc:
                    first = layout.padded_bounds(3)[j][0]
                    size = layout.shape_xyz[j]

                    def run(a):
                        return adaptive_filter_axis(
                            a,
                            c.gamma,
                            -1 - j,
                            periodic,
                            c.dc_filter_threshold,
                            c.dc_filter_scale,
                            index_offset=first,
                            global_length=size,
                        )

                else:

                    def run(a):
                        return filter_axis(a, c.filter_sigma, -1 - j, periodic)

                return wall_filter_pass(c, j, run, q) if is_wall_mesh(c.mesh) else run

            ops = tuple(make(j) for j in range(3))
            return compile_wall_passes(ops, c) if config.compile_rhs else ops

        self._owned_background_filter = None
        self._owned_filter_calls = 0
        filter_mode=os.getenv("PCC_CARTESIAN_OWNED_FILTER")
        self._filter_during_exchange=filter_mode=="stream-overlap"
        if (filter_mode in ("stream","stream-compiled","stream-overlap","xy-z-compiled") and config.filter_sigma
                and q.is_cuda and q.dtype == torch.float64):
            from .cartesian_background_filter import CartesianBackgroundFilter
            self._owned_background_filter = CartesianBackgroundFilter(
                config, layout, q.device, tile=(32,8,48), warp=True, two_pass=filter_mode=="xy-z-compiled"
            )
        self._filters = passes(False) if config.filter_sigma else None
        self._standard_background_passes = self._filters
        if (filter_mode in ("stream-compiled","stream-overlap","xy-z-compiled") and config.compile_rhs
                and self._owned_background_filter is not None
                and not self._owned_background_filter.calibrate(self._filter_halo.out,self._filters)):
            self._owned_background_filter=None
        self._dc_passes = passes(True) if config.dc_filter_enabled else None
        self._filter = lambda x: self._apply_filters(x, self._filters)
        self._dc_filter = (
            (lambda x: self._apply_filters(x, self._dc_passes))
            if self._dc_passes
            else None
        )
        self._gated_dc = None
        if owned_pressure_dc and self._dc_passes:
            from .brick_dc_owned import OwnedPressureDC

            self._dc_filter = self._gated_dc = OwnedPressureDC(
                config, layout, q, process_group
            )
            if os.getenv("PCC_CARTESIAN_OWNED_DC_INPLACE", "0") == "1":
                self._project_exclusive_rk = self._project_exclusive_dc
                self._standard_rk_filter = self._filter
        elif pressure_gated_dc and self._dc_passes:
            from .brick_dc_exchange import PressureGatedDC

            self._dc_filter = self._gated_dc = PressureGatedDC(
                config, layout, q, process_group
            )
        elif sparse_brick_dc and self._dc_passes:
            from .brick_dc import SparseBrickDC

            sparse = SparseBrickDC(
                config, layout.padded_bounds(3), self._filter_halo.shape, q.device
            )

            def apply_sparse(values):
                padded = self._exchange(self._filter_halo, values)
                return sparse(padded)[
                    (slice(None), *self._filter_halo.owned)
                ].contiguous()

            self._dc_filter = apply_sparse
        self._local_valid = lambda x: _torch_valid(x, config.gamma)
        self._local_cfl = self._cfl_components
        self._aux_finite = None
        if config.compile_rhs:
            self._local_valid = torch.compile(self._local_valid, fullgraph=True)
            self._local_cfl = torch.compile(self._local_cfl, fullgraph=True)
            self._aux_finite = torch.compile(
                lambda x: x.isfinite().all(), fullgraph=True
            )
        self._standard_local_valid = self._local_valid
        self._stage_aux_native = self._aux_finite
        if config.les_model != "none":
            from .sgs import effective_diffusivity

            rhs_config = self.local_config
            owned = self._volume_halo.owned

            def max_diffusivity(padded):
                return effective_diffusivity(padded, rhs_config)[owned].amax()

            self._max_diffusivity = (
                torch.compile(max_diffusivity, fullgraph=True)
                if config.compile_rhs
                else max_diffusivity
            )
        self._cfl_reductions = None
        cfl_mode = os.getenv("PCC_CARTESIAN_CFL_KERNEL","off")
        if cfl_mode not in ("off","local","wale","both","joint","overlap"):
            raise ValueError("Unknown Cartesian CFL kernel mode")
        if (cfl_mode != "off" and q.is_cuda and q.dtype==torch.float64 and config.les_model=="wale"
                and config.viscosity_law in ("constant","sutherland")):
            from .cartesian_cfl_gpu import CFLReductions
            self._cfl_reductions = CFLReductions(self,cfl_mode)
            if cfl_mode in ("local","both","joint","overlap"):
                self._local_cfl = self._cfl_reductions.components
            if cfl_mode in ("wale","both","joint","overlap"):
                self._max_diffusivity = self._cfl_reductions.diffusivity
        self._consecutive_local_cfl=self._local_cfl
        self.initial_integrals = self._integrals()

    def _ib_dc_overlap_active(self):
        return False

    def _can_flow_rk(self, q, scratch):
        if not (getattr(self, "_flow_rk_enabled", False) and (self._wall_rhs_ahead is None or getattr(self._wall_rhs_ahead,"fused",False))
                and q.is_contiguous() and scratch.is_contiguous()
                and q.untyped_storage().data_ptr() != scratch.untyped_storage().data_ptr()
                and getattr(self, "_project_exclusive_rk", None) == self._project_exclusive_dc
                and self._dc_filter is self._gated_dc and self._filter is self._standard_rk_filter):
            return False
        from .brick_wall import RotorWallOwners
        native = all(
            getattr(getattr(self, name), "__func__", None) is getattr(CartesianSolver3D, name)
            for name in ("_project", "_farfield", "_farfield_aux", "_rhs_stage",
                         "_validate_stage", "_validate_coupled", "_apply_filters")
        )
        wall = self.ib
        native_wall = wall is None or (
            type(wall) is RotorWallOwners and getattr(wall.apply, "__func__", None) is RotorWallOwners.apply
            and getattr(wall._project, "__func__", None) is RotorWallOwners._project
        )
        return native and native_wall and all(getattr(t[0], "supports_conservative_rk", False)
                                               for t in self._rhs_tiles)

    def _advance_persistent(self, q0, aux0, dt, t, filter_scale):
        quiet = getattr(self, "_quiet_transverse_rhs", None)
        owner = None
        if quiet is not None and getattr(quiet, "validated_owner", False):
            from .quiet_validated_owner import start
            owner = start(self, quiet, q0)
            self._validated_owner = owner
        try:
            if quiet is None or not (quiet.fixed_rollback or (quiet.exact_loads == "rollback" and quiet.exact_words)):
                return super()._advance_persistent(q0, aux0, dt, t, filter_scale)
            from .quiet_rollback_lease import attempt
            quiet.rollback_lease = attempt(self, quiet, q0)
            try:
                return super()._advance_persistent(q0, aux0, dt, t, filter_scale)
            finally:
                quiet.rollback_lease = None
        finally:
            if owner is not None:
                self._validated_owner = None

    def _rhs_stage_into_flow(self, q, aux, out, stage, q0):
        self._flow_rk_base = q0
        validated = getattr(self, "_validated_owner", None)
        if validated is not None:
            validated.enter_rhs(stage, q, out, q0)
        quiet = getattr(self, "_quiet_transverse_rhs", None)
        if quiet is not None and quiet.rollback_lease is not None:
            quiet.rollback_lease.begin_stage(q, out, stage, q0)
        try:
            self._rhs_stage(q, aux, out, stage)
            self._flow_rk_stages += 1
        finally:
            self._flow_rk_base = None

    def _project(self, q, dt, time):
        return Solver3D._project(self, q, dt, time)

    def _project_exclusive_dc(self, q, dt, time):
        from .brick_wall import RotorWallOwners

        # Stage hooks may retain the register supplied to them. Only the
        # native rotor / free-flow path grants the lifetime needed by DC.
        native = all(
            getattr(getattr(self, name), "__func__", None) is getattr(CartesianSolver3D, name)
            for name in ("_project", "_farfield", "_rhs_stage", "_validate_stage")
        )
        native_wall = self.ib is None or (
            type(self.ib) is RotorWallOwners
            and getattr(self.ib.apply, "__func__", None) is RotorWallOwners.apply
        )
        if not (native and native_wall and self._dc_filter is self._gated_dc):
            return self._project(q, dt, time)
        return Solver3D._project(self, q, dt, time, owned_dc=self._gated_dc)

    def _filter_exclusive_rk(self, q, exclusive_input):
        if (self._filter is not self._standard_rk_filter
                or getattr(self._apply_filters, "__func__", None) is not CartesianSolver3D._apply_filters):
            return self._filter(q), False
        if not self._filters:
            return q, exclusive_input
        return self._apply_filters(q, self._filters, report_fresh=True)

    def _exchange(self, halo, q):
        if halo is self._volume_halo:
            self._step_cfl_face = None
        timer = getattr(self, "section_timer", None)
        if timer:
            timer.push("halo")
        try:
            return halo(q)
        finally:
            if timer:
                timer.pop()

    def refresh_halos(self, q=None):
        field = self.state.q if q is None else q
        if self.operator_rhs_halo:
            self._step_cfl_face = None
            if self._public_halo is None:
                self._public_halo = BrickExchange(
                    self.layout, field, 6, self.process_group
                )
            return self._exchange(self._public_halo, field)
        return self._exchange(self._volume_halo, field)

    def sample_pressure(self, points, perturbation=True):
        """Trilinear interpolation from each corner's Cartesian volume owner."""
        from itertools import product
        from .mesh import fractional_index
        from .state import primitive

        points = np.atleast_2d(np.asarray(points, dtype=float))
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite (N,3) probe coordinates")
        indices = []
        fraction = []
        for j, axis in enumerate(self.global_axes):
            if np.any(points[:, j] < axis[0]) or np.any(points[:, j] > axis[-1]):
                raise ValueError("Pressure probe lies outside grid cell centres")
            f = fractional_index(axis, points[:, j])
            lo = np.minimum(np.floor(f).astype(int), len(axis) - 2)
            indices.append(lo)
            fraction.append(f - lo)
        values = self.state.q.new_zeros(len(points))
        for corner in product((0, 1), repeat=3):
            coords = [lo + bit for lo, bit in zip(indices, corner)]
            mask = np.logical_and.reduce(
                [(x >= a) & (x < b) for x, (a, b) in zip(coords, self.layout.bounds)]
            )
            if mask.any():
                pos = [x[mask] - a for x, (a, b) in zip(coords, self.layout.bounds)]
                active = self.state.q[(slice(None), *reversed(pos))]
                pressure = primitive(active, self.config.gamma)[2]
                weight = np.prod(
                    [
                        f[mask] if bit else 1 - f[mask]
                        for f, bit in zip(fraction, corner)
                    ],
                    axis=0,
                )
                values[np.flatnonzero(mask)] += pressure * values.new_tensor(weight)
        sampled = self._reduce(values, dist.ReduceOp.SUM).cpu().numpy()
        return sampled - 1 / self.config.gamma if perturbation else sampled

    def _apply_filters(self, q, ops, *, report_fresh=False):
        if not ops:
            return q
        if (getattr(self,"_filter_during_exchange",False) and self._owned_background_filter is not None
                and ops is self._standard_background_passes and self._filter_halo is self._standard_filter_halo
                and getattr(self._exchange,"__func__",None) is CartesianSolver3D._exchange):
            result=self._owned_background_filter.during_exchange(q,lambda:self._exchange(self._filter_halo,q))
            self._owned_filter_calls+=1
            return (result,True) if report_fresh else result
        padded = self._exchange(self._filter_halo, q)
        if (getattr(self, "_owned_background_filter", None) is not None and ops is getattr(self, "_standard_background_passes", None)):
            result = self._owned_background_filter(padded)
            self._owned_filter_calls += 1
            return (result, True) if report_fresh else result
        for op in ops:
            padded = op(padded)
        view = padded[(slice(None), *self._filter_halo.owned)]
        result = view.contiguous()
        # A contiguous crop may borrow the filter's storage. Only a
        # materialized crop certifies a new allocation for the next projection.
        return (result, not view.is_contiguous()) if report_fresh else result

    def _evaluate_rhs_tile(self, tile_spec, field, slices, direct_z, aux, out, stage, *, publish=True, flow_base=None, _phase_proof=None):
        k, base, target, dt = stage
        evaluate, aux_in, aux_base, aux_target, pairs, _, interior, dst, _ = (
            tile_spec
        )
        view = field[slices]
        arguments = {}
        pack = getattr(self,"_pack_rhs_input",False) or evaluate in getattr(self,"_reference_strided_tiles",())
        pool_mode=os.getenv('PCC_CUDA_MATERIAL_POOL')
        pool_roles=os.getenv('PCC_CUDA_RHS_TILE_POOL') if pool_mode in ('plain','compressed') else None
        private_tile=(pool_roles in ('input','partial','both') and publish and view.is_cuda
                      and view.dtype==torch.float64 and (1<<20)<=view.numel()<=60_000_000
                      and getattr(evaluate, "supports_conservative_rk", False)
                      and evaluate not in getattr(self,"_rhs_graphs",{}))
        quiet = getattr(self, "_quiet_transverse_rhs", None)
        delay_copy = (quiet is not None and publish and evaluate in quiet.operator and not pack
                      and not private_tile and not view.is_contiguous())
        if delay_copy:
            tile = view
        elif private_tile and pool_roles in ('input','both') and not view.is_contiguous():
            from .rhs_material_tiles import dense_input
            can_pack=pack and getattr(evaluate, "input_pack_available", lambda: False)()
            tile,prepared=dense_input(view,can_pack,pool_mode)
            if prepared is not None:
                arguments["input_source"]=prepared
        elif (publish and pack and not view.is_contiguous()
                and getattr(evaluate, "input_pack_available", lambda: False)()):
            from .prepare_cute import _PackedInput
            prepared = _PackedInput(view)
            if prepared.arguments is not None:
                tile = prepared.dense
                arguments["input_source"] = prepared
            else:
                tile = view.contiguous()
        else:
            tile = view.contiguous()
        dest = aux_target if k == 1 else aux_in
        shape = aux_in.owned_shape
        rhs = (self._rhs_storage[: prod(shape)].view(shape)
               if direct_z is None else out[:, direct_z])
        tile_stage = (k, None if k == 1 else aux_base, dest, dt)
        rollback = flow_base if flow_base is not None else getattr(self, "_flow_rk_base", None)
        if private_tile and pool_roles in ('partial','both') and rollback is not None:
            from .rhs_material_tiles import empty_partial
            rhs=empty_partial(field,shape,pool_mode)
        plan = getattr(self, "_owned_pml_plans", {}).get(evaluate) if publish else None
        rows = None
        if plan is not None and evaluate.owned_pml_available():
            rows = plan.bind(aux, base, target, k, tile, rhs, dt, out, rollback)
        rounded = None
        quiet_rows = rows
        if quiet is not None and quiet_rows is None and not pairs and not any(aux_in.boxes):
            quiet_rows = (((), (), ()),) * 3
        if (quiet is not None and publish and rollback is not None and quiet_rows is not None
                and evaluate in quiet.evaluators and view.stride(-1) == 1
                and torch.cuda.current_stream(view.device).cuda_stream == quiet.stream
                and not torch.cuda.is_current_stream_capturing()):
            from .energy_cute import fast_division_active
            if not fast_division_active() and (quiet.eligible(view) if _phase_proof is None
                    else _phase_proof.eligible(quiet,stage,field,evaluate,view)):
                certified_base = False
                if quiet.rollback_lease is not None:
                    certified_base = quiet.rollback_lease.after_exact_test(
                        evaluate, stage, field, view[quiet.evaluators[evaluate]], rollback[dst], _phase_proof)
                rollback_options = {"rollback_proven": True} if certified_base else {}
                if (evaluate in quiet.operator and
                        quiet.joint(evaluate, view, interior, rhs, out[dst], rollback[dst], tile_stage, quiet_rows,
                                    **rollback_options)):
                    if rows is not None:
                        self._owned_pml_calls += 1
                        self._owned_pml_saved_words += (2 if k == 1 else 3) * plan.owned_words
                    return
                rounded = quiet.spatial_input(view)
        if delay_copy and rounded is None:
            tile = view.contiguous()
            if rows is None and plan is not None and evaluate.owned_pml_available():
                rows = plan.bind(aux, base, target, k, tile, rhs, dt, out, rollback)
        if rows is None:
            for box, source, pbox, local in pairs:
                aux_in.view(pbox)[local].copy_(aux.view(box)[source])
                if k != 1:
                    aux_base.view(pbox)[local].copy_(base.view(box)[source])
        else:
            arguments["owned_aux"] = rows
        allow_graph="input_source" not in arguments or (rows is not None
                and evaluate in getattr(self,"_reference_strided_tiles",())
                and os.getenv('PCC_CARTESIAN_REFERENCE_STRIDED_GRAPH')=='1')
        if publish and rollback is not None and allow_graph:
            graph = getattr(self, "_rhs_graphs", {}).get(evaluate)
            if graph is not None:
                arguments["_cartesian_graph"] = graph
        if rounded is not None:
            # Use the original spatial/PML operator on the private input. The
            # current conservative register and rollback both retain all FP64 words.
            evaluate(rounded, aux_in, out=rhs, stage=tile_stage, owned_aux=quiet_rows)
            quiet.update(k, view[quiet.evaluators[evaluate]], rollback[dst], rhs[interior], out[dst], dt)
        elif rollback is None:
            evaluate(tile, aux_in, out=rhs, stage=tile_stage, **arguments)
            if direct_z is None:
                out[dst].copy_(rhs[interior])
        else:
            if os.getenv("PCC_CUTE_RHS_PARTIAL") in ("fp32","highword","signed-zero"):
                arguments["_private_rhs_partial"] = True
            evaluate(tile, aux_in, out=rhs, stage=tile_stage,
                     rk_output=(None if k == 1 else rollback[dst], out[dst]), **arguments)
        if "input_source" in arguments and rounded is None:
            self._packed_input_calls += 1
            self._packed_input_words += tile.numel()
        if rows is not None:
            self._owned_pml_calls += 1
            self._owned_pml_saved_words += (2 if k == 1 else 3) * plan.owned_words
        elif publish:
            for box, source, pbox, local in pairs:
                target.view(box)[source].copy_(dest.view(pbox)[local])

    def _capture_filter_stage(self,q,padded,stage):
        if stage==2:
            for face in getattr(getattr(self,"_filter_halo",None),"filter_stage_anchors",()):
                face.capture(q,padded)

    def _rhs_stage(self, q, aux, out, stage):
        k = stage[0]
        halo = self._volume_halo
        precalculated = ()
        ahead = getattr(self, "_wall_rhs_ahead", None)
        q_ready = None
        if ahead is not None:
            from .brick_wall import RotorWallOwners

            if (getattr(ahead,"during_validation",False) and ahead.pending is not None
                    and getattr(self,"_active_next_halo",None) is None):
                # The private next-stage output never aliases q. Halo packing
                # can read the accepted q before private RHS/auxiliary publication.
                q_ready = torch.cuda.current_stream(q.device).record_event()
            precalculated = ahead.consume(q, aux, out, stage)
            wall = self.ib
            # Foreign hooks may retain or modify a stage register.
            native = all(getattr(getattr(self, name), "__func__", None) is getattr(CartesianSolver3D, name)
                         for name in ("_project", "_farfield", "_farfield_aux", "_rhs_stage", "_validate_stage",
                                      "_validate_coupled"))
            if (native and type(wall) is RotorWallOwners and wall.sparse_exchange
                    and getattr(wall.apply, "__func__", None) is RotorWallOwners.apply
                    and getattr(wall._project, "__func__", None) is RotorWallOwners._project):
                ahead.arm(stage, out)
                wall._rhs_lookahead = ahead
            else:
                ahead.clear()

        copy_lease=None
        skin_lease=None
        selective_lease=None
        phase_proof=None
        quiet=getattr(self,"_quiet_transverse_rhs",None)
        batch_enabled=routed_batch_enabled=False
        if quiet is not None and (quiet.phase_batch or quiet.routed_batch) and len(quiet.evaluators) >= 2:
            from .quiet_transverse_batch import scan_phase, stage_enabled
            stage_safe=stage_enabled(self,quiet,stage,q,out,ahead,precalculated)
            batch_enabled=stage_safe and quiet.phase_batch
            routed_batch_enabled=stage_safe and quiet.routed_batch

        def evaluate_tile(tile_spec, field, slices, direct_z):
            if (selective_lease is not None and field is halo.out and
                    selective_lease.apply(tile_spec,direct_z,field,out,aux,stage,self._flow_rk_base)):
                return
            if phase_proof is None:
                self._evaluate_rhs_tile(tile_spec, field, slices, direct_z, aux, out, stage)
            else:
                self._evaluate_rhs_tile(tile_spec,field,slices,direct_z,aux,out,stage,_phase_proof=phase_proof)

        early_wall = getattr(self,"_active_next_halo",None)
        repaired = early_wall.enter(k) if early_wall is not None else None
        padded = self._step_cfl_face if k == 1 else repaired
        local_tiles_done = False
        self._step_cfl_face = None
        if padded is not None and k == 1:
            # A caller's wall preparation hook can touch q. All ranks must agree
            # to reuse or refresh, including if just one rank changed its state.
            owned = padded[(slice(None), *halo.owned)]
            dirty = (q.view(torch.int64) != owned.view(torch.int64)).any().int()
            if self._reduce(dirty, dist.ReduceOp.MAX).item():
                padded = None
        if padded is None and getattr(halo,"flow_mesh",None) is not None:
            halo.flow_context=(k-1,stage[3])
        adaptive = getattr(self, "_adaptive_rank_rhs", None)
        schedule = start = None
        if (adaptive is not None and padded is None and early_wall is None and ahead is None
                and getattr(self, "_flow_rk_base", None) is not None):
            from .energy_cute import fast_division_active
            if not fast_division_active():
                schedule = adaptive.stages[k-1]
                whole, start = schedule.begin()
                if whole:
                    complete = adaptive.exchange(self, halo, q)
                    if self._ready_rank_rhs.run(self, q, complete, aux, out, stage, refresh_owned=False):
                        self._capture_filter_stage(q, complete, k)
                        schedule.finish(True, start)
                        return out
                    # A storage or solver option can disqualify the whole-rank
                    # epilogue. Consume the already-exchanged halos exactly once.
                    schedule.fallbacks += 1
                    for tile, direct in zip(self._rhs_tiles, self._rhs_direct_z):
                        if tile[-1] is None:
                            evaluate_tile(tile, complete, tile[5], direct)
                        else:
                            evaluate_tile(tile, q, tile[-1], direct)
                    self._capture_filter_stage(q, complete, k)
                    return out
        if padded is not None:
            if k == 1:
                self.reused_cfl_halos += 1
            ready = getattr(self, "_ready_rank_rhs", None)
            if (ready is not None and not precalculated and getattr(self, "_flow_rk_base", None) is not None
                    and ready.run(self,q,padded,aux,out,stage,refresh_owned=(k!=1))):
                self._capture_filter_stage(q,padded,k)
                return out
            if batch_enabled:
                indices=(i for i,t in enumerate(self._rhs_tiles) if t[-1] is not None and i not in precalculated)
                phase_proof=scan_phase(self,quiet,stage,q,out,aux,indices,True,"deep")
            for i, (tile, direct_z) in enumerate(zip(self._rhs_tiles, self._rhs_direct_z)):
                if tile[-1] is not None and i not in precalculated:
                    evaluate_tile(tile, q, tile[-1], direct_z)
        elif self._comm_pool is None:
            padded = self._exchange(halo, q)
        else:
            overlap_timer = getattr(self, "rhs_overlap_timer", None)
            marks = overlap_timer.begin() if overlap_timer is not None else None
            milestones = {phase: Future() for phase in self._early_rhs_groups}

            def publish(phase=0):
                if phase in milestones:
                    ready = torch.cuda.Event()
                    ready.record()
                    milestones[phase].set_result(ready)

            halo_call=halo
            if quiet is not None and getattr(quiet,"selective_copy",False):
                from .quiet_selective_copy import offer as offer_selective
                selective_lease=offer_selective(self,quiet,stage,q,out,aux,ahead,precalculated)
                if selective_lease is not None:
                    halo_call=selective_lease.exchange
            if selective_lease is None and quiet is not None and getattr(quiet,"skin_copy",False):
                from .quiet_skin_copy import offer as offer_skin
                skin_lease=offer_skin(self,quiet,stage,q,out,aux,ahead,precalculated)
                if skin_lease is not None:
                    halo_call=skin_lease.exchange
            if selective_lease is None and skin_lease is None and quiet is not None and getattr(quiet,"owned_copy_cert",False):
                from .quiet_owned_lease import offer
                copy_lease=offer(self,quiet,stage,q,out,aux,ahead,precalculated)
                if copy_lease is not None:
                    from functools import partial
                    halo_call=partial(halo,_owned_transverse=copy_lease)

            def refresh():
                with torch.cuda.device(q.device), torch.cuda.stream(self._comm_stream):
                    if marks is not None:
                        marks.halo_start.record()
                    if not milestones:
                        halo_call(q, owned_patches=self._rhs_copy_patches)
                    elif self._rhs_multi_ready:
                        halo_call(q, owned_patches=self._rhs_copy_patches, stage_ready=publish)
                    else:
                        halo_call(q, owned_patches=self._rhs_copy_patches, local_ready=publish)
                    ready = marks.halo_done if marks is not None else torch.cuda.Event()
                    ready.record()
                    return ready

            main_stream = torch.cuda.current_stream(q.device)
            if q_ready is None:
                self._comm_stream.wait_stream(main_stream)
            else:
                self._comm_stream.wait_event(q_ready)
            future = self._comm_pool.submit(refresh)
            if milestones:
                def finish_local(task):
                    # A hook can defer a milestone to the final event; a
                    # failed or cancelled worker must release every waiter.
                    for checkpoint in milestones.values():
                        if not checkpoint.done():
                            try:
                                checkpoint.set_result(task.result())
                            except BaseException as exc:
                                checkpoint.set_exception(exc)
                future.add_done_callback(finish_local)
            if marks is not None:
                marks.interior_start.record(main_stream)
            phase_marks = []
            deep_finished = False
            try:
                if batch_enabled:
                    indices=(i for i,t in enumerate(self._rhs_tiles) if t[-1] is not None and i not in precalculated)
                    phase_proof=scan_phase(self,quiet,stage,q,out,aux,indices,True,"deep")
                for i, (tile, direct_z) in enumerate(zip(self._rhs_tiles, self._rhs_direct_z)):
                    if tile[-1] is not None and i not in precalculated:
                        evaluate_tile(tile, q, tile[-1], direct_z)
                if marks is not None:
                    marks.interior_done.record(main_stream)
                deep_finished = True
                for phase, checkpoint in milestones.items():
                    timer = getattr(self, "section_timer", None)
                    if timer:
                        timer.push("halo")
                    try:
                        main_stream.wait_event(checkpoint.result())
                    finally:
                        if timer:
                            timer.pop()
                    if marks is not None:
                        before = torch.cuda.Event(enable_timing=True)
                        after = torch.cuda.Event(enable_timing=True)
                        before.record(main_stream)
                    if batch_enabled:
                        phase_proof=scan_phase(self,quiet,stage,halo.out,out,aux,self._early_rhs_groups[phase],False,"early-"+str(phase))
                    for index in self._early_rhs_groups[phase]:
                        tile = self._rhs_tiles[index]
                        evaluate_tile(tile, halo.out, tile[5], self._rhs_direct_z[index])
                        self._local_rhs_tiles_evaluated += 1
                        self._rhs_evaluated_by_phase[phase] += 1
                    if marks is not None:
                        after.record(main_stream)
                        phase_marks.append((phase,before,after))
                local_tiles_done = bool(milestones)
            finally:
                if selective_lease is not None:
                    import sys
                    work_failed=sys.exc_info()[0] is not None
                if marks is not None and not deep_finished:
                    marks.interior_done.record(main_stream)
                timer = getattr(self, "section_timer", None)
                if timer:
                    timer.push("halo")
                try:
                    try:
                        main_stream.wait_event(future.result())
                    except BaseException:
                        main_stream.wait_stream(self._comm_stream)
                        raise
                    if marks is not None and (not milestones or local_tiles_done):
                        overlap_timer.finish(
                            marks,
                            main_stream,
                            any(tile[-1] is not None for tile in self._rhs_tiles),
                            phase_marks=phase_marks,
                        )
                finally:
                    if selective_lease is not None and work_failed:
                        selective_lease.restore()
                    if timer:
                        timer.pop()
            padded = halo.out
        if skin_lease is not None and skin_lease.finish(padded,out,aux,stage,self._flow_rk_base):
            self._capture_filter_stage(q,padded,k)
            return out
        routed=None
        if quiet is not None and getattr(quiet,"routed_cert",False):
            from .quiet_routed_certificate import final_phase
            routed=final_phase(self,quiet,stage,padded,q,out,aux,ahead,precalculated)
            if routed is not None:
                routed.lease=copy_lease
                phase_proof=routed
        if (routed_batch_enabled and routed is not None) or (batch_enabled and routed is None):
            indices=(i for i,(t,done) in enumerate(zip(self._rhs_tiles,self._rhs_local_tiles))
                     if t[-1] is None and not (local_tiles_done and done))
            grouped=scan_phase(self,quiet,stage,padded,out,aux,indices,False,"final",routed=routed)
            phase_proof=routed if grouped is None else grouped
        try:
            for tile, direct_z, eligible in zip(self._rhs_tiles, self._rhs_direct_z, self._rhs_local_tiles):
                if tile[-1] is None and not (local_tiles_done and eligible):
                    evaluate_tile(tile, padded, tile[5], direct_z)
        except BaseException:
            if selective_lease is not None:
                selective_lease.restore()
            raise
        if selective_lease is not None:
            selective_lease.close()
        self._capture_filter_stage(q,padded,k)
        if schedule is not None:
            schedule.finish(False, start)
        return out

    def _farfield(self, q):
        for sl in self._rim:
            q[sl] = self.reference
        return q

    def _farfield_aux(self, aux):
        for box, slices in self._aux_rim:
            view = aux.view(box)
            for sl in slices:
                view[sl] = 0.0
        return aux

    def _validate_stage(self,q,aux):
        packing = os.getenv("PCC_RHS_VALIDATE_PACK")
        if packing in ("x", "xyz-primary") and os.getenv("PCC_VALIDATE", "stage") == "stage":
            from .validated_x_pack import prepare
            prepare(self, q, packing)
        certificate = getattr(self, "_step_reference_verdict", None)
        if certificate is not None:
            self._reference_verdict = certificate
        try:
            return super()._validate_stage(q,aux)
        except BaseException:
            lease = getattr(getattr(self, '_volume_halo', None), '_validated_x_pack', None)
            if lease is not None:
                lease.discard()
            raise
        finally:
            if certificate is not None:
                self._reference_verdict = None

    def step(self, dt=None, *, diagnostics=True, filter_scale=1.0):
        # Scope the snapshot to a single call. A public estimate_dt, checkpoint
        # restore or rejected attempt can never donate an earlier face buffer.
        self._capture_step_cfl = self.reuse_cfl_halo and dt is None
        cfl_batch=getattr(self,'_consecutive_cfl',None)
        if cfl_batch is not None:
            cfl_batch.demands_next=dt is None
        self._active_next_halo = None
        if (os.getenv("PCC_WALL_EARLY_HALO") == "1" and self._comm_pool is not None
                and self.operator_rhs_halo and not self.layout.periodic and self._wall_rhs_ahead is None
                and all(min(np.diff(self.layout.cuts(i))) >= 12 for i in range(3))):
            from .brick_wall import RotorWallOwners
            from .wall_next_halo import NextWallHalo
            wall = self.ib
            if (type(wall) is RotorWallOwners and wall._early_halo_requested and wall._route_control is None
                    and not (wall._kinetic_return or wall._momentum_return or wall._compress_return)
                    and getattr(wall.apply,"__func__",None) is RotorWallOwners.apply
                    and getattr(wall._project,"__func__",None) is RotorWallOwners._project
                    and all(getattr(getattr(self,name),"__func__",None) is getattr(CartesianSolver3D,name)
                            for name in ("_project","_farfield","_rhs_stage","_validate_stage","_validate_coupled"))):
                if self._next_wall_halo is None:
                    self._next_wall_halo = NextWallHalo(self)
                self._active_next_halo = wall._next_halo = self._next_wall_halo
        trace_wall = None
        if os.getenv("PCC_WALL_DISTRIBUTED_TRACES") == "1" and self._wall_rhs_ahead is None and self._active_next_halo is None:
            from .brick_wall import RotorWallOwners
            wall = self.ib
            if (type(wall) is RotorWallOwners and wall._trace_requested and self.config.low_memory_rk
                    and not (wall._kinetic_return or wall._momentum_return or wall._compress_return)
                    and getattr(wall.apply,"__func__",None) is RotorWallOwners.apply
                    and getattr(wall._project,"__func__",None) is RotorWallOwners._project
                    and all(getattr(getattr(self,name),"__func__",None) is getattr(CartesianSolver3D,name)
                            for name in ("_project","_farfield","_rhs_stage","_validate_stage","_validate_coupled"))):
                trace_wall=wall
                wall._trace_active=True
        verdict = None
        if ((trace_wall is None or os.getenv("PCC_WALL_TRACE_PIPELINE") == "1")
                and os.getenv("PCC_WALL_COMBINE_VALIDATION") == "1" and os.getenv("PCC_VALIDATE", "stage") == "stage"
                and (self._wall_rhs_ahead is None or getattr(self._wall_rhs_ahead,"during_validation",False)
                     or os.getenv("PCC_WALL_LOOKAHEAD_COMBINED")=="1")):
            from .brick_wall import RotorWallOwners
            wall = self.ib
            if (type(wall) is RotorWallOwners and wall.pipeline_return
                    and getattr(wall.apply, "__func__", None) is RotorWallOwners.apply
                    and getattr(wall._project, "__func__", None) is RotorWallOwners._project
                    and self._filter is getattr(self, "_standard_rk_filter", None) and self._dc_filter is self._gated_dc
                    and all(getattr(getattr(self, name), "__func__", None) is getattr(CartesianSolver3D, name)
                            for name in ("_project", "_farfield", "_farfield_aux", "_rhs_stage",
                                         "_validate_stage", "_validate_coupled", "_apply_filters"))):
                verdict = wall
                verdict._defer_stage_verdict = True
                observer=wall.stage_scalar_observer
                if (os.getenv("PCC_WALL_BATCH_STAGE_LOADS")=="1" and wall._mixed_collective is None
                        and (observer is None or getattr(observer,"reads_only_stage_scalars",False))):
                    from .wall_stage_loads import RKWallLoads
                    wall._stage_loads=RKWallLoads(lambda:self._projection_stage)
                if (os.getenv("PCC_WALL_OVERLAP_VALIDITY") == "1"
                        and self.state.q.is_cuda and self.state.q.dtype == torch.float64
                        and 1.+1e-12 <= self.config.gamma <= 64.
                        and self._local_valid is getattr(self,"_standard_local_valid",None)):
                    from .wall_validity_proof import WallValidityProof
                    if getattr(self,"_wall_validity_cache",None) is None:
                        self._wall_validity_cache = WallValidityProof(self.state.q.device)
                    verdict._flow_proof = self._wall_validity_cache
                    proof=verdict._flow_proof
                    if (os.getenv("PCC_WALL_DC_VALIDITY")=="1" and self._gated_dc is not None
                            and self.reference.shape==(5,1,1,1)):
                        from .brick_dc_owned import OwnedPressureDC
                        dc=self._gated_dc
                        if (type(dc) is OwnedPressureDC and dc._dependencies is None and dc.tile_schedule is None
                                and all(getattr(getattr(dc,k),"__func__",None) is getattr(OwnedPressureDC,k)
                                        for k in ("apply_owned_register","_filter_register","apply_axis","_propose_region"))):
                            from .dc_validity import DCValidity
                            if getattr(self,"_dc_validity_cache",None) is None:
                                self._dc_validity_cache=DCValidity(self.state.q.device)
                            proof.dc_source=dc._flow_certificate=self._dc_validity_cache
                            proof.rim_reference=self.reference if self._rim else None
        self._stage_aux_check = None
        observer=getattr(self.ib,"stage_scalar_observer",None)
        if (os.getenv("PCC_PML_VALIDATE_OVERLAP") == "1" and self.state.q.is_cuda
                and self.state.pml_aux is not None and self.state.pml_aux.data.numel()
                and self.config.persistent_rk_buffers and os.getenv("PCC_VALIDATE","stage")=="stage"
                and self._wall_rhs_ahead is None and self._active_next_halo is None
                and self._aux_finite is self._stage_aux_native
                and (observer is None or getattr(observer,"reads_only_stage_scalars",False))):
            from .aux_validation import AuxiliaryValidation
            if getattr(self,"_aux_validation_cache",None) is None:
                self._aux_validation_cache=AuxiliaryValidation(self.state.q.device)
            self._stage_aux_check=self._aux_validation_cache
        self._step_reference_verdict = None
        cert = getattr(getattr(self, "_volume_halo", None), "_reference_faces", None)
        if (cert is not None and os.getenv("PCC_RHS_REFERENCE_VERDICT") == "1"
                and self.config.low_memory_rk and self._pml_stage_rhs is not None
                and self._wall_rhs_ahead is None and self._active_next_halo is None
                and os.getenv("PCC_VALIDATE", "stage") == "stage"
                and all(getattr(getattr(self, name), "__func__", None) is getattr(CartesianSolver3D,name)
                        for name in ("_rhs_stage","_validate_stage","_validate_coupled",
                                     "_rhs_stage_into_flow","_private_register"))):
            self._step_reference_verdict = cert
        try:
            return super().step(dt, diagnostics=diagnostics, filter_scale=filter_scale)
        finally:
            lease = getattr(getattr(self, '_volume_halo', None), '_validated_x_pack', None)
            if lease is not None:
                lease.discard()
            if self._stage_aux_check is not None:
                self._stage_aux_check.clear()
            self._stage_aux_check = None
            if self._step_reference_verdict is not None:
                self._step_reference_verdict.clear()
            self._step_reference_verdict = None
            if verdict is not None:
                verdict._defer_stage_verdict = False
                verdict._stage_loads = None
                if verdict._flow_proof is not None:
                    if verdict._flow_proof.dc_source is not None:
                        verdict._flow_proof.dc_source.clear()
                        self._gated_dc._flow_certificate=None
                        verdict._flow_proof.dc_source=verdict._flow_proof.rim_reference=None
                    verdict._flow_proof.clear()
                    verdict._flow_proof = None
                if verdict._pending_stage_verdict is not None:
                    pending_sum = verdict._pending_stage_verdict[2]
                    if pending_sum is not None:
                        pending_sum.wait()
                    verdict._pending_stage_verdict = None
            if trace_wall is not None:
                trace_wall._trace_active=False
            if self._active_next_halo is not None:
                self._active_next_halo.clear()
                self.ib._next_halo = self._active_next_halo = None
            self._capture_step_cfl = False
            self._step_cfl_face = None
            if self._wall_rhs_ahead is not None:
                self._wall_rhs_ahead.clear()

    def _consecutive_step_indices(self,count):
        # Only native advance loops use this window. An independent public
        # step or a run with a caller-supplied callback always recomputes CFL.
        if os.getenv("PCC_CFL_STAGE_VERDICT")!="1" or count<2:
            yield from range(count)
            return
        from .cfl_stage_verdict import ConsecutiveCFL
        batch=ConsecutiveCFL.open(self)
        self._consecutive_cfl=batch
        try:
            for i in range(count):
                if batch is not None:batch.has_next=i+1<count
                yield i
        finally:
            if batch is not None:
                batch.clear()
                self._consecutive_cfl_reuses=getattr(self,'_consecutive_cfl_reuses',0)+batch.reuses
            self._consecutive_cfl=None

    def estimate_dt(self):
        # Reuse the production reduction, wall speed and CFL arithmetic. Its
        # LES gradient expects z-only slicing, so supply the Cartesian owned maximum.
        from .numerics import diffusion_rate_factor

        c = self.config
        native=getattr(self,'_cfl_reductions',None)
        packed = os.getenv('PCC_CARTESIAN_PACKED_CFL') == '1' or getattr(native,'joint_enabled',False)
        batch=getattr(self,'_consecutive_cfl',None)
        saved=batch.take(self) if batch is not None else None
        if saved is not None:
            wave,diffusivity,speed=saved
            packed=True
        elif packed:
            from .packed_cfl import reduced_components
            wave, diffusivity, speed = reduced_components(self)
        else:
            rates = self._reduce(self._local_cfl(self.state.q), dist.ReduceOp.MAX)
            diffusivity = float(rates[3])
            if c.les_model != "none":
                cached = getattr(self, "_les_dt_cache", None)
                if (
                    cached is None
                    or abs(self.state.iteration - cached[0]) >= c.les_dt_interval
                ):
                    padded = self._exchange(self._volume_halo, self.state.q)
                    value = self._reduce(self._max_diffusivity(padded), dist.ReduceOp.MAX)
                    if self._capture_step_cfl:
                        self._step_cfl_face = padded
                    cached = self._les_dt_cache = (self.state.iteration, float(value))
                diffusivity = max(diffusivity, cached[1])
            wave = float(rates[:3].sum())
        rate = wave + self._sponge_max
        rate += (
            diffusion_rate_factor(c)
            * diffusivity
            * max(4 / 3, c.gamma / c.prandtl)
            * sum(1 / h**2 for h in self._cfl_spacing)
        )
        if packed:
            if callable(speed):
                speed = speed()
            if speed is not None:
                rate += speed / min(self._cfl_spacing)
        elif self.ib is not None and hasattr(self.ib, "maximum_wall_speed"):
            speed = self.state.q.new_tensor(self.ib.maximum_wall_speed(self.state.time))
            rate += float(self._reduce(speed, dist.ReduceOp.MAX)) / min(
                self._cfl_spacing
            )
        dt = c.cfl / rate
        return min(dt, c.dt_max) if c.dt_max is not None else dt

    def _integrals(self):
        q = self.state.q
        axes = mesh_axes(self.config)
        if axes:
            vals = []
            for j, (a, (lo, hi)) in enumerate(zip(axes, self.layout.bounds)):
                shape = [1] * 3
                shape[2 - j] = hi - lo
                vals.append(q.new_tensor(a.metric[lo:hi]).reshape(shape))
            weights = (vals[0] * vals[1]) * vals[2]
            total = torch.stack([(x * weights).sum() for x in q])
        else:
            total = q.sum(dim=(1, 2, 3))
        return (
            self._reduce(total * prod(self.config.spacing), dist.ReduceOp.SUM)
            .detach()
            .cpu()
            .numpy()
        )

    def close(self):
        if self._comm_pool is not None:
            self._comm_pool.shutdown(wait=True)
            self._comm_pool = None
        volume_halo = getattr(self, "_volume_halo", None)
        for face in getattr(volume_halo, "_viscous_faces", ()):
            drain = getattr(face, "finish_forecasts", None)
            if drain is not None:
                drain()
        pipeline = getattr(volume_halo, "_face_pipeline", None)
        fabric = getattr(volume_halo, "_fabric", None)
        try:
            if hasattr(pipeline, "close"):
                pipeline.close()
            if fabric is not None:
                fabric.close()
        finally:
            if self.ib is not None and hasattr(self.ib, "close"):
                self.ib.close()

    def set_incident_field(self, incident):
        if incident is not None:
            raise ValueError("The Cartesian rotor path uses the freestream exterior")

    @property
    def halo_workspace_metadata(self):
        lease = getattr(self._volume_halo, "_validated_x_pack", None)
        return dict(
            validated_x_faces={} if lease is None else lease.statistics,
            process_grid_xyz=self.layout.partitions,
            rhs_fabric_bytes=dict(getattr(getattr(self._volume_halo,"_fabric",None),"bytes",{})),
            conservative_rk_epilogue_stages=getattr(self, "_flow_rk_stages", 0),
            owned_pml_stages=getattr(self, "_owned_pml_calls", 0),
            adaptive_rhs_schedules=[stage.metadata() for stage in getattr(getattr(self, "_adaptive_rank_rhs", None), "stages", ())],
            transverse_validated_owner_scans=getattr(getattr(self,"_quiet_transverse_rhs",None),"validated_owner_scans",0),
            transverse_validated_owner_fallbacks=getattr(getattr(self,"_quiet_transverse_rhs",None),"validated_owner_fallbacks",0),
            transverse_validated_owner_uses=getattr(getattr(self,"_quiet_transverse_rhs",None),"validated_owner_uses",0),
            transverse_selective_copies=getattr(getattr(self,"_quiet_transverse_rhs",None),"selective_copies",0),
            transverse_selective_leaf_hits=getattr(getattr(self,"_quiet_transverse_rhs",None),"selective_leaf_hits",0),
            transverse_selective_leaf_fallbacks=getattr(getattr(self,"_quiet_transverse_rhs",None),"selective_leaf_fallbacks",0),
            transverse_selective_full_restores=getattr(getattr(self,"_quiet_transverse_rhs",None),"selective_full_restores",0),
            transverse_selective_omitted_words=getattr(getattr(self,"_quiet_transverse_rhs",None),"selective_omitted_words",0),
            transverse_selective_restored_words=getattr(getattr(self,"_quiet_transverse_rhs",None),"selective_restored_words",0),
            transverse_skin_copies=getattr(getattr(self,"_quiet_transverse_rhs",None),"skin_copies",0),
            transverse_skin_completed=getattr(getattr(self,"_quiet_transverse_rhs",None),"skin_completed",0),
            transverse_skin_restores=getattr(getattr(self,"_quiet_transverse_rhs",None),"skin_restores",0),
            transverse_skin_saved_words=getattr(getattr(self,"_quiet_transverse_rhs",None),"skin_saved_words",0),
            transverse_owned_copy_calls=getattr(getattr(self,"_quiet_transverse_rhs",None),"owned_copy_calls",0),
            transverse_owned_bitmap_uses=getattr(getattr(self,"_quiet_transverse_rhs",None),"owned_bitmap_uses",0),
            transverse_constant_current_calls=getattr(getattr(self,"_quiet_transverse_rhs",None),"constant_current_calls",0),
            transverse_constant_rollback_calls=getattr(getattr(self,"_quiet_transverse_rhs",None),"constant_rollback_calls",0),
            transverse_routed_checks=getattr(getattr(self,"_quiet_transverse_rhs",None),"routed_checks",0),
            transverse_routed_hits=getattr(getattr(self,"_quiet_transverse_rhs",None),"routed_hits",0),
            transverse_routed_first_words=list((getattr(getattr(self,"_quiet_transverse_rhs",None),"routed_witness",None) or {}).values()),
            transverse_phase_groups=getattr(getattr(self,"_quiet_transverse_rhs",None),"phase_groups",0),
            transverse_phase_views=getattr(getattr(self,"_quiet_transverse_rhs",None),"phase_views",0),
            transverse_phase_used=getattr(getattr(self,"_quiet_transverse_rhs",None),"phase_used",0),
            transverse_phase_fallback=getattr(getattr(self,"_quiet_transverse_rhs",None),"phase_fallback",0),
            transverse_underflow_checks=getattr(getattr(self, "_quiet_transverse_rhs", None), "attempts", 0),
            transverse_underflow_hits=getattr(getattr(self, "_quiet_transverse_rhs", None), "hits", 0),
            transverse_underflow_joint=getattr(getattr(self, "_quiet_transverse_rhs", None), "joint_hits", 0),
            packed_cfl_calls=getattr(self, '_packed_cfl_calls', 0),
            packed_cfl_refreshes=getattr(self, '_packed_cfl_refreshes', 0),
            packed_cfl_deferred=getattr(self, '_packed_cfl_deferred', 0),
            rhs_reference_validation_reuses=getattr(getattr(self._volume_halo,"_reference_faces",None),"reused_verdicts",0),
            rhs_reference_face_checks=getattr(getattr(self._volume_halo,"_reference_faces",None),"calls",0),
            rhs_reference_face_omissions=getattr(getattr(self._volume_halo,"_reference_faces",None),"skipped",0),
            rhs_reference_face_raw_bytes=getattr(getattr(self._volume_halo,"_reference_faces",None),"raw_saved",0),
            native_cfl_rate_reductions=getattr(getattr(self,"_cfl_reductions",None),"rate_calls",0),
            joint_cfl_refreshes=getattr(getattr(self,"_cfl_reductions",None),"joint_calls",0),
            overlapped_cfl_refreshes=getattr(getattr(self,"_cfl_reductions",None),"overlap_calls",0),
            native_cfl_wale_reductions=getattr(getattr(self,"_cfl_reductions",None),"wale_calls",0),
            validation_rhs_tiles=getattr(self._wall_rhs_ahead,"validation_tiles",0),
            rhs_wavefront=getattr(self,"_wavefront","off"),
            whole_brick_requested=getattr(self,"_whole_brick_requested",False),
            whole_brick_active=getattr(self,"_whole_brick_active",False),
            ready_rhs_candidates=list(getattr(getattr(self,"_ready_rank_rhs",None),"candidates",(0,0,0))),
            ready_rhs_stages=list(getattr(getattr(self,"_ready_rank_rhs",None),"hits",(0,0,0))),
            ready_rhs_speculative_skips=getattr(getattr(self,"_ready_rank_rhs",None),"speculative_skips",0),
            ready_rhs_owned_refreshes=getattr(getattr(self,"_ready_rank_rhs",None),"owned_refreshes",0),
            rhs_graph_replays=sum(g.binds for g in getattr(self, "_rhs_graphs", {}).values()),
            rhs_graph_captures=sum(g.captures for g in getattr(self, "_rhs_graphs", {}).values()),
            rhs_graph_fallbacks=sorted({g.last_failure for g in getattr(self, "_rhs_graphs", {}).values() if g.last_failure}),
            owned_pml_saved_copy_words=getattr(self, "_owned_pml_saved_words", 0),
            packed_input_calls=getattr(self, "_packed_input_calls", 0),
            packed_input_saved_read_words=getattr(self, "_packed_input_words", 0),
            rk_owned_dc_inplace_calls=getattr(self._gated_dc, "rk_inplace_calls", 0),
            dc_bulk_passes=getattr(self._gated_dc, "bulk_passes", 0),
            dc_tile_passes=getattr(getattr(self._gated_dc, "tile_schedule", None), "passes", 0),
            dc_certificate_stages=getattr(self._gated_dc, "certificate_stages", 0),
            dc_certified_axes=getattr(self._gated_dc, "certified_axes", 0),
            dc_certified_faces=getattr(self._gated_dc, "certified_faces", 0),
            early_wall_halos=getattr(self._next_wall_halo,"exchanges",0),
            early_wall_halos_used=getattr(self._next_wall_halo,"reused",0),
            early_wall_ghost_rows=getattr(self._next_wall_halo,"ghost_rows",0),
            early_wall_wan_rows=getattr(self._next_wall_halo,"wan_rows",0),
            wall_rhs_launched=getattr(self._wall_rhs_ahead, "launched", 0),
            wall_rhs_consumed=getattr(self._wall_rhs_ahead, "consumed", 0),
            wall_rhs_fused_tiles=getattr(self._wall_rhs_ahead,"fused_tiles",0),
            wall_rhs_early_tiles=getattr(self._wall_rhs_ahead,"early_tiles",0),
            wall_rhs_private_flag_tiles=getattr(self._wall_rhs_ahead,"private_flag_tiles",0),
            wall_rhs_invalidated_tiles=getattr(self._wall_rhs_ahead,"invalidated_tiles",0),
            wall_rhs_discarded=getattr(self._wall_rhs_ahead, "discarded", 0),
            wall_rhs_prefetch_errors=getattr(self._wall_rhs_ahead, "failed", 0),
            wall_rhs_last_error=getattr(self._wall_rhs_ahead, "last_error", None),
            reused_cfl_halos=self.reused_cfl_halos,
            preceding_stage_cfl_reuses=getattr(self,"_consecutive_cfl_reuses",0)+getattr(getattr(self,"_consecutive_cfl",None),"reuses",0),
            rhs_staged_owned_cells=self._rhs_copy_cells,
            rhs_tile_prepared_cells=sum(
                prod(s.stop - s.start for s in tile[5][1:]) for tile in self._rhs_tiles
            ),
            rhs_tile_directional_cells=sum(
                prod(tile[1].owned_shape[1:]) for tile in self._rhs_tiles
            ),
            rhs_tile_scratch_bytes=self._rhs_storage.nbytes,
            rhs_direct_output_cells=sum(
                prod(s.stop - s.start for s in tile[7][1:])
                for tile, z in zip(self._rhs_tiles, self._rhs_direct_z) if z is not None
            ),
            rhs_tile_pml_scratch_bytes=sum(
                t[1].data.nbytes + t[2].data.nbytes for t in self._rhs_tiles
            ),
            node_ranks_xyz=self.layout.ranks_per_node_xyz,
            physical_host_ids=getattr(self.layout,"physical_host_ids",None),
            rhs_send_bytes=self._volume_halo.sent_bytes,
            owned_background_filter_calls=getattr(self,"_owned_filter_calls",0),
            background_filter_overlapped_calls=getattr(getattr(self,"_owned_background_filter",None),"overlapped_calls",0),
            overlapped_aux_checks=getattr(getattr(self,"_aux_validation_cache",None),"consumed",0),
            owned_filter_rounding=getattr(getattr(self,"_owned_background_filter",None),"rounding",None),
            filter_stage_predicted_frames=sum(f.sent_anchored for f in getattr(self._filter_halo,"filter_stage_anchors",())),
            filter_block_pack_faces=getattr(self._filter_halo, "block_pack_faces", 0),
            direct_filter_exchanges=getattr(self._filter_halo, "calls", 0),
            direct_filter_prefix_exchanges=getattr(self._filter_halo, "routed_prefix_calls", 0),
            wall_dc_physical_scans_reused=getattr(getattr(self,"_wall_validity_cache",None),"reused_dc_scans",0),
            filter_send_bytes=self._filter_halo.sent_bytes,
            inter_node_raw_bytes=sum(
                h.raw_network_bytes
                for h in (self._volume_halo, self._filter_halo, self._gated_dc)
                if h is not None
            ),
            dc_band_only=getattr(self._gated_dc, "band_only", False),
            dc_prefetched_frames=getattr(getattr(self._gated_dc, "column_prefetch", None), "remote_frames", 0),
            dc_prefetched_columns=getattr(getattr(self._gated_dc, "column_prefetch", None), "first_flight_hits", 0),
            dc_repair_frames=getattr(getattr(self._gated_dc, "column_prefetch", None), "repair_frames", 0),
            dc_network_tiles=getattr(self._gated_dc, "network_tiles", 0),
            dc_active_tiles=getattr(self._gated_dc, "active_network_tiles", 0),
            dc_private_storage=getattr(self._gated_dc, "private_storage", None),
            dc_network_bytes=getattr(self._gated_dc, "wire_bytes", 0),
            inter_node_wire_bytes=sum(
                h.wire_bytes
                for h in (self._volume_halo, self._filter_halo, self._gated_dc)
                if h is not None
            ),
        )
