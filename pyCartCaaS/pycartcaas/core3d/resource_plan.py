"""Explicit planning envelopes for float64 z-slab 3D calculations.

This is an allocation model, not an exact peak-memory or strong-scaling
prediction. It keeps root-only sparse immersed-boundary work separate from
device slabs and supports upward calibration from measured CUDA peaks.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

GIB = 1024 ** 3
MIB = 1024 ** 2


@dataclass(frozen=True)
class MemoryAssumptions:
    """Conservative initial envelope; replace with measured runner evidence."""
    scalar_bytes: int = 8
    conservative_components: int = 5
    owned_state_buffers: int = 6
    padded_q_fields: int = 5
    padded_flux_fields: int = 15
    padded_primitive_fields: int = 5
    padded_rhs_fields: int = 5
    padded_viscous_fields: int = 20
    padded_filter_fields: int = 16
    padded_other_fields: int = 14
    owned_sponge_fields: int = 1
    owned_pml_state_buffers: int = 8
    padded_pml_temporary_fields: int = 15
    allocator_multiplier: float = 1.2
    workspace_reserve_bytes: int = 2 * GIB
    device_headroom_fraction: float = .25
    device_fixed_reserve_bytes: int = 4 * GIB
    sparse_index_bytes: int = 8
    sparse_lu_fill_ratio: float = 32.
    root_factor_workspace_multiplier: float = 3.
    output_host_state_buffers: int = 2
    slice_fields: int = 8

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid nonnegative memory assumption {key}")
            if key not in ("allocator_multiplier", "device_headroom_fraction", "sparse_lu_fill_ratio", "root_factor_workspace_multiplier") and not isinstance(value, int):
                raise ValueError(f"Memory count/byte assumption {key} must be an integer")
        if (self.scalar_bytes != 8 or self.conservative_components != 5 or self.owned_state_buffers < 2
                or self.owned_pml_state_buffers < 6 or self.padded_pml_temporary_fields < 5
                or self.allocator_multiplier < 1 or not 0 <= self.device_headroom_fraction < 1
                or self.sparse_lu_fill_ratio < 1 or self.root_factor_workspace_multiplier < 1):
            raise ValueError("Invalid float64 field count or planning margin")


def query_gpu_inventory():
    """Read actual total/free device bytes; no NVIDIA product-spec assumptions."""
    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=20)
    devices = []
    for row in csv.reader(io.StringIO(result.stdout)):
        if row:
            index, name, total, free = [item.strip() for item in row]
            devices.append({"index": int(index), "name": name, "total_bytes": int(total) * MIB,
                            "free_bytes": int(free) * MIB})
    if not devices:
        raise RuntimeError("nvidia-smi returned no devices")
    return {"source": "nvidia-smi memory.total/memory.free in MiB", "index_space": "physical_nvidia_smi; may differ under CUDA_VISIBLE_DEVICES", "gpus": devices,
            "queried_utc": datetime.now(timezone.utc).isoformat()}


def refinement_scaling(factor):
    if not isinstance(factor, int) or factor < 1:
        raise ValueError("refinement factor must be a positive integer")
    return {"spacing_refinement": factor, "volume_cells_ratio": factor ** 3,
            "surface_markers_asymptotic_ratio": factor ** 2,
            "steps_same_time_acoustic_ratio": factor, "steps_same_time_viscous_ratio": factor ** 2,
            "fluid_cell_updates_same_time_acoustic_ratio": factor ** 4,
            "fluid_cell_updates_same_time_viscous_ratio": factor ** 5,
            "interpretation": "Same physical duration; acoustic dt scales as h, viscous dt as h^2. Not a measured wall-time/speedup estimate. Root sparse factorization and communication add costs."}


def refine_case(spec, factor, *, end_time=5., world_size=8, profile="validation"):
    """Keep physical geometry/Re/domain while refining all Cartesian axes."""
    scaling = refinement_scaling(factor)
    if not math.isfinite(end_time) or end_time <= 0 or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("end_time and world_size must be positive")
    result = deepcopy(spec)
    cfg = result["config"]
    from .config import CaseConfig3D
    base = CaseConfig3D.from_dict(cfg,backend='torch')
    original_spacing = [cfg[length] / cfg[n] for length, n in (("length_x", "nx"), ("length_y", "ny"), ("length_z", "nz"))]
    for key in ("nx", "ny", "nz"):
        cfg[key] *= factor
    cfg["boundary_condition"] = base.boundary_condition
    cfg["sponge_cells"] = base.sponge_cells * factor
    if base.boundary_condition=='nonlinear_pml':
        cfg['pml_cells']=base.absorbing_cells * factor
    cfg["backend"], cfg["device"] = "torch", "cuda:0"
    # Compilation is opt-in until this distributed shape's eager parity gate.
    cfg["compile_rhs"] = False
    h = min(original_spacing) / factor
    result["surface_edge"] = 1.15 * h
    if isinstance(result["geometry"], dict) and result["geometry"].get("type") == "sphere":
        result["geometry"]["mesher"] = "fibonacci"
        result["initial_condition"] = "stokes_sphere"
    result["ib_density_mode"], result["ib_distribution_flag"], result["ib_linear_solver"] = "exact", 3, "direct"
    result["end_time"] = float(end_time)
    result["preset"] = f"multigpu_{profile}_{factor}x"
    for key in ("branch_initialization", "execution_restart", "restart_note"):
        result.pop(key, None)
    result["initialization_notice"] = "Fresh initial condition at t=0 on this refined grid. No coarse checkpoint is silently interpolated. Reproducing a mature branch requires an explicit verified regridding workflow."
    result["purpose"] = ("Short refined-grid distributed workflow/animation verification; no statistical or acoustic-convergence claim."
                         if profile == "validation" else "Finite-duration refined-grid research configuration. Extend after checking startup exclusion, cycle count, stationarity and mesh/time/domain/filter sensitivity.")
    result["distributed"] = {"world_size": world_size, "axis": "z", "halo_width": 6,
                              "surface_strategy": "root_sparse_exact", "checkpoint_layout": "rank_sharded",
                              "device_mapping": "Runner replaces config.device from LOCAL_RANK; do not place every rank on cuda:0."}
    result["resource_planning"] = {"baseline_spacing_xyz": original_spacing, "refinement": scaling,
          "profile": profile, "duration_is_acceptance_evidence": False,
          "background_filter_reference_dt_preserved": result.get("filter_reference_dt"),
          "adcf_note": "ADCF remains configured per RK projection; background filter time scaling does not rescale ADCF. Refined dt changes its application cadence."}
    if spec.get("ib_distribution_flag", 105) != 3:
        result["resource_planning"]["explicit_numerical_changes_from_baseline"] = {
            "ib_distribution_flag": {"baseline": spec.get("ib_distribution_flag", 105), "refined": 3,
                "reason": "Compact kernel selected explicitly for the distributed sparse-root path; comparisons to the old kernel are not a grid-only study."}}
    return result


@lru_cache(maxsize=16)
def _measured_surface(geometry_json, hs, file_geometry):
    from ..geometry3d import generate_surface, load_geometry
    geometry = json.loads(geometry_json)
    mesh = load_geometry(geometry, hs) if file_geometry else generate_surface(geometry, hs)
    return mesh.quality_report()


@lru_cache(maxsize=8)
def _measured_bodies(bodies_json):
    from .bodies import build_bodies_mesh
    return build_bodies_mesh(json.loads(bodies_json)).quality_report()


def _surface_estimate(spec, h, assumptions, measure=False, *, grid_shape=None):
    geometry = spec.get("geometry", {})
    bodies = spec.get("bodies")
    hs = float(spec.get("surface_edge", 1.15 * h))
    if not math.isfinite(hs) or hs <= 0:
        raise ValueError("surface_edge must be positive and finite")
    if bodies is not None and not measure:
        return {"available": False, "reason": "A multi-body surface requires measure_surface=True with its sources available."}
    if bodies is None and not isinstance(geometry, dict) and not measure:
        return {"available": False, "reason": "File geometry requires measured surface_marker_count/surface_area or measure_surface=True with its source available."}
    kind = "multi_body" if bodies is not None else (geometry.get("type", geometry.get("kind")) if isinstance(geometry, dict) else "file")
    measured = None
    if bodies is not None:
        # Every body meshed exactly as the run does (its own edge and placement), then summed.
        measured = deepcopy(_measured_bodies(json.dumps({"bodies": bodies, "surface_edge": hs}, sort_keys=True)))
        markers = measured.get("quadrature_points",measured["vertices"])
        area = measured.get("quadrature_area",measured["surface_area"])
    elif measure:
        measured = deepcopy(_measured_surface(json.dumps(geometry, sort_keys=True), hs, not isinstance(geometry, dict)))
        markers, area = measured["vertices"], measured["surface_area"]
    elif kind == "sphere":
        radius = float(geometry.get("radius", .5))
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Sphere radius must be positive and finite")
        area = 4 * math.pi * radius ** 2
        if geometry.get("mesher", geometry.get("sampling")) in ("fibonacci", "spherical_fibonacci"):
            markers = max(12, round(area / (math.sqrt(3) * hs * hs / 2)))
        else:
            # Upper envelope of discrete icosahedral refinement levels.
            markers = math.ceil(4 * area / (math.sqrt(3) * hs * hs / 2))
    elif kind in ("car", "simplified_car"):
        length, width, height = [float(geometry.get(k, d)) for k, d in (("length", 2.8), ("width", 1.2), ("height", 1.))]
        if min(length, width, height) <= 0 or not all(math.isfinite(x) for x in (length, width, height)):
            raise ValueError("Car dimensions must be positive and finite")
        profile = [(-.5 * length, -.5 * height), (.5 * length, -.5 * height), (.5 * length, -.02 * height),
                   (.29 * length, .04 * height), (.14 * length, .5 * height), (-.16 * length, .5 * height),
                   (-.29 * length, .03 * height), (-.5 * length, -.02 * height)]
        pairs = list(zip(profile, profile[1:] + profile[:1]))
        side = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in pairs)) / 2
        perimeter = sum(math.dist(a, b) for a, b in pairs)
        area = 2 * side + width * perimeter
        markers = math.ceil(1.1 * area / (math.sqrt(3) * hs * hs / 2))
    elif kind == "rotor":
        blades = int(geometry.get("blades", geometry.get("n_blades", geometry.get("B", 3))))
        radius = float(geometry.get("radius", geometry.get("tip_radius", 1.)))
        span = radius - float(geometry.get("root_radius", .22))
        chord = float(geometry.get("chord", .25))
        tip = float(geometry.get("tip_chord", chord))
        if blades < 1 or min(radius, span, chord, tip) <= 0 or not all(math.isfinite(x) for x in (radius, span, chord, tip)):
            raise ValueError("Invalid rotor dimensions")
        area = blades * span * (chord + tip) / 2
        perimeter = blades * (2 * span + chord + tip)
        markers = math.ceil(area / (math.sqrt(3) * hs * hs / 2) + perimeter / (2 * hs) + blades)
    else:
        return {"available": False, "reason": "Unknown analytic geometry; supply a measured marker count and area."}
    support = {2: 1., 3: 1.5, 4: 2., 5: 2., 105: 2.5}.get(spec.get("ib_distribution_flag", 105))
    if support is None:
        raise ValueError("Unsupported delta kernel for surface planning")
    stencil = math.ceil(2 * support) ** 3
    nnz_i = markers * stencil
    active = math.ceil(1.35 * 2 * support * area / h ** 2)
    neighbors = max(1, math.ceil(1.3 * math.pi * (2 * support * h / hs) ** 2))
    nnz_g = min(markers ** 2, markers * neighbors)
    nnz_lu = min(markers ** 2 + markers, math.ceil(assumptions.sparse_lu_fill_ratio * nnz_g))
    scalar, index = assumptions.scalar_bytes, assumptions.sparse_index_bytes
    csr_i = (scalar + index) * nnz_i + index * (markers + 1)
    csr_it = (scalar + index) * nnz_i + index * (active + 1)
    gram = (scalar + index) * nnz_g + index * (markers + 1)
    factor = (scalar + index) * nnz_lu + 2 * index * (markers + 1)
    moving = any(float(value) != 0 for value in spec.get("omega", [0, 0, 0])) or any(
        float(value) != 0 for body in bodies or () for value in body.get("omega", [0, 0, 0]))
    poses = 2 if moving else 1
    replicated_host = poses * (csr_i + csr_it + 4 * scalar * active + 8 * scalar * markers)
    root_host = replicated_host + poses * (gram + math.ceil(assumptions.root_factor_workspace_multiplier * factor) + 12 * scalar * markers + 4 * scalar * active)
    result = {"available": True, "marker_count": markers, "surface_area": area,
            "marker_count_source": "actual generated mesh" if measured else "analytic sizing estimate; rim/curvature details approximate",
            "mesh_quality": measured, "surface_edge": hs, "surface_edge_over_h": hs / h,
            "active_cells_estimate": active, "interpolation_nnz_upper_stencil_estimate": nnz_i,
            "gram_nnz_estimate": nnz_g, "sparse_lu_factor_nnz_envelope": nnz_lu,
            "pose_cache_entries": poses, "replicated_compact_geometry_host_bytes_per_rank": replicated_host,
            "root_host_peak_envelope_bytes": root_host,
            "device_compact_buffer_bytes_per_rank_envelope": 8 * scalar * active + 8 * scalar * markers,
            "compact_flow_gather_bytes_per_projection": 4 * scalar * active,
            "point_impulse_broadcast_bytes_per_rank_projection": 3 * scalar * markers,
            "compact_exchange_peak_bytes_estimate": scalar * (8 * active + 3 * markers),
            "dense_surface_matrix_allocated": False, "flow_communication": "compact_active_support_only",
            "dense_marker_matrix_bytes_not_allocated": scalar * markers ** 2,
            "note": "Root-only sparse LU/PCG is not divided by GPU count. Fill/workspace are estimates; root CPU memory and moving-geometry rebuild time must be measured. No dense marker-squared Gram is required by distributed IB."}
    if spec.get('ib_wall_model') is not None:
        # Whole-surface upper estimates per rank until a measured slab support
        # distribution is available. The wall law samples on its own stencil
        # and spreads on a second stencil, one pair per cached pose.
        caches = poses * (csr_i + csr_it + 2*(3*8 + 3*scalar)*active
                          + (2*8 + 7*scalar)*markers)
        scratch = scalar * (32*markers + 24*active)
        result['wall_model_cached_stencils_and_pose_bytes'] = caches
        result['wall_model_scratch_bytes_per_rank_envelope'] = scratch
        result['device_compact_buffer_bytes_per_rank_envelope'] += caches + scratch
    use_gpu_normals = (spec.get('ib_gpu_projection') and
                       (spec.get('ib_wall_model') is not None or not spec['config'].get('ns_flag')))
    if use_gpu_normals:
        from .ib_stencil_gpu import BITMAP_BUDGET
        # Packed occupancy and its prefix, plus one conservative full-size scan workspace.
        bitmap = BITMAP_BUDGET if grid_shape is None else min(BITMAP_BUDGET, 8*((math.prod(grid_shape)+31)//32)+4)
        result['pose_bitmap_scan_bytes_per_rank_envelope'] = 2 * bitmap
        result['device_compact_buffer_bytes_per_rank_envelope'] += 2 * bitmap
    if spec.get('ib_linear_solver') == 'root_gpu':
        dense_limit = spec.get('ib_root_gpu_dense_limit', 2048)
        block_size = spec.get('ib_root_gpu_block_size', 256)
        block_limit = spec.get('ib_root_gpu_max_block_bytes', 512 * MIB)
        graph = spec.get('ib_root_gpu_graph_batch_size', 0)
        coalesced = spec.get('ib_root_gpu_coalesced_blocks', False)
        for key, value, minimum in (('dense_limit', dense_limit, 0), ('block_size', block_size, 1),
                                     ('max_block_bytes', block_limit, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError('Invalid root_gpu ' + key)
        if type(graph) is not int or graph not in (0, 8):
            raise ValueError('root_gpu graph_batch_size must be0 or8')
        if type(coalesced) is not bool or (coalesced and graph != 8):
            raise ValueError('root_gpu coalesced_blocks requires a boolean and graph_batch_size8')
        dense = markers <= dense_limit
        if graph and (dense or not spec['config'].get('ns_flag') or spec.get('ib_wall_model') is not None):
            raise ValueError('root_gpu graph8 requires large exact NS strategy')
        if spec.get('ib_density_mode', 'exact') != 'exact':
            raise ValueError('root_gpu planning requires exact density')
        matrix_bytes = scalar * markers ** 2 if dense else 0
        bs = min(block_size, markers)
        block_bytes = math.ceil(markers / bs) * bs * bs * scalar if not dense else 0
        mirror_bytes = block_bytes if coalesced else 0
        # Two poses remain cached for moving SSPRK. Six dense matrices per
        # pose conservatively cover normal-dot, Gram, Cholesky and workspace;
        # the implementation materializes sparse I/IT, never dense I.T.
        # Large mode retains block inverses; four block arrays cover setup.
        dense_workspace = poses * 6 * matrix_bytes
        block_workspace = poses * (4 * block_bytes + mirror_bytes)
        scratch_vectors = poses * scalar * (24 * markers + 8 * active)
        gram_workspace = 0
        if spec.get('ib_gpu_projection') and not dense:
            from .ib_gpu_kernels import GRAM_WORKSPACE_BYTES, GRAM_ROW_NEIGHBORS
            gram_workspace = min(GRAM_WORKSPACE_BYTES, markers * (12 * GRAM_ROW_NEIGHBORS + 4))
        # A per-body root can fall below the dense threshold even for a large assembly.
        group_dense = poses * 6 * scalar * min(markers, dense_limit)**2 if spec.get('ib_root') == 'per_body' else 0
        normal_workspace = 0
        if use_gpu_normals and not dense:
            from .ib_normal_gpu import NORMAL_MATRIX_BUDGET
            ptr_bytes = 4*(markers+1)
            couplings = markers * min(markers, GRAM_ROW_NEIGHBORS)
            normal_workspace = poses * min(NORMAL_MATRIX_BUDGET, ptr_bytes + 12*couplings) + ptr_bytes
        setup_workspace = max(group_dense, dense_workspace + block_workspace + gram_workspace + normal_workspace)
        root_gpu_peak = poses * (csr_i + csr_it) + setup_workspace + scratch_vectors
        result.update(root_gpu_strategy='small_dense' if dense else 'spatial_block_pcg',
                      root_gpu_dense_limit=dense_limit, root_gpu_block_size=block_size,
                      root_gpu_max_block_bytes=block_limit, root_gpu_graph_batch_size=graph,
                      root_gpu_coalesced_blocks=coalesced,
                      root_gpu_block_mirror_bytes_per_pose=mirror_bytes,
                      root_gpu_block_factor_bytes_per_pose=block_bytes,
                      root_gpu_block_within_limit=block_bytes + mirror_bytes <= block_limit,
                      root_gpu_peak_envelope_bytes=root_gpu_peak,
                      root_gpu_dense_matrix_bytes_per_pose=matrix_bytes,
                      root_gpu_dense_workspace_envelope_bytes=dense_workspace,
                      root_gpu_block_workspace_envelope_bytes=block_workspace,
                      root_gpu_gram_row_workspace_bytes=gram_workspace,
                      root_gpu_normal_matrix_workspace_envelope_bytes=normal_workspace,
                      root_gpu_per_group_dense_workspace_envelope_bytes=group_dense,
                      dense_surface_matrix_allocated=dense,
                      dense_marker_matrix_bytes_not_allocated=0 if dense else scalar * markers ** 2,
                      root_host_peak_envelope_bytes=replicated_host + poses * (gram + block_bytes + 12 * scalar * markers + 4 * scalar * active),
                      note='Exact-density root GPU execution only. Strategy is chosen explicitly before solving; no numerical fallback or diagonal shift. Root device budget includes two moving poses, CSR operators, solve vectors and conservative dense/block workspace. Small dense uses a root-only marker-squared Gram; large PCG uses bounded principal blocks. Host sparse LU is not allocated. Actual warmup peaks and optional CuPy pool usage remain necessary.')
    return result


def plan_resources(spec, world_size=8, *, hardware=None, halo_width=6, calibration=None,
                   measure_surface=False, assumptions=None, frames_retained=60):
    """Return a transparent per-rank owned/padded allocation envelope."""
    a = assumptions or MemoryAssumptions()
    if isinstance(a, dict):
        a = MemoryAssumptions(**a)
    if a.scalar_bytes != 8 or a.conservative_components != 5:
        raise ValueError("This planner covers five conservative float64 fields")
    if not isinstance(frames_retained, int) or frames_retained < 0:
        raise ValueError("frames_retained must be a nonnegative integer")
    if not isinstance(world_size, int) or world_size < 1 or not isinstance(halo_width, int) or halo_width < 3:
        raise ValueError("world_size>=1 and a stencil-compatible integer halo_width>=3 required")
    from .config import CaseConfig3D
    values=dict(spec['config'])
    values.setdefault('backend','torch')
    configuration=CaseConfig3D.from_dict(values)
    if configuration.wall_refinement is not None:
        from .mesh import is_wall_mesh,wall_config,case_wall_config
        if not is_wall_mesh(configuration.mesh):
            option=json.loads(configuration.wall_refinement)
            if all(axis in option.get("regions",{}) for axis in option["axes"]):
                configuration=wall_config(configuration)
            else:
                from .bodies import build_case_mesh
                configuration=case_wall_config(configuration,build_case_mesh(spec),spec)
    cfg=asdict(configuration)
    prefetch = spec.get('ib_geometry_prefetch', False)
    coalesced = spec.get('ib_root_gpu_coalesced_blocks', False)
    if type(prefetch) is not bool or type(coalesced) is not bool:
        raise ValueError('ib_geometry_prefetch and ib_root_gpu_coalesced_blocks must be booleans')
    if coalesced and (spec.get('ib_linear_solver') != 'root_gpu' or
                      spec.get('ib_root_gpu_graph_batch_size', 0) != 8 or cfg['ns_flag'] != 1):
        raise ValueError('Coalesced block layout requires the root_gpu NS graph8 strategy')
    execution_options = {
        'revision': 'gpu-code-schedule-20261102-v1',
        'overlap_halo': configuration.overlap_halo,
        'streamed_energy_rhs': configuration.streamed_energy_rhs,
        'ib_geometry_prefetch': prefetch,
        'ib_root_gpu_coalesced_blocks': coalesced,
        'GPU_qualification_performed_for_this_revision': False,
        'energy_shared_scalar_outputs': (18 if configuration.streamed_energy_rhs else 36)
            if cfg['ns_flag'] == 1 and cfg['viscous_scheme'] == 'energy_stable' else None,
        'streamed_one_direction_flux_scalar_outputs': 10 if configuration.streamed_energy_rhs else None,
        'peak_envelope_discounted_for_optimizations': False,
        'scope': 'Code-level schedules only. Historical memory headroom/allocator multipliers remain unchanged; future GPU warmup, output and communication validation are required.'}
    # Later schedules enter the fingerprint only when enabled, so calibrations
    # of configurations that do not use them keep their historical fingerprint.
    for name in ('persistent_rk_buffers', 'compact_pml_aux', 'fused_energy_kernels'):
        if getattr(configuration, name):
            execution_options[name] = True
    from .pml import pml_enabled,side_axis,transported_axes
    pml=pml_enabled(configuration)
    z_transport=pml and 2 in transported_axes(configuration)
    if pml:
        for n,name in zip((configuration.nx,configuration.ny,configuration.nz),('x','y','z')):
            if name not in configuration.periodic_axes and (configuration.absorbing_cells<4 or 2*configuration.absorbing_cells>=n):
                raise ValueError('A PML needs >=4 cells and a nonempty physical interior')
    if cfg.get("ns_flag", 0) not in (0, 1):
        raise ValueError("ns_flag must be 0 or 1")
    dims = [cfg[key] for key in ("nx", "ny", "nz")]
    if any(not isinstance(n, int) or n < 8 for n in dims):
        raise ValueError("nx,ny,nz must be integers >=8")
    nx, ny, nz = dims
    lengths = [float(cfg[k]) for k in ("length_x", "length_y", "length_z")]
    if any(not math.isfinite(x) or x <= 0 for x in lengths):
        raise ValueError("Domain lengths must be positive and finite")
    if cfg.get("ns_flag", 0) and halo_width < 6:
        raise ValueError("Current NS cross/composed first derivatives require six q halo cells")
    owned_base, remainder = divmod(nz, world_size)
    planes = spec.get("z_slab_planes")
    if planes is not None:
        # Explicit execution decomposition (distributed_harness z_slab_planes): plan each slab.
        planes = [int(p) for p in planes]
        if configuration.wall_refinement is not None and all(p>0 for p in planes):
            from .mesh import refined_slab_counts
            planes=refined_slab_counts(configuration,planes)
        if len(planes) != world_size or sum(planes) != nz:
            raise ValueError("z_slab_planes must list one plane count per rank summing to nz")
    if (min(planes) if planes is not None else owned_base) < halo_width:
        raise ValueError("Each rank must own at least halo_width z layers; this runner does not use multihop thin-slab halos")
    spacing = [lengths[i] / dims[i] for i in range(3)]
    h = min(spacing)
    if configuration.wall_refinement is not None:
        from .mesh import wall_ib_spacing
        h=min(wall_ib_spacing(configuration))
    surface = _surface_estimate(spec, h, a, measure=measure_surface, grid_shape=dims)
    if hardware is None:
        hardware = {"source": "unmeasured planning default; replace using query_gpu_inventory", "gpus": [
            {"index": i, "name": "B200 planning capacity", "total_bytes": 183359 * MIB, "free_bytes": None} for i in range(world_size)]}
    devices = hardware.get("gpus", [])
    if len(devices) < world_size:
        raise ValueError("Hardware inventory has fewer devices than requested local ranks")
    factor = float((calibration or {}).get("tensor_multiplier", 1.))
    extra = int((calibration or {}).get("workspace_reserve_bytes", a.workspace_reserve_bytes))
    if factor < 1 or not math.isfinite(factor) or extra < a.workspace_reserve_bytes:
        raise ValueError("Calibration must not reduce the initial planning envelope")
    padded_components = {"q_halo_work": a.padded_q_fields, "directional_fluxes": a.padded_flux_fields,
                         "primitive_fields": a.padded_primitive_fields, "rhs": a.padded_rhs_fields,
                         "viscous_gradient_stress_heat": a.padded_viscous_fields if cfg.get("ns_flag") else 0,
                         "filter_scratch": a.padded_filter_fields if cfg.get("dc_filter_enabled") else (10 if cfg.get("filter_sigma", 0) else 0),
                         "other_compiled_temporaries": a.padded_other_fields}
    if pml:
        padded_components.update(pml_directional_temporaries=a.padded_pml_temporary_fields,
                                 pml_viscosity_mask=1)
    energy_liveness=None
    if cfg.get('ns_flag') and cfg['viscous_scheme']=='energy_stable':
        concurrent_directions=1 if cfg['compile_rhs'] else 3
        padded_components['viscous_gradient_stress_heat']+=15
        padded_components.update(energy_stable_hypergradients=concurrent_directions*15,
                                 energy_stable_packed_directional_fluxes=concurrent_directions*5)
        energy_liveness={'execution':'compiled_serial_directions' if cfg['compile_rhs'] else 'eager_conservative_three_directions',
            'extra_padded_scalars':15+concurrent_directions*20,
            'separate_viscous_flux_scalars':15,'hypergradient_scalars':concurrent_directions*15,
            'packed_directional_flux_scalars':concurrent_directions*5,
            'basis':'Compiled energy/PML evaluators call finish(..., gradient(fields), ...) one direction at a time. With no autograd, the15-field gradient argument dies when finish returns; directional outputs are owned-state buffers already budgeted separately. Eager named gradients may overlap on reassignment, so its previous75-scalar envelope is retained.',
            'base_fields_auxiliary_buffers_allocator_and_headroom_unchanged':True,
            'measured_warmup_still_required':True}
    # The historical inventory above is intentionally unchanged. Only the
    # explicit compiled low-storage driver has reviewed non-overlapping
    # phases. Eager updates/other operators retain the old summed envelope.
    phase_selected=bool(configuration.low_memory_rk and cfg['backend']=='torch' and
                        cfg['compile_rhs'] and cfg['ns_flag'] and
                        cfg['viscous_scheme']=='energy_stable' and pml)
    phase_model=None
    if phase_selected:
        phase_model={'schema':'pycartcaas.compiled-low-memory-rk-phases.v1',
            'selected':True,'arithmetic_and_dtype':'Original projected SSPRK3, FP64; no lower precision or changed forcing.',
            'phases':{
                'coupled_rhs':{'owned_scalar_fields':85,'padded_scalar_fields':90},
                'fused_stage_update':{'owned_scalar_fields':80,'padded_scalar_fields':6},
                'projection_ADCF_validation':{'owned_scalar_fields':45,'padded_scalar_fields':40},
                'background_filter_and_blend':{'owned_scalar_fields':50,'padded_scalar_fields':40}},
            'rhs_owned_basis':{'rollback_and_current_q_aux':40,'q_directional_accumulator_transients':15,'auxiliary_direction_list_and_stack':30},
            'rhs_padded_basis':{'inviscid_viscous_hyperfields_mu_prepare_outputs':36,'single_axis_high_differences':15,'halo_mask_kernel_workspace_reserve':39},
            'requirements':['low_memory_rk=True','torch backend, compile_rhs=True, energy_stable NS and active nonlinear PML',
                'Original rollback tensors are read-only; dead stage states and old RHS are released before subsequent RHS.',
                'Pointwise RK and filter blend are compiled; no eager full-state expression temporaries.',
                'CUDA graphs/persistent input pools disabled for compiled flow/RK; allocation peaks and reserved bytes must be measured.'],
            'interpretation':'Peak is the maximum phase, not the sum of mutually exclusive phases. Communication, compact surface solvers, axes and profiles are added outside that maximum. Existing allocator multiplier, workspace and25%headroom are retained.',
            'allocator_advice':{'PYTORCH_ALLOC_CONF':'expandable_segments:True',
                'CUDA_graphs':'Disable in actual compiler settings; environment text alone is not proof.',
                'acceptance':'Actual allocated AND reserved peaks, including warmup/output, must fit unchanged device budget.'},
            'scope':'Conservative reviewed allocation model, not a proof of compiled allocator peak or OOM immunity.'}
        energy_liveness=dict(energy_liveness,low_memory_phase_model_replaces_historical_state_sum=True,
            base_fields_auxiliary_buffers_allocator_and_headroom_unchanged=False,
            original_allocator_and_headroom_unchanged=True)
    # Persistent-register schedule (persistent_rk_buffers + streamed operator):
    # owned conservative registers q0/stage/RHS, two auxiliary registers (the
    # auxiliary RHS is consumed by its fused stage update), optionally stored
    # only on the PML layers. Counts are the measured liveness of
    # output/three_dimensional/memory_optimization_20261102 plus reserve.
    persistent_selected=bool(phase_selected and configuration.persistent_rk_buffers and
                             configuration.streamed_energy_rhs)
    if persistent_selected:
        fused=bool(getattr(configuration,'fused_energy_kernels',False))
        rhs_padded=(36 if fused else 90)
        phase_model={'schema':'pycartcaas.compiled-persistent-rk-phases.v1',
            'selected':True,'arithmetic_and_dtype':'Original projected SSPRK3, FP64; same stage expressions on persistent registers.',
            'phases':{
                'coupled_rhs':{'owned_scalar_fields':15,'auxiliary_registers':2,'padded_scalar_fields':rhs_padded},
                'fused_stage_update':{'owned_scalar_fields':15,'auxiliary_registers':2,'padded_scalar_fields':6},
                'projection_ADCF_validation':{'owned_scalar_fields':20,'auxiliary_registers':2,'padded_scalar_fields':20},
                'background_filter_and_blend':{'owned_scalar_fields':25,'auxiliary_registers':2,'padded_scalar_fields':20}},
            'rhs_owned_basis':{'rollback_q0':5,'fresh_stage_register':5,'persistent_conservative_rhs':5,
                               'auxiliary_registers':'rollback aux0 + stage register; no auxiliary RHS buffer'},
            'rhs_padded_basis':({'halo_q':5,'shared_streamed_fields_measured':27,'reserve':4} if fused else
                {'halo_q':5,'shared_streamed_fields':18,'one_direction_flux_pair':10,'high_differences_and_realized_deltas':30,
                 'finish_derivative_and_hyper_temporaries':21,'reserve':6}),
            'compact_pml_aux':bool(configuration.compact_pml_aux),
            'fused_energy_kernels':fused,
            'filter_phase_basis':{'ADCF':'halo 5 + one padded pass in/out 10 + sensor temporaries; owned DC output 5',
                                  'background_filter':'halo 5 + one padded pass in/out 10 + temporaries; owned filtered 5 + blend 5'},
            'measurement':'Proxy 512x384x176 slab (B200): peak 65.7 owned-field equivalents with fused kernels, 121.2 without (both incl. compact aux).',
            'requirements':['low_memory_rk, persistent_rk_buffers and streamed_energy_rhs; torch compile_rhs',
                'Measured allocated/reserved peaks on the target GPU remain mandatory (calibration).'],
            'interpretation':'Peak is the maximum phase. Auxiliary registers are 15 FP64 values per cell (dense) or the exact per-rank layer-box size (compact_pml_aux). Allocator multiplier, workspace and 25% headroom are unchanged.',
            'scope':'Reviewed allocation model of the persistent schedule, calibrated by measurement; not a proof of OOM immunity.'}
    per_rank, start = [], 0
    periodic_z = "z" in cfg.get("periodic_axes", [])
    for rank in range(world_size):
        owned = planes[rank] if planes is not None else owned_base + (rank < remainder)
        cells, padded = nx * ny * owned, nx * ny * (owned + 2 * halo_width)
        owned_q = cells * 5 * a.scalar_bytes
        owned_work = cells * 5 * (a.owned_state_buffers - 1) * a.scalar_bytes
        pad_bytes = {key: count * padded * a.scalar_bytes for key, count in padded_components.items()}
        sponge = cells * a.owned_sponge_fields * a.scalar_bytes if cfg['boundary_condition']=='sponge' else 0
        auxiliary=cells*15*a.scalar_bytes if pml else 0
        if pml and configuration.compact_pml_aux:
            from .pml_compact import plan_boxes
            auxiliary=plan_boxes(configuration,(5,owned,ny,nx),z_start=start)[1]*a.scalar_bytes
        auxiliary_work=auxiliary*(a.owned_pml_state_buffers-1)
        profile_bytes=(nx+ny+owned+2*halo_width)*a.scalar_bytes if pml else 0
        device_surface = surface.get("device_compact_buffer_bytes_per_rank_envelope", 0)
        # Automatic or per-body roots are chosen later from the swept bands.
        # Reserve the full envelope on each candidate rank.
        ib_root = spec.get('ib_root', 0)
        charged = ib_root in ('auto', 'per_body') or (not isinstance(ib_root, bool) and ib_root == rank)
        root_gpu_surface = surface.get('root_gpu_peak_envelope_bytes', 0) if charged else 0
        neighbors = 0 if world_size == 1 else (2 if periodic_z else int(rank > 0) + int(rank < world_size - 1))
        face = halo_width * nx * ny * 5 * a.scalar_bytes
        halo_staging = 2 * neighbors * face
        strip_plane = configuration.absorbing_cells*(ny if side_axis(configuration)==0 else nx) if z_transport else 0
        auxiliary_send = neighbors*2*strip_plane*halo_width*5*a.scalar_bytes
        axes_bytes = sum(dims) * a.scalar_bytes
        legacy_tensor = owned_q + owned_work + auxiliary + auxiliary_work + profile_bytes + sum(pad_bytes.values()) + sponge + device_surface + root_gpu_surface + halo_staging + axes_bytes
        phase_bytes=None
        components={"conservative_q": owned_q, "rk_and_owned_work_states": owned_work,
                 "owned_sponge": sponge, "halo_send_receive_staging": halo_staging,
                 "owned_pml_auxiliary":auxiliary,"pml_rk_and_owned_work_states":auxiliary_work,
                 "pml_broadcast_1d_profiles":profile_bytes,
                 "replicated_1d_axes": axes_bytes, "compact_surface_device_buffers_envelope": device_surface,
                 "root_gpu_surface_solver_envelope": root_gpu_surface,
                 **{f"padded_{key}": value for key, value in pad_bytes.items()}}
        tensor=legacy_tensor
        if phase_model is not None:
            phase_bytes={name:dict(**counts,owned_bytes=counts['owned_scalar_fields']*cells*a.scalar_bytes,
                           padded_bytes=counts['padded_scalar_fields']*padded*a.scalar_bytes,
                           auxiliary_bytes=counts.get('auxiliary_registers',0)*auxiliary,
                           total_bytes=(counts['owned_scalar_fields']*cells+counts['padded_scalar_fields']*padded)*a.scalar_bytes
                                       +counts.get('auxiliary_registers',0)*auxiliary)
                         for name,counts in phase_model['phases'].items()}
            maximum_phase=max(item['total_bytes']for item in phase_bytes.values())
            components={'conservative_q':owned_q,'owned_pml_auxiliary':auxiliary,
                'low_memory_phase_work_and_padded_peak':maximum_phase-owned_q-auxiliary,
                'halo_send_receive_staging':halo_staging,'pml_broadcast_1d_profiles':profile_bytes,
                'replicated_1d_axes':axes_bytes,'compact_surface_device_buffers_envelope':device_surface,
                'root_gpu_surface_solver_envelope':root_gpu_surface}
            tensor=sum(components.values())
        if strip_plane:
            # Two strip corrections survive the base RHS. One padded strip and its send/receive buffers are live at a time.
            strip_work=(4*owned+2*halo_width+2*neighbors*halo_width)*strip_plane*5*a.scalar_bytes
            components['pml_tangential_strip_work']=strip_work
            tensor+=strip_work
        if configuration.overlap_halo:
            # Extra owned XY/interior/edge outputs: retain a conservative
            # allowance rather than claiming an unmeasured lower CUDA peak.
            overlap_scratch = 3 * owned_q
            components['overlapped_filter_extra_owned_allowance'] = overlap_scratch
            tensor += overlap_scratch
        peak = math.ceil(tensor * a.allocator_multiplier * factor) + max(extra, a.workspace_reserve_bytes)
        device = devices[rank]
        total = int(device["total_bytes"])
        free = device.get("free_bytes")
        if total <= 0 or (free is not None and not 0 <= int(free) <= total):
            raise ValueError("Device memory must satisfy 0<=free<=total and total>0")
        usable_free = int(free) if free is not None else total
        budget = max(0, min(math.floor(total * (1 - a.device_headroom_fraction)), usable_free - a.device_fixed_reserve_bytes))
        per_rank.append({"rank": rank, "gpu_index": device.get("index", rank),
            "owned_z_start": start, "owned_z_stop": start + owned, "owned_z_layers": owned,
            "padded_z_layers": owned + 2 * halo_width, "owned_cells": cells, "padded_cells": padded,
            "ghost_fraction_of_padded": 2 * halo_width / (owned + 2 * halo_width),
            "ghost_cells_over_owned": 2 * halo_width / owned,
            "components_bytes":components,
            "low_memory_phase_bounds_bytes":phase_bytes,
            "historical_summed_tensor_envelope_bytes":legacy_tensor if phase_selected else None,
            "model_tensor_bytes": tensor, "estimated_peak_device_bytes": peak,
            "total_device_bytes": total, "observed_free_device_bytes": free, "budget_bytes": budget,
            "estimated_within_budget": peak <= budget,
            "estimated_budget_remaining_bytes": budget - peak,
            "halo_send_bytes_per_exchange": neighbors * face,
            "pml_auxiliary_send_bytes_per_rhs":auxiliary_send,
            "halo_send_plus_receive_bytes_per_exchange": 2 * neighbors * face,
            "owned_checkpoint_q_bytes": owned_q,
            "owned_checkpoint_pml_auxiliary_bytes":auxiliary,
            "checkpoint_host_scratch_bytes_envelope":a.output_host_state_buffers*min(64*MIB,owned_q),
            "replicated_compact_geometry_host_bytes": surface.get("replicated_compact_geometry_host_bytes_per_rank", 0),
            "geometry_prefetch_extra_host_bytes_envelope":
                surface.get("replicated_compact_geometry_host_bytes_per_rank", 0) if prefetch else 0})
        start += owned
    fingerprint = hashlib.sha256(json.dumps({"ns_flag": cfg.get("ns_flag"), "viscous_scheme": cfg.get("viscous_scheme"),
        "dc_filter_enabled": cfg.get("dc_filter_enabled"), "compile_rhs": cfg.get("compile_rhs"),
        "boundary_condition":cfg['boundary_condition'],"pml_enabled":pml,
        "pml_cells":configuration.absorbing_cells,"pml_formulation":configuration.pml_formulation,
        "pml_sigma_max":configuration.pml_sigma_max,"pml_exponent":configuration.pml_exponent,
        "halo_width": halo_width, "assumptions": asdict(a),
        "planner_model_revision":"energy-liveness-v2","padded_scalar_field_counts":padded_components,
        "execution_options":execution_options}, sort_keys=True).encode()).hexdigest()
    if phase_selected:
        fingerprint=hashlib.sha256(json.dumps({'historical_inventory_fingerprint':fingerprint,
            'active_phase_model':phase_model},sort_keys=True).encode()).hexdigest()
    if spec.get('ib_linear_solver') == 'root_gpu':
        fingerprint = hashlib.sha256(json.dumps({'base_execution_fingerprint': fingerprint,
            'surface_solver': {key: surface.get(key) for key in ('root_gpu_strategy', 'root_gpu_dense_limit',
                'root_gpu_block_size', 'root_gpu_graph_batch_size', 'marker_count', 'pose_cache_entries')},
            'root_gpu_peak_envelope_bytes': surface.get('root_gpu_peak_envelope_bytes')}, sort_keys=True).encode()).hexdigest()
    global_q = 5 * math.prod(dims) * a.scalar_bytes
    global_auxiliary=15*math.prod(dims)*a.scalar_bytes if pml else 0
    slice_bytes = nx * ny * a.slice_fields * a.scalar_bytes
    blocked = [f"rank {r['rank']}: estimated peak {r['estimated_peak_device_bytes']} bytes exceeds budget {r['budget_bytes']} bytes"
               for r in per_rank if not r["estimated_within_budget"]]
    if calibration is not None and calibration.get('reference_execution_fingerprint') != fingerprint:
        blocked.append('Calibration execution fingerprint differs from this code schedule; historical CUDA peaks do not qualify the new execution layout.')
    if not surface.get("available"):
        blocked.append("Surface coupling memory is unavailable; measure the supplied surface before launch.")
    if surface.get('root_gpu_block_within_limit') is False:
        blocked.append('Root GPU principal-block storage exceeds ib_root_gpu_max_block_bytes.')
    if surface.get('root_gpu_dense_matrix_bytes_per_pose', 0) > 512 * MIB:
        blocked.append('Root exact CUDA dense Gram exceeds its512MiB implementation limit; select explicit sparse strategy.')
    return {"schema": "pycartcaas.core3d.resource-plan.v1", "case": spec.get("case"),
            "scope": "planning envelope, not an exact peak or scalability prediction; validate after warmup and checkpoint output",
            "world_size": world_size, "partition_axis": "z", "halo_width": halo_width,
            "global_shape_xyz": dims, "spacing_xyz": spacing, "global_cells": math.prod(dims),
            "boundary_condition":cfg['boundary_condition'],"pml_auxiliary_enabled":pml,
            "pml_auxiliary_halo_exchange":world_size>1 and z_transport,
            "cells_per_reference_length_xyz": [cfg.get("reference_length", 1.) / x for x in spacing],
            "assumptions": asdict(a), "padded_scalar_field_counts": padded_components,
            "padded_counts_interpretation":('Historical per-operation inventory, not summed in selected low-memory phase model.' if phase_selected else 'Historical simultaneous-allocation envelope.'),
            "low_memory_rk_requested":configuration.low_memory_rk,
            "low_memory_phase_model":phase_model,
            "execution_optimizations":execution_options,
            "energy_stable_liveness":energy_liveness,
            "execution_fingerprint": fingerprint, "calibration": calibration,
            "hardware": hardware, "per_rank": per_rank,
            "all_estimated_within_budget": all(r["estimated_within_budget"] for r in per_rank),
            "eligible_to_launch": not blocked, "launch_block_reasons": blocked,
            "launch_gate_note": "Refuse allocation if false. A true planning gate still requires measured warmup/output peaks and is not an OOM guarantee.",
            "calibration_execution_matches": (calibration is None or calibration.get("reference_execution_fingerprint") == fingerprint),
            "maximum_estimated_peak_device_bytes": max(r["estimated_peak_device_bytes"] for r in per_rank),
            "owned_load_max_over_mean": max(r["owned_cells"] for r in per_rank) / (math.prod(dims) / world_size),
            "surface": surface,
            "outputs": {"global_q_bytes_per_checkpoint_uncompressed": global_q,
                        "global_pml_auxiliary_bytes_per_checkpoint_uncompressed":global_auxiliary,
                        "global_restart_state_bytes_uncompressed":global_q+global_auxiliary,
                        "checkpoint_auxiliary_layout":"separate direction groups; five FP64 fields per bounded chunk" if pml else None,
                        "largest_owned_q_checkpoint_bytes": max(r["owned_checkpoint_q_bytes"] for r in per_rank),
                        "root_full_field_gather_bytes_if_explicitly_requested": global_q,
                        "default_full_field_gather": False, "slice_axis": "z", "slice_fields": a.slice_fields,
                        "slice_uncompressed_bytes_per_frame": slice_bytes,
                        "retained_frames": frames_retained, "slice_bytes_all_retained_frames": frames_retained * slice_bytes,
                        "compression_ratio_assumed": 1., "note": "Disk/host estimates before compression; MP4/GIF size is content/encoder dependent. Sharded checkpoints avoid root full-field gathers."},
            "notes": ["Base padded flux/viscous fields plus conservative/RK states are initial envelopes, not exact simultaneous liveness.",
                      ("Explicit compiled low_memory_rk uses reviewed phase maxima with85 owned and90 padded scalar fields at coupled RHS. Historical six-q/eight-Au buffer constants and inventories are retained for comparison, not summed into this phase bound. Auxiliaries remain15 owned FP64 fields with no halos."
                       if phase_selected else "Active nonlinear PML adds15 owned FP64 auxiliaries with eight total state/RK/RHS buffers, directional padded temporaries and one viscosity mask. Auxiliaries have no halos or inter-rank transfers."),
                      ("Compiled low-memory RK releases dead stages; flow/RK CUDA graph pools must be disabled. Expandable segments may reduce reserved-memory fragmentation, but actual allocated and reserved warmup/output peaks must still meet the unchanged budget."
                       if phase_selected else "Energy-stable viscosity adds35 padded scalars for compiled serial directional kernels:15 separate viscous fluxes,15 one-axis hypergradients and5 packed fields. Eager execution retains the previous75-scalar three-direction envelope. All base fields, eight auxiliary buffers, allocator reserve and headroom remain; measured warmup is mandatory."),
                      "Budget=min(75% total VRAM, observed free VRAM minus 4 GiB) under default assumptions; estimates also include 20% allocator margin and 2 GiB workspace reserve.",
                      "Halo traffic is per exchange. Count actual RHS/ADCF/background-filter exchanges from the runner; scalar collectives and compact IB traffic are additional.",
                      ("Root GPU exact surface solver memory is charged only to rank0; moving bodies retain two exact poses. See surface.strategy/workspace estimates and measure both Torch and optional CuPy pools."
                       if spec.get('ib_linear_solver')=='root_gpu' else
                       "Root sparse surface factors are host memory and are not divided by world_size; moving bodies retain two exact poses."),
                      "No communication bandwidth or GPU speedup is assumed. More ranks reduce cells per slab and increase halo overhead.",
                      "ADCF is applied per RK projection; preserving background filter_reference_dt does not make ADCF time-step independent."]}


def calibrate_peak_model(plan, observations, *, measurement_margin=1.2):
    """Raise the model using measured allocated/reserved CUDA peaks per rank."""
    if measurement_margin < 1 or not math.isfinite(measurement_margin) or not observations:
        raise ValueError("Nonempty observations and measurement_margin>=1 required")
    ranks = {r["rank"]: r for r in plan["per_rank"]}
    ratios, gaps = [], []
    for observation in observations:
        rank = int(observation["rank"])
        if rank not in ranks:
            raise ValueError("Observation rank is outside the reference plan")
        allocated = int(observation["max_memory_allocated_bytes"])
        reserved = int(observation.get("max_memory_reserved_bytes", allocated))
        if allocated <= 0 or reserved < allocated:
            raise ValueError("Measured CUDA peaks must satisfy reserved>=allocated>0")
        ratios.append(allocated / ranks[rank]["model_tensor_bytes"])
        gaps.append(reserved - allocated)
    return {"schema": "pycartcaas.core3d.resource-calibration.v1",
            "tensor_multiplier": max(1., measurement_margin * max(ratios)),
            "workspace_reserve_bytes": max(plan["assumptions"]["workspace_reserve_bytes"], math.ceil(measurement_margin * max(gaps))),
            "reference_execution_fingerprint": plan["execution_fingerprint"],
            "reference_shape_xyz": plan["global_shape_xyz"], "reference_world_size": plan["world_size"],
            "measurement_margin": measurement_margin, "observations": observations,
            "scope": "Upward calibration only. New shapes, compilation paths, filters, checkpoint staging and surface patterns still require measured warmup validation; this is not an OOM guarantee."}


def assess_measured_peaks(plan, observations):
    ranks = {r["rank"]: r for r in plan["per_rank"]}
    checks = []
    for observation in observations:
        rank = int(observation["rank"])
        if rank not in ranks:
            raise ValueError("Observation rank is outside the plan")
        allocated = int(observation["max_memory_allocated_bytes"])
        reserved = int(observation.get("max_memory_reserved_bytes", allocated))
        if allocated < 0 or reserved < allocated:
            raise ValueError("Measured CUDA peaks must satisfy reserved>=allocated>=0")
        checks.append({"rank": rank, "observed_reserved_bytes": reserved,
                       "budget_bytes": ranks[rank]["budget_bytes"],
                       "within_budget": reserved <= ranks[rank]["budget_bytes"],
                       "within_planning_envelope": reserved <= ranks[rank]["estimated_peak_device_bytes"]})
    complete = len({c["rank"] for c in checks}) == plan["world_size"]
    status = "measured_budget_failed" if any(not c["within_budget"] for c in checks) else ("measured_budget_passed" if complete else "measured_budget_incomplete")
    return {"status": status, "all_ranks_observed": complete, "ranks": checks,
            "interpretation": "Measured peaks apply to the exercised path only; include compilation warmup and checkpoint/frame output before a long run."}


def write_recommended_configs(project, *, hardware=None, world_size=8, validation_time=5., research_time=120.):
    """Write explicit short/research refined cases and an auditable plan report.

    This operation prepares files only. It does not allocate flow states,
    start workers, or claim that a requested duration is physically mature.
    """
    project = Path(project).resolve()
    source_dir = project / "examples/three_dimensional/configs"
    destination = source_dir / "multigpu"
    destination.mkdir(parents=True, exist_ok=True)
    root = project / "output/three_dimensional"
    root.mkdir(parents=True, exist_ok=True)
    recipes = (("sphere_re800_production", "sphere_ns", 2), ("car_full", "car_ns", 2),
               ("rotor_euler_full", "rotor_euler", 2), ("rotor_euler_full", "rotor_euler", 4),
               ("rotor_ns_full", "rotor_ns", 2), ("rotor_ns_full", "rotor_ns", 4))
    records, baseline_rows = [], []
    for source_name, label, factor in recipes:
        base = json.loads((source_dir / f"{source_name}.json").read_text())
        original_h = min(base["config"][length] / base["config"][n]
                         for length, n in (("length_x", "nx"), ("length_y", "ny"), ("length_z", "nz")))
        baseline_rows.append({"case": label, "source": str((source_dir / f"{source_name}.json").relative_to(project)),
                              "baseline_spacing": original_h, "refinement": refinement_scaling(factor)})
        for profile, duration in (("validation", validation_time), ("research", research_time)):
            spec = refine_case(base, factor, end_time=duration, world_size=world_size, profile=profile)
            file = destination / f"{label}_{factor}x_{profile}.json"
            file.write_text(json.dumps(spec, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            plan = plan_resources(spec, world_size, hardware=hardware, measure_surface=True)
            plan_path = root / "multigpu_resource_plans" / f"{label}_{factor}x_{profile}.json"
            plan_path.parent.mkdir(exist_ok=True)
            plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            records.append({"case": label, "factor": factor, "profile": profile,
                "config": str(file.relative_to(project)), "plan_file": str(plan_path.relative_to(project)),
                "end_time": duration, "spacing": plan["spacing_xyz"][0],
                "global_shape_xyz": plan["global_shape_xyz"], "global_cells": plan["global_cells"],
                "cells_per_reference_length": plan["cells_per_reference_length_xyz"][0],
                "marker_count": plan["surface"]["marker_count"], "surface_edge_over_h": plan["surface"]["surface_edge_over_h"],
                "maximum_estimated_peak_device_gib": plan["maximum_estimated_peak_device_bytes"] / GIB,
                "root_host_surface_peak_mib_envelope": plan["surface"]["root_host_peak_envelope_bytes"] / MIB,
                "maximum_ghost_cells_over_owned": max(r["ghost_cells_over_owned"] for r in plan["per_rank"]),
                "eligible_to_launch": plan["eligible_to_launch"]})
    optional = refine_case(json.loads((source_dir / "rotor_ns_full.json").read_text()), 8,
                           end_time=validation_time, world_size=world_size)
    optional_plan = plan_resources(optional, world_size, hardware=hardware, measure_surface=False)
    analysis = {"schema": "pycartcaas.core3d.refined-resource-recommendations.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(), "preparation_only": True,
        "world_size": world_size, "hardware": hardware, "baselines": baseline_rows, "recommendations": records,
        "optional_deeper_rotor": {"spacing": optional_plan["spacing_xyz"][0],
            "chord_cells": optional_plan["cells_per_reference_length_xyz"][0],
            "global_cells": optional_plan["global_cells"], "scaling": refinement_scaling(8),
            "maximum_estimated_peak_device_gib": optional_plan["maximum_estimated_peak_device_bytes"] / GIB,
            "note": "Not one of the default execution configurations. Budget fit alone does not make its large step count or root moving-surface work affordable."},
        "acceptance": "Short cases verify execution/animations; t=120 research requests are not promises of shedding cycles, statistical stationarity, spatial convergence or calibrated far-field noise."}
    (root / "multigpu_resource_recommendations.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    lines = ["# 多 GPU 加密网格与资源规划", "",
        "本页由 `pycartcaas.core3d.resource_plan.write_recommended_configs` 生成；准备配置与资源估算，不启动 CFD。动画和分布式 runner 的用法见 [MULTIGPU_3D.md](MULTIGPU_3D.md)。", "",
        "## 已核实硬件与预算", ""]
    inventory = hardware.get("gpus", []) if hardware else []
    if inventory:
        first = inventory[0]
        lines += [f"本次只读查询为 {len(inventory)} 张 {first.get('name', 'GPU')}。第一张报告总量 {first['total_bytes']/MIB:.0f} MiB（{first['total_bytes']/GIB:.2f} GiB），空闲 {first.get('free_bytes', 0)/GIB:.2f} GiB；完整逐卡快照保存在 JSON。运行时必须以每个 LOCAL_RANK 的 `torch.cuda.mem_get_info()` 重新测量，不能在设置 `CUDA_VISIBLE_DEVICES` 后直接按物理 nvidia-smi 序号映射。", ""]
    lines += ["默认每卡预算为 `min(总量×75%, 当前空闲−4 GiB)`。模型另在张量容量上乘 1.2，并留至少 2 GiB 工作区；预算不足时 `eligible_to_launch=false`，初始化全流场前拒绝，不能依靠触发 OOM 探测。估算不是精确峰值或内存保证。", "",
        "## 主推荐网格", "",
        "| 算例 | 加密 | h | 体网格 | 单元总数 | 参考长度网格数 | 表面节点 | 每卡模型峰值 GiB | ghost/owned |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for row in records:
        if row["profile"] != "validation":
            continue
        shape = "×".join(map(str, row["global_shape_xyz"]))
        lines.append(f"| {row['case']} | {row['factor']}× | {row['spacing']:.6g} | {shape} | {row['global_cells']:,} | {row['cells_per_reference_length']:.2f} | {row['marker_count']} | {row['maximum_estimated_peak_device_gib']:.2f} | {row['maximum_ghost_cells_over_owned']:.2f} |")
    lines += ["", "圆球参考长度为直径，车体为车长，转子为弦长 .45。原始球体 D/h=20、车体 L/h=32、转子弦向3.6；本次公开配置将球体/车体各加密2×，转子加密2×/4×到弦向7.2/14.4。转子 h=.015625 对应弦向28.8，可用 `refine_case(base, 8)`另行规划；它不是本批默认执行配置。", "",
        f"每种空间配置均保存 `*_validation.json`（t={validation_time:g}）和 `*_research.json`（t={research_time:g}）。短算例用于多卡流程、分区和动画检查，不能证明周期统计或噪声收敛。研究时长也不保证球体完成足够的启动排除窗或脱落周期。新网格从 t=0 初始化，不会静默把旧网格检查点插值成新结果。", "",
        "表面目标边长随 h 取1.15h，球体显式选 Fibonacci，避免离散细分等级造成实际点距显著小于 h。核3与 exact 密度投影均显式写入配置；若旧转子基线使用核105，核的改变会记录在 `explicit_numerical_changes_from_baseline`，该旧/新比较不能称为只改变网格。背景滤波 `filter_reference_dt` 保持不变；ADCF仍按每个RK投影执行，不能据此声称滤波对时间步独立。", "",
        "## 成本缩放与域分解", "",
        "空间间距减半，三维单元约8×；同物理时长的步数在声学限制下约2×、粘性限制下约4×，因此流体单元更新量约16–32×。4×加密对应约256–1024×，8×对应4096–32768×。这些是工作量比例，不是已测 wall time；8张卡不能消除根进程表面求解和通信的串行部分。", "",
        "z层按余数均分；每rank必须拥有至少6层，当前N-S交叉/组合一阶导数需要6层q halo。内存以 owned 30个标量场（q/RK工作包络）加 padded 约80个标量场（N-S flux、梯度、应力、热传导、滤波和编译临时量）估算，Euler相应减少；另列halo收发暂存、坐标、海绵和紧支撑缓冲。该包络不宣称所有数组同时存活。", "",
        "`ghost/owned=12/local_nz`；表中最薄rank是上限。细网格的halo比例下降，但小网格多卡可能被通信主导。模型给每次交换的发送/接收字节数；实际RHS、ADCF和背景滤波的交换次数由runner记录，不能假设每步仅一次。", "",
        "## 表面耦合与输出", "",
        "各rank复制紧支撑几何并保有局部owned列，只有rank0形成稀疏Gram与LU预条件器，用矩阵自由 exact PCG；不分配dense表面节点平方矩阵。根进程LU填充和工作区不按GPU数平摊，移动转子最多保留两个姿态。根CPU的内存与重建时间仍须实测，规则加密使表面节点约4×增长。", "",
        "每次投影只收集紧支撑ρ/momentum并广播表面冲量；通信与 Nactive、Nmarker 成正比。`compact_exchange_peak_bytes` 的实现实测值与模型可对照，模型也明确排除其不覆盖的本地CSR/LU/PCG工作区。", "",
        "默认分片保存owned q，禁止默认root聚合全三维场；计划单独列全量q字节数、各rank检查点、host输出暂存以及2D切片帧。输出量按未压缩估算，GIF/MP4体积取决于画面与编码参数，没有预设压缩收益。", "",
        "## 用实测峰值校准", "",
        "runner在分配流体前收集每rank free/total并门控；预热、实际step以及检查点/帧输出后记录 `max_memory_allocated_bytes`、`max_memory_reserved_bytes`。将每rank观测送入 `calibrate_peak_model(plan, observations)`；校准只提高张量倍率/工作区，不降低初始包络。`assess_measured_peaks`要求所有rank都已观测，任何一rank超预算即失败；部分rank观测仅为incomplete。", "",
        "新尺寸、编译开关、滤波与输出路径仍需重新测量。校准不证明后续所有形状均不会OOM，也不能将足够VRAM解释为足够的运行时间或物理分辨率。", "",
        "```bash", "# 只生成公开配置与规划，不启动计算", "python -m pycartcaas.core3d.resource_plan --write-recommendations --project . --probe-gpus", "",
        "# 单个配置，实际surface节点数与当前显存", "python -m pycartcaas.core3d.resource_plan examples/three_dimensional/configs/multigpu/rotor_ns_4x_validation.json --ranks 8 --probe-gpus --measure-surface --output output/three_dimensional/resource_plan_example.json", "```", "",
        "[全部建议与硬件快照](../output/three_dimensional/multigpu_resource_recommendations.json) · [公开配置目录](../examples/three_dimensional/configs/multigpu/)"]
    (project / "docs").mkdir(exist_ok=True)
    (project / "docs/MULTIGPU_RESOURCE_PLAN.md").write_text("\n".join(lines) + "\n")
    (destination / "README.md").write_text("# Refined z-slab configurations\n\nGenerated by `python -m pycartcaas.core3d.resource_plan --write-recommendations --project .`.\n\n`validation`: t=5 execution/render verification; `research`: t=120 requested duration, not physical convergence acceptance. All cases use float64, g=6, explicit root sparse exact IB, and rank-sharded output metadata. The runner must map LOCAL_RANK to its CUDA device.\n\nSee [resource analysis](../../../../docs/MULTIGPU_RESOURCE_PLAN.md).\n")
    return analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, nargs="?")
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--halo", type=int, default=6)
    parser.add_argument("--probe-gpus", action="store_true")
    parser.add_argument("--measure-surface", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write-recommendations", action="store_true")
    parser.add_argument("--project", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    if args.write_recommendations:
        report = write_recommended_configs(args.project, hardware=query_gpu_inventory() if args.probe_gpus else None,
                                           world_size=args.ranks)
        print(f"Prepared {len(report['recommendations'])} configurations; no CFD launched")
        return 0
    if args.case is None or args.output is None:
        parser.error("case and --output are required unless --write-recommendations is selected")
    calibration = json.loads(args.calibration.read_text()) if args.calibration else None
    case_spec=json.loads(args.case.read_text())
    option=case_spec.get("config",{}).get("wall_refinement")
    if option is not None and option is not False:
        from .bodies import resolve_case_paths
        resolve_case_paths(case_spec,args.case)
    plan = plan_resources(case_spec, args.ranks, hardware=query_gpu_inventory() if args.probe_gpus else None,
                          halo_width=args.halo, calibration=calibration, measure_surface=args.measure_surface)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"estimated_within_budget": plan["all_estimated_within_budget"],
                      "peak_gib_per_rank_envelope": plan["maximum_estimated_peak_device_bytes"] / GIB,
                      "cells": plan["global_cells"], "ranks": plan["world_size"]}, indent=2))
    return 0 if plan["all_estimated_within_budget"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
