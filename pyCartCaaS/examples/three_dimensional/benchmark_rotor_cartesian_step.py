"""Coupled 11+9 WMLES, dynamic CFL and three wall projections per timed step."""

import argparse
from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rotor_cartesian_inputs import case_inputs
from pycartcaas.core3d.brick_halo import PREDICTIVE_CODECS
from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.distributed_harness import _grouped_ib
from pycartcaas.core3d.distributed_wall import DistributedWallModelBoundary
from pycartcaas.core3d.wall_model import EquilibriumWallModel
from pycartcaas.core3d.section_timing import SectionTimer
from pycartcaas.core3d.placement import CartesianPlacement


def crop_case(cfg, axes, mesh, h):
    # Full rotating disk, fine spacing and original cell-centre alignment.
    # This shorter, uniform outer domain is a separate verification case.
    pts = mesh.wall_points
    radius = np.linalg.norm(pts[:, :2], axis=1).max()
    limits = [(-radius, radius), (-radius, radius), (pts[:, 2].min(), pts[:, 2].max())]
    origin = []
    dims = []
    for axis, (lo, hi) in zip(axes, limits):
        center = axis[np.argmin(abs(axis))]
        first = int(np.floor((lo - center) / h)) - 20
        last = int(np.ceil((hi - center) / h)) + 21
        n = ((last - first + 7) // 8) * 8
        origin.append(float(center + (first - 0.5) * h))
        dims.append(n)
    args = asdict(cfg)
    args.update(
        mesh=None,
        wall_refinement=None,
        pml_cells=12,
        origin=tuple(origin),
        nx=dims[0],
        ny=dims[1],
        nz=dims[2],
        length_x=dims[0] * h,
        length_y=dims[1] * h,
        length_z=dims[2] * h,
    )
    cf = CaseConfig3D(**args)
    return cf, tuple(o + (np.arange(n) + 0.5) * h for o, n in zip(origin, dims))


def compare_checkpoint(solver, location):
    """Compare every conservative value and every compact PML value to a v2 checkpoint."""
    from copy import copy
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.brick_io import slab_view
    from pycartcaas.core3d.distributed_io import load_checkpoint

    view = (
        slab_view(solver, with_aux=True)
        if isinstance(solver.layout, BrickLayout)
        else solver
    )
    other = copy(view)
    other.state = copy(view.state)
    other.state.q = torch.empty_like(view.state.q)
    other.state.pml_aux = view.state.pml_aux.empty_like()
    load_checkpoint(other, location)
    if (
        view.state.iteration != other.state.iteration
        or abs(view.state.time - other.state.time) > 1e-12
    ):
        raise ValueError("Reference iteration or physical clock differs")
    values = [torch.amax(abs(x - y)) for x, y in zip(view.state.q, other.state.q)]
    for j in range(3):
        errs = [
            (view.state.pml_aux.view(b) - other.state.pml_aux.view(b)).abs().max()
            for b in view.state.pml_aux.boxes[j]
        ]
        values.append(max(errs) if errs else view.state.q.new_zeros(()))
    maximum = torch.stack(values)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    errors = maximum.tolist()
    if max(errors) > 1e-9:
        raise ValueError(f"Full field mismatch: {errors}")
    return dict(
        q_linf=errors[:5], pml_linf=errors[5:], reference_steps=other.state.iteration
    )


def state_fingerprint(state):
    """Hash all FP64 words in a fixed slab order outside the step timer."""
    from hashlib import sha256

    def checksum(chunks):
        digest = sha256()
        for chunk in chunks:
            buf = chunk.detach().cpu().contiguous().numpy()
            digest.update(memoryview(buf).cast("B"))
        return digest.hexdigest()

    q = state.q
    slab = max(1, (16 << 20) // (q.shape[-2] * q.shape[-1] * q.element_size()))
    aux = state.pml_aux.data
    return dict(
        q=checksum(v for field in q for v in field.split(slab)),
        pml=checksum(aux.split(max(1, (16 << 20) // aux.element_size()))),
    )


def capture_successive_steps(solver, directory):
    """Capture two ordered input traces after timing, including retries if present."""
    from rotor_cartesian_audit import audit_dc_axis, audit_state

    rhs = solver._rhs_stage
    background = solver._filter
    gated = solver._gated_dc
    axis_pass = gated.apply_axis
    timing = solver.section_timer
    ledger = []

    def record(q, width):
        phases = ledger[-1]["halos"]
        location = directory / f"step{ledger[-1]['step']}"
        tag = f"halo{2 * len(phases):02d}"
        phases.append(
            audit_state(solver, (width,), q, location, tag, capture_only=True)
        )

    def rhs_observer(q, *args):
        record(q, 6)
        return rhs(q, *args)

    def background_observer(q):
        record(q, 3)
        return background(q)

    def dc_observer(q, axis):
        ledger[-1]["dc"].append(audit_dc_axis(solver, q, axis, column_audit=True))
        return axis_pass(q, axis)

    solver._rhs_stage = rhs_observer
    solver._filter = background_observer
    gated.apply_axis = dc_observer
    solver.section_timer = None
    try:
        for _ in range(2):
            ledger.append(dict(step=solver.state.iteration + 1, halos=[], dc=[]))
            solver.step(diagnostics=False)
    finally:
        solver._rhs_stage = rhs
        solver._filter = background
        gated.apply_axis = axis_pass
        solver.section_timer = timing
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path,
                        help="Prepared 11+9 input manifest; see ROTOR_CARTESIAN.md")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Validate the manifest and print the mesh/marker counts on CPU, then exit")
    parser.add_argument("--cpu-affinity", choices=("system","gpu"),
        default=os.getenv("PCC_RANK_CPU_AFFINITY", "system"),
        help="Bind the rank launch thread and future workers to allocated cores near its GPU")
    parser.add_argument("--audit-144-stages", action="store_true")
    parser.add_argument(
        "--face-samples", type=Path, help="Optional offline wire-codec research samples"
    )
    parser.add_argument("--audit-144-dc", action="store_true")
    parser.add_argument(
        "--warm-face-samples",
        type=Path,
        help="Capture two consecutive post-timing steps from the full gated Cartesian rotor",
    )
    parser.add_argument("--audit-144-faces", action="store_true")
    parser.add_argument("--write-reference", type=Path)
    parser.add_argument("--check-reference", type=Path)
    parser.add_argument("--hash-state", action="store_true")
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--case", choices=["full", "crop"], default="full")
    parser.add_argument("--grid", type=int, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--process-cuts-xyz",
        type=json.loads,
        help="Three JSON arrays of global cell cut indices",
    )
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--node-block", type=int, nargs=3)
    placement.add_argument("--auto-node-block", action="store_true")
    parser.add_argument(
        "--placement-json",
        type=Path,
        help="Explicit Cartesian volume and optional whole-blade placement file",
    )
    parser.add_argument(
        "--profile-placement",
        action="store_true",
        help="Measure concurrent RHS halo/interior work, exposed join time and wall phases",
    )
    parser.add_argument(
        "--wall-preconditioner-travel",
        type=float,
        default=0.0,
        help="Maximum material displacement in local cells before rebuilding the SPD preconditioner",
    )
    parser.add_argument("--prefetch-wall", action="store_true")
    parser.add_argument("--normal-initial-guess", choices=("zero", "last", "stage", "stage-linear", "stage-innovation"),
                        help="Initial wall impulse for cooperative PCG: zero, last projection, last accepted matching "
                             "RK stage, two-step same-stage extrapolation, or that extrapolation corrected using "
                             "completed stages of the current step")
    parser.add_argument("--certify-wall-support", action="store_true")
    parser.add_argument("--overlap-brick-rhs", action="store_true")
    parser.add_argument("--owned-pressure-dc", action="store_true")
    parser.add_argument(
        "--persistent-normal-pcg",
        nargs="?",
        const="graph",
        choices=("graph", "cooperative"),
    )
    parser.add_argument("--operator-rhs-halo", action="store_true")
    parser.add_argument(
        "--trim-rhs-tiles",
        action="store_true",
        help="Evaluate only output z planes owned by each RHS tile",
    )
    parser.add_argument("--reuse-cfl-halo", action="store_true")
    parser.add_argument("--pressure-gated-dc", action="store_true")
    parser.add_argument("--sparse-brick-dc", action="store_true")
    parser.add_argument("--local-wall-owners", action="store_true")
    parser.add_argument(
        "--sparse-wall-exchange",
        action="store_true",
        help="Use nonempty P2P routes and return only changed wall support rows",
    )
    parser.add_argument("--profile-fluid", action="store_true")
    parser.add_argument("--profile-wall", action="store_true")
    parser.add_argument(
        "--audit-wall-returns",
        action="store_true",
        help="Check a second sparse P2P wall return against the production result on each timed stage",
    )
    parser.add_argument(
        "--compress-inter-node",
        nargs="?",
        const="byteplane",
        default=False,
        choices=("byteplane", *PREDICTIVE_CODECS),
        help="GPU lossless codec for cross-node faces (bare flag selects byteplane)",
    )
    parser.add_argument("--rhs-tile-depth", type=int)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, help="Output timing JSON (required for runs)")
    args = parser.parse_args()
    if args.check_inputs:
        cfg, axes, spacing, mesh, spec, hashes = case_inputs(args.inputs)
        if args.case == "crop":
            cfg, axes = crop_case(cfg, axes, mesh, spacing[0])
        print(json.dumps(dict(case=args.case, shape_xyz=[cfg.nx, cfg.ny, cfg.nz],
                              marker_counts=np.bincount(mesh.wall_marker_ids).tolist(),
                              marker_sha256=hashes), indent=2))
        return
    if args.output is None:
        parser.error("--output is required for timed runs")
    if args.steps < 1 or args.warmup < 0:
        parser.error("steps must be positive and warmup nonnegative")
    has_grid = args.grid is not None or args.placement_json is not None
    if args.profile_placement and not has_grid:
        parser.error("Placement profiling requires Cartesian bricks")
    if args.auto_node_block and args.placement_json is not None:
        parser.error("The placement file specifies its own reference node block")
    if args.certify_wall_support and not has_grid:
        parser.error("Rigid wall certification requires Cartesian wall owners")
    if args.persistent_normal_pcg and not has_grid:
        parser.error("Persistent rotor PCG requires Cartesian wall owners")
    if args.normal_initial_guess and not has_grid:
        parser.error("The normal PCG initial guess requires Cartesian wall owners")
    if args.auto_node_block and not has_grid:
        parser.error("Automatic node selection requires a Cartesian process grid")
    if (args.audit_wall_returns or args.sparse_wall_exchange) and not has_grid:
        parser.error("Wall routing options require Cartesian blade owners (--grid)")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    network_options = None
    if os.getenv("PCC_CARTESIAN_IB_MAP"):
        from pycartcaas.core3d.rhs_fabric_groups import nccl_options
        if os.getenv("NCCL_NET") or os.getenv("NCCL_IB_DISABLE","0") != "0":
            raise ValueError("A Cartesian IB map needs per-communicator network selection and enabled IB")
        network_options = nccl_options("Socket")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=12),pg_options=network_options)
    rank, world = dist.get_rank(), dist.get_world_size()
    # One execution configuration for every node, including hosts that cold-pull the image.
    settings = [None]
    if rank == 0:
        plan, error = None, None
        try:
            if args.placement_json is not None:
                plan = CartesianPlacement.load(args.placement_json)
                if args.grid and tuple(args.grid) != plan.process_grid_xyz:
                    raise ValueError("--grid disagrees with the placement file")
                if (
                    args.node_block
                    and tuple(args.node_block) != plan.ranks_per_node_xyz
                ):
                    raise ValueError("--node-block disagrees with the placement file")
                if world != len(plan.brick_rank_map):
                    raise ValueError(
                        f"Placement requires {len(plan.brick_rank_map)} ranks, got {world}"
                    )
                args.grid = list(plan.process_grid_xyz)
                args.node_block = list(plan.ranks_per_node_xyz)
                if args.process_cuts_xyz is None:
                    args.process_cuts_xyz = plan.process_cuts_xyz
            elif args.node_block is None:
                args.node_block = (1, 1, 1)
        except (OSError, ValueError) as exc:
            error = str(exc)
        settings[0] = vars(args), plan, error
    dist.broadcast_object_list(settings, src=0)
    options, plan, error = settings[0]
    if error is not None:
        dist.destroy_process_group()
        parser.error(error)
    args = argparse.Namespace(**options)
    affinity = None
    if args.cpu_affinity == "gpu":
        from pycartcaas.core3d.rank_cpu_affinity import bind_launch_thread
        affinity = bind_launch_thread(device)

    def note(message):
        if rank == 0:
            print(message, flush=True)

    try:
        cfg, axes, spacing, mesh, spec, hashes = case_inputs(args.inputs)
        if args.case == "crop":
            cfg, axes = crop_case(cfg, axes, mesh, spacing[0])
        from dataclasses import replace

        cfg = replace(cfg, device=str(device))
        note(
            f"initialize {args.case} {cfg.nx}x{cfg.ny}x{cfg.nz}, process grid {args.grid}"
        )
        solver = DistributedSolver3D.initialize(
            cfg,
            process_grid=args.grid,
            process_cuts_xyz=args.process_cuts_xyz,
            ranks_per_node_xyz="auto" if args.auto_node_block else args.node_block,
            compress_inter_node=args.compress_inter_node,
            rhs_tile_depth=args.rhs_tile_depth,
            sparse_brick_dc=args.sparse_brick_dc,
            overlap_brick_rhs=args.overlap_brick_rhs,
            pressure_gated_dc=args.pressure_gated_dc,
            reuse_cfl_halo=args.reuse_cfl_halo,
            owned_pressure_dc=args.owned_pressure_dc,
            operator_rhs_halo=args.operator_rhs_halo,
            trim_rhs_tiles=args.trim_rhs_tiles,
            brick_rank_map=plan.brick_rank_map if plan else None,
        )
        model = EquilibriumWallModel(cfg, spec["ib_wall_model"]["height"])
        if args.grid is None:
            opts = dict(
                ns_flag=0,
                linear_solver="root_gpu",
                gpu_projection=True,
                density_mode="exact",
                distribution_flag=3,
                local_spacing=spacing,
                root_gpu_block_size=32,
                root_gpu_dense_limit=2048,
                tolerance=spec["ib_tolerance"],
                periodic_axes=cfg.periodic_axes,
            )
            solver.ib = DistributedWallModelBoundary(
                _grouped_ib(spec, solver, mesh, world, axes, opts, spacing), model
            )
        else:
            from pycartcaas.core3d.brick_wall import RotorWallOwners

            solver.ib = RotorWallOwners(
                mesh,
                axes,
                spacing,
                solver.layout,
                model,
                spec["ib_tolerance"],
                preconditioner_travel=args.wall_preconditioner_travel,
                local_owners=args.local_wall_owners,
                prefetch_geometry=args.prefetch_wall,
                sparse_exchange=args.sparse_wall_exchange,
                blade_owner_ranks=plan.blade_owner_ranks if plan else None,
                profile_wall_phases=args.profile_placement,
                **({"normal_initial_guess": args.normal_initial_guess} if args.normal_initial_guess else {}),
                **({"certify_wall_support": True} if args.certify_wall_support else {}),
                **(
                    {
                        "persistent_normal_pcg": args.persistent_normal_pcg
                        if args.persistent_normal_pcg == "cooperative"
                        else True
                    }
                    if args.persistent_normal_pcg
                    else {}
                ),
            )
        solver.boundary_signature = dict(
            marker_sha256=hashes,
            body_motion=spec["bodies"][:2],
            wall=spec["ib_wall_model"],
        )
        if args.restart:
            from pycartcaas.core3d.distributed_io import load_checkpoint

            load_checkpoint(solver, args.restart)
        else:
            note("initial wall projection")
            solver.project_initial_boundary()
        for i in getattr(solver,'_consecutive_step_indices',range)(args.warmup):
            solver.step(diagnostics=False)
        note("timed coupled steps")
        solver.section_timer = SectionTimer(device)
        if args.profile_placement:
            from pycartcaas.core3d.section_timing import RHSOverlapTimer

            solver.rhs_overlap_timer = RHSOverlapTimer(device)
            solver.ib.reset_wall_phase_timings()
        if args.grid:
            initial_wall_bytes = solver.ib.nic_bytes.copy()
            initial_halo = solver.halo_workspace_metadata
        wall_return_audit = None
        if args.audit_wall_returns:
            from rotor_cartesian_audit import audit_distributed_returns

            wall_return_audit = audit_distributed_returns(solver.ib)
        stages = []
        def record_stage(slip, residual, iterations):
            stages.append((slip, residual, iterations))
        record_stage.reads_only_stage_scalars = True

        if hasattr(solver.ib, "stage_scalar_observer"):
            solver.ib.stage_scalar_observer = record_stage
        else:
            original = solver.ib.apply

            def audited_stage(*values, **options):
                result = original(*values, **options)
                record_stage(result["normal_slip_linf"], result["linear_relative_residual"],
                             result["linear_iterations"])
                return result

            solver.ib.apply = audited_stage
        cfl_events = []
        if args.profile_wall or args.profile_fluid:
            from functools import wraps
            import pycartcaas.core3d.brick_wall as wall

            def profile(obj, name, section):
                original_method = getattr(obj, name)

                @wraps(original_method)
                def measured(*values, **options):
                    from threading import current_thread, main_thread

                    if current_thread() is not main_thread():
                        return original_method(*values, **options)
                    solver.section_timer.push(section)
                    try:
                        return original_method(*values, **options)
                    finally:
                        solver.section_timer.pop()

                setattr(obj, name, measured)

            if args.profile_fluid:
                for method, label in (
                    ("_rhs_stage", "fluid_rhs"),
                    ("_dc_filter", "fluid_dc"),
                    ("_filter", "fluid_background"),
                    ("_farfield", "fluid_farfield"),
                    ("_validate_stage", "fluid_stage_checks"),
                    ("_validate_coupled", "fluid_checks"),
                ):
                    if callable(getattr(solver, method, None)):
                        profile(solver, method, label)
                estimate = solver.estimate_dt

                def timed_cfl():
                    begin, end = (
                        torch.cuda.Event(enable_timing=True) for _ in range(2)
                    )
                    begin.record()
                    value = estimate()
                    end.record()
                    cfl_events.append((begin, end))
                    return value

                solver.estimate_dt = timed_cfl
            if args.profile_wall and args.grid:
                for obj, method, section_name in (
                    (solver.ib, "_operators", "wall_new_geometry"),
                    (solver.ib, "_route", "wall_route"),
                    (solver.ib, "_project", "wall_physics"),
                    (wall, "device_root_preparation", "wall_gram"),
                    (wall.RootGPUInfluenceSolve, "_setup_blocks", "wall_factor"),
                    (wall.RootGPUInfluenceSolve, "solve", "wall_pcg"),
                    (solver.ib, "_shear", "wall_spalding"),
                ):
                    profile(obj, method, section_name)

        torch.cuda.synchronize()
        dist.barrier()
        start = perf_counter()
        times = []
        dt = []
        force = []
        torque = []
        slip = []
        res = []
        accepted = []
        extra_stages = 0
        for i in getattr(solver,'_consecutive_step_indices',range)(args.steps):
            before = len(stages)
            begin = perf_counter()
            diagnostic = solver.step(diagnostics=False)
            torch.cuda.synchronize()
            times.append(perf_counter() - begin)
            dt.append(solver.last_dt)
            attempted = stages[before:]
            if len(attempted) < 3:
                raise RuntimeError(
                    f"Expected three RK wall stages, found {len(attempted)}"
                )
            accepted.extend(attempted[-3:])
            extra_stages += len(attempted) - 3
            force.append(diagnostic["body_force"])
            torque.append(diagnostic["body_torque"])
            slip.append(diagnostic["normal_slip_linf"])
            res.append(diagnostic["linear_relative_residual"])
            if i == 0 or (i + 1) % 20 == 0:
                note(f"step {i + 1} dt {dt[-1]:.9g}, local seconds {times[-1]:.4f}")
        elapsed = perf_counter() - start
        section = solver.section_timer.summary()
        final = solver.diagnostics()
        times_dev = torch.tensor(times, device=device, dtype=torch.float64)
        dist.all_reduce(times_dev, op=dist.ReduceOp.MAX)
        longest = torch.tensor(elapsed, device=device, dtype=torch.float64)
        dist.all_reduce(longest, op=dist.ReduceOp.MAX)
        local_report = dict(
            host=os.environ.get("PCC_ALLOCATED_HOST", socket.gethostname()),
            cpu_affinity=affinity,
            rank=rank,
            owned=list(solver.state.q.shape),
            sections=section,
            halos=solver.halo_workspace_metadata,
            peak_bytes=torch.cuda.max_memory_allocated(device),
        )
        if args.grid:
            local_report.update(
                halo_timed={
                    k: solver.halo_workspace_metadata[k] - initial_halo[k]
                    for k in (
                        "inter_node_wire_bytes",
                        "inter_node_raw_bytes",
                        "dc_network_bytes",
                        "reused_cfl_halos",
                    )
                },
                wall_nic_bytes_timed={
                    k: v - initial_wall_bytes[k] for k, v in solver.ib.nic_bytes.items()
                },
                pose_builds=solver.ib.pose_builds,
                compact_column_solves=getattr(getattr(solver.ib, "normal_workspace", None), "compact_column_calls", 0),
                paired_stencil_builds=getattr(solver.ib, "paired_stencil_builds", 0),
                paired_pose_rounds=getattr(solver.ib, "paired_pose_rounds", 0),
                paired_pose_full_second_words=getattr(solver.ib, "paired_pose_full_second_words", 0),
                paired_pose_wire_second_words=getattr(solver.ib, "paired_pose_wire_second_words", 0),
                prefetched_count_routes=getattr(solver.ib, "prefetched_count_routes", 0),
                prefetched_routes=getattr(solver.ib, "prefetched_routes", 0),
                wall_mixed_collectives=getattr(getattr(solver.ib,"_mixed_collective",None),"calls",0),
                wall_route_envelope={k:getattr(solver.ib._route_envelope,k) for k in ("builds","reuses","fallbacks","prefetched_reuses")}
                                    if getattr(solver.ib,"_route_envelope",None) is not None else None,
                combined_stage_verdicts=getattr(solver.ib, "combined_stage_verdicts", 0),
                stage_load_reductions=getattr(solver.ib,"stage_load_reductions",0),
                route_support_certified=getattr(
                    solver.ib, "route_support_certified", False
                ),
                support_checks_skipped=getattr(solver.ib, "support_checks_skipped", 0),
                packed_pose_rounds=getattr(solver.ib, "packed_pose_rounds", 0),
                wall_host_counts={key:getattr(getattr(solver.ib,"_host_counts",None),key,0)
                                  for key in ("calls","sent_interhost_packets","sent_interhost_bytes")},
                preconditioner_builds=solver.ib.preconditioner_builds,
                preconditioner_travel_certificates=getattr(solver.ib,"travel_certificates",0),
                component_count=solver.ib.component_count,
                local_markers=len(solver.ib.points),
                owner_map=solver.ib.assignments.tolist(),
                repartitions=solver.ib.repartitions,
                brick_coords_xyz=list(solver.layout.coords),
                brick_bounds_xyz=solver.layout.bounds,
            )
            history = getattr(solver.ib, "normal_guess_history", None)
            if history is not None:
                local_report["normal_initial_guess"] = history.statistics()
            morton = getattr(solver.ib.normal_workspace, "morton_layout", None)
            if morton is not None:
                local_report["normal_morton_layout"] = {"builds": morton.builds, "reuses": morton.reuses}
            if getattr(solver.ib,"_trace_material_margin",0.):
                local_report["wall_trace_material_schedule"]={
                    "builds":solver.ib.trace_query_builds,"reuses":solver.ib.trace_query_reuses}
            graph=getattr(solver.ib,"_normal_graph_envelope",None)
            if graph is not None:
                local_report["normal_graph_envelope"]={k:getattr(graph,k) for k in ("builds","reuses","fallbacks")}
            for counter in ("transverse_validated_owner_scans","transverse_validated_owner_fallbacks","transverse_validated_owner_uses","transverse_selective_copies","transverse_selective_leaf_hits","transverse_selective_leaf_fallbacks","transverse_selective_full_restores","transverse_selective_omitted_words","transverse_selective_restored_words","transverse_skin_copies","transverse_skin_completed","transverse_skin_restores","transverse_skin_saved_words","transverse_owned_copy_calls","transverse_owned_bitmap_uses","transverse_routed_checks","transverse_routed_hits","transverse_phase_groups","transverse_phase_views","transverse_phase_used","transverse_phase_fallback","transverse_underflow_checks","transverse_underflow_hits","transverse_underflow_joint","packed_cfl_calls", "packed_cfl_refreshes", "packed_cfl_deferred", "rk_owned_dc_inplace_calls", "owned_pml_stages", "owned_pml_saved_copy_words", "rhs_graph_replays", "rhs_graph_captures", "ready_rhs_speculative_skips", "ready_rhs_owned_refreshes"):
                if counter in initial_halo:
                    local_report["halo_timed"][counter] = (
                        local_report["halos"][counter] - initial_halo[counter]
                    )
            for counter in ("ready_rhs_candidates", "ready_rhs_stages"):
                if counter in initial_halo:
                    local_report["halo_timed"][counter] = [a-b for a,b in zip(local_report["halos"][counter],initial_halo[counter])]
        if args.profile_placement:
            local_report["rhs_overlap"] = solver.rhs_overlap_timer.summary()
            local_report["wall_phase_timings"] = solver.ib.wall_phase_timings()
        if args.profile_wall or args.profile_fluid:
            local_report["detail_ms"] = {
                k: v / args.steps for k, v in solver.section_timer.totals.items()
            }
        if wall_return_audit is not None:
            local_report["wall_return_audit"] = wall_return_audit
        if cfl_events:
            local_report["cfl_ms"] = [a.elapsed_time(b) for a, b in cfl_events]
        if args.hash_state:
            local_report["state_sha256"] = state_fingerprint(solver.state)
        ranks = [None] * world
        dist.all_gather_object(ranks, local_report)
        stage_counts = np.asarray(accepted)
        if (
            not np.isfinite(stage_counts).all()
            or stage_counts[:, :2].max() >= spec["ib_tolerance"]
        ):
            raise RuntimeError(
                f"Accepted stages exceed the wall tolerance: {stage_counts.max(0)}"
            )
        if args.write_reference:
            from pycartcaas.core3d.distributed_io import save_checkpoint

            save_checkpoint(solver, args.write_reference)
        field_check = (
            compare_checkpoint(solver, args.check_reference)
            if args.check_reference
            else None
        )
        if rank == 0:
            v = times_dev.cpu().numpy()
            report = dict(
                case=args.case,
                shape_xyz=[cfg.nx, cfg.ny, cfg.nz],
                world=world,
                grid_xyz=args.grid,
                process_cuts_xyz=args.process_cuts_xyz,
                node_block_xyz=solver.layout.ranks_per_node_xyz
                if args.grid
                else args.node_block,
                automatic_node_block=args.auto_node_block,
                placement_file=str(args.placement_json) if plan else None,
                brick_rank_map=plan.brick_rank_map if plan else None,
                blade_owner_ranks=plan.blade_owner_ranks if plan else None,
                profile_placement=args.profile_placement,
                hardware=torch.cuda.get_device_name(),
                warmup=args.warmup,
                steps=args.steps,
                virtual_144_stage_audit=None,
                virtual_144_face_audit=None,
                full_field_reference=field_check,
                marker_sha256=hashes,
                wall_markers=len(mesh.wall_points),
                step_s=v.tolist(),
                median_s=float(np.median(v)),
                p95_s=float(np.percentile(v, 95)),
                elapsed_per_step_s=longest.item() / args.steps,
                extra_attempted_stages=extra_stages,
                stages_max=stage_counts.max(0).tolist(),
                all_stage_iterations=stage_counts[:, 2].astype(int).tolist(),
                rhs_tile_depth=args.rhs_tile_depth,
                overlap_brick_rhs=args.overlap_brick_rhs,
                sparse_brick_dc=args.sparse_brick_dc,
                pressure_gated_dc=args.pressure_gated_dc,
                owned_pressure_dc=args.owned_pressure_dc,
                operator_rhs_halo=args.operator_rhs_halo,
                trim_rhs_tiles=args.trim_rhs_tiles,
                persistent_normal_pcg=args.persistent_normal_pcg,
                normal_initial_guess=args.normal_initial_guess,
                certify_wall_support=args.certify_wall_support,
                reuse_cfl_halo=args.reuse_cfl_halo,
                prefetch_geometry=args.prefetch_wall,
                compression=bool(args.compress_inter_node),
                halo_codec=args.compress_inter_node or "raw",
                local_owners=args.local_wall_owners,
                sparse_wall_exchange=args.sparse_wall_exchange,
                preconditioner_travel=args.wall_preconditioner_travel,
                dt=dt,
                force=force,
                torque=torque,
                normal_slip=slip,
                residual=res,
                rank_data=ranks,
                density_min=final["density_min"],
                pressure_min=final["pressure_min"],
                mass_drift=final["mass_relative_drift"],
                scope="Full coupled physical steps including actual CFL, WALE, compact nonlinear Euler PML, both filters, moving-wall shear and normal corrections. Initialization, warm-up, final global diagnostics and I/O excluded.",
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.output.with_suffix(".pending")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
            tmp.replace(args.output)
            note(f"median {report['median_s']} P95 {report['p95_s']}")
        if args.warm_face_samples:
            if not args.grid or solver._gated_dc is None or args.case != "full":
                raise ValueError(
                    "Warm face capture requires the full Cartesian case and gated DC"
                )
            ledger = capture_successive_steps(solver, args.warm_face_samples)
            if rank == 0:
                report["consecutive_audit"] = ledger
                tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
                tmp.replace(args.output)
        audit = None
        if args.audit_144_faces:
            from rotor_cartesian_audit import audit_state

            audit = audit_state(solver)
        stage_wire = None
        if args.audit_144_stages or args.audit_144_dc:
            from rotor_cartesian_audit import audit_state

            if not args.grid or (args.audit_144_stages and args.overlap_brick_rhs):
                raise ValueError("Stage audit requires sequential Cartesian exchanges")
            stage_wire = []
            original_exchange = solver._exchange
            solver.section_timer = None

            def observe_exchange(halo, values):
                width = 6 if halo is solver._volume_halo else 3
                tag = f"halo{len(stage_wire):02d}"
                stage_wire.append(
                    audit_state(solver, (width,), values, args.face_samples, tag)
                )
                return original_exchange(halo, values)

            if args.audit_144_stages:
                solver._exchange = observe_exchange
            gated = solver._gated_dc
            if gated is not None:
                from rotor_cartesian_audit import audit_dc_axis

                original_axis = gated.apply_axis

                def observe_axis(field, axis):
                    stage_wire.append(
                        dict(
                            iteration=solver.state.iteration,
                            faces=[
                                audit_dc_axis(
                                    solver, field, axis, column_audit=args.audit_144_dc
                                )
                            ],
                        )
                    )
                    return original_axis(field, axis)

                gated.apply_axis = observe_axis
            try:
                solver.step(diagnostics=False)
            finally:
                solver._exchange = original_exchange
                if gated is not None:
                    gated.apply_axis = original_axis
        if rank == 0 and (stage_wire is not None or audit is not None):
            report.update(
                virtual_144_face_audit=audit, virtual_144_stage_audit=stage_wire
            )
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
            tmp.replace(args.output)
        if args.grid:
            solver.close()
        else:
            solver.ib.close()
    except BaseException:
        # A rank failed before its peers. Let torchrun tear the group down.
        import traceback

        traceback.print_exc()
        raise
    else:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
