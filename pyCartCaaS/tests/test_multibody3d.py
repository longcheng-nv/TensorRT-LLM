"""Several rigid bodies (multi-row rotors): motion, loads, distributed parity, harness and geometry."""
from __future__ import annotations

from datetime import timedelta
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pycartcaas.core3d.bodies import (build_bodies_mesh, ib_motion_kwargs, mesh_bodies, resolve_case_paths,
                                      rotor_rows, swept_bounds)
from pycartcaas.core3d.ib import ImmersedBoundary3D, rigid_motion
from pycartcaas.geometry3d import generate_surface

ROOT = Path(__file__).resolve().parents[1]


def _axes(n=(18, 18, 20)):
    return tuple((np.arange(k) - (k - 1) / 2) * .1 for k in n)


def _state(axes):
    x, y, z = axes
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    rho = 1. + .17 * np.sin(2 * xx + zz) * np.cos(yy)
    velocity = np.stack((.15 + .02 * np.sin(yy + zz), -.04 + .03 * np.cos(xx), .09 + .02 * np.sin(xx - yy)))
    q = np.empty((5,) + rho.shape)
    q[0] = rho
    q[1:4] = rho * velocity
    q[4] = (1.8 + .03 * np.cos(xx + yy + zz)) + .5 * rho * np.sum(velocity**2, axis=0)
    return q


def _rotor(blades, radius, z, pitch):
    return {"type": "rotor", "blades": blades, "radius": radius, "root_radius": .12, "chord": .16,
            "pitch_degrees": pitch, "center": [0., 0., z]}


def _two_rows(edge=.16, gap=.32, omega=.3):
    return {"surface_edge": edge, "bodies": [
        {"name": "front", "geometry": _rotor(3, .4, -gap / 2, 18.), "omega": [0., 0., omega], "rotation_center": [0., 0., -gap / 2]},
        {"name": "rear", "geometry": _rotor(2, .36, gap / 2, -18.), "omega": [0., 0., -omega], "rotation_center": [0., 0., gap / 2]}]}


def test_single_body_list_reproduces_the_rigid_motion_path_bitwise():
    mesh = generate_surface(_rotor(3, .4, -.3, 18.), .16)
    axes = _axes()
    motion = dict(omega=(.2, -.1, .3), rotation_center=(0., .01, -.3), translation_velocity=(.01, .02, -.005))
    options = dict(ns_flag=1, density_mode="exact", tolerance=1e-12)
    legacy = ImmersedBoundary3D(mesh, axes, **motion, **options)
    general = ImmersedBoundary3D(mesh, axes, bodies=[dict(motion, name="only")],
                                 body_vertex_ids=np.zeros(len(mesh.vertices), dtype=int), **options)
    for time in (0., .0125, .025, 1.7):
        for a, b in zip(legacy.geometry(time), general.geometry(time)):
            np.testing.assert_array_equal(a, b)
    q1, q2 = _state(axes), _state(axes)
    d1, d2 = legacy.apply(q1, .01, .025), general.apply(q2, .01, .025)
    np.testing.assert_array_equal(q1, q2)
    for name in ("force", "torque", "work_rate", "wall_error_max"):
        assert d1[name] == d2[name]
    assert d2["body_names"] == ["only"] and "body_force" not in d1
    np.testing.assert_allclose(d2["body_force"][0], d2["force"], rtol=0, atol=10 * d2["force_balance_error"] / .01 + 1e-14)


@pytest.mark.parametrize("quadrature", ["vertex", "triangle"])
def test_counter_rotating_rows_follow_their_own_rigid_motion(quadrature):
    spec = _two_rows()
    mesh = build_bodies_mesh(spec)
    entries = mesh_bodies(mesh)
    assert [e["name"] for e in entries] == ["front", "rear"] and entries[1]["vertex_stop"] == len(mesh.vertices)
    ib = ImmersedBoundary3D(mesh, _axes(), ns_flag=1, density_mode="exact", tolerance=1e-12, quadrature=quadrature,
                            **ib_motion_kwargs(spec, mesh))
    assert ib.moving and ib.body_names == ("front", "rear")
    time = .7
    points, normals, velocity = ib.geometry(time)
    for (indices, omega, center, translation), entry in zip(ib.body_groups, entries):
        expected = rigid_motion(ib.reference_points[indices], ib.reference_normals[indices], omega, center, translation, time)
        for actual, wanted in zip((points[indices], normals[indices], velocity[indices]), expected):
            np.testing.assert_array_equal(actual, wanted)
        np.testing.assert_allclose(velocity[indices], np.cross(entry["omega"], points[indices] - entry["rotation_center"]), atol=1e-15)
    # The rows turn in opposite senses: angular velocity along +z for the front, -z for the rear row.
    for (indices, *_), sign in zip(ib.body_groups, (1., -1.)):
        r = points[indices] - np.array([0., 0., points[indices][:, 2].mean()])
        assert np.all(sign * (r[:, 0] * velocity[indices][:, 1] - r[:, 1] * velocity[indices][:, 0]) > 0)


def test_per_body_loads_add_up_to_the_total_load():
    spec = _two_rows()
    spec["bodies"][1]["rotation_center"] = [0., 0., -.16]      # common centre: torques add directly
    spec["bodies"][1]["geometry"]["center"] = [0., 0., .16]
    mesh = build_bodies_mesh(spec)
    axes = _axes()
    ib = ImmersedBoundary3D(mesh, axes, ns_flag=1, density_mode="exact", tolerance=1e-12, **ib_motion_kwargs(spec, mesh))
    q = _state(axes)
    d = ib.apply(q, .01, .3)
    assert d["wall_error_max"] < 1e-10
    total_force = np.sum(d["body_force"], axis=0)
    np.testing.assert_allclose(total_force, d["force"], rtol=0, atol=d["force_balance_error"] / .01 + 1e-12)
    np.testing.assert_allclose(np.sum(d["body_torque"], axis=0), d["torque"], rtol=0,
                               atol=d["torque_balance_error"] + 1e-12)
    assert not np.allclose(d["body_force"][0], d["body_force"][1])


def test_prefetch_pose_of_several_bodies_equals_the_geometry():
    from pycartcaas.core3d.ib_geometry_prefetch import PoseInputs, prepare_pose
    spec = _two_rows()
    mesh = build_bodies_mesh(spec)
    axes = _axes()
    ib = ImmersedBoundary3D(mesh, axes, ns_flag=1, **ib_motion_kwargs(spec, mesh))
    inputs = PoseInputs(ib.reference_points, ib.reference_normals, ib.areas, ib.axes, ib.rotation_center, ib.omega,
                        ib.translation_velocity, 3, (), ((0, len(axes[2])),), 0, 0, (len(axes[2]), len(axes[1]), len(axes[0])),
                        None, bodies=ib.body_groups)
    prepared = prepare_pose(inputs, .41)
    for actual, wanted in zip((prepared["points"], prepared["normals"], prepared["wall_velocity"]), ib.geometry(.41)):
        np.testing.assert_array_equal(actual, wanted)


def test_invalid_body_definitions_are_rejected():
    spec = _two_rows()
    mesh = build_bodies_mesh(spec)
    with pytest.raises(ValueError, match="not both"):
        ImmersedBoundary3D(mesh, _axes(), omega=(0., 0., 1.), **ib_motion_kwargs(spec, mesh))
    with pytest.raises(ValueError, match="unique"):
        ImmersedBoundary3D(mesh, _axes(), bodies=[{"name": "a"}, {"name": "a"}])
    with pytest.raises(ValueError, match="no surface markers"):
        ImmersedBoundary3D(mesh, _axes(), bodies=[{}, {}, {}])
    with pytest.raises(ValueError, match="must not also set"):
        build_bodies_mesh(dict(_two_rows(), omega=[0., 0., 1.]))
    with pytest.raises(ValueError, match="duplicate body name"):
        build_bodies_mesh({"surface_edge": .16, "bodies": [{"name": "a", "geometry": _rotor(3, .4, -.3, 18.)},
                                                          {"name": "a", "geometry": _rotor(3, .4, .3, 18.)}]})
    with pytest.raises(ValueError, match="overlap or touch"):
        build_bodies_mesh(_two_rows(gap=0.))
    # Coaxial rows turning against each other with overlapping swept annuli would collide.
    crossing = _two_rows(gap=.1)
    crossing["bodies"][1]["geometry"].update(pitch_degrees=18., azimuth_degrees=60.)
    with pytest.raises(ValueError, match="(swept annuli overlap|overlap or touch)"):
        build_bodies_mesh(crossing)


def _distributed_worker(rank, world, init_method, result_path):
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=90))
    try:
        axes = _axes()
        bounds = np.linspace(0, len(axes[2]), world + 1, dtype=int)
        start, stop = int(bounds[rank]), int(bounds[rank + 1])
        root = world - 1
        spec = _two_rows()
        mesh = build_bodies_mesh(spec)
        for prefetch in (False, True):
            options = dict(ns_flag=1, density_mode="exact", tolerance=1e-12, **ib_motion_kwargs(spec, mesh))
            ib = DistributedImmersedBoundary3D(mesh, axes, owned_z_start=start, owned_z_stop=stop, root=root,
                                               geometry_prefetch=prefetch, **options)
            reference = ImmersedBoundary3D(mesh, axes, **options) if rank == root else None
            initial = _state((axes[0], axes[1], axes[2][start:stop]))
            for time, dt in ((.025, .01), (.0125, .01), (.025, .01)):
                if prefetch:
                    ib.prepare_step(time - dt, dt)
                q = torch.as_tensor(initial.copy())
                diagnostic = ib.apply(q, dt, time)
                gathered = [None] * world if rank == root else None
                dist.gather_object(q.numpy(), gathered, dst=root)
                if rank == root:
                    expected = _state(axes)
                    ref = reference.apply(expected, dt, time)
                    np.testing.assert_allclose(np.concatenate(gathered, axis=1), expected, rtol=0., atol=3e-14)
                    for name in ("force", "torque", "body_force", "body_torque"):
                        np.testing.assert_allclose(diagnostic[name], ref[name], rtol=1e-10, atol=3e-13)
                    assert diagnostic["body_names"] == ["front", "rear"]
            ib.close()
        if rank == root:
            Path(result_path).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_distributed_multibody_projection_matches_the_serial_reference(tmp_path):
    import torch.multiprocessing as mp
    result = tmp_path / "result.txt"
    mp.spawn(_distributed_worker, args=(2, "file://" + str(tmp_path / "group"), str(result)), nprocs=2, join=True)
    assert result.read_text() == "ok"


def test_serial_harness_runs_a_two_row_rotor_and_guards_restart(tmp_path):
    from pycartcaas.core3d.harness import case_spec, run_case
    spec = case_spec("rotor_ns")
    for key in ("geometry", "omega", "rotation_center"):
        spec.pop(key, None)
    spec["bodies"] = [
        {"name": "front", "geometry": {"type": "rotor", "blades": 3, "root_radius": .2, "tip_radius": .9, "chord": .4,
                                       "pitch_degrees": 20., "camber": .025, "center": [0., 0., -.45]},
         "omega": [0., 0., .24], "rotation_center": [0., 0., -.45]},
        {"name": "rear", "geometry": {"type": "rotor", "blades": 2, "root_radius": .2, "tip_radius": .8, "chord": .4,
                                      "pitch_degrees": -20., "camber": -.025, "center": [0., 0., .45]},
         "omega": [0., 0., -.24], "rotation_center": [0., 0., .45]}]
    spec["end_time"] = .008
    spec["sample_every"] = 1
    out = tmp_path / "two_rows"
    report = run_case(spec, out, make_plots=False)
    assert report["status"] == "passed", report["checks"]
    ib = report["final_diagnostics"]["ib"]
    assert ib["body_names"] == ["front", "rear"] and np.shape(ib["body_force"]) == (2, 3)
    assert ib["wall_error_max"] < 1e-8
    loads = np.loadtxt(out / "body_loads.csv", delimiter=",", skiprows=1, ndmin=2)
    history = np.loadtxt(out / "history.csv", delimiter=",", skiprows=1, ndmin=2)
    assert loads.shape == (len(history), 2 + 2 * 6)
    np.testing.assert_array_equal(loads[0, 2:], 0.)                 # t=0 row: no measured step yet
    bodies = json.loads((out / "bodies.json").read_text())["bodies"]
    assert [b["name"] for b in bodies] == ["front", "rear"]
    rows = {row["name"]: row for row in report["physical_evidence"]["bodies"]}
    assert rows["front"]["blades"] == 3 and rows["rear"]["blades"] == 2
    assert rows["front"]["omega_sign_along_first_axis"] == 1. and rows["rear"]["omega_sign_along_first_axis"] == -1.
    spec["end_time"] = .016
    spec["bodies"][1]["omega"] = [0., 0., -.3]
    with pytest.raises(ValueError, match="bodies differs"):
        run_case(spec, tmp_path / "changed", restart=out / "checkpoint.npz", make_plots=False)


def _analytic_blade(r0=.3, r1=1., chord=.25, stagger=-45., camber=.04, thickness=.08, stations=40, points=60):
    """Closed blade surface (open root/tip) whose cylindrical sections have a known camber line."""
    xi = .5 * (1 - np.cos(np.linspace(0., math.pi, points)))
    radii = np.linspace(r0, r1, stations)
    gamma = math.radians(stagger)
    rings = []
    for r in radii:
        mean = 4 * camber * chord * xi * (1 - xi)
        half = .5 * thickness * chord * 4 * np.sqrt(np.maximum(xi * (1 - xi), 0.)) * (1 - .3 * xi)
        upper = np.column_stack((xi * chord, mean + half))
        lower = np.column_stack((xi * chord, mean - half))
        loop = np.vstack((upper, lower[-2:0:-1]))
        a = loop[:, 0] * math.cos(gamma) - loop[:, 1] * math.sin(gamma)
        s = loop[:, 0] * math.sin(gamma) + loop[:, 1] * math.cos(gamma)
        theta = s / r
        rings.append(np.column_stack((a, r * np.cos(theta), r * np.sin(theta))))
    m = len(rings[0])
    vertices = np.vstack(rings)
    faces = []
    for k in range(stations - 1):
        for j in range(m):
            a0, a1 = k * m + j, k * m + (j + 1) % m
            b0, b1 = a0 + m, a1 + m
            faces += [(a0, b0, a1), (a1, b0, b1)]
    return vertices, np.asarray(faces), dict(chord=chord, gamma=gamma, camber=camber)


def test_camber_extraction_recovers_an_analytic_camber_line():
    from pycartcaas.geometry3d.camber import camber_row_surface, extract_camber_table
    vertices, faces, known = _analytic_blade()
    table = extract_camber_table(vertices, faces, axis=(1., 0., 0.), stations=9, chord_points=31, root_margin=.05, tip_cut=.95)
    chord, gamma, camber = known["chord"], known["gamma"], known["camber"]
    e1 = np.asarray(table["frame_e1"])
    theta0 = math.atan2(e1[2], e1[1])          # table azimuths are measured from e1, the blade's mean azimuth
    for station in table["stations"]:
        assert station["section_loops"] == 1
        assert station["chord"] == pytest.approx(chord, rel=2e-3)
        assert station["stagger_degrees_from_axis"] == pytest.approx(math.degrees(gamma), abs=1.5)
        a, s = np.asarray(station["axial"]), (np.asarray(station["theta"]) + theta0) * station["r"]
        # Back to the blade-chord frame: the camber offset is 4 c f xi (1 - xi).
        x = a * math.cos(gamma) + s * math.sin(gamma)
        y = -a * math.sin(gamma) + s * math.cos(gamma)
        np.testing.assert_allclose(y, 4 * camber * chord * (x / chord) * (1 - x / chord), atol=2e-3 * chord)
        assert station["max_camber_over_chord"] == pytest.approx(camber, abs=2e-3)
    mesh = camber_row_surface(dict(type="camber_row", blades=3, **{k: table[k] for k in ("axis", "center", "frame_e1", "stations")}), .02)
    assert mesh.metadata["zero_thickness"] and mesh.metadata["blades"] == 3
    quality = mesh.quality_report()
    assert quality["nonmanifold_edges"] == 0 and quality["inconsistent_interior_edges"] == 0
    assert .9 < quality["edge_mean"] / .02 < 1.25
    mesh.vertex_quadrature()


def test_cror_case_places_two_counter_rotating_rows_inside_the_uniform_block():
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.mesh import ib_reference_axes, physical_axes
    from pycartcaas.core3d.resource_plan import plan_resources
    path = ROOT / "examples/three_dimensional/configs/cror_11x9/cror_11x9_ns_h64_smoke.json"
    spec = resolve_case_paths(json.loads(path.read_text()), path)
    mesh = build_bodies_mesh(spec)
    rows = {row["name"]: row for row in rotor_rows(mesh)}
    assert rows["front_row"]["blades"] == 11 and rows["rear_row"]["blades"] == 9
    assert rows["front_row"]["omega_sign_along_first_axis"] == 1. and rows["rear_row"]["omega_sign_along_first_axis"] == -1.
    assert rows["front_row"]["tip_radius"] == pytest.approx(.99, abs=1e-3)
    entries = mesh_bodies(mesh)
    front = mesh.vertices[entries[0]["vertex_start"]:entries[0]["vertex_stop"]]
    rear = mesh.vertices[entries[1]["vertex_start"]:entries[1]["vertex_stop"]]
    assert front[:, 2].max() < rear[:, 2].min()                    # front row upstream of the rear row (+z flow)
    lo, hi = swept_bounds(mesh)
    assert hi[0] < 1. and lo[2] > -.4 and hi[2] < .4
    cfg = CaseConfig3D.from_dict(dict(spec["config"], device="cpu"))   # configuration only; no solver is built
    ib_reference_axes(cfg, physical_axes(cfg), mesh.vertices, bodies=entries, distribution_flag=3)
    plan = plan_resources(spec, world_size=8, measure_surface=True)
    assert plan["surface"]["marker_count"] == len(mesh.vertices)
    # Marker spacing of the staggered camber lattice (h = 1/64, surface edge 1.15 h). Markers closer
    # than the kernel spacing make the influence matrix stiff: the earlier unstaggered lattice had a
    # mean nearest distance of 0.98 h and needed 2.6x more root PCG iterations.
    from scipy.spatial import cKDTree
    nearest = cKDTree(mesh.vertices).query(mesh.vertices, k=2)[0][:, 1] / (1 / 64)
    assert nearest.mean() > 1.05 and np.percentile(nearest, 5) > .8 and nearest.min() > .6


def _gpu_worker(rank, filename, fast):
    import os
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d import CaseConfig3D, conservative
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    if fast:
        os.environ["PCC_IB_ROOT_FAST"] = "block=cols16_r256_pipe,iters=1,predict,precapture,async,morton,devpose"
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method="file://" + filename, rank=rank, world_size=2, timeout=timedelta(seconds=180))
    try:
        cfg = CaseConfig3D(nx=20, ny=20, nz=28, length_x=2., length_y=2., length_z=2.8, ns_flag=1, reference_velocity=.24,
                           reynolds=100, viscous_scheme="direct_laplacian", freestream_velocity=(0., 0., .05),
                           boundary_condition="nonlinear_pml", pml_cells=4, sponge_cells=0, filter_sigma=.01,
                           dc_filter_enabled=True, backend="torch", device=f"cuda:{rank}")
        spec = {"surface_edge": .11, "bodies": [
            {"name": "front", "geometry": _rotor(3, .5, -.3, 18.), "omega": [0., 0., .24], "rotation_center": [0., 0., -.3]},
            {"name": "rear", "geometry": _rotor(2, .45, .3, -18.), "omega": [0., 0., -.24], "rotation_center": [0., 0., .3]}]}
        mesh = build_bodies_mesh(spec)
        reference, actual = DistributedSolver3D.initialize(cfg), DistributedSolver3D.initialize(cfg)
        for solver, device_resident in ((reference, False), (actual, True)):
            solver.ib = DistributedImmersedBoundary3D(
                mesh, solver.global_axes, owned_z_start=solver.layout.z_start, owned_z_stop=solver.layout.z_stop,
                ns_flag=1, density_mode="exact", distribution_flag=3, linear_solver="root_gpu", root_gpu_dense_limit=0,
                root_gpu_graph_batch_size=8 if device_resident else 0, root_gpu_coalesced_blocks=device_resident,
                gpu_projection=device_resident, geometry_prefetch=device_resident, tolerance=1e-10,
                **ib_motion_kwargs(spec, mesh))
            z, y, x = np.meshgrid(solver.state.z, solver.state.y, solver.state.x, indexing="ij")
            rho = 1. + .02 * np.sin(x + 2 * y + z)
            velocity = np.stack([cfg.velocity[i] + .01 * np.cos(x + i * y + 2 * z) for i in range(3)])
            pressure = 1 / cfg.gamma + .006 * np.cos(7 * z + 2 * x)
            backend = solver.state.backend
            solver.state.q = conservative(backend.asarray(rho), backend.asarray(velocity), backend.asarray(pressure), cfg.gamma, backend)
            solver.project_initial_boundary(.002)
        for _ in range(4):
            expected, observed = reference.step(.002), actual.step(.002)
            torch.testing.assert_close(actual.state.q, reference.state.q, rtol=0., atol=5e-12)
            for name in ("force", "torque", "body_force", "body_torque"):
                np.testing.assert_allclose(observed["ib"][name], expected["ib"][name], rtol=1e-9, atol=3e-10)
            assert observed["ib"]["body_names"] == ["front", "rear"]
            assert observed["ib"]["ib_projection_execution"] == "gpu_resident"
            assert observed["ib"]["wall_error_max"] < 1e-9
        actual.ib.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not __import__("torch").cuda.is_available() or __import__("torch").cuda.device_count() < 2,
                    reason="Needs two idle CUDA GPUs")
@pytest.mark.parametrize("fast", [False, True])
def test_two_gpu_multibody_device_projection_matches_the_host_root_path(tmp_path, fast):
    pytest.importorskip("cupy")
    import torch.multiprocessing as mp
    mp.spawn(_gpu_worker, args=(str(tmp_path / "init"), fast), nprocs=2, join=True)


def _grouped_worker(rank, world, init_method, result_path):
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.bodies import motion_list, submesh
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.distributed_ib_groups import GroupedImmersedBoundary3D, per_body_groups
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=90))
    try:
        axes = _axes()
        layouts = [(0, 10), (10, 20)]
        start, stop = layouts[rank]
        spec = _two_rows(gap=1.)
        mesh = build_bodies_mesh(spec)
        roots, groups = per_body_groups(mesh, layouts, axes[2], .1, 3)
        assert roots == [0, 1] and groups == [[0], [1]]
        options = dict(ns_flag=1, density_mode="exact", distribution_flag=3, tolerance=1e-12)
        members = [DistributedImmersedBoundary3D(submesh(mesh, g), axes, owned_z_start=start, owned_z_stop=stop, root=r,
                                                 bodies=motion_list(submesh(mesh, g)), **options) for r, g in zip(roots, groups)]
        grouped = GroupedImmersedBoundary3D(members, groups)
        single = DistributedImmersedBoundary3D(mesh, axes, owned_z_start=start, owned_z_stop=stop, root=1,
                                               **ib_motion_kwargs(spec, mesh), **options)
        assert grouped.root == [0, 1] and grouped.body_names == ("front", "rear")
        initial = _state((axes[0], axes[1], axes[2][start:stop]))
        for time in (.025, .0125, .025):
            q_grouped, q_single = torch.as_tensor(initial.copy()), torch.as_tensor(initial.copy())
            d_grouped, d_single = grouped.apply(q_grouped, .01, time), single.apply(q_single, .01, time)
            np.testing.assert_allclose(q_grouped.numpy(), q_single.numpy(), rtol=0., atol=1e-11)
            for name in ("force", "torque", "body_force", "body_torque", "work_rate", "surface_work_rate"):
                np.testing.assert_allclose(d_grouped[name], d_single[name], rtol=1e-8, atol=1e-11)
            assert d_grouped["wall_error_max"] < 1e-10 and d_grouped["body_names"] == ["front", "rear"]
            assert [g["root"] for g in d_grouped["ib_groups"]] == [0, 1]
        assert grouped.maximum_wall_speed(.3) == pytest.approx(single.maximum_wall_speed(.3), rel=1e-12)
        grouped.close(); single.close()
        if rank == 0:
            Path(result_path).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_grouped_roots_match_the_single_root_projection(tmp_path):
    import torch.multiprocessing as mp
    result = tmp_path / "result.txt"
    mp.spawn(_grouped_worker, args=(2, "file://" + str(tmp_path / "group"), str(result)), nprocs=2, join=True)
    assert result.read_text() == "ok"


def test_rows_too_close_for_separate_roots_are_rejected():
    from pycartcaas.core3d.distributed_ib_groups import per_body_groups
    mesh = build_bodies_mesh(_two_rows(gap=.32))
    with pytest.raises(ValueError, match="swept support boxes overlap"):
        per_body_groups(mesh, [(0, 10), (10, 20)], _axes()[2], .1, 3)
    roots, groups = per_body_groups(mesh, [(0, 20), (20, 21)], _axes()[2], .1, 3)
    assert roots == [0] and groups == [[0, 1]]          # same root: one joint group, no restriction


def test_per_body_roots_require_permanently_disjoint_support():
    from pycartcaas.core3d.distributed_ib_groups import per_body_groups
    spec = _two_rows(gap=1.)
    layouts = [(0, 10), (10, 20)]
    mesh = build_bodies_mesh(spec)
    assert per_body_groups(mesh, layouts, _axes()[2], .1, 3, ('z',))[0] == [0, 1]
    across_seam = build_bodies_mesh(_two_rows(gap=1.66))
    with pytest.raises(ValueError, match="separating axis"):
        per_body_groups(across_seam, layouts, _axes()[2], (.1, .1, .1), 3, periodic_axes=('z',))
    with pytest.raises(ValueError, match="separating axis"):
        per_body_groups(mesh, layouts, _axes()[2], (.1, .1, .24), 3)
    spec['bodies'][0]['translation_velocity'] = [0., 0., .01]
    with pytest.raises(ValueError, match="separating axis"):
        per_body_groups(build_bodies_mesh(spec), layouts, _axes()[2], .1, 3)


def _gpu_grouped_worker(rank, filename, fast, wall):
    import os
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d import CaseConfig3D, conservative
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.distributed_harness import _grouped_ib
    if fast:
        os.environ["PCC_IB_ROOT_FAST"] = "block=cols16_r256_pipe,iters=1,predict,precapture,async,morton,devpose"
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method="file://" + filename, rank=rank, world_size=2, timeout=timedelta(seconds=180))
    try:
        cfg = CaseConfig3D(nx=20, ny=20, nz=28, length_x=2., length_y=2., length_z=2.8, ns_flag=1, reference_velocity=.24,
                           reynolds=100, viscous_scheme="direct_laplacian", freestream_velocity=(0., 0., .05),
                           boundary_condition="nonlinear_pml", pml_cells=4, sponge_cells=0, filter_sigma=.01,
                           dc_filter_enabled=True, backend="torch", device=f"cuda:{rank}")
        spec = {"surface_edge": .11, "bodies": [
            {"name": "front", "geometry": _rotor(3, .5, -.4, 18.), "omega": [0., 0., .24], "rotation_center": [0., 0., -.4]},
            {"name": "rear", "geometry": _rotor(2, .45, .4, -18.), "omega": [0., 0., -.24], "rotation_center": [0., 0., .4]}]}
        mesh = build_bodies_mesh(spec)
        options = dict(ns_flag=int(not wall), density_mode="exact", distribution_flag=3, linear_solver="root_gpu",
                       root_gpu_dense_limit=0, root_gpu_block_size=32 if wall else 256,
                       root_gpu_graph_batch_size=0 if wall else 8, root_gpu_coalesced_blocks=not wall,
                       gpu_projection=True, periodic_axes=cfg.periodic_axes, geometry_prefetch=True, tolerance=1e-10)
        single, grouped = DistributedSolver3D.initialize(cfg), DistributedSolver3D.initialize(cfg)
        single.ib = DistributedImmersedBoundary3D(mesh, single.global_axes, owned_z_start=single.layout.z_start,
                                                  owned_z_stop=single.layout.z_stop, root=0, **ib_motion_kwargs(spec, mesh), **options)
        grouped.ib = _grouped_ib(spec, grouped, mesh, 2, grouped.global_axes, options, cfg.spacing)
        assert grouped.ib.root == [0, 1]
        if wall:
            from pycartcaas.core3d.distributed_wall import DistributedWallModelBoundary
            from pycartcaas.core3d.wall_model import EquilibriumWallModel
            for solver in (single, grouped):
                solver.ib = DistributedWallModelBoundary(solver.ib, EquilibriumWallModel(cfg, .21))
        for solver in (single, grouped):
            z, y, x = np.meshgrid(solver.state.z, solver.state.y, solver.state.x, indexing="ij")
            rho = 1. + .02 * np.sin(x + 2 * y + z)
            velocity = np.stack([cfg.velocity[i] + .01 * np.cos(x + i * y + 2 * z) for i in range(3)])
            pressure = 1 / cfg.gamma + .006 * np.cos(7 * z + 2 * x)
            backend = solver.state.backend
            solver.state.q = conservative(backend.asarray(rho), backend.asarray(velocity), backend.asarray(pressure), cfg.gamma, backend)
            solver.project_initial_boundary(.002)
        for _ in range(4):
            expected, observed = single.step(.002), grouped.step(.002)
            torch.testing.assert_close(grouped.state.q, single.state.q, rtol=0., atol=1e-10)
            for name in ("force", "torque", "body_force", "body_torque"):
                np.testing.assert_allclose(observed["ib"][name], expected["ib"][name], rtol=1e-7, atol=1e-9)
            assert [g["root"] for g in observed["ib"]["ib_groups"]] == [0, 1]
            assert observed["ib"]["wall_error_max"] < 1e-9
            if wall:
                for key, value in expected['ib']['wall_model'].items():
                    np.testing.assert_allclose(observed['ib']['wall_model'][key], value, rtol=1e-8, atol=1e-11)
                np.testing.assert_allclose(grouped.ib.last_point_force_density, single.ib.last_point_force_density,
                                           rtol=1e-7, atol=1e-8)
        single.ib.close(); grouped.ib.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not __import__("torch").cuda.is_available() or __import__("torch").cuda.device_count() < 2,
                    reason="Needs two idle CUDA GPUs")
@pytest.mark.parametrize("fast,wall", [(False, False), (True, False), (False, True)])
def test_two_gpu_grouped_roots_match_the_single_root_steps(tmp_path, fast, wall):
    pytest.importorskip("cupy")
    import torch.multiprocessing as mp
    mp.spawn(_gpu_grouped_worker, args=(str(tmp_path / "init"), fast, wall), nprocs=2, join=True)
