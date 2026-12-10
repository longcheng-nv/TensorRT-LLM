"""Per-rank section timing (fluid / halo / IB local / IB collective) of the distributed solver."""
from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import time

import numpy as np
import pytest

from pycartcaas.core3d.section_timing import SectionTimer, rank_timing_report


def test_nested_sections_are_charged_to_the_active_section():
    timer = SectionTimer()
    timer.push("ib_local")                      # inactive outside a step: ignored
    timer.begin_step()
    time.sleep(.02)                             # fluid
    timer.push("ib_local"); time.sleep(.03)
    timer.replace("ib_collective"); time.sleep(.01)
    timer.push("halo"); time.sleep(.02)
    timer.pop(); time.sleep(.01)                # back to ib_collective
    timer.pop(); time.sleep(.01)                # back to fluid
    timer.end_step()
    timer.begin_step(); time.sleep(.01); timer.abort_step()     # a failed step is not timed
    summary = timer.summary()
    assert summary["timed_steps"] == 1 and summary["clock"] == "host"
    expected = {"fluid": .03, "ib_local": .03, "ib_collective": .02, "halo": .02}
    for section, seconds in expected.items():
        assert summary[f"{section}_ms_per_step"] == pytest.approx(1e3 * seconds, rel=.5, abs=5.)
    assert summary["step_ms_per_step"] == pytest.approx(sum(summary[f"{s}_ms_per_step"] for s in expected), rel=1e-12)
    timer.reset()
    assert timer.summary()["timed_steps"] == 0


def test_rank_timing_report_expresses_the_root_solve_in_fluid_planes():
    rows = [dict(rank=r, planes=p, fluid_ms_per_step=f, halo_ms_per_step=1., ib_local_ms_per_step=i, ib_collective_ms_per_step=2.)
            for r, p, f, i in ((0, 100, 100., 0.), (1, 50, 50., 30.), (2, 100, 100., 0.))]
    report = rank_timing_report(rows, roots=[1])
    assert report["median_fluid_ms_per_plane"] == pytest.approx(1.)
    assert report["ib_planes_equivalent"] == pytest.approx(30.)
    assert report["max_work_rank"] in (0, 2) and report["max_work_ms_per_step"] == pytest.approx(100.)
    assert [row["ib_root"] for row in report["ranks"]] == [False, True, False]


def _worker(rank, world, init_method, result_path):
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d import CaseConfig3D
    from pycartcaas.core3d.bodies import build_bodies_mesh, ib_motion_kwargs
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=120))
    try:
        cfg = CaseConfig3D(nx=16, ny=16, nz=28, length_x=1.6, length_y=1.6, length_z=2.8, ns_flag=1, reference_velocity=.24,
                           reynolds=100, viscous_scheme="direct_laplacian", freestream_velocity=(0., 0., .05),
                           boundary_condition="nonlinear_pml", pml_cells=4, sponge_cells=0, filter_sigma=.01,
                           backend="torch", device="cpu")
        spec = {"surface_edge": .12, "bodies": [
            {"name": "front", "geometry": {"type": "rotor", "blades": 3, "radius": .4, "root_radius": .12, "chord": .16,
                                           "pitch_degrees": 18., "center": [0., 0., -.3]},
             "omega": [0., 0., .2], "rotation_center": [0., 0., -.3]},
            {"name": "rear", "geometry": {"type": "rotor", "blades": 2, "radius": .36, "root_radius": .12, "chord": .16,
                                          "pitch_degrees": -18., "center": [0., 0., .3]},
             "omega": [0., 0., -.2], "rotation_center": [0., 0., .3]}]}
        mesh = build_bodies_mesh(spec)
        solver = DistributedSolver3D.initialize(cfg)
        solver.ib = DistributedImmersedBoundary3D(mesh, solver.global_axes, owned_z_start=solver.layout.z_start,
                                                  owned_z_stop=solver.layout.z_stop, root=1, ns_flag=1, density_mode="exact",
                                                  distribution_flag=3, tolerance=1e-10, **ib_motion_kwargs(spec, mesh))
        solver.project_initial_boundary(.002)
        solver.section_timer = SectionTimer(solver.state.q.device)
        started = time.perf_counter()
        for _ in range(2):
            solver.step(.002, diagnostics=False)
        wall_ms = 1e3 * (time.perf_counter() - started) / 2
        summary = dict(solver.section_timer.summary(), rank=rank, planes=solver.layout.z_stop - solver.layout.z_start)
        assert summary["timed_steps"] == 2
        for section in ("fluid", "halo", "ib_local", "ib_collective"):
            assert summary[f"{section}_ms_per_step"] > 0, section
        assert summary["step_ms_per_step"] == pytest.approx(wall_ms, rel=.1)
        gathered = [None] * world
        dist.all_gather_object(gathered, summary)
        if rank == 0:
            report = rank_timing_report(gathered, roots=[1])
            assert report["ranks"][1]["ib_root"] and report["ib_planes_equivalent"] > 0
            Path(result_path).write_text(json.dumps(report))
    finally:
        dist.destroy_process_group()


def test_two_rank_solver_records_fluid_halo_and_ib_sections(tmp_path):
    import torch.multiprocessing as mp
    result = tmp_path / "report.json"
    mp.spawn(_worker, args=(2, "file://" + str(tmp_path / "group"), str(result)), nprocs=2, join=True)
    report = json.loads(result.read_text())
    assert report["schema"] == "pycartcaas.rank-timing.v1" and len(report["ranks"]) == 2


def test_profile_window_parsing():
    from pycartcaas.core3d.nvtx import profile_window
    assert profile_window("") is None and profile_window("  ") is None
    assert profile_window("5:15") == (5, 15)
    for bad in ("5", "5:5", "7:3", "-1:4", "a:b", "3:"):
        with pytest.raises(ValueError):
            profile_window(bad)


def test_nvtx_ranges_are_balanced_and_do_not_initialise_cuda():
    """PCC_NVTX=1: section (start/end) and nested (push/pop) ranges in the timer's order, CPU only."""
    import subprocess
    import sys
    code = r'''
import time, torch
from pycartcaas.core3d import nvtx
from pycartcaas.core3d.section_timing import SectionTimer
assert nvtx.ENABLED
pushed, started, handles = [], {}, iter(range(1, 1000))
def push(name): pushed.append(name)
def pop(): pushed.pop()
def start(name):
    handle = next(handles); started[handle] = name; return handle   # without a tool NVTX returns 0 for all
def end(handle): started.pop(handle)
torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop = push, pop
torch.cuda.nvtx.range_start, torch.cuda.nvtx.range_end = start, end
timer = SectionTimer()
for abort in (False, True):
    timer.begin_step()
    assert sorted(started.values()) == ["sec:fluid", "step"]
    timer.push("ib_local")
    with nvtx.nvtx_range("ib:pose"):
        assert pushed == ["ib:pose"]
    timer.replace("ib_collective")
    with nvtx.nvtx_range("ib:bcast"):
        timer.push("halo"); assert sorted(started.values()) == ["sec:halo", "step"]; timer.pop()
    assert sorted(started.values()) == ["sec:ib_collective", "step"] and pushed == []
    timer.pop()
    assert sorted(started.values()) == ["sec:fluid", "step"]
    (timer.abort_step if abort else timer.end_step)()
    assert started == {} and pushed == []
assert timer.summary()["timed_steps"] == 1
assert not torch.cuda.is_initialized()
print("ok")
'''
    env = dict(__import__("os").environ, PCC_NVTX="1", CUDA_VISIBLE_DEVICES="")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-2000:]


def test_nvtx_helpers_are_noops_when_disabled():
    from pycartcaas.core3d import nvtx
    if nvtx.ENABLED:
        pytest.skip("PCC_NVTX is set in this environment")
    with nvtx.nvtx_range("x"):
        pass
    assert nvtx.range_start("x") is None and nvtx.range_end(None) is None
