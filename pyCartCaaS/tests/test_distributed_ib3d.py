"""Reference parity and collective failure contracts for owned-slab IB."""
from __future__ import annotations

from datetime import timedelta
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pycartcaas.core3d.ib import ImmersedBoundary3D


def _axes():
    return ((np.arange(18) - 8.5) * .1,
            (np.arange(18) - 8.5) * .1,
            (np.arange(20) - 9.5) * .1)


def _mesh(kind):
    if kind in ("sphere", "car", "rotor"):
        from pycartcaas.geometry3d import generate_surface
        specifications = {
            "sphere": {"type": "sphere", "radius": .23, "center": [0., 0., -.3]},
            "car": {"type": "car", "length": .8, "width": .5, "height": .35, "center": [0., 0., -.3]},
            "rotor": {"type": "rotor", "blades": 3, "radius": .4, "root_radius": .12,
                      "chord": .16, "pitch_degrees": 18., "center": [0., 0., -.3]},
        }
        return generate_surface(specifications[kind], .2 if kind == "sphere" else .16)
    x, y = np.meshgrid(np.linspace(-.3, .3, 3), np.linspace(-.3, .3, 3))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.9 if kind == "seam" else -.3)))
    normals = np.tile([0., 0., 1.], (len(points), 1))
    area = np.full(len(points), .09)
    return SimpleNamespace(vertex_quadrature=lambda: (points, normals, area), metadata={})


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


def _worker(rank, world, backend, init_method, result_path):
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend, init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=90))
    try:
        axes = _axes()
        bounds = np.linspace(0, len(axes[2]), world + 1, dtype=int)
        start, stop = int(bounds[rank]), int(bounds[rank + 1])
        root = world - 1  # Exercise a root with no surface support of its own.
        cases = [("plane", 0, "momentum", False), ("rotor", 0, "exact", True),
                 ("rotor", 1, "momentum", True), ("sphere", 1, "exact", False),
                 ("car", 1, "exact", False), ("seam", 0, "exact", False)]
        records = []
        for kind, ns_flag, density_mode, moving in cases:
            options = dict(ns_flag=ns_flag, density_mode=density_mode, tolerance=1e-12,
                omega=(.2, -.1, .3) if moving else (0., 0., 0.),
                translation_velocity=(.01, .02, -.005) if moving else (0., 0., 0.))
            if kind == "seam":
                options["periodic_axes"] = ("z",)
            ib = DistributedImmersedBoundary3D(_mesh(kind), axes, owned_z_start=start,
                owned_z_stop=stop, root=root, **options)
            reference = ImmersedBoundary3D(_mesh(kind), axes, **options) if rank == root else None
            initial = _state((axes[0], axes[1], axes[2][start:stop]))
            all_initial = _state(axes) if rank == root else None
            for time in ((.025, .0125, .025) if moving else (0., .025)):
                # Owned view has an actual channel-stride gap from two halos;
                # a flatten/reshape copy must not cause a lost in-place update.
                storage = torch.full((5, stop - start + 4, len(axes[1]), len(axes[0])), -777., device=device, dtype=torch.float64)
                q = storage[:, 2:-2]
                q.copy_(torch.as_tensor(initial, device=device))
                before = q.detach().cpu().numpy().copy()
                diagnostic = ib.apply(q, .01, time)
                actual = q.detach().cpu().numpy()
                np.testing.assert_array_equal(storage[:, :2].cpu().numpy(), -777.)
                np.testing.assert_array_equal(storage[:, -2:].cpu().numpy(), -777.)
                outside = np.ones(initial.shape[1:], dtype=bool)
                outside[ib._local_zyx] = False
                np.testing.assert_array_equal(actual[:, outside], before[:, outside])
                internal0 = before[4] - .5 * np.sum(before[1:4]**2, axis=0) / before[0]
                internal1 = actual[4] - .5 * np.sum(actual[1:4]**2, axis=0) / actual[0]
                np.testing.assert_allclose(internal1, internal0, atol=5e-16, rtol=0.)
                assert ib.matrix is None if rank != root else ib.matrix is not None
                assert diagnostic["dense_surface_matrix_allocated"] is False
                assert diagnostic["flow_communication"] == "compact_active_support_only"
                # Full field reconstruction below is solely a small-grid test
                # oracle. The implementation communicates support cells only.
                gathered = [None] * world if rank == root else None
                dist.gather_object(actual, gathered, dst=root)
                gathered_diag = [None] * world if rank == root else None
                dist.gather_object(diagnostic, gathered_diag, dst=root)
                if rank == root:
                    expected = all_initial.copy()
                    ref = reference.apply(expected, .01, time)
                    assembled = np.concatenate(gathered, axis=1)
                    if not np.allclose(assembled, expected, rtol=0., atol=3e-14):
                        np.savez(result_path + ".failure.npz", actual=assembled, expected=expected, initial=all_initial)
                        Path(result_path + ".failure.json").write_text(json.dumps({"case": [kind, ns_flag, density_mode, moving, time], "distributed": diagnostic, "reference": ref}, indent=2))
                    np.testing.assert_allclose(assembled, expected, rtol=0., atol=3e-14)
                    for name in ("force", "torque", "work_rate", "surface_work_rate", "projection_dissipation_rate"):
                        np.testing.assert_allclose(diagnostic[name], ref[name], rtol=1e-10, atol=3e-13)
                    assert all(value == diagnostic for value in gathered_diag)
                    assert diagnostic["wall_error_max"] < 1e-10
                    if density_mode == "exact":
                        assert diagnostic["exact_energy_identity_error"] < 1e-13
                        if not moving:
                            assert diagnostic["work_rate"] <= 0.
                    records.append({"kind": kind, "ns_flag": ns_flag, "density_mode": density_mode,
                        "time": time, "max_field_error": float(np.max(abs(assembled - expected))),
                        "wall_error_max": diagnostic["wall_error_max"], "force": diagnostic["force"],
                        "active_cells": diagnostic["active_cells"], "compact_exchange_peak_bytes": diagnostic["compact_exchange_peak_bytes"]})
            if moving:
                assert ib.operator_builds == 3  # constructor0 + two stage poses
                if rank == root:
                    assert ib.factorizations == 2
            else:
                assert ib.operator_builds == 1
            # Empty support on the root is legal: it must still solve the
            # complete system gathered from ranks that own the wall support.
            if rank == root and kind == "plane":
                assert len(ib.local_active_indices) == 0

        ib = DistributedImmersedBoundary3D(_mesh("plane"), axes, owned_z_start=start,
            owned_z_stop=stop, root=root)
        q = torch.as_tensor(_state((axes[0], axes[1], axes[2][start:stop])), device=device)
        if len(ib.local_active_indices):
            iz, iy, ix = (axis[0] for axis in ib._local_zyx)
            if rank == 0:
                q[0, iz, iy, ix] = -1.
        try:
            ib.apply(q, .01, 0.)
            raise AssertionError("A rank-local invalid predictor must fail collectively")
        except RuntimeError as exc:
            assert "predictor validation" in str(exc)
        q = torch.as_tensor(_state((axes[0], axes[1], axes[2][start:stop])), device=device)
        try:
            ib.apply(q, .01, float(rank) * .001)
            raise AssertionError("Different stage times must fail collectively")
        except RuntimeError as exc:
            assert "dt/time" in str(exc)
        failing = DistributedImmersedBoundary3D(_mesh("plane"), axes, owned_z_start=start,
            owned_z_stop=stop, root=root)
        if rank == root:
            def fail_factorization(rhs, rho):
                raise RuntimeError("injected sparse factorization failure")
            failing._solve_exact = fail_factorization
        before_failure = q.detach().cpu().numpy().copy()
        try:
            failing.apply(q, .01, 0.)
            raise AssertionError("A failed root solve must fail collectively without regularization")
        except RuntimeError as exc:
            assert "root solve failed" in str(exc) and "injected sparse factorization failure" in str(exc)
        np.testing.assert_array_equal(q.cpu().numpy(), before_failure)
        try:
            DistributedImmersedBoundary3D(_mesh("plane"), axes, owned_z_start=start,
                owned_z_stop=stop, root=rank)
            raise AssertionError("Different roots must fail before mismatched broadcasts")
        except RuntimeError as exc:
            assert "root must agree" in str(exc)
        if rank == root:
            Path(result_path).write_text(json.dumps({"backend": backend, "world_size": world,
                "root": root, "records": records, "collective_failure_checks": 4}, indent=2) + "\n")
    except Exception:
        import traceback
        Path(result_path + f".rank{rank}.error").write_text(traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
@pytest.mark.parametrize("backend,world", [("gloo", 3), ("nccl", 2)])
def test_owned_slab_projection_matches_single_rank(tmp_path, backend, world):
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    if backend == "nccl" and (not dist.is_nccl_available() or torch.cuda.device_count() < world):
        pytest.skip("Two CUDA devices and NCCL are required")
    init_method = "file://" + str(tmp_path / "init")
    result_path = tmp_path / "result.json"
    mp.spawn(_worker, args=(world, backend, init_method, str(result_path)), nprocs=world, join=True)
    result = json.loads(result_path.read_text())
    assert len(result["records"]) == 14
    assert result["collective_failure_checks"] == 4
    assert max(record["max_field_error"] for record in result["records"]) < 3e-14


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_single_rank_numpy_and_compact_memory_guard():
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    axes = _axes()
    ib = DistributedImmersedBoundary3D(_mesh("sphere"), axes, owned_z_start=0, owned_z_stop=len(axes[2]), tolerance=1e-12)
    reference = ImmersedBoundary3D(_mesh("sphere"), axes, density_mode="exact", tolerance=1e-12)
    q, expected = _state(axes), _state(axes)
    result, oracle = ib.apply(q, .02, 0.), reference.apply(expected, .02, 0.)
    np.testing.assert_allclose(q, expected, rtol=0., atol=3e-14)
    np.testing.assert_allclose(result["force"], oracle["force"], rtol=0., atol=3e-13)
    assert result["compact_exchange_peak_bytes"] < q.nbytes
    with pytest.raises(RuntimeError, match="max_compact_exchange_bytes"):
        DistributedImmersedBoundary3D(_mesh("sphere"), axes, owned_z_start=0,
            owned_z_stop=len(axes[2]), max_compact_exchange_bytes=1)
    with pytest.raises(RuntimeError, match="linear_solver"):
        DistributedImmersedBoundary3D(_mesh("sphere"), axes, owned_z_start=0,
            owned_z_stop=len(axes[2]), linear_solver="torch_exact")
