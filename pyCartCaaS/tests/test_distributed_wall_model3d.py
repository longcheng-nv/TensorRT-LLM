"""Owned-slab WMLES must reproduce the serial rotating-wall source at a slab interface."""
from datetime import timedelta

import numpy as np
import pytest

from pycartcaas.core3d.bodies import build_bodies_mesh, motion_list
from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.ib import ImmersedBoundary3D
from pycartcaas.core3d.wall_model import EquilibriumWallModel


def _state(axes):
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
    rho = 1 + .03 * np.sin(2*x + z)
    velocity = np.array([.17 + .04*np.cos(y+z), .04*np.sin(x-y), .1 + .02*np.cos(x+z)])
    pressure = .7 + .02 * np.sin(y-z)
    return np.stack([rho, *(rho*velocity), pressure/.4 + .5*rho*np.sum(velocity**2, axis=0)])


def _compare(rank, rendezvous, cuda=False):
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.distributed_wall import DistributedWallModelBoundary

    device = torch.device('cuda', rank) if cuda else torch.device('cpu')
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group('nccl' if cuda else 'gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        axes = tuple((np.arange(24)-11.5)*.1 for _ in range(3))
        bodies = []
        for name, x, spin in [('front', -.38, .25), ('rear', .38, -.18)]:
            center = [x, 0., 0.]
            bodies.append(dict(name=name, geometry=dict(type='sphere', radius=.22, center=center),
                               omega=[0., 0., spin], rotation_center=center))
        mesh = build_bodies_mesh(dict(bodies=bodies, surface_edge=.16))
        config = CaseConfig3D(ns_flag=1, viscosity_law='sutherland', reynolds=660000.,
                              reference_velocity=.5, reference_length=.22)
        model = EquilibriumWallModel(config, .21)
        common = dict(bodies=motion_list(mesh), density_mode='exact', tolerance=1e-12,
                      distribution_flag=3, local_spacing=(.1, .1, .1))
        z0, z1 = rank*12, (rank+1)*12
        solver = (dict(linear_solver='root_gpu', gpu_projection=True, root_gpu_dense_limit=0,
                       root_gpu_block_size=32) if cuda else {})
        normal = DistributedImmersedBoundary3D(mesh, axes, ns_flag=0, root=1,
                                               owned_z_start=z0, owned_z_stop=z1, **solver, **common)
        boundary = DistributedWallModelBoundary(normal, model)
        reference = ImmersedBoundary3D(mesh, axes, ns_flag=1, wall_model=model, **common)
        for time, weight in [(0., 0.), (.015, 1.), (.008, .25), (.015, 2/3)]:
            whole = _state(axes)
            storage = torch.full((5, 16, 24, 24), -777., dtype=torch.float64, device=device)
            local = storage[:, 2:-2]
            local.copy_(torch.from_numpy(whole[:, z0:z1]))
            expect = reference.apply(whole, .001, time, source_weight=weight)
            actual = boundary.apply(local, .001, time, source_weight=weight)
            np.testing.assert_allclose(local.cpu().numpy(), whole[:, z0:z1], atol=3e-13, rtol=0)
            assert (storage[:, :2] == -777.).all() and (storage[:, -2:] == -777.).all()
            for key in ('force', 'torque', 'body_force', 'body_torque'):
                np.testing.assert_allclose(actual[key], expect[key], rtol=1e-10, atol=2e-12)
            for key, value in expect['wall_model'].items():
                assert actual['wall_model'][key] == pytest.approx(value, rel=2e-11, abs=1e-14)
            assert actual['normal_slip_linf'] < 1e-10
            assert actual['wall_model']['force_balance_error'] < 1e-13
            if weight == 0.:
                assert actual['wall_model']['shear_force_on_body'] == [0., 0., 0.]
        boundary.close()
    finally:
        dist.destroy_process_group()


def test_rotating_wall_source_across_two_slabs(tmp_path):
    torch = pytest.importorskip('torch')
    torch.multiprocessing.spawn(_compare, args=((tmp_path/'rendezvous').as_uri(),), nprocs=2)


def test_gpu_normal_and_wall_stress_cross_two_owned_slabs(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('cupy')
    if torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
        pytest.skip('two NCCL GPUs required')
    torch.multiprocessing.spawn(_compare, args=((tmp_path/'rendezvous').as_uri(), True), nprocs=2)


def test_failed_second_normal_group_rolls_back_shear_and_all_normal_groups(monkeypatch):
    import torch
    from pycartcaas.core3d.bodies import submesh
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.distributed_ib_groups import GroupedImmersedBoundary3D
    from pycartcaas.core3d.distributed_wall import DistributedWallModelBoundary
    axes = tuple((np.arange(32)-15.5)*.1 for _ in range(3))
    bodies = [dict(name=name, geometry=dict(type='sphere', radius=.2, center=[0., 0., z]),
                   omega=[0., 0., spin], rotation_center=[0., 0., z])
              for name, z, spin in [('front', -.55, .25), ('rear', .55, -.18)]]
    mesh = build_bodies_mesh(dict(bodies=bodies, surface_edge=.16))
    parts = [submesh(mesh, [i]) for i in range(2)]
    members = [DistributedImmersedBoundary3D(part, axes, bodies=motion_list(part), ns_flag=0,
               owned_z_start=0, owned_z_stop=32, root=0, density_mode='exact', distribution_flag=3)
               for part in parts]
    model = EquilibriumWallModel(CaseConfig3D(ns_flag=1, reynolds=660000.), .21)
    wall = DistributedWallModelBoundary(GroupedImmersedBoundary3D(members, [[0], [1]]), model)
    q = torch.from_numpy(_state(axes))
    previous = wall.apply(q, .001, .01)
    state, force = q.clone(), wall.last_point_force.copy()
    def reject(*args):
        raise RuntimeError('second row rejected')
    with monkeypatch.context() as patch:
        patch.setattr(members[1], '_root_projection', reject)
        with pytest.raises(RuntimeError, match='second row rejected'):
            wall.apply(q, .001, .02)
    torch.testing.assert_close(q, state, rtol=0., atol=0.)
    np.testing.assert_array_equal(wall.last_point_force, force)
    assert wall.last_diagnostics is previous
    assert wall.apply(q, .001, .02)['normal_slip_linf'] < 1e-9
    wall.close()


def _verify_split_group_retry(rank, rendezvous):
    from contextlib import nullcontext
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.bodies import submesh
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.distributed_ib_groups import GroupedImmersedBoundary3D
    from pycartcaas.core3d.distributed_wall import DistributedWallModelBoundary
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        axes = tuple((np.arange(28)-13.5)*.1 for _ in range(3))
        bodies = [dict(name=name, geometry=dict(type='sphere', radius=.2, center=[x, 0., 0.]),
                       rotation_center=[x, 0., 0.], omega=[0., 0., spin])
                  for name, x, spin in [('left', -.48, .25), ('right', .48, -.18)]]
        mesh = build_bodies_mesh(dict(bodies=bodies, surface_edge=.16))
        z0, z1 = rank*14, (rank+1)*14
        groups = []
        for i in range(2):
            part = submesh(mesh, [i])
            groups.append(DistributedImmersedBoundary3D(part, axes, bodies=motion_list(part), ns_flag=0,
                          root=i, owned_z_start=z0, owned_z_stop=z1, density_mode='exact', distribution_flag=3,
                          linear_solver='root_gpu', gpu_projection=True, root_gpu_dense_limit=0, root_gpu_block_size=32))
        model = EquilibriumWallModel(CaseConfig3D(ns_flag=1, reynolds=660000.), .21)
        wall = DistributedWallModelBoundary(GroupedImmersedBoundary3D(groups, [[0], [1]]), model)
        q = torch.tensor(_state(axes)[:, z0:z1], device=device)
        old = wall.apply(q, .001, .01)
        state, force = q.clone(), wall.last_point_force.copy()
        assert all(len(group.local_active_indices) > 0 for group in groups)
        context = (patch.object(groups[1], '_root_projection_gpu', side_effect=RuntimeError('reject second row'))
                   if rank == 1 else nullcontext())
        with context, pytest.raises(RuntimeError, match='reject second row'):
            wall.apply(q, .001, .02)
        torch.testing.assert_close(q, state, rtol=0., atol=0.)
        np.testing.assert_array_equal(wall.last_point_force, force)
        assert wall.last_diagnostics is old
        assert wall.apply(q, .001, .02)['normal_slip_linf'] < 1e-9
        wall.close()
    finally:
        dist.destroy_process_group()


def test_split_normal_roots_collective_failure_is_atomic_and_retryable(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('cupy')
    if torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
        pytest.skip('two NCCL GPUs required')
    torch.multiprocessing.spawn(_verify_split_group_retry, args=((tmp_path/'rendezvous').as_uri(),), nprocs=2)
