"""Device-resident IB projection (ImmersedBoundary3D(linear_solver='torch_resident'), core3d/ib_resident.py) on CPU
Torch tensors against the CPU sparse path: momentum and exact density modes, no-slip, Euler normal-only and the
wall-model constraint, the wall-model load, and the Torch Spalding solve."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
torch = pytest.importorskip('torch')

from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402
from pycartcaas.core3d.ib import ImmersedBoundary3D  # noqa: E402
from pycartcaas.core3d.wall_model import EquilibriumWallModel  # noqa: E402


def fluid_config(re=2.0e5):
    return CaseConfig3D(ns_flag=1, viscous_scheme='energy_stable', reynolds=re, reference_velocity=1.0,
                        reference_length=1.0, viscosity_law='constant')


def axes(n=24, h=.1):
    a = (np.arange(n) - (n - 1) / 2) * h
    return a, a.copy(), a.copy()


def sphere_mesh(radius=.62, count=180):
    k = np.arange(count) + .5
    phi = np.arccos(1 - 2 * k / count)
    theta = math.pi * (1 + 5 ** .5) * k
    normals = np.column_stack((np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)))
    areas = np.full(count, 4 * math.pi * radius ** 2 / count)
    return SimpleNamespace(vertex_quadrature=lambda: (radius * normals, normals.copy(), areas), metadata={})


def plane_mesh(n=6, half=.3):
    x, y = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    normals = np.tile([0., 0., 1.], (len(points), 1))
    areas = np.full(len(points), (2 * half / (n - 1)) ** 2)
    return SimpleNamespace(vertex_quadrature=lambda: (points, normals, areas), metadata={})


def flow_state(a, seed=5):
    rng = np.random.default_rng(seed)
    shape = tuple(len(v) for v in a[::-1])
    q = np.zeros((5,) + shape)
    q[0] = 1. + .02 * rng.standard_normal(shape)
    velocity = np.array([.13, -.07, .11])[:, None, None, None] + .03 * rng.standard_normal((3,) + shape)
    q[1:4] = q[0] * velocity
    q[4] = 1 / 1.4 / .4 + .5 * q[0] * (velocity * velocity).sum(axis=0)
    return q


DEVICES = ('cpu',) + (('cuda',) if torch.cuda.is_available() else ())


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('density_mode', ('momentum', 'exact'))
@pytest.mark.parametrize('case', ('noslip', 'euler', 'wall_model'))
def test_resident_matches_cpu_path(density_mode, case, device):
    a = axes()
    config = fluid_config()
    kwargs = dict(distribution_flag=3, density_mode=density_mode)
    if case == 'euler':
        kwargs['ns_flag'] = 0
    if case == 'wall_model':
        mesh = plane_mesh()
        make = lambda: dict(wall_model=EquilibriumWallModel(config, .3))
    else:
        mesh = sphere_mesh()
        make = dict
    cpu = ImmersedBoundary3D(mesh, a, linear_solver='direct', **kwargs, **make())
    dev = ImmersedBoundary3D(mesh, a, linear_solver='torch_resident', **kwargs, **make())
    q = flow_state(a)
    q_cpu = q.copy()
    q_dev = torch.tensor(q, device=device)
    d_cpu = cpu.apply(q_cpu, 1e-3, 0.0)
    d_dev = dev.apply(q_dev, 1e-3, 0.0)
    assert np.allclose(q_dev.cpu().numpy(), q_cpu, rtol=0, atol=1e-13)
    for key in ('force', 'torque'):
        assert np.allclose(d_dev[key], d_cpu[key], rtol=1e-10, atol=1e-12)
    for key in ('wall_slip_linf', 'normal_slip_linf', 'work_rate', 'surface_work_rate', 'projection_dissipation_rate'):
        assert d_dev[key] == pytest.approx(d_cpu[key], rel=1e-8, abs=1e-12)
    assert d_dev['normal_slip_linf'] < 1e-8
    assert np.allclose(dev.last_point_force, cpu.last_point_force, rtol=1e-9, atol=1e-11)
    if case == 'wall_model':
        for key in ('u_tau_mean', 'tau_w_mean', 'probe_yplus_mean'):
            assert d_dev['wall_model'][key] == pytest.approx(d_cpu['wall_model'][key], rel=1e-12)
    # the cached LU is reused on the next projection
    dev.apply(q_dev, 1e-3, 0.0)
    assert dev.factorizations == 1


@pytest.mark.parametrize('device', DEVICES)
def test_torch_spalding_matches_numpy(device):
    wm = EquilibriumWallModel(fluid_config(), .1)
    re = np.concatenate([[0.0], np.logspace(-6, 10, 400)])
    u_np = wm.uplus(re)
    u_t = wm.uplus_torch(torch.tensor(re, device=device)).cpu().numpy()
    assert np.allclose(u_t, u_np, rtol=1e-13, atol=0)
    assert u_t[0] == 0.0
    assert np.allclose(u_t[1:] * wm.yplus(u_t[1:]), re[1:], rtol=1e-12)


def test_resident_requires_float64_torch_state():
    a = axes()
    ib = ImmersedBoundary3D(sphere_mesh(), a, distribution_flag=3, linear_solver='torch_resident')
    with pytest.raises(ValueError):
        ib.apply(flow_state(a), 1e-3, 0.0)
