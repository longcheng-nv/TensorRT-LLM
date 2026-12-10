"""Equilibrium wall model (core3d/wall_model.py) and its IB coupling (ImmersedBoundary3D(wall_model=...)) on CPU:
Spalding's law inversion, no penetration after the projection, the tangential wall load tau_w A, and the body force
source of the solver."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402
from pycartcaas.core3d.ib import ImmersedBoundary3D  # noqa: E402
from pycartcaas.core3d.wall_model import EquilibriumWallModel  # noqa: E402


def fluid_config(re=1.0e4):
    return CaseConfig3D(ns_flag=1, viscous_scheme='energy_stable', reynolds=re, reference_velocity=1.0,
                        reference_length=1.0, viscosity_law='constant')


def test_spalding_inversion_limits_and_residual():
    wm = EquilibriumWallModel(fluid_config(), 0.1)
    re = np.logspace(-2, 6, 60)
    up = wm.uplus(re)
    assert np.allclose(up * wm.yplus(up), re, rtol=1e-10)
    assert up[0] == pytest.approx(math.sqrt(re[0]), rel=1e-3)          # viscous sublayer: u+ = y+
    big = up[-1]
    yp = re[-1] / big
    assert big == pytest.approx(math.log(yp) / 0.41 + 5.2, rel=2e-3)    # log layer
    assert np.all(np.diff(up) > 0)


def test_friction_velocity_matches_the_law():
    wm = EquilibriumWallModel(fluid_config(), 0.05)
    speed = np.array([0.0, 0.01, 0.2, 1.3])
    nu = np.full(4, 1e-5)
    u_tau = wm.friction_velocity(speed, nu)
    assert u_tau[0] == 0.0
    for s, ut in zip(speed[1:], u_tau[1:]):
        assert wm.yplus(s / ut) == pytest.approx(0.05 * ut / 1e-5, rel=1e-9)


def axes(n=24, h=.1):
    a = (np.arange(n) - (n - 1) / 2) * h
    return a, a.copy(), a.copy()


def plane_mesh(n=6, half=.3):
    x, y = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    normals = np.tile([0., 0., 1.], (len(points), 1))
    areas = np.full(len(points), (2 * half / (n - 1)) ** 2)
    return SimpleNamespace(vertex_quadrature=lambda: (points, normals, areas), metadata={})


def uniform_q(a, velocity):
    shape = tuple(len(v) for v in a[::-1])
    q = np.zeros((5,) + shape)
    q[0] = 1.
    for i, v in enumerate(velocity):
        q[i + 1] = v
    q[4] = 1 / 1.4 / .4 + .5 * sum(v * v for v in velocity)
    return q


def test_ib_wall_model_no_penetration_and_tangential_load():
    a = axes()
    config = fluid_config(re=2.0e5)
    wm = EquilibriumWallModel(config, 0.3)
    ib = ImmersedBoundary3D(plane_mesh(), a, distribution_flag=3, density_mode='exact', wall_model=wm)
    velocity = (.13, -.07, .11)
    q = uniform_q(a, velocity)
    dt = 1e-3
    d = ib.apply(q, dt, 0.0)
    # no penetration at the markers after the projection
    u = q[1:4] / q[0]
    flat = u.reshape(3, -1)
    trace = ib.interpolation @ flat[:, ib.operators.active_indices].T
    assert np.abs(trace[:, 2]).max() < 1e-12
    # the tangential load is tau_w A along the tangential flow, tau_w from the law at the sampled speed
    tangential = np.array(velocity[:2])
    speed = float(np.linalg.norm(tangential))
    nu = config.viscosity
    u_tau = float(wm.friction_velocity(np.array([speed]), np.array([nu]))[0])
    area = ib.areas.sum()
    expected = u_tau ** 2 * area * tangential / speed
    force = np.array(d['force'])
    assert force[:2] == pytest.approx(expected, rel=1e-6)
    assert d['wall_model']['u_tau_mean'] == pytest.approx(u_tau, rel=1e-9)
    assert d['wall_model']['probe_yplus_mean'] == pytest.approx(0.3 * u_tau / nu, rel=1e-9)


def test_ib_without_wall_model_keeps_the_no_slip_projection():
    a = axes()
    ib = ImmersedBoundary3D(plane_mesh(), a, distribution_flag=3, density_mode='exact')
    q = uniform_q(a, (.13, -.07, .11))
    ib.apply(q, 1e-3, 0.0)
    flat = (q[1:4] / q[0]).reshape(3, -1)
    trace = ib.interpolation @ flat[:, ib.operators.active_indices].T
    assert np.abs(trace).max() < 1e-12


def test_wall_model_validation():
    with pytest.raises(ValueError):
        EquilibriumWallModel(fluid_config(), 0.0)
    with pytest.raises(ValueError):
        ImmersedBoundary3D(plane_mesh(), axes(), ns_flag=0, wall_model=EquilibriumWallModel(fluid_config(), .2))


def test_body_force_source_in_the_rhs():
    import torch
    from pycartcaas.core3d.solver import Solver3D
    c = CaseConfig3D(nx=12, ny=10, nz=8, length_x=1.2, length_y=1., length_z=.8, ns_flag=1,
                     viscous_scheme='energy_stable', periodic_axes=('x', 'y', 'z'), backend='torch', device='cpu',
                     freestream_velocity=(0., 0., 0.), reference_velocity=.1, body_force=(2e-3, 0., 0.),
                     body_force_bounds=(-1e9, 1e9, -.25, .25, -1e9, 1e9))
    s = Solver3D.initialize(c)
    q = s.state.q.clone()
    q[1] += .05 * q[0]
    plain = Solver3D.initialize(CaseConfig3D(**{**c.__dict__, 'body_force': None, 'body_force_bounds': None}))
    dq_force, _ = s._rhs_coupled(q, None)
    dq_plain, _ = plain._rhs_coupled(q, None)
    diff = dq_force - dq_plain
    y = torch.as_tensor(s.state.y).view(1, -1, 1).expand(c.nz, c.ny, c.nx)
    inside = (y.abs() <= .25)
    assert torch.allclose(diff[1][inside], 2e-3 * q[0][inside])
    assert bool((diff[1][~inside] == 0).all()) and bool((diff[2:4] == 0).all())
    assert torch.allclose(diff[4][inside], 2e-3 * q[1][inside])
    with pytest.raises(ValueError):
        CaseConfig3D(body_force=(1., float('nan'), 0.))


@pytest.mark.parametrize('solver_name', ('direct', 'torch_resident'))
def test_wall_shear_is_integrated_once_per_step(solver_name):
    """The wall-model shear is an explicit source: over one SSPRK3 step (stage projections at t+dt, t+dt/2, t+dt)
    the fluid loses tau_w A dt of momentum, not (1 + 2/3 + 1/6) tau_w A dt."""
    import torch
    from pycartcaas.core3d.solver import Solver3D
    from pycartcaas.core3d.state import conservative
    from pycartcaas.backend import get_backend
    n, h = 24, .1
    c = CaseConfig3D(nx=n, ny=n, nz=n, length_x=n * h, length_y=n * h, length_z=n * h, origin=(0., 0., 0.),
                     periodic_axes=('x', 'y', 'z'), ns_flag=1, viscous_scheme='energy_stable', reynolds=2.0e5,
                     reference_velocity=1.0, viscosity_law='constant', mach=0.0, freestream_velocity=(0., 0., 0.),
                     backend='torch', device='cpu', filter_sigma=0.0, cfl=.4)
    solver0 = Solver3D.initialize(c)
    s = solver0.state
    xs, ys, zs = (np.asarray(a, dtype=np.float64) for a in (s.x, s.y, s.z))
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    points = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, zs[n // 2] + h / 2)))
    normals = np.tile([0., 0., 1.], (len(points), 1))
    mesh = SimpleNamespace(vertex_quadrature=lambda: (points, normals, np.full(len(points), h * h)), metadata={})
    wm = EquilibriumWallModel(c, .3)
    ib = ImmersedBoundary3D(mesh, (xs, ys, zs), distribution_flag=3, linear_solver=solver_name,
                            periodic_axes=('x', 'y', 'z'), wall_model=wm)
    solver = Solver3D(s, ib)
    shape = c.shape
    q = conservative(torch.ones(shape, dtype=torch.float64),
                     torch.stack([torch.full(shape, .13), torch.zeros(shape), torch.zeros(shape)]).double(),
                     torch.full(shape, 1 / 1.4, dtype=torch.float64), 1.4, get_backend('torch', 'cpu'))
    s.q.copy_(q)
    u_tau = float(wm.friction_velocity(np.array([.13]), np.array([c.viscosity]))[0])
    dt = 1e-3
    before = float(s.q[1].sum()) * h ** 3
    solver.step(dt=dt, diagnostics=False)
    lost = before - float(s.q[1].sum()) * h ** 3
    expected = u_tau ** 2 * (n * h) ** 2 * dt
    assert lost == pytest.approx(expected, rel=2e-3)
    assert solver.last_ib['force'][0] == pytest.approx(u_tau ** 2 * (n * h) ** 2, rel=2e-3)


def test_viscous_bounds_stop_the_viscous_flux_behind_a_wall():
    """With viscosity only inside |y| <= 1 - 2h, no viscous momentum crosses the wall plane y = +-1 into the
    fictitious fluid behind it (the wall model supplies the wall shear instead)."""
    import torch
    from pycartcaas.core3d.energy_viscosity import energy_rhs
    from pycartcaas.core3d.state import conservative
    from pycartcaas.backend import get_backend
    h, ny, n = 0.05, 56, 16
    base = dict(nx=n, ny=ny, nz=n, length_x=n * h, length_y=ny * h, length_z=n * h, origin=(0., -ny * h / 2, 0.),
                periodic_axes=('x', 'y', 'z'), ns_flag=1, viscous_scheme='energy_stable', reynolds=2000.,
                reference_velocity=.012, viscosity_law='constant', mach=0., freestream_velocity=(0., 0., 0.),
                backend='torch', device='cpu')
    y = (np.arange(ny) + .5) * h - ny * h / 2
    inside = np.abs(y) < 1.
    u = np.where(inside, .15 + .1 * (1 - np.abs(y)), 0.)[None, :, None] * np.ones((n, ny, n))
    q = conservative(torch.ones(u.shape, dtype=torch.float64), torch.tensor(np.stack([u, 0 * u, 0 * u])),
                     torch.full(u.shape, 1 / 1.4, dtype=torch.float64), 1.4, get_backend('torch', 'cpu'))
    outside = torch.tensor(~inside).view(1, -1, 1).expand(n, ny, n)
    leak = float(energy_rhs(q, CaseConfig3D(**base))[1][outside].sum())
    band = 1. - 2 * h
    masked = float(energy_rhs(q, CaseConfig3D(**base, viscous_bounds=(-1e9, 1e9, -band, band, -1e9, 1e9)))[1][outside].sum())
    assert leak > 0
    assert abs(masked) < 1e-2 * leak            # 0.15 % with a two-cell band (exactly 0 with three)
    with pytest.raises(ValueError):
        CaseConfig3D(**base, viscous_bounds=(0., 1., 1., -1., 0., 1.))
