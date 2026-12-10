"""Test unsteady Euler incidence at open faces, oblique PML transport and restart,
and propagation of acoustic and vortical waves in a periodic sponge channel. Also exercise prescribed IB wall motion."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402
from pycartcaas.core3d.incident import PlaneWaveIncidence, acoustic_wave, vortical_gust  # noqa: E402
from pycartcaas.core3d.solver import Solver3D  # noqa: E402

H = 1 / 16
M, ZETA = 0.5, math.radians(30)
U = (M * math.cos(ZETA), M * math.sin(ZETA), 0.0)


def channel(sponge=24):
    nx = 96 + 2 * sponge
    c = CaseConfig3D(nx=nx, ny=32, nz=8, length_x=nx * H, length_y=32 * H, length_z=8 * H,
                     origin=(-nx * H / 2, 0.0, 0.0), periodic_axes=('y', 'z'), ns_flag=0, mach=M,
                     freestream_velocity=U, boundary_condition='sponge', sponge_cells=sponge, sponge_strength=4.0,
                     cfl=0.5, filter_sigma=0.02, backend='torch', device='cpu', low_memory_rk=True)
    return Solver3D.initialize(c)


def run_wave(wave, periods=1.0):
    torch = pytest.importorskip("torch")
    solver = channel()
    incidence = PlaneWaveIncidence(solver, [wave])
    solver.state.q.copy_(incidence.full_field(0.0))
    solver.set_incident_field(incidence)
    period = 2 * math.pi / abs(wave[0])
    steps = int(math.ceil(periods * period / solver.estimate_dt()))
    dt = periods * period / steps
    for _ in range(steps):
        solver.step(dt=dt, diagnostics=False)
    exact = incidence.full_field(solver.state.time)
    x = torch.as_tensor(solver.state.x)
    interior = x.abs() < 2.5
    error = (solver.state.q - exact)[..., interior].abs().max().item()
    scale = (exact - incidence.full_field(solver.state.time + period / 4))[..., interior].abs().max().item()
    return error / scale


def test_convected_gust_passes_through_unchanged():
    k = np.array([2.0, math.pi, 0.0])                  # one wavelength across the periodic y span
    a = 1e-3 * np.array([-k[1], k[0], 0.0]) / np.linalg.norm(k)
    assert run_wave(vortical_gust(U, k, a)) < 1e-2


def test_acoustic_wave_passes_through_unchanged():
    ky, omega = math.pi, 5.0                           # cut on: (omega - U_y k_y)^2 > (1 - U_x^2) k_y^2
    # downstream-running root of (omega - U.k)^2 = kx^2 + ky^2
    ux, uy = U[0], U[1]
    a2 = 1 - ux * ux
    b = 2 * ux * (omega - uy * ky)
    cc = ky * ky - (omega - uy * ky) ** 2
    kx = (-b + math.sqrt(b * b - 4 * a2 * cc)) / (2 * a2)
    wave = acoustic_wave(U, omega, (kx, ky, 0.0), 1e-3)
    assert run_wave(wave) < 2e-2


def test_wave_constructors_validate():
    with pytest.raises(ValueError):
        vortical_gust(U, (1.0, 0.0, 0.0), (1e-3, 0.0, 0.0))          # not solenoidal
    with pytest.raises(ValueError):
        acoustic_wave(U, 1.0, (1.0, 0.0, 0.0), 1e-3)                  # off the dispersion relation


@pytest.mark.parametrize('wave_kind', ['gust', 'acoustic_low', 'acoustic_high'])
@pytest.mark.parametrize('ns', [0, 1])
def test_incoming_side_evolves_prescribed_euler_wave(wave_kind, ns):
    c = CaseConfig3D(nx=64, ny=32, nz=8, length_x=4, length_y=4, length_z=1,
                     periodic_axes=('y', 'z'), freestream_velocity=U, pml_cells=16,
                     ns_flag=ns, reference_velocity=M, reynolds=200, viscous_scheme='energy_stable')
    solver = Solver3D.initialize(c)
    ky = 2*math.pi/c.length_y
    k = np.array([-2. if wave_kind == 'acoustic_high' else 2., ky, 0.])
    if wave_kind == 'gust':
        wave = vortical_gust(U, k, 1.e-3*np.array([-k[1], k[0], 0.]))
    else:
        wave = acoustic_wave(U, np.dot(U,k)+np.linalg.norm(k), k, 1.e-3)
    inc = PlaneWaveIncidence(solver, [wave])
    solver.set_incident_field(inc)
    low = wave_kind != 'acoustic_high'
    assert set(inc.faces) == {low}
    x = slice(6, 10) if low else slice(-10, -6)
    assert not solver.pml_coefficients.viscosity_mask[..., x].any()
    q = inc.full_field(0.)
    dq, da = solver._rhs_coupled(q, solver.state.pml_aux)
    exact = (inc.full_field(1.e-5)-inc.full_field(-1.e-5))/(2.e-5)
    np.testing.assert_allclose(dq[..., x], exact[..., x], atol=5.e-8, rtol=1.e-5)
    np.testing.assert_allclose(da[0,...,x], 0, atol=5.e-8)
    assert not da[1:].any()
    uniform = solver.pml_coefficients.reference[:,0,0,0]
    far = -1 if low else 0
    np.testing.assert_array_equal(solver.state.q[:,0,0,far], uniform)


def test_oblique_side_transports_memory_and_restarts_with_both_incident_faces(tmp_path):
    from pycartcaas.core3d.numerics import spatial_derivative
    cfg = CaseConfig3D(nx=48, ny=24, nz=8, length_x=4, length_y=3, length_z=1,
                       periodic_axes=('y','z'), freestream_velocity=U, pml_cells=8)
    solver = Solver3D.initialize(cfg)
    coeff = solver.pml_coefficients
    assert coeff.beta[0] == pytest.approx(U[0]/(1.-U[0]**2))
    aux = solver.state.pml_aux
    aux[0,0,...,4:7] = np.sin(2*math.pi*solver.state.y/cfg.length_y)[None,:,None] * 1.e-3
    dq, da = solver._rhs_coupled(solver.state.q, aux)
    np.testing.assert_allclose(da[0], dq-U[1]*spatial_derivative(aux[0],cfg,1), atol=2.e-15)
    waves = [acoustic_wave(U, U[0]*kx+abs(kx), (kx,0,0), 1.e-3) for kx in (2.,-2.)]
    inc = PlaneWaveIncidence(solver,waves)
    assert set(inc.faces) == {True,False}
    solver.set_incident_field(inc)
    solver.step()
    path = tmp_path/'forced.npz'
    solver.save_checkpoint(path)
    resumed = Solver3D.load_checkpoint(path)
    solver.step()
    resumed.step()
    np.testing.assert_array_equal(resumed.state.q,solver.state.q)
    np.testing.assert_array_equal(resumed.state.pml_aux,solver.state.pml_aux)


@pytest.mark.parametrize('axis',[1,2])
def test_inviscid_gust_enters_high_y_or_z_face_on_reverse_mean_flow(axis):
    velocity = (.2,-.25,-.1)
    periodic = tuple(name for j,name in enumerate('xyz') if j!=axis)
    cfg = CaseConfig3D(nx=24,ny=28,nz=32,length_x=3.,length_y=3.,length_z=3.,
                       freestream_velocity=velocity,periodic_axes=periodic,pml_cells=10)
    solver = Solver3D.initialize(cfg)
    k = np.array([2*np.pi/cfg.length_x,0.,0.])
    k[axis] = -2.
    amplitude = np.zeros(3)
    amplitude[0],amplitude[axis] = -k[axis]*1.e-3,k[0]*1.e-3
    field = PlaneWaveIncidence(solver,[vortical_gust(velocity,k,amplitude)])
    solver.set_incident_field(field)
    assert set(field.faces)=={False}
    dq,da = solver._rhs_coupled(field.full_field(0.),solver.state.pml_aux)
    exact = (field.full_field(1.e-5)-field.full_field(-1.e-5))/(2.e-5)
    index = [slice(None)]*4
    index[-1-axis] = slice(-8,-6)
    np.testing.assert_allclose(dq[tuple(index)],exact[tuple(index)],rtol=1.e-5,atol=5.e-8)
    np.testing.assert_allclose(da[axis][tuple(index)],0.,atol=5.e-8)


def test_forced_compact_streamed_ns_stage_matches_dense():
    torch = pytest.importorskip("torch")
    from dataclasses import replace
    cfg = CaseConfig3D(nx=30,ny=16,nz=12,length_x=3.,length_y=2.,length_z=1.,
                       freestream_velocity=(.3,.15,-.1),periodic_axes=('y','z'),pml_cells=8,
                       backend='torch',device='cpu',ns_flag=1,viscous_scheme='energy_stable',reynolds=300.)
    dense = Solver3D.initialize(cfg)
    compact = Solver3D.initialize(replace(cfg,streamed_energy_rhs=True,persistent_rk_buffers=True,
                                          low_memory_rk=True,compact_pml_aux=True))
    for solver in (dense,compact):
        k = np.array([2.,2*math.pi/cfg.length_y,0.])
        incoming = acoustic_wave(cfg.velocity,np.dot(cfg.velocity,k)+np.linalg.norm(k),k,1.e-3)
        solver.set_incident_field(PlaneWaveIncidence(solver,[incoming]))
    for _ in range(3):
        dense.step(.001)
        compact.step(.001)
        torch.testing.assert_close(compact.state.q,dense.state.q,rtol=0.,atol=1.e-13)
        torch.testing.assert_close(compact.state.pml_aux.to_dense(),dense.state.pml_aux,rtol=0.,atol=1.e-13)


def test_wall_velocity_function_drives_the_constraint():
    torch = pytest.importorskip("torch")
    from pycartcaas.core3d.ib import ImmersedBoundary3D
    a = tuple((np.arange(24) - 11.5) * .1 for _ in range(3))
    x, y = np.meshgrid(np.linspace(-.3, .3, 6), np.linspace(-.3, .3, 6))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    normals = np.tile([0., 0., 1.], (len(points), 1))
    mesh = SimpleNamespace(vertex_quadrature=lambda: (points, normals, np.full(len(points), .0144)), metadata={})
    target = lambda t: np.tile([0., 0., 0.02 * math.cos(t)], (len(points), 1))
    for solver_name in ('direct', 'torch_resident'):
        ib = ImmersedBoundary3D(mesh, a, ns_flag=0, distribution_flag=3, linear_solver=solver_name,
                                wall_velocity_function=target)
        q = np.zeros((5, 24, 24, 24))
        q[0] = 1.0
        q[4] = 1 / 1.4 / .4
        q = torch.tensor(q) if solver_name == 'torch_resident' else q
        ib.apply(q, 1e-3, 0.7)
        qq = q.numpy() if solver_name == 'torch_resident' else q
        w = (qq[3] / qq[0]).reshape(-1)[ib.operators.active_indices]
        assert np.allclose(ib.interpolation @ w, 0.02 * math.cos(0.7), atol=1e-12)
        assert ib.maximum_wall_speed(0.7) == 0.0
    with pytest.raises(ValueError):
        ImmersedBoundary3D(mesh, a, ns_flag=0, omega=(0, 0, 1.0), wall_velocity_function=target)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_serial_sponge_restores_target_and_can_rebind_at_same_time(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    config = CaseConfig3D(nx=20, ny=12, nz=8, periodic_axes=("y", "z"), sponge_cells=5,
                          boundary_condition="sponge", freestream_velocity=(.3,.1,0.), ns_flag=0,
                          backend=backend, device="cpu", compile_rhs=False)
    solver = Solver3D.initialize(config)
    q = solver.state.backend.to_numpy
    original = q(solver.reference).copy()
    k = np.array([1.5,0.,0.])
    mode = vortical_gust(config.velocity, k, (0.,1.e-3,0.))
    incident = PlaneWaveIncidence(solver, [mode])
    solver.set_incident_field(incident)
    forced = q(solver.reference).copy()
    assert np.max(abs(forced-original)) > 1.e-4
    solver.set_incident_field(None)
    np.testing.assert_array_equal(q(solver.reference), original)
    np.testing.assert_array_equal(q(solver.state.q)[..., :3], original[..., :3])
    solver.set_incident_field(incident)
    np.testing.assert_array_equal(q(solver.reference), forced)
