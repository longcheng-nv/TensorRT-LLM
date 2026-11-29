"""Independent legacy-vs-low-storage RK checks, aliases and failed stages."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.solver import Solver3D
from pycartcaas.core3d.state import conservative


def configuration(pml=True, ns_flag=1):
    return CaseConfig3D(nx=20, ny=18, nz=20, length_x=2.5, length_y=2.25, length_z=2.5,
                        backend='torch', device='cpu', compile_rhs=False, ns_flag=ns_flag,
                        viscous_scheme='energy_stable' if ns_flag else 'composed',
                        periodic_axes=() if pml else ('x', 'y', 'z'),
                        boundary_condition='nonlinear_pml', pml_cells=4,
                        freestream_velocity=(0., 0., .04), filter_sigma=.01)


def impose_manufactured(solver):
    z, y, x = np.meshgrid(solver.state.z, solver.state.y, solver.state.x, indexing='ij')
    rho = torch.as_tensor(1 + .007 * np.sin(2 * x + y + z))
    velocity = torch.as_tensor(np.array([.009 * np.sin(x + 2 * z), .006 * np.cos(y - z), .04 + .004 * np.sin(x - y)]))
    pressure = torch.as_tensor(1 / solver.config.gamma + .0003 * np.cos(x + y + 2 * z))
    solver.state.q = conservative(rho, velocity, pressure, solver.config.gamma, solver.state.backend).contiguous()
    solver._farfield(solver.state.q)
    if solver.state.pml_aux is not None:
        # Legal signed layer memory exercises coupled stages, not just aux=0.
        solver.state.pml_aux.zero_()
        solver.state.pml_aux[0, 0, 4:-4, 4:-4, 3] = 2e-6
        solver.state.pml_aux[1, 2, 4:-4, 3, 4:-4] = -1e-6
        solver.state.pml_aux[2, 4, 3, 4:-4, 4:-4] = 3e-6
    solver.initial_integrals = solver._integrals()


def pair(pml=True, ns_flag=1):
    cfg = configuration(pml, ns_flag)
    baseline = Solver3D.initialize(cfg)
    low = Solver3D.initialize(replace(cfg, low_memory_rk=True))
    for solver in (baseline, low):
        impose_manufactured(solver)
    return baseline, low


@pytest.mark.parametrize('pml', [False, True])
@pytest.mark.parametrize('ns_flag', [0, 1])
def test_actual_rhs_filter_and_coupled_rk_match_legacy_preserving_input_aliases(pml, ns_flag):
    torch.set_num_threads(1)
    baseline, low = pair(pml, ns_flag)
    for _ in range(3):
        q_alias = low.state.q
        q_before = q_alias.clone()
        a_alias = low.state.pml_aux
        a_before = None if a_alias is None else a_alias.clone()
        # Direct RHS input nonmutation is required when rollback keeps aliases.
        low._rhs_coupled(q_alias, a_alias)
        assert torch.equal(q_alias, q_before)
        assert a_alias is None or torch.equal(a_alias, a_before)
        for solver in (baseline, low):
            solver.step(.0004, diagnostics=False, filter_scale=.63)
        torch.testing.assert_close(low.state.q, baseline.state.q, rtol=2e-13, atol=3e-14)
        if a_alias is not None:
            torch.testing.assert_close(low.state.pml_aux, baseline.state.pml_aux, rtol=2e-13, atol=3e-14)
        assert torch.equal(q_alias, q_before)
        assert a_alias is None or torch.equal(a_alias, a_before)
        assert low.state.q.data_ptr() != q_alias.data_ptr()
        if a_alias is not None:
            assert low.state.pml_aux.data_ptr() != a_alias.data_ptr()
        assert low.state.time == baseline.state.time and low.state.iteration == baseline.state.iteration


@pytest.mark.parametrize('failure', ['second_rhs', 'third_validation', 'final_filter'])
def test_failed_low_memory_stage_restores_original_state_and_external_aliases(monkeypatch, failure):
    _, solver = pair(True, 1)
    q_alias, aux_alias = solver.state.q, solver.state.pml_aux
    q_before, aux_before = q_alias.clone(), aux_alias.clone()
    clock = (solver.state.time, solver.state.iteration, solver.last_dt)
    name = {'second_rhs': '_rhs_coupled', 'third_validation': '_validate_coupled', 'final_filter': '_filter'}[failure]
    original = getattr(solver, name)
    calls = 0
    when = 2 if failure == 'second_rhs' else 3 if failure == 'third_validation' else 1

    def injected(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == when:
            raise FloatingPointError('deliberate failed stage')
        return original(*args, **kwargs)

    monkeypatch.setattr(solver, name, injected)
    with pytest.raises(FloatingPointError, match='deliberate'):
        solver.step(.0004, diagnostics=False)
    assert torch.equal(solver.state.q, q_before) and torch.equal(solver.state.pml_aux, aux_before)
    assert torch.equal(q_alias, q_before) and torch.equal(aux_alias, aux_before)
    assert (solver.state.time, solver.state.iteration, solver.last_dt) == clock


def test_three_exact_IB_projections_keep_pressure_and_weighted_physical_impulse():
    from pycartcaas.geometry3d import generate_surface
    from pycartcaas.core3d.ib import ImmersedBoundary3D
    cfg = replace(configuration(True, 1), filter_sigma=0.)
    solvers = [Solver3D.initialize(replace(cfg, low_memory_rk=flag)) for flag in (False, True)]
    mesh = generate_surface({'type': 'sphere', 'radius': .25}, .23)
    diagnostics = []
    for solver in solvers:
        solver.ib = ImmersedBoundary3D(mesh, (solver.state.x, solver.state.y, solver.state.z),
                                      ns_flag=1, density_mode='exact', distribution_flag=3, tolerance=1e-11)
        solver._rhs_coupled = lambda q, a: (torch.zeros_like(q), torch.zeros_like(a))
        original = solver._project
        pressures = []

        def projection(q, dt, time, original=original):
            before = (cfg.gamma - 1) * (q[4] - .5 * torch.sum(q[1:4] ** 2, dim=0) / q[0])
            result, diagnostic = original(q, dt, time)
            after = (cfg.gamma - 1) * (result[4] - .5 * torch.sum(result[1:4] ** 2, dim=0) / result[0])
            pressures.append(float(torch.max(abs(after - before))))
            return result, diagnostic

        solver._project = projection
        before = solver._integrals()[1:4]
        solver.step(.001, diagnostics=False)
        after = solver._integrals()[1:4]
        force = np.asarray(solver.last_ib['force_on_body'])
        np.testing.assert_allclose(after - before, -.001 * force, atol=3e-14, rtol=2e-11)
        assert len(pressures) == 3 and max(pressures) < 2e-15
        diagnostics.append(solver.last_ib)
    torch.testing.assert_close(solvers[0].state.q, solvers[1].state.q, atol=3e-14, rtol=2e-13)
    for name in ('force_on_body', 'torque_on_body', 'work_rate', 'projection_dissipation_rate'):
        np.testing.assert_allclose(diagnostics[0][name], diagnostics[1][name], atol=3e-12, rtol=2e-11)


@pytest.mark.parametrize('with_auxiliary', [False, True])
def test_compiled_pointwise_updates_dynamic_FP64_scalars_and_no_input_alias(with_auxiliary):
    from pycartcaas.core3d.low_memory_rk import make_updates
    torch.set_num_threads(1)
    rng = np.random.default_rng(82)
    q = torch.as_tensor(rng.normal(size=(5, 8, 6, 4)))
    aux = torch.as_tensor(rng.normal(size=(3, 5, 8, 6, 4))) if with_auxiliary else None
    original_q, original_aux = q.clone(), None if aux is None else aux.clone()
    first, second, third, blend = make_updates(compiled=True)
    for dt in (.0001, .003, .00002):
        derivatives = [torch.as_tensor(rng.normal(size=q.shape)) for _ in range(3)]
        aux_derivatives = [torch.as_tensor(rng.normal(size=aux.shape)) for _ in range(3)] if aux is not None else [None] * 3
        scalar = q.new_tensor(dt)
        q1, a1 = first(q, derivatives[0], aux, aux_derivatives[0], scalar)
        q2, a2 = second(q, q1, derivatives[1], aux, a1, aux_derivatives[1], scalar)
        q3, a3 = third(q, q2, derivatives[2], aux, a2, aux_derivatives[2], scalar)
        # Independent NumPy evaluation of the legacy three stage combinations.
        x0 = original_q.numpy()
        x1 = x0 + dt * derivatives[0].numpy()
        x2 = .75 * x0 + .25 * (x1 + dt * derivatives[1].numpy())
        x3 = x0 / 3 + (2 / 3) * (x2 + dt * derivatives[2].numpy())
        np.testing.assert_allclose(q3.numpy(), x3, atol=3e-15, rtol=3e-15)
        assert q1.data_ptr() != q.data_ptr() and q2.data_ptr() != q.data_ptr() and q3.data_ptr() != q.data_ptr()
        if aux is not None:
            b0 = original_aux.numpy()
            b1 = b0 + dt * aux_derivatives[0].numpy()
            b2 = .75 * b0 + .25 * (b1 + dt * aux_derivatives[1].numpy())
            b3 = b0 / 3 + (2 / 3) * (b2 + dt * aux_derivatives[2].numpy())
            np.testing.assert_allclose(a3.numpy(), b3, atol=3e-15, rtol=3e-15)
            assert a3.data_ptr() != aux.data_ptr() and torch.equal(aux, original_aux)
        filtered = q3 * .91
        scale = q.new_tensor(.37)
        mixed = blend(q3, filtered, scale)
        np.testing.assert_allclose(mixed.numpy(), x3 + .37 * (.91 * x3 - x3), atol=3e-15, rtol=3e-15)
        assert torch.equal(q, original_q)
