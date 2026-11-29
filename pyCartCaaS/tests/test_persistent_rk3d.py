"""persistent_rk_buffers: same SSPRK3 stages on reused registers (memory schedule only)."""
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.backend import get_backend
from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.energy_streaming import streamed_energy_rhs
from pycartcaas.core3d.low_memory_rk import first, second, third
from pycartcaas.core3d.pml import PMLCoefficients
from pycartcaas.core3d.solver import Solver3D
from pycartcaas.core3d.state import conservative


def configuration(**changes):
    values = dict(nx=20, ny=18, nz=20, length_x=2.5, length_y=2.25, length_z=2.5,
                  backend='torch', device='cpu', compile_rhs=False, ns_flag=1,
                  viscous_scheme='energy_stable', boundary_condition='nonlinear_pml', pml_cells=4,
                  freestream_velocity=(0., 0., .04), filter_sigma=.01, low_memory_rk=True,
                  streamed_energy_rhs=True, dc_filter_enabled=True, dc_filter_threshold=1e-5)
    values.update(changes)
    return CaseConfig3D(**values)


def impose(solver):
    z, y, x = np.meshgrid(solver.state.z, solver.state.y, solver.state.x, indexing='ij')
    rho = torch.as_tensor(1 + .007 * np.sin(2 * x + y + z))
    velocity = torch.as_tensor(np.array([.009 * np.sin(x + 2 * z), .006 * np.cos(y - z),
                                         .04 + .004 * np.sin(x - y)]))
    pressure = torch.as_tensor(1 / solver.config.gamma + .0003 * np.cos(x + y + 2 * z))
    solver.state.q = conservative(rho, velocity, pressure, solver.config.gamma,
                                  solver.state.backend).contiguous()
    solver._farfield(solver.state.q)
    if solver.state.pml_aux is not None:
        aux = solver.state.pml_aux
        aux.zero_()
        aux[0, 0, 4:-4, 4:-4, 3] = 2e-6
        aux[1, 2, 4:-4, 3, 4:-4] = -1e-6
        aux[2, 4, 3, 4:-4, 4:-4] = 3e-6
    solver.initial_integrals = solver._integrals()


def pair(**changes):
    base = configuration(**changes)
    solvers = [Solver3D.initialize(base), Solver3D.initialize(replace(base, persistent_rk_buffers=True))]
    for solver in solvers:
        impose(solver)
    return solvers


def test_configuration_requires_low_memory_torch_and_a_boolean():
    with pytest.raises(ValueError, match='low_memory_rk'):
        configuration(low_memory_rk=False, persistent_rk_buffers=True)
    with pytest.raises(ValueError, match='boolean'):
        configuration(persistent_rk_buffers=1)
    assert configuration(persistent_rk_buffers=True).persistent_rk_buffers is True


@pytest.mark.parametrize('k', (1, 2, 3))
def test_fused_auxiliary_stage_equals_rhs_then_original_stage_expression(k):
    c = replace(configuration(), backend='numpy')
    rng = np.random.default_rng(5)
    q = conservative(1 + rng.normal(size=c.shape) * .002, rng.normal(size=(3,) + c.shape) * .01,
                     1 / c.gamma + rng.normal(size=c.shape) * .001, c.gamma)
    coefficients = PMLCoefficients.build(c, get_backend('numpy'))
    aux = rng.normal(size=(3,) + q.shape) * 1e-5
    aux0 = rng.normal(size=aux.shape) * 1e-5
    dt = .0007
    dq, da = streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux)
    expected_aux = {1: lambda: first(aux, da, None, None, dt)[0],
                    2: lambda: second(aux0, aux, da, None, None, None, dt)[0],
                    3: lambda: third(aux0, aux, da, None, None, None, dt)[0]}[k]()
    out = np.full_like(q, np.nan)
    current = aux.copy()
    target = np.full_like(aux, np.nan) if k == 1 else current
    result, register = streamed_energy_rhs(q, c, coefficients=coefficients, aux=current, out=out,
                                           stage=(k, None if k == 1 else aux0, target, dt))
    assert result is out and register is target
    np.testing.assert_array_equal(out, dq)
    np.testing.assert_array_equal(register, expected_aux)
    if k == 1:
        np.testing.assert_array_equal(current, aux)


def test_stage_requests_reject_aliasing_and_missing_registers():
    c = replace(configuration(), backend='numpy')
    q = conservative(np.ones(c.shape), np.zeros((3,) + c.shape), np.full(c.shape, 1 / c.gamma), c.gamma)
    coefficients = PMLCoefficients.build(c, get_backend('numpy'))
    aux = np.zeros((3,) + q.shape)
    out = np.empty_like(q)
    with pytest.raises(ValueError, match='alias'):
        streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux, out=q)
    with pytest.raises(ValueError, match='distinct'):
        streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux, out=out, stage=(1, None, aux, .1))
    with pytest.raises(ValueError, match='in place'):
        streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux, out=out,
                            stage=(2, aux.copy(), np.empty_like(aux), .1))
    with pytest.raises(ValueError, match='explicit output'):
        streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux, stage=(1, None, np.empty_like(aux), .1))


@pytest.mark.parametrize('changes', [{}, {'dc_filter_enabled': False},
                                     {'periodic_axes': ('x', 'y', 'z')},
                                     {'streamed_energy_rhs': False}])
def test_eager_steps_are_bitwise_identical_and_preserve_pre_step_aliases(changes):
    torch.set_num_threads(1)
    baseline, persistent = pair(**changes)
    fused = persistent._pml_stage_rhs is not None
    assert fused == (changes.get('streamed_energy_rhs', True) and not changes.get('periodic_axes'))
    for scale in (.63, 1.0, .41):
        q_alias, a_alias = persistent.state.q, persistent.state.pml_aux
        q_before = q_alias.clone()
        a_before = None if a_alias is None else a_alias.clone()
        for solver in (baseline, persistent):
            solver.step(.0004, diagnostics=False, filter_scale=scale)
        assert torch.equal(persistent.state.q, baseline.state.q)
        if a_alias is not None:
            assert torch.equal(persistent.state.pml_aux, baseline.state.pml_aux)
            assert torch.equal(a_alias, a_before)
            assert persistent.state.pml_aux.data_ptr() != a_alias.data_ptr()
        assert torch.equal(q_alias, q_before)
        assert persistent.state.q.data_ptr() != q_alias.data_ptr()
        assert persistent.state.q.data_ptr() != persistent._rk_rhs_buffer.data_ptr()
        assert (persistent.state.time, persistent.state.iteration) == (baseline.state.time, baseline.state.iteration)


@pytest.mark.parametrize('failure', ['second_stage', 'third_validation', 'final_filter'])
def test_failed_persistent_stage_restores_original_state(monkeypatch, failure):
    _, solver = pair()
    solver.step(.0004, diagnostics=False, filter_scale=.7)
    q_alias, aux_alias = solver.state.q, solver.state.pml_aux
    q_before, aux_before = q_alias.clone(), aux_alias.clone()
    clock = (solver.state.time, solver.state.iteration, solver.last_dt)
    calls = {'n': 0}
    if failure == 'second_stage':
        original = solver._rhs_stage
        def broken(*args):
            calls['n'] += 1
            if calls['n'] == 2:
                raise FloatingPointError('injected second-stage failure')
            return original(*args)
        monkeypatch.setattr(solver, '_rhs_stage', broken)
    elif failure == 'third_validation':
        original = solver._validate_coupled
        def broken(*args):
            calls['n'] += 1
            if calls['n'] == 2:
                raise FloatingPointError('injected validation failure')
            return original(*args)
        monkeypatch.setattr(solver, '_validate_coupled', broken)
    else:
        def broken(q):
            raise FloatingPointError('injected filter failure')
        monkeypatch.setattr(solver, '_filter', broken)
    with pytest.raises(FloatingPointError, match='injected'):
        solver.step(.0004, diagnostics=False, filter_scale=.7)
    assert solver.state.q is q_alias and solver.state.pml_aux is aux_alias
    assert torch.equal(q_alias, q_before) and torch.equal(aux_alias, aux_before)
    assert (solver.state.time, solver.state.iteration, solver.last_dt) == clock


def test_compiled_cpu_persistent_path_matches_compiled_low_memory_path():
    torch.set_num_threads(1)
    baseline, persistent = pair(compile_rhs=True, nx=16, ny=16, nz=16)
    assert getattr(persistent._pml_stage_rhs, 'supports_fused_stage', False)
    for _ in range(2):
        for solver in (baseline, persistent):
            solver.step(.0004, diagnostics=False, filter_scale=.63)
        torch.testing.assert_close(persistent.state.q, baseline.state.q, atol=5e-13, rtol=3e-12)
        torch.testing.assert_close(persistent.state.pml_aux, baseline.state.pml_aux, atol=5e-13, rtol=3e-12)


def _worker(rank, initialization, directory):
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.geometry3d import generate_surface
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + initialization, rank=rank, world_size=2,
                            timeout=timedelta(seconds=180))
    try:
        cfg = configuration(nx=20, ny=18, nz=26, length_x=2.5, length_y=2.25, length_z=3.25)
        mesh = generate_surface(dict(type='rotor', blades=3, root_radius=.12, tip_radius=.36,
                                     chord=.14, pitch_degrees=18.), .18)
        solvers = [DistributedSolver3D.initialize(replace(cfg, persistent_rk_buffers=flag)) for flag in (False, True)]
        for solver in solvers:
            solver.ib = DistributedImmersedBoundary3D(mesh, solver.global_axes,
                owned_z_start=solver.layout.z_start, owned_z_stop=solver.layout.z_stop,
                ns_flag=1, density_mode='exact', distribution_flag=3, tolerance=1e-11, omega=(0., 0., .24))
            z, y, x = np.meshgrid(solver.state.z, solver.state.y, solver.state.x, indexing='ij')
            rho = torch.as_tensor(1 + .006 * np.sin(x + y + z))
            velocity = torch.as_tensor(np.array([.003 * np.cos(x + 2 * z), .004 * np.sin(y - z),
                                                 .04 + .003 * np.cos(x - y)]))
            pressure = torch.as_tensor(1 / cfg.gamma + .0002 * np.cos(x + y + z))
            solver.state.q = conservative(rho, velocity, pressure, cfg.gamma, solver.state.backend).contiguous()
            solver._farfield(solver.state.q)
            solver.state.pml_aux.zero_()
            solver.state.pml_aux[0, 0, 3:-3, 3:-3, 3] = 2e-7
            solver._farfield_aux(solver.state.pml_aux)
            solver.project_initial_boundary(.001)
            solver.initial_integrals = solver._integrals()
        assert solvers[1]._pml_stage_rhs is not None
        for _ in range(4):
            q_alias, a_alias = solvers[1].state.q, solvers[1].state.pml_aux
            q_before, a_before = q_alias.clone(), a_alias.clone()
            for solver in solvers:
                solver.step(.0005, diagnostics=False, filter_scale=.73)
            assert torch.equal(solvers[1].state.q, solvers[0].state.q)
            assert torch.equal(solvers[1].state.pml_aux, solvers[0].state.pml_aux)
            assert torch.equal(q_alias, q_before) and torch.equal(a_alias, a_before)
            for name in ('force', 'torque', 'work_rate'):
                assert np.array_equal(np.asarray(solvers[0].last_ib[name]), np.asarray(solvers[1].last_ib[name]))
        Path(directory, f'rank_{rank}.json').write_text(json.dumps({'rank': rank, 'status': 'passed'}))
    finally:
        dist.destroy_process_group()


def test_two_rank_moving_rotor_PML_NS_persistent_registers_bitwise(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / 'group'), str(tmp_path)), nprocs=2, join=True)
    reports = [json.loads((tmp_path / f'rank_{rank}.json').read_text()) for rank in range(2)]
    assert all(row['status'] == 'passed' for row in reports)
