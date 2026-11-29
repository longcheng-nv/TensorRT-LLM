"""Real two-rank Gloo low-storage PML/NS/rotor coupling against legacy RK."""
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
from pycartcaas.core3d.state import conservative
from pycartcaas.geometry3d import generate_surface


def _worker(rank, initialization, directory, compiled_updates):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + initialization, rank=rank, world_size=2,
                            timeout=timedelta(seconds=180))
    try:
        cfg = CaseConfig3D(nx=20, ny=18, nz=26, length_x=2.5, length_y=2.25, length_z=3.25,
                            backend='torch', device='cpu', ns_flag=1, viscous_scheme='energy_stable',
                            boundary_condition='nonlinear_pml', pml_cells=4, compile_rhs=False,
                            freestream_velocity=(0., 0., .04), filter_sigma=.01,
                            dc_filter_enabled=True, dc_filter_threshold=1e-5)
        mesh = generate_surface(dict(type='rotor', blades=3, root_radius=.12, tip_radius=.36,
                                     chord=.14, pitch_degrees=18.), .18)
        solvers = [DistributedSolver3D.initialize(replace(cfg, low_memory_rk=flag)) for flag in (False, True)]
        for solver in solvers:
            solver.ib = DistributedImmersedBoundary3D(mesh, solver.global_axes,
                owned_z_start=solver.layout.z_start, owned_z_stop=solver.layout.z_stop,
                ns_flag=1, density_mode='exact', distribution_flag=3, tolerance=1e-11, omega=(0., 0., .24))
            z, y, x = np.meshgrid(solver.state.z, solver.state.y, solver.state.x, indexing='ij')
            rho = torch.as_tensor(1 + .006 * np.sin(x + y + z))
            velocity = torch.as_tensor(np.array([.003 * np.cos(x + 2 * z), .004 * np.sin(y - z), .04 + .003 * np.cos(x - y)]))
            pressure = torch.as_tensor(1 / cfg.gamma + .0002 * np.cos(x + y + z))
            solver.state.q = conservative(rho, velocity, pressure, cfg.gamma, solver.state.backend).contiguous()
            solver._farfield(solver.state.q)
            solver.state.pml_aux.zero_()
            solver.state.pml_aux[0, 0, 3:-3, 3:-3, 3] = 2e-7
            solver._farfield_aux(solver.state.pml_aux)
            solver.project_initial_boundary(.001)
            solver.initial_integrals = solver._integrals()
        if compiled_updates:
            # Isolate the fused pointwise stage combinations from RHS
            # compilation, so both trajectories use identical PDE operators.
            from pycartcaas.core3d.low_memory_rk import make_updates
            solvers[1]._low_rk_updates = make_updates(compiled=True)
        errors = dict(q=0., aux=0., force=0., torque=0., wall=0., energy=0.)
        for _ in range(4):
            low = solvers[1]
            q_alias, a_alias = low.state.q, low.state.pml_aux
            q_before, a_before = q_alias.clone(), a_alias.clone()
            for solver in solvers:
                solver.step(.0005, diagnostics=False, filter_scale=.73)
            baseline = solvers[0]
            torch.testing.assert_close(low.state.q, baseline.state.q, atol=5e-13, rtol=3e-12)
            torch.testing.assert_close(low.state.pml_aux, baseline.state.pml_aux, atol=5e-13, rtol=3e-12)
            assert torch.equal(q_alias, q_before) and torch.equal(a_alias, a_before)
            assert low.state.q.data_ptr() != q_alias.data_ptr() and low.state.pml_aux.data_ptr() != a_alias.data_ptr()
            errors['q'] = max(errors['q'], float(torch.max(abs(low.state.q - baseline.state.q))))
            errors['aux'] = max(errors['aux'], float(torch.max(abs(low.state.pml_aux - baseline.state.pml_aux))))
            for name in ('force', 'torque', 'work_rate', 'surface_work_rate', 'projection_dissipation_rate'):
                a, b = np.asarray(baseline.last_ib[name]), np.asarray(low.last_ib[name])
                np.testing.assert_allclose(a, b, rtol=2e-9, atol=5e-12)
                if name in errors: errors[name] = max(errors[name], float(np.max(abs(a - b))))
            errors['wall'] = max(errors['wall'], low.last_ib['wall_slip_linf'])
            errors['energy'] = max(errors['energy'], low.last_ib['exact_energy_identity_error'])
            assert low.last_ib['wall_slip_linf'] < 1e-9
            assert low.last_ib['exact_energy_identity_error'] < 1e-10
            assert low.last_ib['force'] == low.last_ib['force_on_body']
        # A final-stage failure on every rank restores the original owned
        # references without touching saved external aliases or clock.
        low = solvers[1]
        q_alias, a_alias = low.state.q, low.state.pml_aux
        before_q, before_a = q_alias.clone(), a_alias.clone()
        clock = low.state.time, low.state.iteration, low.last_dt
        def fail_filter(q): raise FloatingPointError('collective-independent injected final filter failure')
        low._filter = fail_filter
        try:
            low.step(.0005, diagnostics=False)
        except FloatingPointError:
            pass
        else:
            raise AssertionError('Failed filter was not propagated')
        assert torch.equal(low.state.q, before_q) and torch.equal(low.state.pml_aux, before_a)
        assert torch.equal(q_alias, before_q) and torch.equal(a_alias, before_a)
        assert (low.state.time, low.state.iteration, low.last_dt) == clock
        Path(directory, f'rank_{rank}.json').write_text(json.dumps(dict(rank=rank, status='passed',
            steps=4, compiled_pointwise_updates=compiled_updates,
            moving_rotor_crosses_partition=True, errors=errors, failed_step_rollback=True), indent=2) + '\n')
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('compiled_updates', [False, True])
def test_two_rank_real_PML_energy_NS_moving_exact_IB_low_memory_RK(tmp_path, compiled_updates):
    mp.spawn(_worker, args=(str(tmp_path / 'group'), str(tmp_path), compiled_updates), nprocs=2, join=True)
    reports = [json.loads((tmp_path / f'rank_{rank}.json').read_text()) for rank in range(2)]
    assert all(row['status'] == 'passed' and row['failed_step_rollback'] for row in reports)
