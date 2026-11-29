"""compact_pml_aux: nonlinear-PML auxiliaries stored only on their own layers."""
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
from pycartcaas.core3d.halo import SlabLayout, owned_physical_rim
from pycartcaas.core3d.pml import PMLCoefficients
from pycartcaas.core3d.pml_compact import CompactPMLAux, layer_intervals, plan_boxes
from pycartcaas.core3d.solver import Solver3D
from pycartcaas.core3d.state import conservative


def configuration(**changes):
    values = dict(nx=20, ny=18, nz=20, length_x=2.5, length_y=2.25, length_z=2.5,
                  backend='torch', device='cpu', compile_rhs=False, ns_flag=1,
                  viscous_scheme='energy_stable', boundary_condition='nonlinear_pml', pml_cells=4,
                  freestream_velocity=(0., 0., .04), filter_sigma=.01, low_memory_rk=True,
                  streamed_energy_rhs=True, persistent_rk_buffers=True,
                  dc_filter_enabled=True, dc_filter_threshold=1e-5)
    values.update(changes)
    return CaseConfig3D(**values)


def layered_dense(c, shape, z_start=0, seed=3):
    """Random dense auxiliary that is zero outside each directional layer."""
    rng = np.random.default_rng(seed)
    dense = torch.zeros((3,) + shape, dtype=torch.float64)
    for direction in range(3):
        if direction == 2:
            intervals = layer_intervals(c, 2, owned_start=z_start, owned_stop=z_start + shape[1])
        else:
            intervals = layer_intervals(c, direction)
        for lo, hi in intervals:
            index = [slice(None)] * 4
            index[3 - direction] = slice(lo, hi)
            block = dense[direction][tuple(index)]
            block.copy_(torch.as_tensor(rng.normal(size=block.shape) * 1e-5))
    return dense


def test_planner_models_persistent_registers_and_exact_compact_auxiliary_per_rank():
    from pycartcaas.core3d.resource_plan import plan_resources
    config = dict(nx=64, ny=48, nz=48, length_x=8., length_y=6., length_z=6., backend='torch', compile_rhs=True,
                  ns_flag=1, reynolds=5000., reference_velocity=.24, reference_length=.45,
                  viscous_scheme='energy_stable', boundary_condition='nonlinear_pml', pml_cells=10,
                  freestream_velocity=[0., 0., .04], filter_sigma=.01, low_memory_rk=True)
    spec = {'case': 'rotor_ns', 'config': config, 'geometry': {'type': 'rotor', 'blades': 3, 'root_radius': .2,
            'radius': .6, 'chord': .2, 'pitch_degrees': 18.}, 'surface_edge': .16}
    plans = {}
    for name, flags in (('legacy', {}), ('persistent', {'streamed_energy_rhs': True, 'persistent_rk_buffers': True}),
                        ('compact', {'streamed_energy_rhs': True, 'persistent_rk_buffers': True, 'compact_pml_aux': True})):
        s = json.loads(json.dumps(spec)); s['config'].update(flags)
        plans[name] = plan_resources(s, 4, measure_surface=False)
    assert plans['legacy']['low_memory_phase_model']['schema'].endswith('low-memory-rk-phases.v1')
    assert plans['persistent']['low_memory_phase_model']['schema'].endswith('persistent-rk-phases.v1')
    fingerprints = {p['execution_fingerprint'] for p in plans.values()}
    assert len(fingerprints) == 3
    c = CaseConfig3D.from_dict(dict(config, streamed_energy_rhs=True, persistent_rk_buffers=True, compact_pml_aux=True))
    for row_dense, row_compact in zip(plans['persistent']['per_rank'], plans['compact']['per_rank']):
        owned = row_compact['owned_z_layers']
        exact = plan_boxes(c, (5, owned, 48, 64), z_start=row_compact['owned_z_start'])[1] * 8
        assert row_compact['components_bytes']['owned_pml_auxiliary'] == exact
        assert row_dense['components_bytes']['owned_pml_auxiliary'] == 15 * owned * 48 * 64 * 8
        assert row_compact['estimated_peak_device_bytes'] < row_dense['estimated_peak_device_bytes'] \
            < plans['legacy']['per_rank'][0]['estimated_peak_device_bytes']


def test_configuration_requires_the_fused_persistent_schedule():
    with pytest.raises(ValueError, match='persistent_rk_buffers'):
        configuration(persistent_rk_buffers=False, compact_pml_aux=True)
    with pytest.raises(ValueError, match='boolean'):
        configuration(compact_pml_aux=1)


def test_box_plan_matches_sigma_support_for_every_direction_and_slab():
    c = configuration(nx=64, ny=48, nz=48, pml_cells=10)
    coefficients = PMLCoefficients.build(c, get_backend('torch', 'cpu'))
    for j, n in enumerate((64, 48, 48)):
        support = np.flatnonzero(coefficients.sigma[j].reshape(-1).numpy() > 0)
        intervals = layer_intervals(c, j)
        covered = np.concatenate([np.arange(lo, hi) for lo, hi in intervals])
        np.testing.assert_array_equal(covered, support)
    # z slabs: owned-local intervals, possibly empty, never outside the slab.
    assert layer_intervals(c, 2, owned_start=0, owned_stop=6) == [(0, 6)]
    assert layer_intervals(c, 2, owned_start=6, owned_stop=18) == [(0, 4)]
    assert layer_intervals(c, 2, owned_start=18, owned_stop=30) == []
    assert layer_intervals(c, 2, owned_start=36, owned_stop=48) == [(2, 12)]
    assert layer_intervals(replace(c, periodic_axes=('y',)), 1) == []
    boxes, size = plan_boxes(c, (5, 12, 48, 64), z_start=18)
    assert [len(row) for row in boxes] == [2, 2, 0]
    assert size == 5 * 12 * (48 * 20 + 20 * 64)


def test_dense_roundtrip_rim_closure_and_chunks():
    c = configuration()
    layout = SlabLayout(c.nz, c.ny, c.nx, rank=1, world_size=2, halo_width=6)
    shape = layout.owned_shape
    dense = layered_dense(c, shape, z_start=layout.z_start)
    compact = CompactPMLAux.from_dense(dense, c, z_start=layout.z_start)
    assert torch.equal(compact.to_dense(), dense)
    assert compact.stored_fraction < 1
    reference = owned_physical_rim(dense.clone(), layout, c.periodic_axes)
    assert torch.equal(compact.clone().zero_physical_rim(c.periodic_axes).to_dense(), reference)
    for direction in range(3):
        for first, last in ((0, 3), (2, shape[1]), (0, shape[1])):
            torch.testing.assert_close(compact.dense_direction(direction, first, last),
                                       dense[direction][:, first:last], rtol=0., atol=0.)
    target = compact.empty_like().zero_()
    for direction in range(3):
        target.load_dense_direction(direction, dense[direction][:, :4], 0)
        target.load_dense_direction(direction, dense[direction][:, 4:], 4)
    assert target.equal(compact)
    bad = dense.clone()
    bad[0, 0, 0, 0, c.nx // 2] = 1.
    with pytest.raises(ValueError, match='outside'):
        CompactPMLAux.from_dense(bad, c)
    with pytest.raises(ValueError, match='outside'):
        target.load_dense_direction(0, bad[0][:, :2], 0)


@pytest.mark.parametrize('k', (None, 1, 2, 3))
@pytest.mark.parametrize('owned', (None, slice(3, 17), slice(6, 14)))
def test_compact_rhs_and_fused_stages_equal_the_dense_operator(k, owned):
    # slice(6, 14) owns no z-layer cell (layers z<4 and z>=16): zero z boxes,
    # the layout of every interior rank of the 8-rank production slab.
    c = configuration()
    rng = np.random.default_rng(11)
    q = conservative(torch.as_tensor(1 + rng.normal(size=c.shape) * .002),
                     torch.as_tensor(rng.normal(size=(3,) + c.shape) * .01),
                     torch.as_tensor(1 / c.gamma + rng.normal(size=c.shape) * .001), c.gamma)
    coefficients = PMLCoefficients.build(c, get_backend('torch', 'cpu'))
    shape = tuple(q[:, owned].shape) if owned is not None else tuple(q.shape)
    z_start = 0 if owned is None else owned.start
    if owned == slice(6, 14):
        assert [len(row) for row in plan_boxes(c, shape, z_start=z_start)[0]] == [2, 2, 0]
    dense = layered_dense(c, shape, z_start=z_start, seed=7)
    dense0 = layered_dense(c, shape, z_start=z_start, seed=8)
    compact = CompactPMLAux.from_dense(dense, c, z_start=z_start)
    compact0 = CompactPMLAux.from_dense(dense0, c, z_start=z_start)
    dt = torch.tensor(.0007, dtype=torch.float64)
    out_dense, out_compact = torch.empty(shape, dtype=torch.float64), torch.empty(shape, dtype=torch.float64)
    if k is None:
        expected = streamed_energy_rhs(q, c, coefficients=coefficients, aux=dense, owned_slice=owned)
        actual = streamed_energy_rhs(q, c, coefficients=coefficients, aux=compact, owned_slice=owned)
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1].to_dense(), expected[1])
        return
    if k == 1:
        stage_dense = (1, None, torch.empty_like(dense), dt)
        stage_compact = (1, None, compact.empty_like(), dt)
    else:
        stage_dense = (k, dense0, dense, dt)
        stage_compact = (k, compact0, compact, dt)
    _, register_dense = streamed_energy_rhs(q, c, coefficients=coefficients, aux=dense, owned_slice=owned,
                                            out=out_dense, stage=stage_dense)
    _, register_compact = streamed_energy_rhs(q, c, coefficients=coefficients, aux=compact, owned_slice=owned,
                                              out=out_compact, stage=stage_compact)
    assert torch.equal(out_compact, out_dense)
    assert torch.equal(register_compact.to_dense(), register_dense)


def impose(solver):
    z, y, x = np.meshgrid(solver.state.z, solver.state.y, solver.state.x, indexing='ij')
    rho = torch.as_tensor(1 + .007 * np.sin(2 * x + y + z))
    velocity = torch.as_tensor(np.array([.009 * np.sin(x + 2 * z), .006 * np.cos(y - z),
                                         .04 + .004 * np.sin(x - y)]))
    pressure = torch.as_tensor(1 / solver.config.gamma + .0003 * np.cos(x + y + 2 * z))
    solver.state.q = conservative(rho, velocity, pressure, solver.config.gamma,
                                  solver.state.backend).contiguous()
    solver._farfield(solver.state.q)
    dense = layered_dense(solver.config, tuple(solver.state.q.shape), seed=21)
    if solver.config.compact_pml_aux:
        solver.state.pml_aux = CompactPMLAux.from_dense(dense, solver.config)
    else:
        solver.state.pml_aux = dense
    solver._farfield_aux(solver.state.pml_aux)
    solver.initial_integrals = solver._integrals()


def as_dense(aux):
    return aux.to_dense() if isinstance(aux, CompactPMLAux) else aux


@pytest.mark.parametrize('compile_rhs', (False, True))
def test_serial_steps_match_the_dense_persistent_schedule(compile_rhs):
    torch.set_num_threads(1)
    cfg = configuration(compile_rhs=compile_rhs, **({'nx': 16, 'ny': 16, 'nz': 16} if compile_rhs else {}))
    solvers = [Solver3D.initialize(cfg), Solver3D.initialize(replace(cfg, compact_pml_aux=True))]
    for solver in solvers:
        impose(solver)
    assert isinstance(solvers[1].state.pml_aux, CompactPMLAux)
    for scale in (.63, 1.0):
        alias = solvers[1].state.pml_aux
        before = alias.clone()
        for solver in solvers:
            solver.step(.0004, diagnostics=False, filter_scale=scale)
        if compile_rhs:
            torch.testing.assert_close(solvers[1].state.q, solvers[0].state.q, atol=5e-13, rtol=3e-12)
            torch.testing.assert_close(as_dense(solvers[1].state.pml_aux), solvers[0].state.pml_aux,
                                       atol=5e-13, rtol=3e-12)
        else:
            assert torch.equal(solvers[1].state.q, solvers[0].state.q)
            assert torch.equal(as_dense(solvers[1].state.pml_aux), solvers[0].state.pml_aux)
        assert alias.equal(before) and solvers[1].state.pml_aux.data_ptr() != alias.data_ptr()
    d0, d1 = solvers[0].diagnostics(), solvers[1].diagnostics()
    assert d0['pml']['auxiliary_maximum_absolute_value'] == d1['pml']['auxiliary_maximum_absolute_value']


def test_serial_checkpoint_keeps_the_dense_v2_layout(tmp_path):
    cfg = configuration()
    source = Solver3D.initialize(replace(cfg, compact_pml_aux=True))
    impose(source)
    source.step(.0004, diagnostics=False, filter_scale=.5)
    path = source.save_checkpoint(tmp_path / 'c.npz')
    with np.load(path) as data:
        assert data['pml_aux'].shape == (3, 5, cfg.nz, cfg.ny, cfg.nx)
        assert torch.equal(torch.as_tensor(data['pml_aux']), source.state.pml_aux.to_dense())
    target = Solver3D.load_checkpoint(path)
    assert isinstance(target.state.pml_aux, CompactPMLAux)
    assert target.state.pml_aux.equal(source.state.pml_aux)
    assert torch.equal(target.state.q, source.state.q)


def _worker(rank, initialization, directory, world=2):
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.distributed_io import save_checkpoint, load_checkpoint
    from pycartcaas.geometry3d import generate_surface
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + initialization, rank=rank, world_size=world,
                            timeout=timedelta(seconds=180))
    try:
        # world 2: every rank meets one z layer; world 4 (nz=36, 9 planes per rank):
        # ranks 1 and 2 own no z-layer cell (zero z boxes), as the interior ranks
        # of the 8-rank production slab.
        nz = 26 if world == 2 else 36
        cfg = configuration(nx=20, ny=18, nz=nz, length_x=2.5, length_y=2.25, length_z=nz * .125)
        mesh = generate_surface(dict(type='rotor', blades=3, root_radius=.12, tip_radius=.36,
                                     chord=.14, pitch_degrees=18.), .18)
        solvers = [DistributedSolver3D.initialize(replace(cfg, compact_pml_aux=flag)) for flag in (False, True)]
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
            dense = layered_dense(cfg, solver.layout.owned_shape, z_start=solver.layout.z_start, seed=31 + rank)
            dense = owned_physical_rim(dense, solver.layout, cfg.periodic_axes)
            solver.state.pml_aux = (CompactPMLAux.from_dense(dense, solver.config, z_start=solver.layout.z_start)
                                    if solver.config.compact_pml_aux else dense)
            solver.project_initial_boundary(.001)
            solver.initial_integrals = solver._integrals()
        assert isinstance(solvers[1].state.pml_aux, CompactPMLAux)
        z_boxes = len(solvers[1].state.pml_aux.direction_boxes(2))
        assert z_boxes == (1 if world == 2 or rank in (0, world - 1) else 0)
        for _ in range(3):
            for solver in solvers:
                solver.step(.0005, diagnostics=False, filter_scale=.73)
            assert torch.equal(solvers[1].state.q, solvers[0].state.q)
            assert torch.equal(solvers[1].state.pml_aux.to_dense(), solvers[0].state.pml_aux)
            for name in ('force', 'torque', 'work_rate'):
                assert np.array_equal(np.asarray(solvers[0].last_ib[name]), np.asarray(solvers[1].last_ib[name]))
        assert solvers[0].diagnostics()['pml'] == solvers[1].diagnostics()['pml']
        # Checkpoints use the unchanged dense v2 layout; both layouts load either.
        paths = [save_checkpoint(solver, Path(directory) / f'cp{i}', maximum_chunk_bytes=5 * 8 * 20 * 18 * 3)
                 for i, solver in enumerate(solvers)]
        for path in paths:
            for flag in (False, True):
                target = DistributedSolver3D.initialize(replace(cfg, compact_pml_aux=flag))
                load_checkpoint(target, path)
                assert torch.equal(target.state.q, solvers[0].state.q)
                loaded = target.state.pml_aux
                assert isinstance(loaded, CompactPMLAux) == flag
                assert torch.equal(loaded.to_dense() if flag else loaded, solvers[0].state.pml_aux)
        Path(directory, f'rank_{rank}.json').write_text(json.dumps({'rank': rank, 'status': 'passed'}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('world', (2, 4))
def test_moving_rotor_compact_auxiliary_bitwise_and_checkpoints(tmp_path, world):
    mp.spawn(_worker, args=(str(tmp_path / 'group'), str(tmp_path), world), nprocs=world, join=True)
    reports = [json.loads((tmp_path / f'rank_{rank}.json').read_text()) for rank in range(world)]
    assert all(row['status'] == 'passed' for row in reports)
