"""CPU contracts for bounded initialization before multi-GPU execution."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pycartcaas.core3d import CaseConfig3D, Solver3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.distributed_harness import initialize_owned_flow
from pycartcaas.core3d.distributed_harness import (
    AcousticCaptureClock, _acoustic_capture_settings, _root_gpu_options,
)
from pycartcaas.core3d.harness import _seed_wake
from pycartcaas.core3d.initial import initialize_stokes_sphere


def test_chunked_stokes_seed_preserves_pressure_and_matches_original_initializer(monkeypatch):
    cfg = CaseConfig3D(nx=18,ny=18,nz=35,length_x=1.8,length_y=1.8,length_z=3.5,
        backend='torch',device='cpu',ns_flag=1,reference_velocity=.22,
        freestream_velocity=(.18,-.04,.09),sponge_cells=0)
    mesh = SimpleNamespace(metadata={'type':'sphere','radius':.28,'center':[.06,-.03,.04]})
    single, owned = Solver3D.initialize(cfg),DistributedSolver3D.initialize(cfg)
    initialize_stokes_sphere(single,mesh.metadata['radius'],mesh.metadata['center'])
    _seed_wake(single,.007,exclude_sphere=(mesh.metadata['radius'],mesh.metadata['center']))
    # Both flows obey the same prescribed frozen-rim boundary after the seed.
    single._farfield(single.state.q)
    original_meshgrid = np.meshgrid
    block_depths = []
    def bounded_meshgrid(*arrays,**kwargs):
        block_depths.append(len(arrays[0]))
        return original_meshgrid(*arrays,**kwargs)
    monkeypatch.setattr('pycartcaas.core3d.distributed_harness.np.meshgrid',bounded_meshgrid)
    initialize_owned_flow(owned,{'initial_condition':'stokes_sphere','seed_wake':True,
                                'seed_relative_amplitude':.007},mesh)
    assert len(block_depths)>1 and max(block_depths)<cfg.nz
    torch.testing.assert_close(owned.state.velocity,single.state.velocity,rtol=0.,atol=1e-16)
    torch.testing.assert_close(owned.state.p,single.state.p,rtol=0.,atol=4e-16)
    torch.testing.assert_close(owned.state.p,torch.full_like(owned.state.p,1/cfg.gamma),rtol=0.,atol=4e-16)
    np.testing.assert_allclose(owned.initial_integrals,owned._integrals(),rtol=0.,atol=0.)
    z,y,x = original_meshgrid(owned.state.z,owned.state.y,owned.state.x,indexing='ij')
    c = mesh.metadata['center']
    interior = (x-c[0])**2+(y-c[1])**2+(z-c[2])**2<mesh.metadata['radius']**2
    np.testing.assert_array_equal(owned.state.velocity.numpy()[:,interior],0.)


def test_invalid_initial_seed_and_geometry_fail_before_changing_the_flow():
    cfg = CaseConfig3D(nx=12,ny=12,nz=18,backend='torch',device='cpu',sponge_cells=0)
    solver = DistributedSolver3D.initialize(cfg)
    mesh = SimpleNamespace(metadata={'type':'sphere','radius':.3,'center':[0.,0.,0.]})
    initial = solver.state.q.clone()
    for amplitude in (-.001,.10001,float('nan'),float('inf')):
        with pytest.raises(ValueError,match='seed amplitude'):
            initialize_owned_flow(solver,{'initial_condition':'stokes_sphere','seed_wake':True,
                                         'seed_relative_amplitude':amplitude},mesh)
        torch.testing.assert_close(solver.state.q,initial,rtol=0.,atol=0.)
    with pytest.raises(ValueError,match='analytic sphere'):
        initialize_owned_flow(solver,{'initial_condition':'stokes_sphere'},SimpleNamespace(metadata={'type':'car'}))
    with pytest.raises(ValueError,match='Unsupported initial condition'):
        initialize_owned_flow(solver,{'initial_condition':'unknown'},mesh)
    torch.testing.assert_close(solver.state.q,initial,rtol=0.,atol=0.)


def test_optional_acoustic_clock_records_actual_times_and_exact_final_only_once():
    clock = AcousticCaptureClock(0., .1)
    actual = np.r_[np.arange(0., 50., .0023), 50.]
    recorded = []
    for time in actual:
        if clock.due(time):
            recorded.append(time)
            clock.mark(time)
    if clock.last_time != actual[-1]:
        recorded.append(actual[-1]); clock.mark(actual[-1])
    assert clock.frames == 501 and recorded[0] == 0. and recorded[-1] == 50.
    assert np.all(np.diff(recorded) > 0) and not clock.due(50.)
    assert set(recorded).issubset(set(actual))
    np.testing.assert_array_less(np.asarray(recorded[1:-1]) - np.arange(1, 500) * .1, .0023 + 1e-12)
    for invalid in (50., 49., float('nan')):
        with pytest.raises(ValueError):clock.mark(invalid)


def test_acoustic_final_off_cadence_is_real_and_independent_of_regular_frames():
    clock = AcousticCaptureClock(0., .1)
    times = [0., .063, .123, .153]
    recorded = []
    for time in times:
        if clock.due(time):recorded.append(time);clock.mark(time)
    if clock.last_time != times[-1]:recorded.append(times[-1]);clock.mark(times[-1])
    assert recorded == [0., .123, .153]
    assert _acoustic_capture_settings({}) is None
    assert _acoustic_capture_settings({'acoustic_capture': {'enabled': False}}) is None
    assert _acoustic_capture_settings({'acoustic_capture': {'enabled': True}}) == {
        'frame_interval': .1, 'maximum_axis': 128, 'planes': None}
    for spec in ({'enabled': 'yes'}, {'enabled': True, 'frame_interval': 0},
                 {'enabled': True, 'frame_interval': float('nan')},
                 {'enabled': True, 'frame_interval': True},
                 {'enabled': True, 'maximum_axis': 1},
                 {'enabled': True, 'maximum_axis': 128.5}):
        with pytest.raises(ValueError):_acoustic_capture_settings({'acoustic_capture': spec})


def test_exact_root_solver_resource_options_forward_existing_defaults_and_overrides():
    import inspect
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    defaults = _root_gpu_options({})
    assert defaults == {'root_gpu_dense_limit': 2048, 'root_gpu_block_size': 256,
                        'root_gpu_max_block_bytes': 512 * 1024**2, 'root_gpu_graph_batch_size': 0}
    assert set(defaults).issubset(inspect.signature(DistributedImmersedBoundary3D).parameters)
    explicit = {'ib_root_gpu_dense_limit': 4096, 'ib_root_gpu_block_size': 128,
                'ib_root_gpu_max_block_bytes': 1024**3, 'ib_root_gpu_graph_batch_size': 8}
    assert _root_gpu_options(explicit) == {key.removeprefix('ib_'): value for key,value in explicit.items()}
    for key,value in [('dense_limit', -1), ('dense_limit', True), ('dense_limit', 1.5),
                      ('block_size', 0), ('max_block_bytes', 0), ('graph_batch_size', -1)]:
        with pytest.raises(ValueError):_root_gpu_options({'ib_root_gpu_'+key: value})
