"""CPU checks for globally normalized chunked compact initialization."""
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.distributed_harness import initialize_owned_flow
from pycartcaas.core3d.initial import compact_stokes_velocity,compact_wake_perturbation


def configuration():
    return CaseConfig3D(boundary_condition='sponge',nx=48,ny=48,nz=64,length_x=4.8,length_y=4.8,length_z=6.4,
        backend='torch',device='cpu',ns_flag=1,reference_velocity=.3,
        freestream_velocity=(.3,0.,0.),sponge_cells=4,sponge_strength=20.)


def specification():
    return {'initial_condition':'compact_stokes_sphere','seed_wake':True,
        'seed_relative_amplitude':.01,'seed_type':'compact_solenoidal',
        'initial_transition_inner':.65,'initial_transition_outer':1.15}


def geometry():
    return SimpleNamespace(metadata={'type':'sphere','radius':.3,'center':[.04,-.06,.17]})


def check_local_state(solver,spec,mesh):
    z,y,x=np.meshgrid(solver.state.z,solver.state.y,solver.state.x,indexing='ij')
    kwargs=dict(radius=mesh.metadata['radius'],center=mesh.metadata['center'],
        transition_inner=spec['initial_transition_inner'],transition_outer=spec['initial_transition_outer'])
    baseline=compact_stokes_velocity(x,y,z,solver.config.velocity,**kwargs)
    perturb=solver.state.velocity.numpy()-baseline
    local_peak=float(np.sqrt(np.sum(perturb**2,axis=0)).max())
    pressure=solver.state.p.numpy()
    np.testing.assert_allclose(pressure,1/solver.config.gamma,rtol=0.,atol=4e-16)
    np.testing.assert_array_equal(solver.state.rho.numpy(),1.)
    sponge=solver.sponge[solver.layout.owned_slice].numpy()>0
    assert sponge.any()
    # A compatible field has no conservative-state relaxation source in the
    # sponge, not merely a small interpolated wall-velocity error.
    reference=np.broadcast_to(solver.reference.numpy(),solver.state.q.shape)
    np.testing.assert_array_equal(solver.state.q.numpy()[:,sponge],reference[:,sponge])
    before=solver.state.q.clone()
    solver._farfield(solver.state.q)
    torch.testing.assert_close(solver.state.q,before,rtol=0.,atol=0.)
    center=mesh.metadata['center']
    interior=(x-center[0])**2+(y-center[1])**2+(z-center[2])**2<=mesh.metadata['radius']**2
    np.testing.assert_array_equal(solver.state.velocity.numpy()[:,interior],0.)
    return local_peak


def test_compact_chunked_initializer_has_exact_sponge_match_and_normalized_seed(monkeypatch):
    solver=DistributedSolver3D.initialize(configuration());spec=specification();mesh=geometry()
    z,y,x=np.meshgrid(solver.state.z,solver.state.y,solver.state.x,indexing='ij')
    kwargs=dict(radius=mesh.metadata['radius'],center=mesh.metadata['center'],
        transition_inner=spec['initial_transition_inner'],transition_outer=spec['initial_transition_outer'])
    raw=compact_wake_perturbation(x,y,z,**kwargs)
    raw_peak=float(np.sqrt(np.sum(raw*raw,axis=0)).max())
    expected=compact_stokes_velocity(x,y,z,solver.config.velocity,**kwargs)+raw*(.003/raw_peak)
    original=np.meshgrid;depths=[]
    def bounded(*arrays,**kwargs):
        depths.append(len(arrays[0]));return original(*arrays,**kwargs)
    monkeypatch.setattr('pycartcaas.core3d.distributed_harness.np.meshgrid',bounded)
    initialize_owned_flow(solver,spec,mesh)
    assert len(depths)>=8 and max(depths)<=16
    monkeypatch.undo()
    np.testing.assert_allclose(solver.state.velocity.numpy(),expected,rtol=0.,atol=6e-17)
    peak=check_local_state(solver,spec,mesh)
    assert abs(peak-.003)<6e-17
    assert solver.initialization_diagnostics['seed_normalization_raw_peak']==raw_peak
    np.testing.assert_allclose(solver.initial_integrals,solver._integrals(),rtol=0.,atol=0.)


def worker(rank,init_file,directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+init_file,rank=rank,world_size=2,timeout=timedelta(seconds=60))
    try:
        solver=DistributedSolver3D.initialize(configuration());spec=specification();mesh=geometry()
        initialize_owned_flow(solver,spec,mesh)
        peak=torch.tensor(check_local_state(solver,spec,mesh),dtype=torch.float64)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        assert abs(float(peak)-.003)<6e-17
        path=Path(directory)
        np.savez_compressed(path/f'rank{rank}.npz',q=solver.state.q.numpy())
        if rank==0:
            (path/'diagnostic.json').write_text(json.dumps(solver.initialization_diagnostics))
    finally:
        dist.destroy_process_group()


def test_compact_seed_uses_one_global_normalization_across_real_gloo_slabs(tmp_path):
    mp.spawn(worker,args=(str(tmp_path/'group'),str(tmp_path)),nprocs=2,join=True)
    one=DistributedSolver3D.initialize(configuration())
    initialize_owned_flow(one,specification(),geometry())
    parts=[]
    for rank in range(2):
        with np.load(tmp_path/f'rank{rank}.npz') as data:parts.append(data['q'])
    np.testing.assert_array_equal(np.concatenate(parts,axis=1),one.state.q.numpy())
    assert json.loads((tmp_path/'diagnostic.json').read_text())==one.initialization_diagnostics


def test_compact_initializer_rejects_noncompact_seed_and_sponge_overlap_before_write():
    solver=DistributedSolver3D.initialize(configuration());before=solver.state.q.clone()
    for change,pattern in (({'seed_type':'gaussian'},'compact solenoidal'),
                           ({'initial_transition_outer':1.8},'before sponge')):
        with pytest.raises(ValueError,match=pattern):
            initialize_owned_flow(solver,dict(specification(),**change),geometry())
        torch.testing.assert_close(solver.state.q,before,rtol=0.,atol=0.)
