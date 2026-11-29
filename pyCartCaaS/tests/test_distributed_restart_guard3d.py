"""Execute real restart branches with CPU Gloo, without a CUDA allocation.

Only hardware entry points/resource discovery are substituted. The actual
solver initialization, companion checks, manifest validation and shard loading
run; the harness is stopped before stepping/rendering at its layout report.
"""
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.distributed_io import save_checkpoint
from pycartcaas.core3d import distributed_harness as harness
from pycartcaas.core3d import resource_plan
from pycartcaas.geometry3d import generate_surface


class RestartBranchReached(BaseException):
    pass


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@pytest.fixture
def restart_branch(tmp_path,monkeypatch):
    assert not dist.is_initialized()
    cfg=CaseConfig3D(boundary_condition='sponge',nx=24,ny=24,nz=24,length_x=3.,length_y=3.,length_z=3.,
        backend='torch',device='cpu',ns_flag=1,reference_velocity=.2,sponge_cells=0)
    source=DistributedSolver3D.initialize(cfg)
    source.state.time=.123;source.state.iteration=17;source.last_dt=.0042
    # A recognizable interior perturbation verifies actual state restoration,
    # rather than accepting metadata without loading the checkpoint payload.
    q=source.state.q
    q[2,5:9,6:10,7:11]+=.013
    q[4,5:9,6:10,7:11]+=.5*.013**2
    expected=q.clone()
    source.initial_integrals=source._integrals()
    case={'case':'sphere_ns','config':asdict(cfg),'geometry':{'type':'sphere','radius':.23},
        'surface_edge':.2,'omega':[0.,0.,0.],'ib_density_mode':'exact','ib_distribution_flag':3,
        'filter_reference_dt':.005,'end_time':1.,'probe_points':[[.75,.1,.1]],'seed_wake':False}
    mesh=generate_surface(case['geometry'],case['surface_edge'])
    signature={'surface_sha256':hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest(),
        'omega':case['omega'],'rotation_center':mesh.metadata.get('center',[0.,0.,0.]),
        'density_mode':'exact','distribution_flag':3}
    captured={}
    original_initialize=DistributedSolver3D.initialize.__func__
    def initialize(cls,*args,**kwargs):
        solver=original_initialize(cls,*args,**kwargs)
        captured['solver']=solver
        return solver
    monkeypatch.setattr(DistributedSolver3D,'initialize',classmethod(initialize))
    original_config=harness._config
    monkeypatch.setattr(harness,'_config',lambda values,device:original_config(values,'cpu'))
    original_group=dist.init_process_group
    def cpu_group(backend,**kwargs):
        assert backend=='nccl'
        original_group('gloo',init_method='file://'+str(tmp_path/'runtime_group'),
                       rank=0,world_size=1,timeout=timedelta(seconds=30))
    monkeypatch.setattr(dist,'init_process_group',cpu_group)
    original_gather=dist.all_gather_object
    def stop_after_load(target,value,**kwargs):
        if isinstance(value,dict) and 'owned_shape' in value:
            raise RestartBranchReached()
        return original_gather(target,value,**kwargs)
    monkeypatch.setattr(dist,'all_gather_object',stop_after_load)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'set_device',lambda *args:None)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda *args:'CPU-only restart test')
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda *args:(10**12,10**12))
    monkeypatch.setattr(resource_plan,'plan_resources',lambda *args,**kwargs:{'launch_allowed':True})
    monkeypatch.setattr(harness,'_provenance',lambda value:{'source_sha256':{},'case_sha256':canonical_hash(value)})

    def prepare(*,legacy=True,with_provenance=True,changed_saved_rate=None,requested_rate=.005,existing_output=False):
        old=tmp_path/'original';old.mkdir(exist_ok=True)
        original_case=dict(case)
        (old/'case.json').write_text(json.dumps(original_case))
        if with_provenance:
            (old/'provenance.json').write_text(json.dumps({'case_sha256':canonical_hash(original_case)}))
        from pycartcaas.core3d.pml import pml_metadata
        source.boundary_signature=dict(signature,**({} if legacy else {'filter_reference_dt':.005,'pml':pml_metadata(cfg)}))
        manifest=save_checkpoint(source,old/'checkpoint')
        if changed_saved_rate is not None:
            altered=dict(original_case,filter_reference_dt=changed_saved_rate)
            (old/'case.json').write_text(json.dumps(altered))
        target_case=dict(original_case,filter_reference_dt=requested_rate,end_time=2.)
        config=tmp_path/'continuation_input.json';config.write_text(json.dumps(target_case))
        output=tmp_path/'continuation'
        if existing_output:
            output.mkdir();(output/'case.json').write_text('original output sentinel')
        args=SimpleNamespace(config=config,output=output,restart=manifest,end_time=None,
            frame_interval=0.,frame_size=8,steps=1,no_render=True,benchmark=False,
            benchmark_with_ib=False,warmup=0,compile_rhs=False)
        from pycartcaas.core3d.pml import pml_metadata
        return args,manifest,dict(signature,filter_reference_dt=requested_rate,pml=pml_metadata(cfg))
    return prepare,captured,expected,tmp_path


@pytest.mark.parametrize('legacy',[True,False])
def test_valid_legacy_and_signed_restart_restore_state_and_write_bound_signature(restart_branch,legacy):
    prepare,captured,expected,tmp_path=restart_branch
    args,manifest,signature=prepare(legacy=legacy)
    with pytest.raises(RestartBranchReached):harness.execute(args)
    solver=captured['solver']
    assert solver.state.q.device.type=='cpu' and not torch.cuda.is_initialized()
    torch.testing.assert_close(solver.state.q,expected,rtol=0.,atol=0.)
    assert solver.state.time==.123 and solver.state.iteration==17
    assert solver.boundary_signature==signature
    upgraded=save_checkpoint(solver,tmp_path/'upgraded_checkpoint')
    assert json.loads(upgraded.read_text())['boundary_signature']==signature


def test_fresh_output_guard_preserves_original_files_before_config_overwrite(restart_branch):
    prepare,captured,expected,tmp_path=restart_branch
    args,_,_=prepare(existing_output=True)
    with pytest.raises(FileExistsError,match='fresh output'):harness.execute(args)
    assert not captured
    assert (args.output/'case.json').read_text()=='original output sentinel'
    assert set(p.name for p in args.output.iterdir())=={'case.json'}


def test_changed_requested_filter_rate_is_rejected_before_loading(restart_branch):
    prepare,captured,expected,tmp_path=restart_branch
    args,_,_=prepare(requested_rate=.006)
    with pytest.raises(RuntimeError,match='filter_reference_dt differs'):harness.execute(args)
    assert captured['solver'].state.time==0.


def test_legacy_migration_rejects_a_changed_original_case_against_provenance(restart_branch):
    prepare,captured,expected,tmp_path=restart_branch
    args,_,_=prepare(changed_saved_rate=.006,requested_rate=.006)
    with pytest.raises(RuntimeError,match='provenance|case.*hash|checksum'):harness.execute(args)
    assert captured['solver'].state.time==0.


def test_legacy_migration_requires_original_provenance(restart_branch):
    prepare,captured,expected,tmp_path=restart_branch
    args,_,_=prepare(with_provenance=False)
    with pytest.raises(RuntimeError,match='provenance'):harness.execute(args)
    assert captured['solver'].state.time==0.


def test_signed_manifest_without_legacy_provenance_keeps_the_bound_valid_path(restart_branch):
    prepare,captured,expected,tmp_path=restart_branch
    args,_,signature=prepare(legacy=False,with_provenance=False)
    with pytest.raises(RestartBranchReached):harness.execute(args)
    assert captured['solver'].boundary_signature==signature
    torch.testing.assert_close(captured['solver'].state.q,expected,rtol=0.,atol=0.)
    assert not torch.cuda.is_initialized()
