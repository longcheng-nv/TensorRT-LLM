"""Execution schedules, memory accounting and physical-restart separation."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed_harness import _ib_execution_options, _root_gpu_options
from pycartcaas.core3d.resource_plan import plan_resources, GIB


def specification():
    return {'case':'rotor_ns','config':{
        'nx':48,'ny':40,'nz':48,'ns_flag':1,'reynolds':5000.,
        'reference_velocity':.24,'reference_length':.45,'backend':'torch',
        'compile_rhs':True,'low_memory_rk':True,'viscous_scheme':'energy_stable',
        'boundary_condition':'nonlinear_pml','pml_cells':6,'filter_sigma':.01},
        'geometry':{'type':'rotor','blades':3,'root_radius':.2,'radius':.6,
                    'chord':.2,'pitch_degrees':18.},'surface_edge':.16,
        'omega':[0.,0.,.24],'ib_linear_solver':'root_gpu','ib_density_mode':'exact',
        'ib_root_gpu_dense_limit':0,'ib_root_gpu_block_size':16,'ib_root_gpu_graph_batch_size':8}


def test_future_IB_prefetch_defaults_off_and_requires_a_boolean():
    assert _ib_execution_options({}) == {'geometry_prefetch':False}
    assert _ib_execution_options({'ib_geometry_prefetch':True}) == {'geometry_prefetch':True}
    for bad in [1,0,'false',None]:
        with pytest.raises(ValueError,match='boolean'):
            _ib_execution_options({'ib_geometry_prefetch':bad})


def test_coalesced_kernel_requires_the_explicit_supported_strategy():
    assert 'root_gpu_coalesced_blocks' not in _root_gpu_options({})
    spec=specification();spec['ib_root_gpu_coalesced_blocks']=True
    assert _root_gpu_options(spec)['root_gpu_coalesced_blocks'] is True
    for change in [{'ib_root_gpu_coalesced_blocks':'false'},
                   {'ib_root_gpu_graph_batch_size':0}, {'ib_linear_solver':'direct'},
                   {'config':{'ns_flag':0}}]:
        bad=deepcopy(spec);bad.update(change)
        with pytest.raises(ValueError):_root_gpu_options(bad)


@pytest.mark.parametrize('switch',('overlap_halo','streamed_energy_rhs','ib_geometry_prefetch','ib_root_gpu_coalesced_blocks'))
def test_each_schedule_invalidates_historical_calibration_without_lowering_memory_headroom(switch):
    spec=specification();original=plan_resources(spec,2)
    candidate=deepcopy(spec)
    (candidate['config'] if switch in ('overlap_halo','streamed_energy_rhs') else candidate)[switch]=True
    changed=plan_resources(candidate,2)
    assert changed['execution_fingerprint']!=original['execution_fingerprint']
    assert changed['assumptions']==original['assumptions']
    assert changed['execution_optimizations']['peak_envelope_discounted_for_optimizations'] is False
    assert all(a['budget_bytes']==b['budget_bytes'] for a,b in zip(changed['per_rank'],original['per_rank']))
    calibration={'tensor_multiplier':1.,'workspace_reserve_bytes':2*GIB,
                 'reference_execution_fingerprint':original['execution_fingerprint']}
    stale=plan_resources(candidate,2,calibration=calibration)
    assert not stale['calibration_execution_matches'] and not stale['eligible_to_launch']
    assert any('fingerprint' in text for text in stale['launch_block_reasons'])


def test_mirrored_block_storage_counts_before_allocation_budget():
    spec=specification();base=plan_resources(spec,2);bytes_=base['surface']['root_gpu_block_factor_bytes_per_pose']
    assert bytes_>0
    spec['ib_root_gpu_max_block_bytes']=bytes_
    assert plan_resources(spec,2)['surface']['root_gpu_block_within_limit']
    spec['ib_root_gpu_coalesced_blocks']=True
    changed=plan_resources(spec,2)
    assert changed['surface']['root_gpu_block_mirror_bytes_per_pose']==bytes_
    assert not changed['surface']['root_gpu_block_within_limit'] and not changed['eligible_to_launch']
    assert changed['surface']['root_gpu_peak_envelope_bytes']>base['surface']['root_gpu_peak_envelope_bytes']


def test_halo_overlap_adds_scratch_allowance_and_preserves_transferred_bytes():
    spec=specification();base=plan_resources(spec,2)
    spec['config']['overlap_halo']=True;candidate=plan_resources(spec,2)
    for old,new in zip(base['per_rank'],candidate['per_rank']):
        assert new['halo_send_plus_receive_bytes_per_exchange']==old['halo_send_plus_receive_bytes_per_exchange']
        assert new['components_bytes']['overlapped_filter_extra_owned_allowance']==3*old['components_bytes']['conservative_q']
        assert new['model_tensor_bytes']>=old['model_tensor_bytes']


def test_CPU_checkpoint_allows_only_new_equivalent_execution_changes(tmp_path):
    import torch
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_io import save_checkpoint,load_checkpoint
    cfg=CaseConfig3D(nx=8,ny=8,nz=12,backend='torch',device='cpu',ns_flag=1,
        reference_velocity=.24,reynolds=5000.,viscous_scheme='energy_stable',
        boundary_condition='farfield',filter_sigma=.01)
    source=DistributedSolver3D.initialize(cfg)
    source.state.q[1].add_(.01)
    expected=source.state.q.clone()
    path=save_checkpoint(source,tmp_path/'checkpoint',maximum_chunk_bytes=5*8*8*8*2)
    # Simulate the historical JSON before these new default-off fields existed.
    manifest=json.loads(path.read_text())
    for name in ('overlap_halo','streamed_energy_rhs'):manifest['config'].pop(name,None)
    path.write_text(json.dumps(manifest))
    target=DistributedSolver3D.initialize(replace(cfg,overlap_halo=True,streamed_energy_rhs=True))
    load_checkpoint(target,path)
    torch.testing.assert_close(target.state.q,expected,rtol=0.,atol=0.)
    wrong=DistributedSolver3D.initialize(replace(cfg,reynolds=2500.))
    before=wrong.state.q.clone()
    # Distributed I/O wraps local validation failures in the collective error.
    with pytest.raises(RuntimeError,match='reynolds'):
        load_checkpoint(wrong,path)
    torch.testing.assert_close(wrong.state.q,before,rtol=0.,atol=0.)
