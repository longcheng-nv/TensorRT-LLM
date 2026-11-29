"""Phase maxima apply only to the reviewed compiled low-storage path."""
from copy import deepcopy
import math
import pytest
from pycartcaas.core3d.resource_plan import plan_resources,GIB,MIB


def case():
    return {'case':'rotor_ns','config':{'nx':1024,'ny':768,'nz':768,
        'length_x':8.,'length_y':6.,'length_z':6.,'ns_flag':1,
        'freestream_velocity':[0.,0.,.04],'reference_velocity':.24,'reference_length':.45,
        'reynolds':5000.,'backend':'torch','compile_rhs':True,'low_memory_rk':True,
        'viscous_scheme':'energy_stable','boundary_condition':'nonlinear_pml',
        'pml_cells':160,'pml_sigma_max':20.,'pml_exponent':4.,'filter_sigma':.01,
        'dc_filter_enabled':True},
        'geometry':{'type':'rotor','blades':12,'root_radius':.2,'radius':1.,
            'chord':.06,'tip_chord':.45,'pitch_degrees':20,'camber':.025,'planform_mesher':'physical_lattice'},
        'surface_edge':.008984375,'omega':[0.,0.,.24],'ib_distribution_flag':3,
        'ib_density_mode':'exact','ib_linear_solver':'root_gpu','ib_root_gpu_dense_limit':0,
        'ib_root_gpu_block_size':512,'ib_root_gpu_graph_batch_size':8}


def test_explicit_phase_max_arithmetic_and_unchanged_budget():
    s=case();p=plan_resources(s,8);legacy=deepcopy(s);legacy['config']['low_memory_rk']=False;q=plan_resources(legacy,8)
    assert p['low_memory_phase_model']['selected']
    assert p['assumptions']==q['assumptions']
    assert p['assumptions']['owned_pml_state_buffers']==8
    assert p['assumptions']['owned_state_buffers']==6
    assert p['assumptions']['device_headroom_fraction']==.25
    for a,b in zip(p['per_rank'],q['per_rank']):
        assert a['budget_bytes']==b['budget_bytes']
        assert a['halo_send_bytes_per_exchange']==b['halo_send_bytes_per_exchange']
        expected=(85*a['owned_cells']+90*a['padded_cells'])*8
        phases=a['low_memory_phase_bounds_bytes']
        assert phases['coupled_rhs']['total_bytes']==expected
        assert max(x['total_bytes']for x in phases.values())==expected
        assert sum(a['components_bytes'].values())==a['model_tensor_bytes']
        assert a['historical_summed_tensor_envelope_bytes']==b['model_tensor_bytes']
        assert a['estimated_peak_device_bytes']==math.ceil(a['model_tensor_bytes']*1.2)+2*GIB
        assert a['estimated_peak_device_bytes']<b['estimated_peak_device_bytes']
    assert p['eligible_to_launch']
    assert not q['eligible_to_launch']
    assert p['execution_fingerprint']!=q['execution_fingerprint']


def test_four_rank_h16_is_still_refused_not_silently_reduced():
    p=plan_resources(case(),4)
    assert p['low_memory_phase_model']['selected']
    assert not p['eligible_to_launch']
    assert all(not r['estimated_within_budget']for r in p['per_rank'])


@pytest.mark.parametrize('changes',[{'compile_rhs':False},{'backend':'numpy','compile_rhs':False},
    {'viscous_scheme':'direct_laplacian'},{'boundary_condition':'sponge','sponge_cells':160}])
def test_unreviewed_modes_keep_historical_conservative_envelope(changes):
    s=case();s['config'].update(changes);s['ib_root_gpu_graph_batch_size']=0
    p=plan_resources(s,8)
    assert p['low_memory_phase_model']is None
    assert p['low_memory_rk_requested']
    assert all(r['low_memory_phase_bounds_bytes']is None for r in p['per_rank'])
