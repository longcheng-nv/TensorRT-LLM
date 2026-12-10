"""The explicit root GPU strategy is charged to root, not all slabs."""
from copy import deepcopy
import pytest
from pycartcaas.core3d.resource_plan import plan_resources


def case():
    return {'case': 'rotor_ns', 'config': {'nx': 64, 'ny': 48, 'nz': 48,
        'length_x': 8., 'length_y': 6., 'length_z': 6., 'ns_flag': 1,
        'boundary_condition': 'sponge', 'sponge_cells': 7},
        'geometry': {'type': 'rotor', 'blades': 12, 'root_radius': .2, 'radius': 1.,
            'chord': .06, 'tip_chord': .45, 'planform_mesher': 'physical_lattice'},
        'surface_edge': .14375, 'omega': [0., 0., .24], 'ib_distribution_flag': 3,
        'ib_density_mode': 'exact', 'ib_linear_solver': 'root_gpu'}


def test_dense_root_budget_and_strategy_are_explicit():
    s = case()
    s['ib_root_gpu_dense_limit'] = 4096
    p = plan_resources(s, 2, measure_surface=True)
    surface = p['surface']
    matrix = 8 * surface['marker_count'] ** 2
    assert surface['root_gpu_strategy'] == 'small_dense'
    assert surface['dense_surface_matrix_allocated']
    assert surface['root_gpu_dense_matrix_bytes_per_pose'] == matrix
    assert surface['root_gpu_dense_workspace_envelope_bytes'] == 2 * 6 * matrix
    assert surface['dense_marker_matrix_bytes_not_allocated'] == 0
    assert p['per_rank'][0]['components_bytes']['root_gpu_surface_solver_envelope'] == surface['root_gpu_peak_envelope_bytes']
    assert p['per_rank'][1]['components_bytes']['root_gpu_surface_solver_envelope'] == 0
    assert p['per_rank'][0]['estimated_peak_device_bytes'] > p['per_rank'][1]['estimated_peak_device_bytes']


def test_sparse_blocks_budget_and_limit_are_guarded():
    s = case()
    s.update(ib_root_gpu_dense_limit=0, ib_root_gpu_block_size=32)
    p = plan_resources(s, 2, measure_surface=True)
    a = p['surface']
    assert a['root_gpu_strategy'] == 'spatial_block_pcg'
    assert not a['dense_surface_matrix_allocated']
    assert a['root_gpu_dense_matrix_bytes_per_pose'] == 0
    assert a['root_gpu_block_factor_bytes_per_pose'] > 0
    assert a['root_gpu_block_workspace_envelope_bytes'] == 8 * a['root_gpu_block_factor_bytes_per_pose']
    bad = deepcopy(s)
    bad['ib_root_gpu_max_block_bytes'] = 1
    refused = plan_resources(bad, 2, measure_surface=True)
    assert not refused['eligible_to_launch']
    assert any('principal-block' in reason for reason in refused['launch_block_reasons'])
    dense = deepcopy(s)
    dense['ib_root_gpu_dense_limit'] = 4096
    assert p['execution_fingerprint'] != plan_resources(dense, 2, measure_surface=True)['execution_fingerprint']


def test_per_body_gpu_preparation_reserves_each_possible_root():
    s = case()
    geometry, omega = s.pop('geometry'), s.pop('omega')
    s['bodies'] = [dict(name=name, geometry=dict(geometry, center=[0., 0., z]), omega=omega,
                        rotation_center=[0., 0., z]) for name, z in [('front', -.8), ('rear', .8)]]
    s.update(ib_root='per_body', ib_gpu_projection=True, ib_root_gpu_dense_limit=10, ib_root_gpu_block_size=32)
    p = plan_resources(s, 2, measure_surface=True)
    surface = p['surface']
    assert 0 < surface['root_gpu_gram_row_workspace_bytes'] <= 64 * 1024**2
    assert surface['root_gpu_per_group_dense_workspace_envelope_bytes'] > 0
    assert all(rank['components_bytes']['root_gpu_surface_solver_envelope'] == surface['root_gpu_peak_envelope_bytes']
               for rank in p['per_rank'])


@pytest.mark.parametrize('change', [dict(ib_root_gpu_dense_limit=True),
    dict(ib_root_gpu_block_size=0), dict(ib_root_gpu_max_block_bytes=1.5),
    dict(ib_root_gpu_graph_batch_size=1), dict(ib_root_gpu_graph_batch_size=8),
    dict(ib_density_mode='momentum')])
def test_invalid_explicit_solver_options_refused(change):
    s = case()
    s.update(change)
    with pytest.raises(ValueError):
        plan_resources(s, 2)
