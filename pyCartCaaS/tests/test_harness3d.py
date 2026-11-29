"""End-to-end evidence, invalid geometry placement and restart contracts."""
from dataclasses import asdict
import json
import numpy as np
import pytest

from pycartcaas.core3d.harness import case_spec, run_case, _validate_setup
from pycartcaas.core3d import CaseConfig3D
from pycartcaas.geometry3d import generate_surface


@pytest.mark.parametrize('case',['sphere_ns','car_ns','rotor_euler','rotor_ns'])
def test_every_case_runs_a_real_step_with_measured_constraint(case,tmp_path):
    spec=case_spec(case)
    spec['end_time']=.008
    spec['sample_every']=1
    out=tmp_path/case
    report=run_case(spec,out,make_plots=False)
    assert report['status']=='passed'
    assert report['steps']>=1 and all(report['checks'].values())
    assert report['final_diagnostics']['ib']['wall_error_max'] < 1e-8
    assert report['final_diagnostics']['ib']['linear_relative_residual'] < 1e-9
    assert report['physical_validation']=='not_established_by_single_run'
    with np.load(out/'probes.npz') as p:
        assert p['pressure'].shape[1]==5
        assert np.isfinite(p['pressure']).all()
        # Absolute pressure, not a perturbation mistakenly offset a second time.
        assert p['pressure'].mean() == pytest.approx(1/spec['config']['gamma'],abs=.03)
    assert json.loads((out/'provenance.json').read_text())['source_sha256']


def test_step_cap_is_explicitly_incomplete_and_restart_advances(tmp_path):
    spec=case_spec('rotor_euler')
    spec['sample_every']=1
    out=tmp_path/'first'
    first=run_case(spec,out,max_steps=1,make_plots=False)
    assert first['status']=='incomplete' and not first['requested_end_reached']
    second=run_case(spec,tmp_path/'restart',max_steps=1,restart=out/'checkpoint.npz',make_plots=False)
    assert second['time']>first['time']
    assert second['final_diagnostics']['iteration']==2


def test_bad_surface_support_fails_before_time_stepping(tmp_path):
    spec=case_spec('sphere_ns')
    spec['geometry']['radius']=2.5
    with pytest.raises(ValueError,match='support intersects'):
        run_case(spec,tmp_path,make_plots=False)
    record=json.loads((tmp_path/'failure.json').read_text())
    assert record['status']=='failed' and record['error_type']=='ValueError'


def test_restart_rejects_a_different_rotating_boundary(tmp_path):
    spec=case_spec('rotor_euler')
    spec['end_time']=.01
    run_case(spec,tmp_path/'original',make_plots=False)
    spec['end_time']=.02
    spec['omega']=[0.,0.,.35]
    with pytest.raises(ValueError,match='omega differs'):
        run_case(spec,tmp_path/'different',restart=tmp_path/'original'/'checkpoint.npz',make_plots=False)


def test_file_geometry_with_analytic_initial_condition(tmp_path):
    geometry=tmp_path/'sphere.geometry.json'
    geometry.write_text(json.dumps({'type':'sphere','radius':.5,'center':[.1,0,0]}))
    spec=case_spec('sphere_ns')
    spec.update(geometry=str(geometry),initial_condition='stokes_sphere',end_time=.005)
    result=run_case(spec,tmp_path/'run',make_plots=False)
    assert result['status']=='passed'
    assert result['final_diagnostics']['ib']['wall_error_max']<1e-9
