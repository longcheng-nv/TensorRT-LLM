import numpy as np
import pytest
from pycartcaas.core3d.acoustic_visualization import (
    time_window_weights,trapezoidal_time_mean,linear_characteristic_candidates,sampling_summary,reconstruct_axis_divergence)


def test_nonuniform_window_endpoints_integrate_affine_signal_exactly():
    times=np.array([0.,.4,1.1,2.3,4.])
    values=3*times[:,None]+np.array([[2.,7.]])
    np.testing.assert_allclose(trapezoidal_time_mean(times,values,.25,3.1),
        3*(.25+3.1)/2+np.array([2.,7.]),atol=2e-15)
    weights=time_window_weights(times,.25,3.1)
    assert (weights>=0).all() and abs(weights.sum()-1)<1e-15


def test_characteristics_recover_opposed_plane_waves_but_not_vorticity():
    plus=np.array([.2,-.3,.4]);minus=np.array([-.1,.1,.03]);pressure=plus+minus
    velocity=np.zeros((3,3));velocity[2]=(plus-minus)/(1.2*.9)
    actual=linear_characteristic_candidates(pressure,velocity,[0,0,1],rho0=1.2,c0=.9)
    np.testing.assert_allclose(actual[0],plus);np.testing.assert_allclose(actual[1],minus)
    # A solenoidal velocity with a normal component leaks into both candidates.
    leakage=linear_characteristic_candidates(np.zeros(3),velocity,[0,0,1])
    assert np.max(np.abs(leakage[0]))>0
    np.testing.assert_allclose(leakage[0],-leakage[1])


@pytest.mark.parametrize('times,start,end',[
    ([0.,0.,1.],0.,1.),([0.,np.nan,1.],0.,1.),([0.,1.],-.1,1.),([0.,1.],0.,1.1)])
def test_missing_or_invalid_time_evidence_rejected(times,start,end):
    with pytest.raises(ValueError):time_window_weights(times,start,end)


def test_sampling_does_not_claim_short_record_resolves_bpf():
    result=sampling_summary(np.linspace(0,50,101),3,.24,25,50)
    assert 2.8<result['BPF_cycles_in_window']<2.9
    assert result['nominal_nyquist_frequency']==1.
    twelve=sampling_summary(np.linspace(0,50,501),12,.24,25,50)
    assert 21.<twelve['median_samples_per_BPF_period']<22.


def test_characteristics_reject_nonunit_normal_and_nonfinite_values():
    with pytest.raises(ValueError):linear_characteristic_candidates(np.zeros(2),np.zeros((3,2)),[0,0,2])
    with pytest.raises(ValueError):linear_characteristic_candidates(np.array([np.nan]),np.zeros((3,1)),[0,0,1])


def test_three_planes_recover_full_divergence_on_real_lines_and_reject_stride():
    axes=[-.5+(np.arange(16)+.5)/16]*3
    x,y,z=axes;i=j=k=7
    frame={a:v for a,v in zip('xyz',axes)};frame.update(xy_z=z[k],xz_y=y[j],yz_x=x[i])
    for p in ('xy','xz','yz'):
        first,second={'xy':(x,y),'xz':(x,z),'yz':(y,z)}[p];hh,vv=np.meshgrid(first,second)
        xyz={'xy':(hh,vv,np.full(hh.shape,z[k])),'xz':(hh,np.full(hh.shape,y[j]),vv),'yz':(np.full(hh.shape,x[i]),hh,vv)}[p]
        frame['velocity_'+p]=np.array([.2*xyz[0],-.3*xyz[1],.4*xyz[2]])
        frame['pressure_'+p]=.001*(xyz[0]+xyz[1]+xyz[2])
    cfg={**{'n'+a:16 for a in 'xyz'},**{'length_'+a:1. for a in 'xyz'}}
    result=reconstruct_axis_divergence(frame,cfg)
    for a in 'xyz':np.testing.assert_allclose(result[a]['divergence'][3:-3],.3,rtol=2e-6)
    frame['x']=frame['x'][::2]
    with pytest.raises(ValueError,match='stride-one'):reconstruct_axis_divergence(frame,cfg)
