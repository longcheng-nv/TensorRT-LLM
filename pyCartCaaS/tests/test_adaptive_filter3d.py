"""Independent conservation, detection and backend contracts for 3D ADCF."""
import importlib.util
import numpy as np
import pytest

from pycartcaas.core3d.state import conservative,primitive
from pycartcaas.core3d.adaptive_filter import pressure_sensor,adaptive_filter_axis,adaptive_filter_xyz


def state(n=24,kind="smooth",axis=-1):
    shape=(n,n,n)
    index=np.arange(n)
    reshape=[1,1,1];reshape[axis]=n
    wave=np.broadcast_to(np.sin(2*np.pi*index/n).reshape(reshape),shape)
    rho=np.ones(shape)
    velocity=np.zeros((3,)+shape)
    if kind=="smooth":pressure=1/1.4+1e-5*wave
    elif kind=="jump":pressure=np.broadcast_to(np.where(index<n//2,1/1.4,1/1.4+.1).reshape(reshape),shape)
    elif kind=="checkerboard":
        parity=np.broadcast_to(((-1.)**index).reshape(reshape),shape)
        rho=1+.02*parity
        velocity=np.stack([.03+.02*parity,.01*parity,-.015*parity])
        pressure=1/1.4+.08*parity
    else:raise ValueError(kind)
    return conservative(rho,velocity,pressure)


@pytest.mark.parametrize("axis",[-1,-2,-3])
@pytest.mark.parametrize("periodic",[False,True])
def test_smooth_resolved_sound_is_exactly_inactive(axis,periodic):
    q=state(kind="smooth",axis=axis)
    sigma=pressure_sensor(q,1.4,axis,periodic)
    assert np.max(sigma)==0.
    result=adaptive_filter_axis(q,1.4,axis,periodic)
    np.testing.assert_array_equal(result,q)


@pytest.mark.parametrize("axis",[-1,-2,-3])
def test_analytic_checkerboard_detector_and_damping_all_five_fields(axis):
    q=state(kind="checkerboard",axis=axis)
    p=primitive(q)[2]
    amp=.08
    ratio=4*amp*amp/(p*p)+1e-16
    expected=np.maximum(1-1e-5/ratio,0)
    sigma=pressure_sensor(q,1.4,axis,True)
    np.testing.assert_allclose(sigma,expected,rtol=0.,atol=2e-15)
    result=adaptive_filter_axis(q,1.4,axis,True)
    for component in range(5):
        assert np.std(result[component])<.01*np.std(q[component])
    np.testing.assert_allclose(result.sum(axis=(1,2,3)),q.sum(axis=(1,2,3)),rtol=2e-15,atol=3e-11)


@pytest.mark.parametrize("axis",[-1,-2,-3])
def test_nonperiodic_frozen_rim_and_zero_edge_flux_preserve_all_integrals(axis):
    rng=np.random.default_rng(17)
    shape=(12,13,14)
    rho=1+rng.uniform(-.02,.02,size=shape)
    vel=rng.uniform(-.05,.05,size=(3,)+shape)
    pressure=1/1.4+rng.uniform(-.1,.1,size=shape)
    q=conservative(rho,vel,pressure)
    result,sigma=adaptive_filter_axis(q,1.4,axis,False,return_coefficient=True)
    assert sigma.max()>.9  # explicitly active next to the frozen region
    lo=[slice(None)]*4;hi=lo.copy();lo[axis]=slice(0,3);hi[axis]=slice(-3,None)
    np.testing.assert_array_equal(result[tuple(lo)],q[tuple(lo)])
    np.testing.assert_array_equal(result[tuple(hi)],q[tuple(hi)])
    np.testing.assert_allclose(result.sum(axis=(1,2,3)),q.sum(axis=(1,2,3)),rtol=3e-15,atol=5e-12)


def test_scale_is_flux_scaling_and_no_flow_clipping_occurs():
    q=state(n=12,kind="jump")
    full=adaptive_filter_axis(q,1.4,-1,True)
    quarter=adaptive_filter_axis(q,1.4,-1,True,scale=.25)
    np.testing.assert_allclose(quarter,q+.25*(full-q),rtol=0.,atol=2e-16)
    np.testing.assert_array_equal(adaptive_filter_axis(q,1.4,-1,True,scale=0.),q)
    # A deliberately invalid uniform pressure is not silently repaired/reset.
    invalid=q.copy();invalid[4]=-.2;invalid[1:4]=0.
    np.testing.assert_array_equal(adaptive_filter_axis(invalid,1.4,-1,True),invalid)
    assert np.all(primitive(invalid)[2]<0)


def test_xyz_recomputes_sensor_after_each_changed_pressure_and_conserves_energy():
    rng=np.random.default_rng(21);shape=(12,12,12)
    q=conservative(np.ones(shape),rng.normal(scale=.03,size=(3,)+shape),1/1.4+rng.uniform(-.08,.08,size=shape))
    manual=q
    for axis in [-1,-2,-3]:manual=adaptive_filter_axis(manual,1.4,axis,True)
    combined=adaptive_filter_xyz(q,1.4,("x","y","z"))
    np.testing.assert_array_equal(manual,combined)
    np.testing.assert_allclose(combined.sum(axis=(1,2,3)),q.sum(axis=(1,2,3)),rtol=3e-15,atol=5e-12)
    assert np.linalg.norm(combined-q)>0


def test_matches_original_thesis_2d_pressure_filter_away_from_frozen_edges():
    from pycartcaas.core2d.config import CaseConfig2D
    from pycartcaas.core2d.state import State2D
    from pycartcaas.core2d.fluxes import update_conservative_variables
    from pycartcaas.core2d.dc_filter import discontinuity_filter
    cfg=CaseConfig2D(nx=32,ny=16,na=3,npml=3,mach=.1,source_flag=0,ib_flag=0,dc_filter_flag=1)
    s=State2D.allocate(cfg)
    s.p[:]=1/1.4
    s.p[:,16:]+=.1
    s.u[:]=.1;s.v[:]=0.;s.rho[:]=1.
    update_conservative_variables(s)
    before=s.q_stack.copy()
    reference_sigma=discontinuity_filter(s,0,refresh=False)
    q=np.repeat(before[:,None,:,:],8,axis=1)
    result,sigma=adaptive_filter_axis(q,1.4,-1,False,return_coefficient=True)
    np.testing.assert_allclose(result[:,3],s.q_stack,rtol=0.,atol=3e-15)
    np.testing.assert_allclose(sigma[3],reference_sigma,rtol=0.,atol=3e-14)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,reason="torch not installed")
@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("axis",[-1,-2,-3])
def test_numpy_torch_and_compiled_axis_parity(device,axis):
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():pytest.skip("CUDA unavailable")
    q=state(n=12,kind="checkerboard",axis=axis)
    tensor=torch.as_tensor(q,device=device,dtype=torch.float64)
    for periodic in (True,False):
        expected=adaptive_filter_axis(q,1.4,axis,periodic)
        actual=adaptive_filter_axis(tensor,1.4,axis,periodic)
        np.testing.assert_allclose(actual.cpu().numpy(),expected,rtol=0.,atol=3e-15)
    # Compile the physical nonperiodic closure as well as exercising its
    # device-side index masks and exact-zero edge flux on every spatial axis.
    expected=adaptive_filter_axis(q,1.4,axis,False)
    compiled=torch.compile(lambda a:adaptive_filter_axis(a,1.4,axis,False),fullgraph=True)
    got=compiled(tensor)
    np.testing.assert_allclose(got.cpu().numpy(),expected,rtol=0.,atol=3e-14)
    np.testing.assert_allclose(got.sum(dim=(1,2,3)).cpu().numpy(),q.sum(axis=(1,2,3)),rtol=3e-14,atol=3e-11)


@pytest.mark.parametrize("kw",[{"axis":0},{"threshold":0.},{"scale":1.1},{"epsilon":0.}])
def test_invalid_parameters_rejected(kw):
    params=dict(gamma=1.4,axis=-1,periodic=False);params.update(kw)
    with pytest.raises(ValueError):adaptive_filter_axis(state(n=8),**params)
