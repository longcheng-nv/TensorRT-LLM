import numpy as np
import pytest
from pycartcaas.core3d.initial import stokes_velocity,compact_stokes_velocity


def test_compact_sphere_exact_nearfield_and_uniform_exterior_for_arbitrary_flow_axis():
    rng=np.random.default_rng(991);xyz=rng.normal(size=(3,500));r=np.sqrt(np.sum(xyz*xyz,axis=0))
    xyz*=np.linspace(.01,2.8,500)[None]/r[None]
    u=(.2,-.08,.03);radius=.5
    value=compact_stokes_velocity(*xyz,u,radius=radius)
    inner=np.sqrt(np.sum(xyz*xyz,axis=0))<=.9
    np.testing.assert_allclose(value[:,inner],stokes_velocity(*xyz,u)[:,inner],atol=7e-17,rtol=0.)
    outside=np.sqrt(np.sum(xyz*xyz,axis=0))>=1.5
    np.testing.assert_array_equal(value[:,outside],np.broadcast_to(np.asarray(u)[:,None],value[:,outside].shape))
    np.testing.assert_array_equal(value[:,np.sqrt(np.sum(xyz*xyz,axis=0))<radius],0.)


def test_continuum_divergence_cancellation_in_transition_and_different_orientation():
    points=np.array([[1.1,.3,.1],[.1,1.2,.25],[-.9,-.6,.4],[.8,.4,-.8]])
    velocity=(.2,-.08,.03);h=1e-5
    divergence=np.zeros(len(points))
    for direction in range(3):
        offset=np.zeros(3);offset[direction]=h
        plus=compact_stokes_velocity(*(points+offset).T,velocity)
        minus=compact_stokes_velocity(*(points-offset).T,velocity)
        plus2=compact_stokes_velocity(*(points+2*offset).T,velocity)
        minus2=compact_stokes_velocity(*(points-2*offset).T,velocity)
        divergence+=(-plus2[direction]+8*plus[direction]-8*minus[direction]+minus2[direction])/(12*h)
    assert np.max(abs(divergence))<3e-10


def test_compatible_outer_rim_is_unmodified_and_transition_validation():
    x=np.linspace(-3,7,101)[None,None,:];y=np.linspace(-3,3,61)[None,:,None];z=np.linspace(-3,3,61)[:,None,None]
    value=compact_stokes_velocity(x,y,z)
    before=value.copy();reference=np.array([.3,0,0])[:,None,None,None]
    for axis in (-1,-2,-3):
        sl=[slice(None)]*4;sl[axis]=slice(0,3);value[tuple(sl)]=reference
        sl[axis]=slice(-3,None);value[tuple(sl)]=reference
    np.testing.assert_array_equal(value,before)
    with pytest.raises(ValueError):compact_stokes_velocity(0.,0.,0.,transition_inner=.4)


def test_compact_seed_is_wall_zero_exterior_zero_and_continuum_divergence_free():
    from pycartcaas.core3d.initial import compact_wake_perturbation
    points=np.array([[1.1,.3,.1],[.1,1.2,.25],[-.7,-.3,.1],[.8,.4,-.8]])
    h=1e-5;div=np.zeros(len(points))
    for direction in range(3):
        offset=np.zeros(3);offset[direction]=h
        plus=compact_wake_perturbation(*(points+offset).T)
        minus=compact_wake_perturbation(*(points-offset).T)
        plus2=compact_wake_perturbation(*(points+2*offset).T)
        minus2=compact_wake_perturbation(*(points-2*offset).T)
        div+=(-plus2[direction]+8*plus[direction]-8*minus[direction]+minus2[direction])/(12*h)
    assert max(abs(div))<8e-10
    xyz=np.array([[0.,0.,0.],[.5,0.,0.],[0.,-.5,0.],[2.,0.,0.],[0.,0.,-1.6]])
    np.testing.assert_array_equal(compact_wake_perturbation(*xyz.T),0.)
