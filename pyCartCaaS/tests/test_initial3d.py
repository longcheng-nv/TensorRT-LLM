import numpy as np
from pycartcaas.core3d.initial import stokes_sphere_velocity


def test_stokes_initial_is_quiescent_on_and_inside_sphere_and_matches_limits():
    p=np.array([[0,0,0],[.5,0,0],[0,.5,0],[1e8,0,0],[1,0,0],[0,1,0]])
    v=stokes_sphere_velocity(p,velocity=(1,0,0))
    np.testing.assert_array_equal(v[:3],0.)
    np.testing.assert_allclose(v[3],[1,0,0],atol=1e-8)
    # Independent radial and equatorial Stokes-sphere values at r=2a.
    np.testing.assert_allclose(v[4],[5/16,0,0],atol=1e-15)
    np.testing.assert_allclose(v[5],[19/32,0,0],atol=1e-15)


def test_stokes_initial_divergence_free_for_arbitrary_freestream_and_center():
    rng=np.random.default_rng(21)
    p=rng.normal(size=(40,3));p*=1.2/np.linalg.norm(p,axis=1)[:,None]
    center=np.array([.1,-.2,.3]);p+=center
    div=np.zeros(len(p));eps=1e-5
    for i in range(3):
        delta=np.eye(3)[i]*eps
        up=stokes_sphere_velocity(p+delta,(.13,-.17,.02),center=center)
        um=stokes_sphere_velocity(p-delta,(.13,-.17,.02),center=center)
        div+=(up[:,i]-um[:,i])/(2*eps)
    assert np.max(abs(div))<1e-10
