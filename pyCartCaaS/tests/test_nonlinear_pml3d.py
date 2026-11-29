"""Independent A20--A23 equation and physical-boundary checks."""
from dataclasses import replace
import numpy as np
import pytest

from pycartcaas.core3d import CaseConfig3D,State3D,conservative
from pycartcaas.core3d.numerics import rhs,spatial_derivative
from pycartcaas.core3d.pml import PMLCoefficients,pml_rhs,pml_enabled,pml_metadata


def setup(**kwargs):
    values=dict(nx=20,ny=18,nz=16,length_x=4.,length_y=3.6,length_z=3.2,
                pml_cells=4,filter_sigma=0.,mach=.2)
    values.update(kwargs)
    c=CaseConfig3D(**values);s=State3D.initialize(c)
    return c,s,PMLCoefficients.build(c,s.backend)


def test_global_coefficients_never_create_a_slab_seam():
    c,s,p=setup()
    slab=PMLCoefficients.build(c,s.backend,z_start=5,z_stop=11)
    assert not slab.sigma[2].any()
    np.testing.assert_array_equal(slab.viscosity_mask,p.viscosity_mask[5:11])
    edge=PMLCoefficients.build(c,s.backend,z_start=-6,z_stop=8)
    assert edge.sigma[2][0,0,0]==c.pml_sigma_max
    np.testing.assert_array_equal(edge.sigma[2][6:],p.sigma[2][:8])
    assert p.sigma[0][0,0,0]==20.
    assert p.sigma[0][0,0,1]==20.*(.75**4)
    assert p.sigma[0][0,0,4]==0.


@pytest.mark.parametrize("axis",range(3))
def test_mean_flow_correction_is_permuted_with_the_flow(axis):
    u=[0.,0.,0.];u[axis]=-.3
    c,s,p=setup(freestream_velocity=tuple(u))
    assert p.beta[axis]==pytest.approx(-.3/(1-.3**2))
    assert sum(abs(p.beta[j]) for j in range(3) if j!=axis)==0.
    a=np.zeros((3,5)+c.shape)
    dq,da=pml_rhs(s.q,a,c,p)
    assert np.count_nonzero(dq)==np.count_nonzero(da)==0


@pytest.mark.parametrize("ns,scheme",[(0,"composed"),(1,"composed"),(1,"direct_laplacian"),(1,"energy_stable")])
def test_zero_sigma_recovers_existing_physical_operator(ns,scheme):
    c,s,p=setup(ns_flag=ns,reference_velocity=.2,viscous_scheme=scheme,pml_sigma_max=0.)
    rng=np.random.default_rng(91)
    q=s.q+rng.normal(size=s.q.shape)*1.e-6
    dq,da=pml_rhs(q,np.zeros((3,5)+c.shape),c,p)
    np.testing.assert_allclose(dq,rhs(q,c),rtol=1.e-12,atol=2.e-15)
    assert not da.any()


def independent_euler_flux(q,gamma,j):
    rho=q[0];u=q[1:4]/rho
    pressure=(gamma-1)*(q[4]-.5*np.sum(q[1:4]*u,axis=0))
    f=np.empty_like(q);f[0]=q[j+1]
    for i in range(3):f[1+i]=q[1+i]*u[j]+pressure*(i==j)
    f[4]=(q[4]+pressure)*u[j]
    return f


def test_auxiliary_and_primary_equations_faces_edges_corners():
    c,s,p=setup(freestream_velocity=(0.,0.,.25))
    rng=np.random.default_rng(105)
    q=s.q+rng.normal(size=s.q.shape)*1.e-5
    aux=rng.normal(size=(3,5)+c.shape)*1.e-4
    dq,da=pml_rhs(q,aux,c,p)
    expected=np.zeros_like(q)
    for j in range(3):
        flux=independent_euler_flux(q,c.gamma,j)
        fbar=independent_euler_flux(p.reference,c.gamma,j)
        source=p.sigma[j]*(aux[j]+p.beta[j]*(flux-fbar))
        direction=-spatial_derivative(flux,c,j)-source
        expected+=direction
        np.testing.assert_allclose(da[j],direction*(p.sigma[j]>0),rtol=1.e-12,atol=1.e-15)
    np.testing.assert_allclose(dq,expected,rtol=1.e-12,atol=1.e-15)
    # Same Q, distinct memory gives different physics: this is not a relabelled
    # -sigma*(Q-Qbar) sponge.
    other,_=pml_rhs(q,np.zeros_like(aux),c,p)
    assert np.max(np.abs(other-dq))>1.e-3


@pytest.mark.parametrize("scheme",["composed","direct_laplacian","energy_stable"])
def test_ns_stresses_and_heat_are_retained_interior_and_absent_deep_in_layer(scheme):
    c,s,p=setup(nx=32,ny=32,nz=32,pml_cells=10,ns_flag=1,reference_velocity=.2,
                viscous_scheme=scheme,viscosity_law="constant")
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing="ij")
    u=np.stack((.2+.001*np.sin(y),.001*np.sin(z),.001*np.sin(x)))
    q=conservative(np.ones(c.shape),u,(1+.001*np.cos(x))/c.gamma,c.gamma)
    aux=np.zeros((3,5)+c.shape)
    got,_=pml_rhs(q,aux,c,p)
    inv,_=pml_rhs(q,aux,replace(c,ns_flag=0),p)
    physical=rhs(q,c)-rhs(q,replace(c,ns_flag=0))
    np.testing.assert_allclose((got-inv)[:,14:18,14:18,14:18],
                              physical[:,14:18,14:18,14:18],rtol=1.e-8,atol=2.e-14)
    # x=3..6 stencils are entirely in the inviscid x layer.
    np.testing.assert_allclose((got-inv)[:,:, :,3:7],0.,atol=2.e-14)
    assert np.max(np.abs(physical))>1.e-8


def test_owned_rhs_matches_global_without_auxiliary_halos():
    c,s,p=setup()
    rng=np.random.default_rng(13);q=s.q+rng.normal(size=s.q.shape)*1.e-5
    aux=rng.normal(size=(3,5)+c.shape)*1.e-5
    full,fa=pml_rhs(q,aux,c,p)
    own,oa=pml_rhs(q,aux[:,:,5:11],c,p,owned_slice=slice(5,11))
    np.testing.assert_array_equal(own,full[:,5:11])
    np.testing.assert_array_equal(oa,fa[:,:,5:11])


def test_pml_guards_and_legacy_reading():
    with pytest.raises(ValueError,match="oblique"):
        setup(freestream_velocity=(.1,.1,0.))
    with pytest.raises(ValueError,match="subsonic"):setup(mach=1.)
    with pytest.raises(ValueError,match=">=4"):setup(pml_cells=3)
    with pytest.raises(ValueError,match="form"):setup(pml_formulation="full_ns")
    c=CaseConfig3D.from_dict({"sponge_cells":4})
    assert c.boundary_condition=="sponge" and not pml_enabled(c)
    assert pml_metadata(setup()[0])["model_id"].endswith("3d-v1")


@pytest.mark.parametrize("scheme",["direct_laplacian","energy_stable"])
def test_compact_sphere_initialization_has_no_pml_startup_pressure_source(scheme):
    from pycartcaas.core3d.initial import compact_stokes_velocity
    c,s,p=setup(nx=64,ny=64,nz=64,length_x=8.,length_y=8.,length_z=8.,
                pml_cells=6,ns_flag=1,reference_velocity=.3,mach=.3,
                viscous_scheme=scheme,reynolds=800.)
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing="ij")
    velocity=compact_stokes_velocity(x,y,z,c.velocity,radius=.5,
                                      transition_inner=.75,transition_outer=1.8)
    q=conservative(np.ones(c.shape),velocity,np.ones(c.shape)/c.gamma,c.gamma)
    dq,da=pml_rhs(q,np.zeros((3,5)+c.shape),c,p)
    layer=np.broadcast_to(~p.viscosity_mask,c.shape)
    np.testing.assert_allclose(dq[:,layer],0.,atol=2.e-13)
    np.testing.assert_allclose(da[:,:,layer],0.,atol=2.e-13)
