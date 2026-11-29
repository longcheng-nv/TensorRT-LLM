"""Legacy initializer API compatibility and physical-state invariants."""
from dataclasses import replace
import numpy as np
import pytest
from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative
from pycartcaas.core3d.initial import initialize_stokes_sphere,stokes_velocity


@pytest.mark.parametrize('backend',['numpy','torch'])
def test_legacy_stokes_initializer_matches_analytic_velocity_and_preserves_pressure(backend):
    cfg=CaseConfig3D(nx=20,ny=18,nz=16,length_x=3.,length_y=2.7,length_z=2.4,
        ns_flag=1,reference_velocity=.2,freestream_velocity=(.18,-.04,.09),sponge_cells=0,backend=backend,periodic_axes=('x','y','z'))
    solver=Solver3D.initialize(cfg);s=solver.state;b=s.backend
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing='ij');rho=1+.01*np.sin(x+y+z);pressure=1/cfg.gamma+.005*np.cos(x-y)
    velocity=np.broadcast_to(np.asarray(cfg.velocity)[:,None,None,None],(3,)+cfg.shape)
    s.q=conservative(b.asarray(rho),b.asarray(velocity),b.asarray(pressure),cfg.gamma,b)
    initialize_stokes_sphere(solver,.35,(.03,-.02,.01))
    np.testing.assert_allclose(b.to_numpy(s.velocity),stokes_velocity(x,y,z,cfg.velocity,radius=.35,center=(.03,-.02,.01)),atol=4e-17,rtol=2e-15)
    np.testing.assert_allclose(b.to_numpy(s.p),pressure,atol=4e-16,rtol=0.)
    np.testing.assert_array_equal(b.to_numpy(s.rho),rho)
    inside=(x-.03)**2+(y+.02)**2+(z-.01)**2<.35**2
    np.testing.assert_array_equal(b.to_numpy(s.velocity)[:,inside],0.)
    np.testing.assert_allclose(solver.initial_integrals,solver._integrals(),atol=0,rtol=0)


def test_legacy_stokes_rejects_bad_geometry_without_mutating_state():
    solver=Solver3D.initialize(CaseConfig3D(nx=10,ny=10,nz=10,sponge_cells=0));before=solver.state.q.copy()
    for radius,center in ((0.,(0,0,0)),(-1.,(0,0,0)),(.5,(0,float('nan'),0))):
        with pytest.raises(ValueError):initialize_stokes_sphere(solver,radius,center)
        np.testing.assert_array_equal(solver.state.q,before)


def test_legacy_initializer_reapplies_frozen_farfield_and_returns_none():
    cfg=CaseConfig3D(nx=20,ny=18,nz=19,length_x=3.,length_y=2.7,length_z=2.85,
        freestream_velocity=(.18,-.04,.09),sponge_cells=0)
    solver=Solver3D.initialize(cfg)
    assert initialize_stokes_sphere(solver,.35) is None
    reference=solver.reference
    for axis in (-1,-2,-3):
        for rim in (slice(0,3),slice(-3,None)):
            select=[slice(None)]*4;select[axis]=rim
            np.testing.assert_array_equal(solver.state.q[tuple(select)],reference[tuple(select)])
    s=solver.state
    z,y,x=np.meshgrid(s.z[3:-3],s.y[3:-3],s.x[3:-3],indexing='ij')
    np.testing.assert_allclose(s.velocity[:,3:-3,3:-3,3:-3],stokes_velocity(x,y,z,cfg.velocity,radius=.35),rtol=0.,atol=3e-17)
