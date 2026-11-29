"""Full-NS equation checks for the explicit alternative viscous discretization."""
from dataclasses import replace
import math
import numpy as np
import pytest
from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative
from pycartcaas.core3d.numerics import rhs


def config(**kwargs):
    options=dict(nx=16,ny=16,nz=16,length_x=2*math.pi,length_y=2*math.pi,
                 length_z=2*math.pi,mach=0.,ns_flag=1,reference_velocity=1.,
                 reynolds=20.,viscosity_law='constant',viscous_scheme='direct_laplacian',
                 periodic_axes=('x','y','z'),sponge_cells=0,filter_sigma=0.)
    options.update(kwargs)
    return CaseConfig3D(**options)


def test_checkerboard_shear_decay_becomes_internal_heat_at_constant_total_energy():
    c=config();solver=Solver3D.initialize(c);s=solver.state
    mode=np.broadcast_to((-1.)**np.arange(c.ny)[None,:,None],c.shape)
    u=np.zeros((3,)+c.shape);u[0]=1e-4*mode
    q=conservative(np.ones(c.shape),u,np.ones(c.shape)/c.gamma,c.gamma)
    s.q=q.copy();initial=solver._integrals();initial_kinetic=.5*np.sum(u*u)*math.prod(c.spacing)
    for _ in range(20):solver.step(.001,diagnostics=False)
    amplitude=np.mean(s.velocity[0]*mode)
    eigenvalue=-272/(45*c.spacing[1]**2)
    expected=1e-4*np.exp(c.viscosity*eigenvalue*s.time)
    assert abs(amplitude/expected-1)<1e-9
    np.testing.assert_allclose(solver._integrals(),initial,rtol=2e-14,atol=1e-12)
    final_kinetic=.5*np.sum(s.q[1:4]**2/s.q[0])*math.prod(c.spacing)
    assert final_kinetic<initial_kinetic
    initial_internal=initial[4]-initial_kinetic
    final_internal=solver._integrals()[4]-final_kinetic
    assert abs((final_internal-initial_internal)-(initial_kinetic-final_kinetic))<1e-12
    # The inherited composed derivative has the exact Nyquist null mode.
    composed=rhs(q,replace(c,viscous_scheme='composed'))
    np.testing.assert_allclose(composed[1],0.,atol=1e-15)


def test_checkerboard_temperature_obeys_physical_thermal_diffusion_rate():
    c=config();solver=Solver3D.initialize(c);s=solver.state
    mode=np.broadcast_to((-1.)**np.arange(c.nx)[None,None,:],c.shape)
    temperature=1+1e-4*mode
    s.q=conservative(np.ones(c.shape),np.zeros((3,)+c.shape),temperature/c.gamma,c.gamma)
    energy0=solver._integrals()[4]
    for _ in range(20):solver.step(.001,diagnostics=False)
    temperature=c.gamma*s.p/s.rho
    amplitude=np.mean((temperature-1)*mode)
    eigenvalue=-272/(45*c.spacing[0]**2)
    expected=1e-4*np.exp((c.gamma*c.viscosity/c.prandtl)*eigenvalue*s.time)
    assert abs(amplitude/expected-1)<2e-9
    assert abs(solver._integrals()[4]-energy0)<1e-12
    np.testing.assert_allclose(s.velocity,0.,atol=1e-14)


def test_full_longitudinal_stress_converges_to_four_thirds_viscosity():
    errors=[]
    for n in (16,32,64):
        c=config(nx=n,ny=8,nz=8)
        s=Solver3D.initialize(c).state
        x=np.broadcast_to(s.x[None,None,:],c.shape)
        u=np.zeros((3,)+c.shape);u[0]=.01*np.sin(x)
        q=conservative(np.ones(c.shape),u,np.ones(c.shape)/c.gamma,c.gamma)
        viscous=rhs(q,c)-rhs(q,replace(c,ns_flag=0))
        exact=-(4/3)*c.viscosity*u[0]
        errors.append(np.linalg.norm(viscous[1]-exact)/np.linalg.norm(exact))
    orders=np.log2(np.array(errors[:-1])/errors[1:])
    assert np.min(orders)>3.5
    assert errors[-1]<1e-6


def test_variable_sutherland_full_ns_conserves_all_five_periodic_integrals():
    c=config(viscosity_law='sutherland')
    solver=Solver3D.initialize(c);s=solver.state
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing='ij')
    rho=1+.03*np.sin(x)*np.cos(y)
    u=np.stack([.04*np.sin(y)*np.cos(z),.03*np.cos(z)*np.sin(x),.02*np.sin(x)*np.cos(y)])
    pressure=(1+.08*np.cos(x+y+z))/c.gamma
    s.q=conservative(rho,u,pressure,c.gamma)
    derivative=rhs(s.q,c)
    np.testing.assert_allclose(derivative.sum(axis=(1,2,3)),0.,atol=2e-13)
    initial=solver._integrals()
    solver.run(steps=5)
    np.testing.assert_allclose(solver._integrals(),initial,rtol=3e-14,atol=2e-12)


def test_compiled_direct_ns_step_and_cfl_match_numpy():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():pytest.skip('CUDA not available')
    c=config(nx=10,ny=10,nz=10,viscosity_law='sutherland',filter_sigma=.01)
    reference=Solver3D.initialize(c);s=reference.state
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing='ij')
    rho=1+.01*np.sin(x)*np.cos(y)
    u=np.stack([.03*np.sin(y),.02*np.cos(z),.02*np.cos(x)])
    q=conservative(rho,u,(1+.02*np.sin(z))/c.gamma,c.gamma)
    s.q=q.copy();dt=reference.estimate_dt()
    reference.step(.001)
    gpu=Solver3D.initialize(replace(c,backend='torch',device='cuda:5',compile_rhs=True))
    gpu.state.q=gpu.state.backend.asarray(q)
    assert abs(gpu.estimate_dt()/dt-1)<3e-14
    gpu.step(.001)
    np.testing.assert_allclose(gpu.state.backend.to_numpy(gpu.state.q),reference.state.q,rtol=4e-14,atol=4e-15)


def test_unknown_viscous_scheme_rejected():
    with pytest.raises(ValueError):config(viscous_scheme='undocumented')
