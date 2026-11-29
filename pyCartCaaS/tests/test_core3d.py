"""Equation-level checks for 3D conservative transport, stresses and sound."""
import math
from dataclasses import replace
import numpy as np
import pytest
from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative,primitive
from pycartcaas.core3d.numerics import derivative,rhs,selective_filter,viscosity


def periodic(**kw):
    defaults=dict(nx=16,ny=16,nz=16,length_x=2*math.pi,length_y=2*math.pi,
                  length_z=2*math.pi,mach=0.,periodic_axes=("x","y","z"),
                  sponge_cells=0,filter_sigma=0.,cfl=.3)
    defaults.update(kw)
    return CaseConfig3D(**defaults)


@pytest.mark.parametrize("periodic_bc",[True,False])
@pytest.mark.parametrize("ns_flag",[0,1])
def test_freestream_all_components(periodic_bc,ns_flag):
    c=periodic(ns_flag=ns_flag,reference_velocity=.2,freestream_velocity=(.1,-.07,.04),
               periodic_axes=("x","y","z") if periodic_bc else (),sponge_cells=0 if periodic_bc else 5,
               boundary_condition="nonlinear_pml" if periodic_bc else "sponge")
    solver=Solver3D.initialize(c);q=solver.state.q.copy()
    solver.run(steps=5)
    np.testing.assert_allclose(solver.state.q,q,rtol=0,atol=3e-15)


def test_all_three_flux_directions_oblique_acoustic_wave():
    c=periodic(nx=24,ny=24,nz=24)
    solver=Solver3D.initialize(c);s=solver.state
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing="ij")
    phase=x+y+z
    amplitude=1e-6
    p0=1/c.gamma
    perturb=amplitude*np.cos(phase)
    rho=1+perturb
    velocity=np.stack([perturb/math.sqrt(3)]*3)
    s.q=conservative(rho,velocity,p0+perturb,c.gamma)
    t_end=.3
    while s.time<t_end-1e-14:solver.step(min(solver.estimate_dt(),t_end-s.time))
    exact=amplitude*np.cos(phase-math.sqrt(3)*t_end)
    numerical=s.p-p0
    assert np.linalg.norm(numerical-exact)/np.linalg.norm(exact)<3e-4
    assert abs(solver.diagnostics()["mass_relative_drift"])<1e-12


@pytest.mark.parametrize("component,direction",[(0,2),(1,0),(2,1)])
@pytest.mark.parametrize("viscous_scheme",["composed","direct_laplacian"])
def test_transverse_shear_viscous_decay(component,direction,viscous_scheme):
    c=periodic(nx=24,ny=24,nz=24,ns_flag=1,reference_velocity=1.,reynolds=20.,viscosity_law="constant",viscous_scheme=viscous_scheme)
    solver=Solver3D.initialize(c);s=solver.state
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing="ij");coordinates=(x,y,z)
    shape=np.sin(coordinates[direction]);amplitude=1e-4
    velocity=np.zeros((3,)+c.shape);velocity[component]=amplitude*shape
    s.q=conservative(np.ones(c.shape),velocity,np.ones(c.shape)/c.gamma,c.gamma)
    t_end=.25
    while s.time<t_end-1e-14:solver.step(min(solver.estimate_dt(),t_end-s.time))
    measured=np.sum(s.velocity[component]*shape)/np.sum(shape**2)
    expected=amplitude*np.exp(-c.viscosity*t_end)
    assert abs(measured/expected-1)<4e-6


def test_manufactured_longitudinal_stress_and_thermal_flux():
    c=periodic(ns_flag=1,reference_velocity=1.,reynolds=10.,viscosity_law="constant")
    solver=Solver3D.initialize(c);s=solver.state
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing="ij")
    amplitude=1e-5
    velocity=np.zeros((3,)+c.shape);velocity[2]=amplitude*np.sin(z)
    q=conservative(np.ones(c.shape),velocity,np.ones(c.shape)/c.gamma,c.gamma)
    visc=rhs(q,c)-rhs(q,replace(c,ns_flag=0))
    expected=(4/3)*c.viscosity*derivative(derivative(velocity[2],c.spacing[2],-3),c.spacing[2],-3)
    np.testing.assert_allclose(visc[3],expected,rtol=1e-8,atol=1e-14)
    pressure=(1+amplitude*np.cos(x))/c.gamma
    q=conservative(np.ones(c.shape),np.zeros((3,)+c.shape),pressure,c.gamma)
    visc=rhs(q,c)-rhs(q,replace(c,ns_flag=0))
    expected=c.viscosity/((c.gamma-1)*c.prandtl)*derivative(derivative(c.gamma*pressure,c.spacing[0],-1),c.spacing[0],-1)
    np.testing.assert_allclose(visc[4],expected,rtol=1e-7,atol=1e-14)


def test_periodic_global_conservation_and_filter():
    c=periodic(nx=12,ny=12,nz=12,filter_sigma=.02)
    solver=Solver3D.initialize(c);s=solver.state
    rng=np.random.default_rng(4)
    rho=1+rng.normal(size=c.shape)*1e-5
    velocity=rng.normal(size=(3,)+c.shape)*1e-5
    pressure=(1+rng.normal(size=c.shape)*1e-5)/c.gamma
    s.q=conservative(rho,velocity,pressure,c.gamma)
    before=solver._integrals()
    solver.run(steps=12)
    np.testing.assert_allclose(solver._integrals(),before,rtol=1e-14,atol=2e-13)


def test_restart_and_direct_pressure_probes(tmp_path):
    solver=Solver3D.initialize(periodic(nx=10,ny=10,nz=10))
    solver.run(steps=2)
    solver.last_ib={"force":[1.,2.,3.],"wall_slip_linf":1e-12}
    path=solver.save_checkpoint(tmp_path/"flow.npz")
    restarted=Solver3D.load_checkpoint(path)
    assert restarted.last_ib==solver.last_ib
    assert not list(tmp_path.glob("*.tmp"))
    solver.step();restarted.step()
    np.testing.assert_array_equal(solver.state.q,restarted.state.q)
    np.testing.assert_allclose(restarted.sample_pressure([[0,0,0],[.2,.3,.4]]),0.,atol=2e-15)
    assert restarted.state.iteration==3
    with pytest.raises(ValueError):restarted.sample_pressure([[100,0,0]])


def test_invalid_physics_rejected():
    with pytest.raises(ValueError):CaseConfig3D(ns_flag=1,mach=0)
    with pytest.raises(ValueError):CaseConfig3D(nx=4)
    with pytest.raises(ValueError):CaseConfig3D(periodic_axes=("a",))
    solver=Solver3D.initialize(periodic())
    with pytest.raises(ValueError):solver.step(-1)


def test_numpy_torch_cpu_and_cuda_parity():
    torch=pytest.importorskip("torch")
    devices=[("cpu",False)]+([("cuda:0",False),("cuda:0",True)] if torch.cuda.is_available() else [])
    c=periodic(nx=10,ny=10,nz=10,ns_flag=1,reference_velocity=.2,reynolds=100.,filter_sigma=.02,
               periodic_axes=(),sponge_cells=3,boundary_condition="sponge")
    reference=Solver3D.initialize(c)
    z,y,x=np.meshgrid(reference.state.z,reference.state.y,reference.state.x,indexing="ij")
    rho=1+1e-4*np.sin(x)*np.cos(y)
    velocity=np.stack([.01*np.sin(y),.01*np.cos(z),.01*np.cos(x)])
    q=conservative(rho,velocity,(1+1e-4*np.sin(z))/c.gamma,c.gamma)
    reference.state.q=q.copy()
    reference_dt=reference.estimate_dt()
    dt=.01;reference.step(dt)
    for device,compiled in devices:
        solver=Solver3D.initialize(replace(c,backend="torch",device=device,compile_rhs=compiled))
        solver.state.q=solver.state.backend.asarray(q.copy())
        assert abs(solver.estimate_dt()/reference_dt-1)<3e-14
        solver.step(dt)
        np.testing.assert_allclose(solver.state.backend.to_numpy(solver.state.q),reference.state.q,rtol=3e-14,atol=3e-15)
        if compiled:
            bad=solver.state.q.clone();bad[0,0,0,0]=-1
            with pytest.raises(FloatingPointError):solver._validate(bad)
            bad=solver.state.q.clone();bad[4,0,0,0]=float('inf')
            with pytest.raises(FloatingPointError):solver._validate(bad)


def test_ssprk_projection_load_exactly_balances_momentum(monkeypatch):
    """Stage projections enter the final state with weights 1/6, 2/3, 1."""
    import pycartcaas.core3d.solver as solver_module
    monkeypatch.setattr(solver_module,"rhs",lambda q,*args:q*0)
    c=periodic(nx=10,ny=10,nz=10)
    class PrescribedProjection:
        calls=0
        times=[]
        def apply(self,q,dt,time):
            self.calls+=1;self.times.append(time)
            delta=np.array([1.,-2.,3.])*self.calls*1e-5
            old_kinetic=.5*(q[1:4]**2).sum(axis=0)/q[0]
            q[1:4]+=delta[:,None,None,None]
            q[4]+=.5*(q[1:4]**2).sum(axis=0)/q[0]-old_kinetic
            force=-delta*math.prod(c.spacing)*math.prod(c.shape)/dt
            return {"force":force.tolist(),"force_on_body":force.tolist(),
                    "work_rate":2.*self.calls,"surface_work_rate":3.*self.calls,
                    "projection_dissipation_rate":float(self.calls),"exact_energy_identity_error":0.}
    ib=PrescribedProjection()
    solver=Solver3D.initialize(c,ib=ib)
    before=solver._integrals()[1:4]
    dt=.01
    solver.step(dt,diagnostics=False)
    after=solver._integrals()[1:4]
    np.testing.assert_allclose(after-before,-dt*np.array(solver.last_ib["force"]),atol=2e-15)
    np.testing.assert_array_equal(solver.last_ib["force"],solver.last_ib["force_on_body"])
    np.testing.assert_allclose(ib.times,[dt,dt/2,dt])
    assert solver.last_ib["projection_dissipation_rate"]==4.5
    assert solver.last_ib["exact_energy_identity_error"]==0.


def test_fractional_last_step_filter_does_not_create_inverse_dt_wall_load(monkeypatch):
    import pycartcaas.core3d.solver as solver_module
    monkeypatch.setattr(solver_module,"rhs",lambda q,*args:q*0)
    c=periodic(nx=10,ny=10,nz=10)
    class StationaryWall:
        def apply(self,q,dt,time):
            impulse=q[1:4].sum(axis=(1,2,3))*math.prod(c.spacing)
            q[1:4]=0
            return {"force":(impulse/dt).tolist()}
    def run_step(dt,scale):
        solver=Solver3D.initialize(c,ib=StationaryWall())
        def filter_with_known_impulse(q):
            q=q.copy();q[1]+=1e-5
            return q
        solver._filter=filter_with_known_impulse
        solver.step(dt,filter_scale=scale,diagnostics=False)
        return np.array(solver.last_ib['force'])
    full=run_step(.01,1.)
    scaled=run_step(.001,.1)
    unscaled=run_step(.001,1.)
    np.testing.assert_allclose(scaled,full,rtol=1e-14,atol=1e-15)
    np.testing.assert_allclose(unscaled,10*full,rtol=1e-14,atol=1e-15)
    with pytest.raises(ValueError):Solver3D.initialize(c).step(.01,filter_scale=-.1)
