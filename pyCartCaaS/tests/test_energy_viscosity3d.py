"""Energy, spectra, consistency and materialization checks independent of PML."""
from dataclasses import replace
import math
import numpy as np
import pytest

from pycartcaas.core3d import CaseConfig3D,conservative
from pycartcaas.core3d import energy_viscosity as energy
from pycartcaas.core3d.numerics import spatial_derivative,rhs
from pycartcaas.core3d.viscous_laplacian import weighted_laplacian_axis


def config(**changes):
    values=dict(nx=16,ny=8,nz=8,length_x=2*math.pi,length_y=2*math.pi,length_z=2*math.pi,
        ns_flag=1,mach=0.,reference_velocity=1.,reynolds=100.,viscosity_law="constant",
        periodic_axes=("x","y","z"),sponge_cells=0,filter_sigma=0.,viscous_scheme="energy_stable")
    values.update(changes);return CaseConfig3D(**values)


def scalar(field,coefficient,c,direction):
    fields=np.zeros((5,)+field.shape);fields[0]=field
    g=energy.prepare_energy_hyper(fields,c,direction)
    return (spatial_derivative(coefficient*spatial_derivative(field,c,direction,coefficients=energy.D6),
        c,direction,coefficients=energy.D6)+energy.finish_energy_hyper(g,coefficient,c,direction)[1])


def viscous_only(q,c,mask=None):
    inv,visc,fields,mu=energy.prepare_energy_fields(q,c,mask)
    result=q*0
    for j in range(3):
        g=energy.prepare_energy_hyper(fields,c,j)
        result+=energy.energy_direction(inv[j]*0,visc[j],g,mu,c,j)
    return result


@pytest.mark.parametrize("direction",(0,1,2))
def test_constant_scalar_symbol_matches_original_sixth_laplacian(direction):
    c=config(nx=12,ny=12,nz=12);rng=np.random.default_rng(4)
    field=rng.normal(size=c.shape);mu=np.full(c.shape,.27)
    actual=scalar(field,mu,c,direction)
    expected=weighted_laplacian_axis(field,mu,c.spacing[direction],-1-direction,True)
    np.testing.assert_allclose(actual,expected,atol=5e-14,rtol=3e-14)
    np.testing.assert_array_equal(energy.prepare_energy_hyper(field[None]*0+.3,c,direction),0.)


def test_variable_coefficient_scalar_converges_at_sixth_order():
    errors=[]
    for n in (16,32,64):
        c=config(nx=n)
        x=(np.arange(n)+.5)*c.spacing[0]
        field=np.broadcast_to(np.sin(x),c.shape);mu=np.broadcast_to(1+.1*np.cos(x),c.shape)
        expected=np.broadcast_to(-np.sin(x)-.1*np.sin(2*x),c.shape)
        errors.append(float(np.sqrt(np.mean((scalar(field,mu,c,0)-expected)**2))))
    assert math.log(errors[0]/errors[1],2)>5.5
    assert math.log(errors[1]/errors[2],2)>5.5


@pytest.mark.parametrize("profile",("binary","random"))
@pytest.mark.parametrize("modes",((1,0),(2,1)))
def test_complete_three_component_stress_block_has_no_positive_energy_mode(monkeypatch,profile,modes):
    """Assemble the actual complex Fourier block, not just scalar diffusion."""
    c=config(nx=16,length_x=16.,length_y=8.,length_z=8.)
    rng=np.random.default_rng(11);mu_x=np.ones(c.nx) if profile=="binary" else np.exp(rng.uniform(-3,3,c.nx))
    mu_x[:4]=0;mu_x[-4:]=0
    mu=np.broadcast_to(mu_x,c.shape)
    monkeypatch.setattr(energy,"viscosity",lambda temperature,cfg:mu)
    z,y=np.meshgrid(np.arange(c.nz),np.arange(c.ny),indexing="ij")
    phase=np.exp(2j*np.pi*(modes[0]*y/c.ny+modes[1]*z/c.nz))
    columns=[]
    for column in range(3*c.nx):
        velocity=np.zeros((3,)+c.shape,dtype=np.complex128)
        component,index=divmod(column,c.nx);velocity[component,:,:,index]=phase
        q=conservative(np.ones(c.shape),velocity,np.ones(c.shape)/c.gamma,c.gamma)
        columns.append(viscous_only(q,c)[1:4,0,0,:].reshape(-1))
    matrix=np.stack(columns,axis=1)
    np.testing.assert_allclose(matrix,matrix.conj().T,rtol=3e-13,atol=3e-12)
    eigenvalues=np.linalg.eigvalsh((matrix+matrix.conj().T)/2)
    assert eigenvalues[-1]<=1e-10


@pytest.mark.parametrize("seed",(1,7,12))
def test_arbitrary_three_dimensional_mu_preserves_kinetic_dissipation_and_conservation(monkeypatch,seed):
    c=config(nx=10,ny=10,nz=10);rng=np.random.default_rng(seed)
    mu=np.exp(rng.normal(size=c.shape)*2)
    mu[rng.random(size=c.shape)<.35]=0
    monkeypatch.setattr(energy,"viscosity",lambda temperature,cfg:mu)
    velocity=rng.normal(size=(3,)+c.shape)*.01
    q=conservative(np.ones(c.shape),velocity,np.ones(c.shape)/c.gamma,c.gamma)
    response=viscous_only(q,c)
    assert float(np.sum(velocity*response[1:4]))<=1e-10
    np.testing.assert_allclose(response.sum(axis=(1,2,3)),0.,atol=2e-10,rtol=0)
    constant=conservative(np.ones(c.shape),np.full((3,)+c.shape,.07),np.ones(c.shape)/c.gamma,c.gamma)
    np.testing.assert_array_equal(viscous_only(constant,c),0.)


def test_nyquist_shear_has_physical_diffusion_instead_of_a_null():
    c=config();mode=np.broadcast_to((-1.)**np.arange(c.nx),c.shape)
    velocity=np.zeros((3,)+c.shape);velocity[1]=1e-4*mode
    q=conservative(np.ones(c.shape),velocity,np.ones(c.shape)/c.gamma,c.gamma)
    result=viscous_only(q,c)
    expected=-(272/45)*c.viscosity/c.spacing[0]**2*velocity[1]
    np.testing.assert_allclose(result[2],expected,rtol=2e-14,atol=1e-18)
    assert np.sum(velocity[1]*result[2])<0
    np.testing.assert_allclose(result[4],0.,atol=2e-17)


def test_variable_viscosity_rigid_rotation_has_no_interior_momentum_force():
    c=config(nx=32,ny=32,nz=32,length_x=4.,length_y=4.,length_z=4.,periodic_axes=(),
        boundary_condition="farfield",viscosity_law="sutherland")
    axes=[-2+(np.arange(32)+.5)*.125]*3
    z,y,x=np.meshgrid(*axes,indexing="ij")
    velocity=np.stack((-.02*y,.02*x,x*0))
    temperature=1+.1*np.cos(x)*np.cos(y)*np.cos(z)
    q=conservative(np.ones(c.shape),velocity,temperature/c.gamma,c.gamma)
    response=viscous_only(q,c)
    np.testing.assert_allclose(response[1:4,8:-8,8:-8,8:-8],0.,atol=3e-12,rtol=0)


def test_full_nonlinear_periodic_rhs_conserves_all_five_components():
    c=config(nx=10,ny=10,nz=10);rng=np.random.default_rng(3)
    q=conservative(1+rng.normal(size=c.shape)*1e-4,rng.normal(size=(3,)+c.shape)*.01,
        (1+rng.normal(size=c.shape)*1e-4)/c.gamma,c.gamma)
    response=energy.energy_rhs(q,c)
    np.testing.assert_allclose(response.sum(axis=(1,2,3)),0.,atol=3e-12,rtol=0)
    np.testing.assert_allclose(response,rhs(q,c),atol=0,rtol=0)


@pytest.mark.parametrize("compiled",(False,True))
def test_numpy_torch_cpu_materialized_rhs_parity(compiled):
    torch=pytest.importorskip("torch")
    c=config(nx=10,ny=10,nz=10,viscosity_law="sutherland");rng=np.random.default_rng(9)
    q=conservative(1+rng.normal(size=c.shape)*1e-4,rng.normal(size=(3,)+c.shape)*.005,
        (1+rng.normal(size=c.shape)*1e-4)/c.gamma,c.gamma)
    expected=energy.energy_rhs(q,c)
    tc=replace(c,backend="torch",device="cpu",compile_rhs=compiled)
    tensor=torch.tensor(q,dtype=torch.float64)
    evaluate=energy.make_compiled_energy_rhs(tc) if compiled else lambda value:energy.energy_rhs(value,tc)
    actual=evaluate(tensor).detach().numpy()
    np.testing.assert_allclose(actual,expected,atol=3e-14,rtol=3e-12)
