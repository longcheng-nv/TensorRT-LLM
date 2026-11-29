"""Direct viscous execution boundaries preserve the reference equations."""
from dataclasses import replace
import numpy as np
import pytest
from pycartcaas.core3d import CaseConfig3D,State3D,conservative
from pycartcaas.core3d.numerics import rhs
from pycartcaas.core3d.viscous_gpu import materialized_direct_rhs,make_compiled_direct_rhs


def state(periodic,law='sutherland'):
    c=CaseConfig3D(nx=12,ny=10,nz=9,length_x=3.,length_y=2.5,length_z=2.,
                  ns_flag=1,mach=.3,reynolds=500.,viscous_scheme='direct_laplacian',
                  viscosity_law=law,periodic_axes=('x','y','z') if periodic else (),sponge_cells=0)
    s=State3D.initialize(c)
    z,y,x=np.meshgrid(s.z,s.y,s.x,indexing='ij')
    rho=1+.04*np.sin(x)*np.cos(y)
    velocity=np.stack([.3+.03*np.sin(y)*np.cos(z),.02*np.cos(z)*np.sin(x),.01*np.cos(x)*np.sin(y)])
    pressure=(1+.06*np.cos(x+y+z))/c.gamma
    return c,conservative(rho,velocity,pressure,c.gamma),s.q


@pytest.mark.parametrize('periodic',[False,True])
@pytest.mark.parametrize('law',['constant','sutherland'])
def test_numpy_materialized_direct_exact(periodic,law):
    c,q,reference=state(periodic,law)
    sponge=np.full(c.shape,.1)
    expected=rhs(q,c,sponge,reference)
    actual=materialized_direct_rhs(q,c,sponge,reference)
    np.testing.assert_array_equal(actual,expected)
    if periodic:
        # Sponge contribution is deliberately excluded from the conservative check.
        np.testing.assert_allclose(materialized_direct_rhs(q,c).sum(axis=(1,2,3)),0.,atol=1e-12)


def test_compiled_materialized_direct_cuda_parity():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    device='cuda:5' if torch.cuda.device_count()>5 else 'cuda:0'
    c,q,reference=state(False)
    c=replace(c,backend='torch',device=device)
    q=torch.as_tensor(q,device=device);reference=torch.as_tensor(reference,device=device)
    sponge=torch.full(c.shape,.1,dtype=q.dtype,device=device)
    operation=make_compiled_direct_rhs(c,sponge,reference)
    actual=operation(q).cpu().numpy()
    expected=rhs(q,c,sponge,reference).cpu().numpy()
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=3e-14)
    np.testing.assert_allclose(operation(reference).cpu().numpy(),0.,rtol=0,atol=1e-15)
