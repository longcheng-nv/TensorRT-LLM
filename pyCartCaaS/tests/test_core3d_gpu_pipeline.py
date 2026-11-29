"""The materialized-flux execution preserves the reference 3D equations."""
import numpy as np
import pytest
from pycartcaas.core3d import CaseConfig3D, State3D, conservative
from pycartcaas.core3d.numerics import rhs,selective_filter
from pycartcaas.core3d.numerics_gpu import materialized_rhs, make_compiled_rhs,make_compiled_filter,filter_axis


def smooth_state(config):
    state=State3D.initialize(config)
    z,y,x=np.meshgrid(state.z,state.y,state.x,indexing="ij")
    rho=1+.002*np.sin(x)*np.cos(y)
    velocity=np.stack([.2+.02*np.sin(y)*np.cos(z), .01*np.cos(z)*np.sin(x),
                       .01*np.sin(x)*np.cos(y)])
    pressure=(1+.003*np.sin(x+y+z))/config.gamma
    q=conservative(rho,velocity,pressure,config.gamma)
    return state.backend.asarray(q), state.q.copy() if config.backend=="numpy" else state.q.clone()


@pytest.mark.parametrize("ns_flag",[0,1])
@pytest.mark.parametrize("periodic",[False,True])
def test_materialized_flux_numpy_exact(ns_flag,periodic):
    c=CaseConfig3D(nx=12,ny=10,nz=9,ns_flag=ns_flag,
                  periodic_axes=("x","y","z") if periodic else ())
    q,reference=smooth_state(c)
    sponge=np.ones(c.shape)*.1
    np.testing.assert_array_equal(materialized_rhs(q,c,sponge,reference),rhs(q,c,sponge,reference))
    filtered=q
    for i,name in enumerate(("x","y","z")):
        filtered=filter_axis(filtered,c.filter_sigma,-1-i,name in c.periodic_axes)
    np.testing.assert_array_equal(filtered,selective_filter(q,c.filter_sigma,c))


def test_materialized_compiled_cuda_parity_and_freestream():
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():pytest.skip("CUDA unavailable")
    device="cuda:5" if torch.cuda.device_count()>5 else "cuda:0"
    c=CaseConfig3D(nx=12,ny=10,nz=9,ns_flag=1,backend="torch",device=device)
    q,reference=smooth_state(c);sponge=torch.ones(c.shape,device=c.device,dtype=q.dtype)*.1
    compiled=make_compiled_rhs(c,sponge,reference)
    actual=compiled(q).cpu().numpy()
    expected=rhs(q,c,sponge,reference).cpu().numpy()
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=3e-14)
    actual_filter=make_compiled_filter(c)(q).cpu().numpy()
    expected_filter=selective_filter(q,c.filter_sigma,c).cpu().numpy()
    np.testing.assert_allclose(actual_filter,expected_filter,rtol=3e-14,atol=3e-15)
    uniform=State3D.initialize(c).q
    np.testing.assert_allclose(compiled(uniform).cpu().numpy(),0.,rtol=0,atol=1e-15)
