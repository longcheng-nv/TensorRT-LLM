"""Equation-level checks for the optional direct viscous Laplacian."""
import math
import numpy as np
import pytest

from pycartcaas.core3d.viscous_laplacian import (
    NYQUIST_SYMBOL, weighted_laplacian, weighted_laplacian_axis)


def test_smooth_variable_coefficient_manufactured_sixth_order():
    errors=[]
    for n in (32, 64, 128):
        h=2*math.pi/n
        x=(np.arange(n)+.5)*h
        c=1+.2*np.sin(x)
        f=np.cos(2*x)
        exact=-4*c*np.cos(2*x)-.4*np.cos(x)*np.sin(2*x)
        numerical=weighted_laplacian_axis(f,c,h,0,periodic=True)
        errors.append(np.sqrt(np.mean((numerical-exact)**2)))
    orders=np.log2(np.array(errors[:-1])/errors[1:])
    assert np.all(orders>5.8), (errors,orders)


def test_periodic_pair_conservation_and_symmetry_with_packed_fields():
    rng=np.random.default_rng(8)
    f=rng.normal(size=(3,12,10,14))
    g=rng.normal(size=f.shape)
    c=1+.2*rng.random(f.shape[1:])
    spacing=(.2,.3,.4)
    lf=weighted_laplacian(f,c,spacing,("x","y","z"))
    lg=weighted_laplacian(g,c,spacing,("x","y","z"))
    np.testing.assert_allclose(lf.sum(axis=(1,2,3)),0,atol=2e-11)
    np.testing.assert_allclose(np.sum(f*lg),np.sum(lf*g),rtol=2e-14,atol=2e-11)
    # Component packing must not roll the viscosity along a component axis.
    for component in range(3):
        np.testing.assert_array_equal(lf[component],weighted_laplacian(
            f[component],c,spacing,("x","y","z")))


def test_checkerboard_is_damped_and_all_constant_coefficient_modes_nonpositive():
    n=32;h=.1;c=.03
    checkerboard=(-1.)**np.arange(n)
    lap=weighted_laplacian_axis(checkerboard,c,h,0,periodic=True)
    np.testing.assert_allclose(lap,c*NYQUIST_SYMBOL/h**2*checkerboard,rtol=2e-15)
    theta=np.linspace(0,math.pi,1001)
    s=np.sin(theta/2)
    symbol=-4*s*s*(1+s*s/3+8*s**4/45)
    assert symbol[0]==0 and np.all(symbol[1:]<0)


def test_constant_annihilation_nonperiodic_rim_and_scalar_broadcast():
    rng=np.random.default_rng(9)
    field=np.ones((3,9,10,11))
    c=rng.random(field.shape[1:])+1
    np.testing.assert_array_equal(weighted_laplacian(field,c,(.1,.2,.3)),0)
    f=rng.random((9,10,11))
    directional=weighted_laplacian_axis(f,2.,.1,-1,periodic=False)
    np.testing.assert_array_equal(directional[...,:3],0)
    np.testing.assert_array_equal(directional[...,-3:],0)
    # A one-dimensional x coefficient is constant along the y/z axes.
    cx=1+.1*np.arange(11)
    actual=weighted_laplacian(field*f,cx,(.1,.2,.3),("x","y","z"))
    expected=weighted_laplacian(field*f,np.broadcast_to(cx,f.shape),(.1,.2,.3),("x","y","z"))
    np.testing.assert_array_equal(actual,expected)


def test_numpy_torch_cpu_cuda_and_compiled_operator_parity():
    torch=pytest.importorskip('torch')
    rng=np.random.default_rng(10)
    f=rng.normal(size=(3,9,10,11))*.01
    c=1+.2*rng.random(f.shape[1:])
    spacing=(.1,.2,.3)
    expected=weighted_laplacian(f,c,spacing,("x","z"))
    devices=['cpu']+(['cuda:5'] if torch.cuda.is_available() and torch.cuda.device_count()>5 else [])
    for device in devices:
        ft=torch.as_tensor(f,device=device,dtype=torch.float64)
        ct=torch.as_tensor(c,device=device,dtype=torch.float64)
        actual=weighted_laplacian(ft,ct,spacing,("x","z"))
        np.testing.assert_allclose(actual.cpu().numpy(),expected,rtol=3e-14,atol=3e-15)
        if device.startswith('cuda'):
            compiled=torch.compile(lambda v,a:weighted_laplacian(v,a,spacing,("x","z")),fullgraph=True)
            np.testing.assert_allclose(compiled(ft,ct).cpu().numpy(),expected,rtol=3e-14,atol=3e-15)
