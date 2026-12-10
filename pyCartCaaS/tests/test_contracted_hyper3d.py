"""Compare the shared variable-viscosity stencil with the existing directional operator."""
from types import SimpleNamespace

import numpy as np
import pytest

from pycartcaas.core3d.energy_viscosity import finish_energy_hyper, prepare_energy_hyper
from pycartcaas.core3d.hyper_contraction import difference_weights


@pytest.mark.parametrize("order", (1, 4))
@pytest.mark.parametrize("direction", (0, 1, 2))
def test_uniform_spacing_with_nonuniform_viscosity(direction, order):
    rng = np.random.default_rng(777 + direction)
    mu = rng.uniform(0, .004, size=(15, 18, 16))
    mu[2:7, :4, 1:5] = 0
    fields = rng.normal(size=(5, *mu.shape))
    cfg = SimpleNamespace(spacing=(2**-5, 2**-6, 2**-7), gamma=1.4, prandtl=.72, periodic_axes='xyz')
    native = finish_energy_hyper(prepare_energy_hyper(fields, cfg, direction), mu, cfg, direction)
    axis = -1 - direction
    response = np.zeros_like(fields)
    forward = fields
    for _ in range(order):
        forward = np.roll(forward, -1, axis) - forward
    for i, row in enumerate(difference_weights(order)):
        offset = i - 6
        weight = sum(c*np.roll(mu, 3-d, axis) for d, c in enumerate(row))
        delta = np.roll(forward, -offset, axis)
        response += weight * delta
    response /= cfg.spacing[direction]**2
    expected = np.zeros_like(fields)
    expected[1:4] = response[:3]
    expected[4] = response[3] + response[4] / ((cfg.gamma-1)*cfg.prandtl)
    np.testing.assert_allclose(native, expected, atol=1.e-12, rtol=1.e-13)
    np.testing.assert_array_equal(finish_energy_hyper(prepare_energy_hyper(fields*0 + 1, cfg, direction), mu,
                                                       cfg, direction), np.zeros_like(fields))


def test_varying_viscosity_quadratic_form_stays_dissipative():
    rng = np.random.default_rng(9361)
    n = 257
    x = np.arange(n)
    for field in (np.sin(2*np.pi*x/n), np.cos(46*np.pi*x/n), rng.normal(size=n)):
        mu = rng.random(n)
        mu[0:n:4] = 0.0
        expected = 0.0
        for order, weight in ((4, 1/80), (5, 1/600), (6, 1/3600)):
            midpoint = np.roll(mu, -(order//2))
            if order%2:
                midpoint = .5*(midpoint + np.roll(midpoint,-1))
            diff = field.copy()
            for _ in range(order):
                diff = np.roll(diff,-1)-diff
            expected -= weight * np.dot(diff, midpoint*diff)
        for order in (1,4):
            diff = field.copy()
            for _ in range(order):
                diff = np.roll(diff,-1)-diff
            response = np.zeros_like(field)
            for r, row in enumerate(difference_weights(order)):
                weights = sum(w*np.roll(mu, 3-d) for d,w in enumerate(row))
                response += weights*np.roll(diff, 6-r)
            actual = np.dot(field, response)
            assert actual <= 0
            np.testing.assert_allclose(actual, expected, atol=5.e-14, rtol=3.e-13)


@pytest.mark.parametrize("direction", (0,1,2))
def test_stretched_grid_uses_odd_order_midpoint_spacing(direction, monkeypatch):
    from pycartcaas.core3d import mesh

    rng=np.random.default_rng(910+direction)
    mu=rng.uniform(0,.003,(14,15,16))
    fields=rng.normal(size=(5,*mu.shape))
    axis=-1-direction
    lengths=mu.shape[axis]
    hs_shape=[1,1,1]
    hs_shape[axis]=lengths
    h=rng.uniform(.013,.09,lengths).reshape(hs_shape)
    monkeypatch.setattr(mesh,'metric_spacing',lambda *args:h)
    cfg=SimpleNamespace(mesh='stretched',periodic_axes='xyz',gamma=1.4,prandtl=.72)
    native=finish_energy_hyper(prepare_energy_hyper(fields,cfg,direction),mu,cfg,direction)
    ratio=mu/h
    odd_ratio=(mu+np.roll(mu,-1,axis))/(h+np.roll(h,-1,axis))
    values=[np.roll(ratio,3-d,axis) for d in range(7)]+[np.roll(odd_ratio,3-d,axis) for d in range(6)]
    forward=fields
    for _ in range(4):forward=np.roll(forward,-1,axis)-forward
    response=np.zeros_like(fields)
    for i,row in enumerate(difference_weights(4,stretched=True)):
        weight=sum(c*x for c,x in zip(row,values))
        response+=weight*np.roll(forward,6-i,axis)
    response/=h
    expected=np.zeros_like(fields)
    expected[1:4]=response[:3]
    expected[4]=response[3]+response[4]/((cfg.gamma-1)*cfg.prandtl)
    np.testing.assert_allclose(native,expected,rtol=5e-14,atol=2e-13)


def test_constant_viscosity_six_symmetric_pairs_recover_exact_native_impulse():
    from fractions import Fraction
    from math import comb
    from pycartcaas.core3d.energy_viscosity import HYPER_ORDERS,HYPER_WEIGHTS
    from pycartcaas.core3d.uniform_viscosity_hyper import symmetric_weights
    rng=np.random.default_rng(93424)
    for values in (*np.eye(13,dtype=int),*rng.integers(-900,900,size=(25,13))):
        rows=[Fraction(int(v),17) for v in values]
        expected=Fraction()
        for k,weight in zip(HYPER_ORDERS,HYPER_WEIGHTS):
            coeff=[(-1)**(k-n)*comb(k,n) for n in range(k+1)]
            expected-=Fraction.from_float(weight)*sum(a*b*rows[6+i-j]
                          for j,b in enumerate(coeff) for i,a in enumerate(coeff))
        actual=sum(w*((rows[6+s]-rows[6])+(rows[6-s]-rows[6]))
                   for s,w in enumerate(symmetric_weights(),start=1))
        assert actual==expected


def test_symmetric_pairs_match_all_variable_viscosity_impulses_exactly():
    from fractions import Fraction as F
    from math import comb
    from pycartcaas.core3d.energy_viscosity import HYPER_ORDERS,HYPER_WEIGHTS
    from pycartcaas.core3d.hyper_face_coupling import face_weights
    weights=face_weights()
    for source in range(-6,7):
        def field(i):return F(i==source)
        for material in range(-3,4):
            def mu(i):return F(i==material)
            reference=F()
            for k,w in zip(HYPER_ORDERS,HYPER_WEIGHTS):
                c=[(-1)**(k-p)*comb(k,p) for p in range(k+1)]
                for j in range(k+1):
                    at=k//2-j
                    mid=(mu(at)+mu(at+1))/2 if k%2 else mu(at)
                    reference-=F.from_float(w)*c[j]*mid*sum(a*field(i-j) for i,a in enumerate(c))
            actual=F()
            for s,row in enumerate(weights,1):
                right=sum(x*mu(i-3) for i,x in enumerate(row))
                left=sum(x*mu(i-3-s) for i,x in enumerate(row))
                actual+=right*(field(s)-field(0))+left*(field(-s)-field(0))
            assert actual==reference


@pytest.mark.parametrize('axis',(0,1,2))
@pytest.mark.parametrize('axial',(0,1,2))
def test_directionally_constant_axial_kinetic_and_temperature_have_zero_native_hyper(axis,axial):
    rng=np.random.default_rng(557+axis+3*axial)
    mus=rng.uniform(0,1.e-3,size=(17,19,21))
    mus[:,:,0]=0.0
    fields=rng.normal(size=(5,*mus.shape))
    # Nonconstant transverse components exchange signs along the stencil.
    # Equal floating-point magnitude keeps the native kinetic response exactly zero.
    for f in range(3):
        mag=np.abs(np.take(fields[f],[0],axis=2-axis))
        fields[f]=mag if f==axial else mag*np.sign(fields[f])
    fields[3]=.5*((fields[0]*fields[0]+fields[1]*fields[1])+fields[2]*fields[2])
    fields[4]=np.take(fields[4],[0],axis=2-axis)
    cfg=SimpleNamespace(spacing=(2.**-5,2.**-6,2.**-7),gamma=1.4,prandtl=.72,periodic_axes='xyz')
    actual=finish_energy_hyper(prepare_energy_hyper(fields,cfg,axis),mus,cfg,axis)
    assert all(np.any(actual[f+1]!=0.) for f in range(3) if f!=axial)
    assert np.all(actual[axial+1].view(np.uint64)==0)
    assert np.all(actual[4].view(np.uint64)==0)


def test_constant_euler_profiles_have_positive_zero_drp_numerators():
    from pycartcaas.core3d.numerics import DRP

    # Include the finite extremes considered by the proof and both signs of
    # zero. Adjacent transverse lines are independent in a directional derivative.
    lines=np.array([0.,-0.,2.**-1074,-2.**-1074,.2,-.11,2.**499,-2.**499])
    grid=np.broadcast_to(lines[:,None],(lines.size,23)).copy()
    acc=DRP[0]*(grid[:,4:-2]-grid[:,2:-4])
    acc+=DRP[1]*(grid[:,5:-1]-grid[:,1:-5])
    acc+=DRP[2]*(grid[:,6:]-grid[:,:-6])
    assert np.all(acc.view(np.uint64)==0)
    grid[1,7]=0.
    assert np.any(grid[1].view(np.uint64)!=grid[1,0].view(np.uint64))
