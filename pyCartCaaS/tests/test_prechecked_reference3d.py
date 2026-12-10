"""The optional pre-scan is legal only for bounded reference thermodynamics and viscosity."""
from fractions import Fraction
import math

import numpy as np
import pytest

from pycartcaas.core3d.reference_precheck import ordinary_material


@pytest.mark.parametrize('sutherland',(True,False))
def test_accepted_coarse_bounds_imply_native_reference_temperature_and_mu_are_ordinary(sutherland):
    def fma(a,b,c):
        return float(Fraction.from_float(float(a))*Fraction.from_float(float(b))+Fraction.from_float(float(c)))
    rng=np.random.default_rng(90724)
    for _ in range(100):
        gamma=rng.uniform(1.126,1.998);gm1=gamma-1
        mom=rng.uniform(-2.,2.,size=3)
        material=2.**rng.uniform(-168,59)
        tref=2.**rng.uniform(-23,23);s=2.**rng.uniform(-23,23)
        wanted=rng.uniform(.751,1.249)
        ref=(1.,*mom,.5*np.dot(mom,mom)+wanted/(gamma*gm1))
        assert ordinary_material(gamma,gm1,material,tref,s,gm1*.72,ref,sutherland)
        kinetic=fma(mom[2],mom[2],fma(mom[0],mom[0],mom[1]*mom[1]))
        temp=gamma*(gm1*fma(-.5,kinetic,ref[4]))
        mu=material*temp**1.5*(tref+s)/(tref*temp+s) if sutherland else material
        assert .5<temp<2. and 2.**-250<mu<2.**100


@pytest.mark.parametrize('index,bad',[(0,1.),(1,math.nan),(2,2.**-175),(2,2.**60),
                                    (3,0.),(4,-1.),(5,math.nan),(6,(.9,0.,0.,0.,2.)),
                                    (6,(1.,0.,0.,0.,0.)),(6,(1.,0.,math.nan,0.,1.8))])
def test_ambiguous_material_or_state_falls_back(index,bad):
    values=[1.4,.4,.0001,1.,.1,.288,(1.,0.,0.,.2,1./(.4*1.4)+.02)]
    values[index]=bad
    assert not ordinary_material(*values,True)
