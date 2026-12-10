from fractions import Fraction
import math
import random

from pycartcaas.core3d.transverse_reference import flux_constants


def fused(a,b,c):
    return float(Fraction(a)*Fraction(b)+Fraction(c))


def test_transverse_pressure_and_normal_flux_are_constant_inside_certified_interval():
    rng=random.Random(374)
    for axial in (.2,-.2,.5,math.nextafter(.5,1.),.0625,-.093,1.,2.**-35):
        energy=1.8057142857142863
        constants=flux_constants(axial,energy,1.4-1.)
        assert constants
        kinetic,limit,pressure=constants
        for x,y in [(math.nextafter(limit,0.),-math.nextafter(limit,0.)),(-0.,0.),
                    *((rng.uniform(-limit,limit),rng.uniform(-limit,limit)) for _ in range(100))]:
            xy=fused(x,x,y*y)
            for square in (fused(axial,axial,xy),axial*axial+xy):
                actual=(1.4-1.)*fused(-.5,square,energy)
                assert .5*square==kinetic and actual==pressure
                for v in (x,y):
                    assert fused(v,v,actual)==pressure and v*v+actual==pressure


def test_transverse_specialization_requires_positive_ordinary_pressure():
    assert not flux_constants(0.,1.8,.4)
    assert not flux_constants(math.inf,1.8,.4)
    assert not flux_constants(.2,math.nan,.4)
    assert not flux_constants(2.,.1,.4)
