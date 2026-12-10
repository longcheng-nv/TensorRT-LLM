"""Round-to-nearest margins that keep a transverse perturbation's diagonal Euler flux unchanged."""
from fractions import Fraction
from functools import lru_cache
import math


@lru_cache(maxsize=32)
def flux_constants(axial,energy,gm1):
    if not all(math.isfinite(x) and 2.**-100<abs(x)<2.**90 for x in (axial,energy,gm1)):
        return ()
    exact_square=Fraction(axial)**2
    square=float(exact_square)
    kinetic=.5*square
    pressure=gm1*float(Fraction(energy)-Fraction(square)/2)
    if not 2.**-200<pressure<2.**200:
        return ()
    upper_square=(Fraction(square)+Fraction(math.nextafter(square,math.inf)))/2-exact_square
    # The prepared Euler kernel contracts axial²+xy; the native kinetic
    # path can instead round axial² first. Both additions must round to square.
    margin=min(upper_square,Fraction(math.ulp(square))/2,Fraction(math.ulp(pressure))/2)
    if margin<=0:
        return ()
    power=math.frexp(float(margin))[1]//2-4
    limit=math.ldexp(1.,power)
    if not 16*Fraction(limit)**2<margin:
        return ()
    return kinetic,limit,pressure
