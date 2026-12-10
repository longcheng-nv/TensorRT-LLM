"""Sufficient material bounds for the exact freestream shortcuts."""
from math import isfinite

def ordinary_material(gamma,gm1,muref,tref,s,den,reference,sutherland):
    # The native FP64 pressure/temperature chain is at most ten bounded
    # operations here. Its absolute error is below 2^-44 with these operands.
    # The wide gap to [1/2,2] avoids making a libdevice rounding assumption.
    if (len(reference)!=5 or reference[0]!=1. or not 1.125<=gamma<=2. or not .125<=gm1<=1.
            or not 2.**-40<den<2.**40 or not all(isfinite(x) for x in reference)
            or max(map(abs,reference[1:4]))>2. or abs(reference[4])>16.):
        return False
    thermal=gamma*gm1*(reference[4]-.5*sum(u*u for u in reference[1:4]))
    if not .75<thermal<1.25 or not (muref==0. or 2.**-170<muref<2.**60):
        return False
    # For positive tref and s>=0, (tref+s)/(tref*T+s) is between 1/2 and 2.
    # T^1.5 is in [1/4,4]. Every native positive viscosity is therefore
    # safely inside (2^-250,2^100); masked viscosity is exactly zero.
    return not sutherland or (2.**-24<tref<2.**24 and 0.<=s<2.**24)
