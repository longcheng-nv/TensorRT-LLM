"""Evaluate the original molecular viscosity at exactly unit nondimensional temperature."""
from math import isfinite


def specialize(mu_ref,t_ref,s,exponent):
    # These bounds keep both original products and the positive quotient in the
    # normal range. The unmodified device expression handles all other materials.
    if (exponent!=1.5 or not 2.**-64<mu_ref<2.**64 or
            not 2.**-64<t_ref<2.**64 or not 0.<=s<2.**64):
        return 0
    summed=t_ref+s
    value=(mu_ref*summed)/summed
    return (3,value) if isfinite(value) else 0
