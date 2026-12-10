"""Require ordinary, live divisors before using the exact corrected quotient on a retry."""
from math import isfinite


def for_retry(metric, nominal, denominator, inverse, length, mesh):
    if not (isfinite(nominal) and 2.**-40 < nominal < 2.**40
            and isfinite(denominator) and 2.**-80 < denominator < 2.**80):
        return False, None
    if not mesh:
        # The kernel uses h and h*h for the uniform non-mesh stencil.
        return True, None
    if inverse:
        return 2.**-80 < inverse < 2.**80, None
    from .energy_metric_table import for_launch
    table=for_launch(metric,length,1)
    return table is not None, table
