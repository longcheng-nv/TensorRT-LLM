"""Case-owned binary64 scalar parameters that can be reused by every direction CTA."""
from functools import lru_cache
from math import isfinite


@lru_cache(maxsize=128)
def values(spacing,gamma,prandtl,mode):
    """Compute the same source scalars as the immutable direction constants tensor."""
    h=float(spacing)
    gm1=float(gamma)-1.
    den=gm1*float(prandtl)
    if not (2.**-40<h<2.**40 and 2.**-80<den<2.**80 and isfinite(gm1)):
        return ()
    # h ** 2 also constructs the value originally transferred to the device.
    h2=h**2
    reciprocal=(1./den,1./h,1./h2)
    if mode=='reciprocal':
        return reciprocal
    if mode=='stencil':
        from .energy_viscosity import D6
        from .numerics import DRP
        return (*reciprocal,h,h2,den,gm1,*DRP,*D6)
    return ()


def for_constants(config,direction,tensor,mode):
    """A modified/unversioned tensor retains every live device load."""
    if mode not in ('reciprocal','stencil'):
        return ()
    try:
        version=tensor._version
    except RuntimeError:
        return ()
    return values(config.spacing[direction],config.gamma,config.prandtl,mode) if version==0 else ()
