"""Opt-in pressure-sensed adaptive filtering in three Cartesian directions.

This is the thesis section3.2.3, Eqs.(3.7)--(3.12) extension of
``core2d.dc_filter``.  It reuses the original detector and optimized four-point
flux coefficients; the pressure sensor is refreshed from conservative q on
every directional call.  Smooth resolved small-amplitude sound is untouched,
while the coefficient approaches one near pressure jumps/grid oscillations.

All five conservative variables receive the same flux-difference update.
Periodic fluxes telescope.  On a nonperiodic direction, the first and last
three cells stay frozen and the filter flux across either edge of the active
region is exactly zero.  Thus the filter itself preserves all five global
integrals even when its sensor is active at a frozen rim.  This zero-edge-flux
closure is explicit; it is stronger than the legacy 2D closure's assumption
that the edge sensor vanishes.  Rims in other directions are the caller's
boundary-condition responsibility, as in the directional 2D routine.

The array path contains no data-dependent Python branches or host reductions
and can be compiled separately for each axis with ``torch.compile``.  Only the
mathematical sensor coefficient is bounded to [0,1].  Neither density nor
pressure is clipped or reset.  This is not a positivity-preserving flux scheme
and cannot rescue a predictor that already has invalid density/pressure.
"""
from __future__ import annotations

import math
import numpy as np

from ..core2d.dc_filter import DC_DETECTOR,DC_STENCILS,DC_STENCIL_OFFSETS
from .state import primitive


def _axis(axis):
    if isinstance(axis,str):
        try:return {"x":-1,"y":-2,"z":-3}[axis]
        except KeyError:raise ValueError("axis must be x,y,z or -1,-2,-3") from None
    if axis not in (-1,-2,-3):
        raise ValueError("axis must be x,y,z or -1,-2,-3 (spatial trailing axes)")
    return axis


def _array_ops(value):
    if type(value).__module__.startswith("torch"):
        import torch
        return (lambda field,shift,axis:torch.roll(field,shift,dims=axis)),torch
    return (lambda field,shift,axis:np.roll(field,shift,axis=axis)),np


def _index_mask(value,axis,lower,upper):
    """Broadcast mask lower <= i < upper without a host/device synchronization."""
    _,xp=_array_ops(value)
    n=value.shape[axis]
    if xp is np:
        index=np.arange(n)
    else:
        index=xp.arange(n,device=value.device)
    shape=[1]*value.ndim;shape[axis]=n
    return ((index>=lower)&(index<upper)).reshape(shape)


def _validate(q,gamma,axis,threshold,epsilon):
    axis=_axis(axis)
    if q.ndim!=4 or q.shape[0]!=5:
        raise ValueError("Expected conservative q[5,nz,ny,nx]")
    if q.shape[axis]<8:
        raise ValueError("Adaptive filter needs at least eight cells along its axis")
    if not math.isfinite(gamma) or gamma<=1:
        raise ValueError("gamma must be finite and greater than one")
    if not math.isfinite(threshold) or threshold<=0 or not math.isfinite(epsilon) or epsilon<=0:
        raise ValueError("threshold and epsilon must be finite and positive")
    return axis


def pressure_sensor(q,gamma,axis,periodic,threshold=1e-5,epsilon=1e-16,*,index_offset=0,global_length=None):
    """Return the raw cell coefficient sigma from thesis Eqs.(3.10)--(3.12).

    For pressure p, Dp=(-p[i-1]+2p[i]-p[i+1])/4;
    r=((Dp-Dp_plus)^2+(Dp-Dp_minus)^2)/(2*p^2)+epsilon;
    sigma=max(1-threshold/r,0).  Nonperiodic outer two coefficients are zero
    where the complete detector would require unavailable ghost values.
    ``axis`` is x/y/z or the trailing array axis -1/-2/-3, respectively.
    """
    axis=_validate(q,gamma,axis,threshold,epsilon)
    pressure=primitive(q,gamma)[2]
    roll,xp=_array_ops(q)
    cm,c0,cp=DC_DETECTOR
    dp=cm*roll(pressure,1,axis)+c0*pressure+cp*roll(pressure,-1,axis)
    plus=dp-roll(dp,-1,axis);minus=dp-roll(dp,1,axis)
    magnitude=.5*(plus*plus+minus*minus)
    ratio=magnitude/(pressure*pressure)+epsilon
    coefficient=1.-threshold/ratio
    coefficient=np.clip(coefficient,0.,1.) if xp is np else coefficient.clamp(0.,1.)
    if not periodic:
        length=pressure.shape[axis] if global_length is None else global_length
        mask=_index_mask(pressure,axis,2-index_offset,length-2-index_offset)
        coefficient=xp.where(mask,coefficient,coefficient*0.)
    return coefficient


def adaptive_filter_axis(q,gamma,axis,periodic,threshold=1e-5,scale=1.,
                         *,epsilon=1e-16,return_coefficient=False,index_offset=0,global_length=None):
    """Return one conservative optimized-four-point adaptive-filter pass.

    ``scale`` in [0,1] scales the entire filter flux, e.g. for a shortened time
    step.  With ``return_coefficient=True``, also return the scaled cell
    coefficient used; ``pressure_sensor`` returns its unscaled counterpart.
    Inputs are never mutated.  This function does not refresh physical boundary
    values or enforce an immersed-wall condition; its caller owns those steps.
    """
    axis=_validate(q,gamma,axis,threshold,epsilon)
    if not math.isfinite(scale) or not 0<=scale<=1:
        raise ValueError("scale must be finite and lie in [0,1]")
    roll,xp=_array_ops(q)
    coefficient=pressure_sensor(q,gamma,axis,periodic,threshold,epsilon,
                                index_offset=index_offset,global_length=global_length)
    strength=.5*(coefficient+roll(coefficient,-1,axis))*scale
    coeffs=DC_STENCILS[2];offsets=DC_STENCIL_OFFSETS[2]
    forward=coeffs[0]*roll(q,-offsets[0],axis)
    for c,j in zip(coeffs[1:],offsets[1:]):
        forward=forward+c*roll(q,-j,axis)
    flux=strength[None,...]*forward
    if not periodic:
        length=q.shape[axis] if global_length is None else global_length
        mask=_index_mask(q,axis,3-index_offset,length-4-index_offset)
        flux=xp.where(mask,flux,flux*0.)
    previous=roll(flux,1,axis)
    if not periodic and index_offset==0 and global_length is not None and q.shape[axis]<global_length:
        # A local patch touching the lower physical wall has no incoming flux at i=0.
        # Its last padded face can lie strictly inside the global domain.
        mask=_index_mask(q,axis,1,q.shape[axis])
        previous=xp.where(mask,previous,0.)
    result=q-(flux-previous)
    return (result,coefficient*scale) if return_coefficient else result


def channel_filter_pass(operator, closure):
    """Supply independent even ghost values for the two sides of each channel wall."""
    axis = closure.axis
    lower, upper = closure.lower, closure.upper
    # The sensor at a face and its two adjacent fluxes need at most three ghost cells.
    halo = 3
    if closure.backend == "torch":
        import torch
        concatenate = torch.cat
        flip = lambda q: q.flip((-1,))
    else:
        concatenate = np.concatenate
        flip = lambda q: np.flip(q, axis=-1)

    def filter_region(q):
        extended = concatenate((flip(q[..., :halo]), q, flip(q[..., -halo:])), -1)
        extended = extended.swapaxes(axis, -1)
        return operator(extended).swapaxes(axis, -1)[..., halo:-halo]

    def apply(q):
        line = q.swapaxes(axis, -1)
        inside = filter_region(line[..., lower:upper])
        exterior = concatenate((line[..., upper:], line[..., :lower]), -1)
        outside = filter_region(exterior)
        split = line.shape[-1] - upper
        result = concatenate((outside[..., split:], inside, outside[..., :split]), -1)
        return result.swapaxes(axis, -1)

    return apply


def adaptive_filter_xyz(q,gamma,periodic_axes=(),threshold=1e-5,scale=1.,*,epsilon=1e-16):
    """x, then y, then z passes; each pass senses the updated pressure."""
    for name,axis in (("x",-1),("y",-2),("z",-3)):
        q=adaptive_filter_axis(q,gamma,axis,name in periodic_axes,threshold,scale,epsilon=epsilon)
    return q


__all__=["pressure_sensor","adaptive_filter_axis","adaptive_filter_xyz"]
