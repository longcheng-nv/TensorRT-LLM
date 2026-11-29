"""Conservative sixth-order variable-coefficient Cartesian Laplacian.

This is an explicit alternative to composing two collocated first derivatives.
For a constant coefficient, its Fourier symbol is

  -4*c/h**2 * s**2 * (1+s**2/3+8*s**4/45),  s=sin(k*h/2),

so every nonconstant periodic Fourier mode is damped, including Nyquist.
Pairwise arithmetic coefficient averages give a symmetric conservative
operator. For smooth variable coefficients, the moment identities
sum(a_m*m**2)=1 and sum(a_m*m**4)=sum(a_m*m**6)=0 cancel the second- and
fourth-order truncation errors in (c*f')', leaving sixth-order error.

The long-range coefficients include a negative weight. Thus positivity or a
discrete maximum principle is not asserted for arbitrarily rough coefficients.
The physical viscosity and conductivity remain unchanged by this option.
"""
from __future__ import annotations

import numpy as np

LAPLACIAN_WEIGHTS = (1.5, -3.0/20.0, 1.0/90.0)
NYQUIST_SYMBOL = -272.0/45.0


def weighted_laplacian_axis(field, coefficient, h, axis, periodic=True):
    """Approximate ``d/dx (coefficient * d(field)/dx)`` along one axis.

    ``coefficient`` may be a scalar or a same-backend array broadcastable to
    ``field``. Leading component/batch dimensions are supported: coefficient
    axes are aligned with the trailing field axes by normal broadcasting.
    Nonperiodic outer three cells of this directional result are frozen.
    """
    if h <= 0:
        raise ValueError("Grid spacing must be positive")
    axis = axis % field.ndim
    if field.shape[axis] < 7:
        raise ValueError("The sixth-order Laplacian needs at least seven cells")
    relative_axis = axis-field.ndim
    coefficient_ndim = getattr(coefficient, "ndim", 0)
    if type(field).__module__.startswith("torch"):
        import torch
        roll = lambda value, shift, dim: torch.roll(value, shift, dims=dim)
    else:
        roll = lambda value, shift, dim: np.roll(value, shift, axis=dim)
    result = field*0
    for offset, weight in enumerate(LAPLACIAN_WEIGHTS, 1):
        plus = roll(field, -offset, axis)
        minus = roll(field, offset, axis)
        # A missing leading coefficient axis broadcasts as a constant there.
        if coefficient_ndim and relative_axis >= -coefficient_ndim:
            coefficient_plus = roll(coefficient, -offset, relative_axis)
            coefficient_minus = roll(coefficient, offset, relative_axis)
        else:
            coefficient_plus = coefficient_minus = coefficient
        result += weight*(
            0.5*(coefficient+coefficient_plus)*(plus-field)
            +0.5*(coefficient+coefficient_minus)*(minus-field))
    result = result/(h*h)
    if not periodic:
        sl = [slice(None)]*field.ndim
        sl[axis] = slice(0, 3)
        result[tuple(sl)] = 0
        sl[axis] = slice(-3, None)
        result[tuple(sl)] = 0
    return result


def weighted_laplacian(field, coefficient, spacing_xyz, periodic_axes=(), *, config=None):
    """Sum the three physical-axis operators on ``[...,nz,ny,nx]``.

    Example: a velocity stack ``[3,nz,ny,nx]`` and scalar viscosity field
    ``[nz,ny,nx]`` produce a stack of the three viscous Laplacians.
    """
    if field.ndim < 3 or len(spacing_xyz) != 3:
        raise ValueError("Three trailing physical axes and three spacings are required")
    result = field*0
    for index, name in enumerate(("x", "y", "z")):
        term = weighted_laplacian_axis(
            field, coefficient, spacing_xyz[index], -1-index,
            name in periodic_axes)
        if index==2 and config is not None and hasattr(config,"global_z_first") and not config.global_z_periodic:
            n=field.shape[-3]
            if type(field).__module__.startswith("torch"):
                import torch
                positions=torch.arange(n,device=field.device)+config.global_z_first
            else:positions=np.arange(n)+config.global_z_first
            shape=[1]*field.ndim;shape[-3]=n
            term=term*((positions>=3)&(positions<config.global_nz-3)).reshape(shape)
        result += term
    return result
