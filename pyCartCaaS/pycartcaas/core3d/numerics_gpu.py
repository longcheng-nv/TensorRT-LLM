"""Materialized-flux execution of the existing three-dimensional equations.

Separately compiling the flux and divergence operators prevents a compiler
from expanding viscous first derivatives repeatedly inside their divergence.
All coefficients, nondimensional scaling and boundary predicates are shared
with the reference operator. No precision or physical model changes occur.
"""
from __future__ import annotations

from .state import primitive
from .numerics import derivative, spatial_derivative, viscosity


def prepare_fluxes(q, config, viscous_mask=None):
    """Return directional conservative fluxes with shape ``(3,5,nz,ny,nx)``."""
    rho, velocity, pressure = primitive(q, config.gamma)
    temperature = config.gamma * pressure / rho
    deriv = lambda f, i: spatial_derivative(f, config, i)
    direct=config.viscous_scheme=="direct_laplacian"
    if config.ns_flag:
        grad_v = [[deriv(velocity[i], j) for j in range(3)] for i in range(3)]
        divergence = sum(grad_v[i][i] for i in range(3))
        mu = viscosity(temperature, config)
        if viscous_mask is not None:mu=mu*viscous_mask
        conductivity = mu / ((config.gamma-1) * config.prandtl)
    fluxes = []
    for j in range(3):
        flux = q*0
        flux[0] = q[1+j]
        flux[1:4] = q[1:4] * velocity[j][None, ...]
        flux[1+j] += pressure
        flux[4] = (q[4]+pressure)*velocity[j]
        if config.ns_flag:
            viscous_energy = pressure*0
            for i in range(3):
                stress = mu * ((grad_v[j][i] if direct else grad_v[i][j]+grad_v[j][i])-(2/3)*divergence*(i == j))
                flux[1+i] -= stress
                viscous_energy += velocity[i]*stress
            if not direct:viscous_energy += conductivity*deriv(temperature, j)
            flux[4] -= viscous_energy
        fluxes.append(flux)
    if type(q).__module__.startswith("torch"):
        import torch
        return torch.stack(fluxes, dim=0)
    import numpy as np
    return np.stack(fluxes, axis=0)


def flux_divergence(fluxes, q, config, sponge=None, reference=None):
    """Apply the same ordered DRP divergence and optional sponge as ``rhs``."""
    out = q*0
    for j, name in enumerate(("x", "y", "z")):
        out -= spatial_derivative(fluxes[j], config, j)
    if config.ns_flag and config.viscous_scheme=="direct_laplacian":
        from .viscous_laplacian import weighted_laplacian
        rho,velocity,pressure=primitive(q,config.gamma)
        temperature=config.gamma*pressure/rho
        mu=viscosity(temperature,config)
        conductivity=mu/((config.gamma-1)*config.prandtl)
        lap=lambda field,coefficient:weighted_laplacian(field,coefficient,config.spacing,config.periodic_axes,config=config)
        out[1:4]+=lap(velocity,mu)
        out[4]+=lap(.5*(velocity*velocity).sum(axis=0),mu)+lap(temperature,conductivity)
    if sponge is not None:
        out -= sponge[None, ...]*(q-reference)
    return out


def materialized_rhs(q, config, sponge=None, reference=None):
    """Uncompiled equivalent, primarily useful for equation-level parity."""
    if config.ns_flag and config.viscous_scheme=="energy_stable":
        from .numerics import rhs
        return rhs(q,config,sponge,reference)
    return flux_divergence(prepare_fluxes(q, config), q, config, sponge, reference)


def make_compiled_rhs(config, sponge=None, reference=None):
    """Create a full-graph compiled operator with an explicit flux boundary.

    Compilation errors propagate. Arguments and all arithmetic remain float64
    when the supplied flow state is float64.
    """
    import torch
    if config.ns_flag and config.viscous_scheme=="energy_stable":
        from .energy_viscosity import make_compiled_energy_rhs
        run=make_compiled_energy_rhs(config)
        if sponge is None:return run
        damp=torch.compile(lambda out,q:out-sponge[None,...]*(q-reference),fullgraph=True)
        return lambda q:damp(run(q),q)
    flux = torch.compile(lambda q: prepare_fluxes(q, config), fullgraph=True)
    div = torch.compile(lambda f, q: flux_divergence(f, q, config, sponge, reference),
                        fullgraph=True)
    def evaluate(q):
        return div(flux(q), q)
    return evaluate


def filter_axis(q, sigma, axis, periodic):
    """One unchanged sixth-difference filter pass along one array axis."""
    if type(q).__module__.startswith("torch"):
        import torch
        roll=lambda f,n:torch.roll(f,n,dims=axis)
    else:
        import numpy as np
        roll=lambda f,n:np.roll(f,n,axis=axis)
    high=(20*q-15*(roll(q,1)+roll(q,-1))+
          6*(roll(q,2)+roll(q,-2))-(roll(q,3)+roll(q,-3)))/64
    if not periodic:
        sl=[slice(None)]*q.ndim
        sl[axis]=slice(0,3);high[tuple(sl)]=0
        sl[axis]=slice(-3,None);high[tuple(sl)]=0
    return q-sigma*high


def make_compiled_filter(config):
    """Compile independent x/y/z passes to materialize intermediate fields."""
    if not config.filter_sigma:
        return lambda q:q
    import torch
    # Distinct code objects avoid spending one compile-cache entry per axis
    # for every grid/configuration tried in a multi-case verification run.
    passes=(
        torch.compile(lambda q:filter_axis(q,config.filter_sigma,-1,"x" in config.periodic_axes),fullgraph=True),
        torch.compile(lambda q:filter_axis(q,config.filter_sigma,-2,"y" in config.periodic_axes),fullgraph=True),
        torch.compile(lambda q:filter_axis(q,config.filter_sigma,-3,"z" in config.periodic_axes),fullgraph=True),
    )
    def evaluate(q):
        for run in passes:q=run(q)
        return q
    return evaluate
