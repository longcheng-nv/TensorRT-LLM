"""Materialize thermodynamic fields before the direct viscous stencil.

This is an execution boundary for the existing direct-Laplacian NS option.
Neighbor viscosity values are read from a buffer rather than recomputing
primitive conversion and the Sutherland power at every stencil offset.
"""
from __future__ import annotations

from .state import primitive
from .numerics import derivative,spatial_derivative,viscosity
from .numerics_gpu import prepare_fluxes
from .viscous_laplacian import weighted_laplacian


def prepare_direct_fields(q,config):
    """Return cross fluxes, velocity, temperature, mu, kinetic energy and kappa."""
    rho,velocity,pressure=primitive(q,config.gamma)
    temperature=config.gamma*pressure/rho
    mu=viscosity(temperature,config)
    kinetic=.5*(velocity*velocity).sum(axis=0)
    conductivity=mu/((config.gamma-1)*config.prandtl)
    return prepare_fluxes(q,config),velocity,temperature,mu,kinetic,conductivity


def direct_divergence(fluxes,q,velocity,temperature,mu,kinetic,conductivity,
                      config,sponge=None,reference=None):
    """Original ordered divergence and diffusion using materialized inputs."""
    out=q*0
    for j,name in enumerate(("x","y","z")):
        out-=spatial_derivative(fluxes[j],config,j)
    lap=lambda field,coefficient:weighted_laplacian(
        field,coefficient,config.spacing,config.periodic_axes,config=config)
    out[1:4]+=lap(velocity,mu)
    out[4]+=lap(kinetic,mu)+lap(temperature,conductivity)
    if sponge is not None:out-=sponge[None,...]*(q-reference)
    return out


def materialized_direct_rhs(q,config,sponge=None,reference=None):
    """Uncompiled equivalent for equation-level comparisons."""
    if config.ns_flag!=1 or config.viscous_scheme!='direct_laplacian':
        raise ValueError('The materialized direct viscous operator requires direct_laplacian NS')
    fields=prepare_direct_fields(q,config)
    return direct_divergence(fields[0],q,*fields[1:],config,sponge,reference)


def make_compiled_direct_rhs(config,sponge=None,reference=None):
    """Compile field production separately from all shifted coefficient reads."""
    if config.ns_flag!=1 or config.viscous_scheme!='direct_laplacian':
        raise ValueError('The materialized direct viscous operator requires direct_laplacian NS')
    import torch
    prepare=torch.compile(lambda q:prepare_direct_fields(q,config),fullgraph=True)
    finish=torch.compile(lambda flux,q,v,t,mu,k,kappa:direct_divergence(
        flux,q,v,t,mu,k,kappa,config,sponge,reference),fullgraph=True)
    def evaluate(q):
        flux,v,t,mu,k,kappa=prepare(q)
        return finish(flux,q,v,t,mu,k,kappa)
    return evaluate
