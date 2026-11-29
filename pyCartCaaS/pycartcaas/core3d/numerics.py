"""Three-direction DRP flux divergence and physical viscous/thermal fluxes.

The optimized DRP coefficients and nondimensional stress/heat scaling follow
Core2D. A method-of-lines SSPRK3 integrator is used by Solver3D. This module
does not claim bitwise equivalence with the alternating 5/6-stage LDDRK path
of Core2D.
"""
from __future__ import annotations
import numpy as np
from .state import primitive

DRP=(0.770882380518225552,-0.166705904414580469,0.02084314277031176)


def derivative(field,spacing,axis,periodic=True,coefficients=DRP):
    """Antisymmetric DRP7 derivative; nonperiodic outer three cells frozen.

    Pair differences annihilate a constant exactly. The frozen rim is set to
    the freestream in the integrator and isolated by the absorbing layer; all evolving
    cells use the central stencil without periodic wraparound.
    """
    torch_mode=type(field).__module__.startswith("torch")
    if torch_mode:
        import torch
        result=sum(c*(torch.roll(field,-j,dims=axis)-torch.roll(field,j,dims=axis))
                   for j,c in enumerate(coefficients,1))/spacing
    else:
        result=sum(c*(np.roll(field,-j,axis=axis)-np.roll(field,j,axis=axis))
                   for j,c in enumerate(coefficients,1))/spacing
    if not periodic:
        s=[slice(None)]*field.ndim
        s[axis]=slice(0,3); result[tuple(s)]=0
        s[axis]=slice(-3,None); result[tuple(s)]=0
    return result


def spatial_derivative(field,config,direction,coefficients=DRP):
    """DRP derivative with optional global-index boundary metadata for slabs.

    A padded subdomain uses periodic local indexing.  The global physical rim
    still freezes intermediate gradients, including those sampled by the outer
    viscous divergence.  Ordinary configurations use the plain operator unchanged.
    """
    name=("x","y","z")[direction]
    if getattr(config,"mesh",None) is not None:
        # Thesis 3.2.2 stretched mesh: d/dx = (1/x_xi) d/dxi with the analytic per-cell metric.
        from .mesh import metric_spacing
        spacing=metric_spacing(config,direction,field)
    else:spacing=config.spacing[direction]
    result=derivative(field,spacing,-1-direction,name in config.periodic_axes,coefficients)
    if direction==2 and hasattr(config,"global_z_first") and not config.global_z_periodic:
        n=field.shape[-3]
        if type(field).__module__.startswith("torch"):
            import torch
            index=torch.arange(n,device=field.device)+config.global_z_first
        else:index=np.arange(n)+config.global_z_first
        shape=[1]*field.ndim;shape[-3]=n
        result=result*((index>=3)&(index<config.global_nz-3)).reshape(shape)
    return result


def viscosity(temperature,config):
    if config.viscosity_law=="constant": return temperature*0+config.viscosity
    s=config.sutherland_temperature
    return config.viscosity*temperature**1.5*(config.temperature_ref+s)/(config.temperature_ref*temperature+s)


def diffusion_rate_factor(config):
    """Conservative explicit viscous allowance shared by serial/MPI paths."""
    return 8. if config.viscous_scheme in ("direct_laplacian","energy_stable") else 2.


def rhs(q,config,sponge=None,reference=None):
    """Return d(rho,rho*u,rho*v,rho*w,E)/dt with full 3D NS fluxes."""
    if config.ns_flag and config.viscous_scheme=="energy_stable":
        from .energy_viscosity import energy_rhs
        out=energy_rhs(q,config)
        if sponge is not None:out-=sponge[None,...]*(q-reference)
        return out
    rho,velocity,pressure=primitive(q,config.gamma)
    temperature=config.gamma*pressure/rho
    deriv=lambda f,i:spatial_derivative(f,config,i)
    out=q*0
    grad_v=None
    direct=config.viscous_scheme=="direct_laplacian"
    if config.ns_flag:
        grad_v=[[deriv(velocity[i],j) for j in range(3)] for i in range(3)]
        divergence=sum(grad_v[i][i] for i in range(3))
        mu=viscosity(temperature,config)
        # T = gamma*p/rho; cp*Tscale = 1/(gamma-1) under a_inf=1.
        conductivity=mu/((config.gamma-1)*config.prandtl)
    for j in range(3):
        flux=q*0
        flux[0]=q[1+j]
        flux[1:4]=q[1:4]*velocity[j][None,...]
        flux[1+j]+=pressure
        flux[4]=(q[4]+pressure)*velocity[j]
        if config.ns_flag:
            viscous_energy=pressure*0
            for i in range(3):
                stress=mu*((grad_v[j][i] if direct else grad_v[i][j]+grad_v[j][i])-(2/3)*divergence*(i==j))
                flux[1+i]-=stress
                viscous_energy+=velocity[i]*stress
            if not direct:viscous_energy+=conductivity*deriv(temperature,j)
            flux[4]-=viscous_energy
        out-=deriv(flux,j)
    if config.ns_flag and direct:
        from .viscous_laplacian import weighted_laplacian
        lap=lambda field,coefficient:weighted_laplacian(field,coefficient,config.spacing,config.periodic_axes,config=config)
        out[1:4]+=lap(velocity,mu)
        kinetic_specific=.5*(velocity*velocity).sum(axis=0)
        out[4]+=lap(kinetic_specific,mu)+lap(temperature,conductivity)
    if sponge is not None: out-=sponge[None,...]*(q-reference)
    return out


def selective_filter(q,sigma,config):
    """Separable conservative sixth-difference high-wavenumber filter."""
    if not sigma: return q
    torch_mode=type(q).__module__.startswith("torch")
    if torch_mode:
        import torch
        roll=lambda f,n,a:torch.roll(f,n,dims=a)
    else: roll=lambda f,n,a:np.roll(f,n,axis=a)
    for i,name in enumerate(("x","y","z")):
        axis=-1-i
        high=(20*q-15*(roll(q,1,axis)+roll(q,-1,axis))+
              6*(roll(q,2,axis)+roll(q,-2,axis))-
              (roll(q,3,axis)+roll(q,-3,axis)))/64
        if name not in config.periodic_axes:
            s=[slice(None)]*q.ndim
            s[axis]=slice(0,3);high[tuple(s)]=0
            s[axis]=slice(-3,None);high[tuple(s)]=0
        q=q-sigma*high
    return q

