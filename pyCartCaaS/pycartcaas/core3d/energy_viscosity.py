"""Sixth-order, energy-stable viscous stresses and heat conduction.

Inviscid transport retains DRP7. Viscous gradients and their conservative
divergence use the same centered sixth-order D6 operator. Negative quadratic
forms in forward differences of order4/5/6 supply the missing high-wavenumber
diffusion. For constant coefficients the resulting scalar symbol is exactly
the existing seven-point sixth-order direct Laplacian, including at Nyquist.

For nonnegative variable viscosity every stress and hyper correction has a
nonpositive global kinetic-energy quadratic form. This remains true across
the zero-viscosity Euler-PML interface, without background-filter damping.
"""
from __future__ import annotations

from math import comb
import numpy as np

from .state import primitive
from .numerics import spatial_derivative,viscosity

D6=(.75,-.15,1/60)
HYPER_ORDERS=(4,5,6)
HYPER_WEIGHTS=(1/80,1/600,1/3600)


def _stack(values,like):
    if type(like).__module__.startswith("torch"):
        import torch
        return torch.stack(values,dim=0)
    return np.stack(values,axis=0)


def _roll(field,shift,axis):
    if type(field).__module__.startswith("torch"):
        import torch
        return torch.roll(field,shift,dims=axis)
    return np.roll(field,shift,axis=axis)


def _difference(field,order,axis,sign):
    """(shift(sign)-I)^order; first differences annihilate constants exactly.

    Only order+1 original offsets occur. No nested high-order stencil is
    composed with another high-order stencil inside one compiled operator.
    """
    delta=_roll(field,sign,axis)-field
    result=delta*((-1)**(order-1))
    for offset in range(1,order):
        result=result+((-1)**(order-1-offset))*comb(order-1,offset)*_roll(delta,sign*offset,axis)
    return result


def _freeze_physical_rim(field,config,direction):
    name=("x","y","z")[direction]
    if direction==2 and hasattr(config,"global_z_first"):
        if config.global_z_periodic:return field
        first=config.global_z_first;total=config.global_nz
    else:
        if name in config.periodic_axes:return field
        first=0;total=(config.nx,config.ny,config.nz)[direction]
    n=field.shape[-1-direction]
    if type(field).__module__.startswith("torch"):
        import torch
        indices=torch.arange(n,device=field.device)+first
    else:indices=np.arange(n)+first
    shape=[1]*field.ndim;shape[-1-direction]=n
    return field*((indices>=3)&(indices<total-3)).reshape(shape)


def prepare_energy_fields(q,config,viscous_mask=None):
    """Return inviscid fluxes, positive viscous fluxes, [u3,K,T], and mu.

    The thermodynamics and Sutherland power are evaluated once before any
    shifted hyper-stencil reads. A PML caller supplies its global-index mask.
    """
    if config.ns_flag!=1:
        raise ValueError("Energy-stable viscosity requires Navier-Stokes")
    rho,u,p=primitive(q,config.gamma)
    temperature=config.gamma*p/rho
    mu=viscosity(temperature,config)
    if viscous_mask is not None:mu=mu*viscous_mask
    kappa=mu/((config.gamma-1)*config.prandtl)
    gradient=[[spatial_derivative(u[i],config,j,coefficients=D6) for j in range(3)] for i in range(3)]
    if getattr(config,'les_model','none')!='none':
        # Explicit LES: mu_eff = mu + mu_t (masked like mu), kappa_eff = mu_eff / ((gamma - 1) Pr).
        from .sgs import effective_viscosity
        mu,kappa=effective_viscosity(rho,mu,gradient,config,viscous_mask)
    divergence=sum(gradient[i][i] for i in range(3))
    euler_fluxes=[];viscous_fluxes=[]
    for j in range(3):
        euler=q*0
        euler[0]=q[1+j];euler[1:4]=q[1:4]*u[j][None,...];euler[1+j]+=p
        euler[4]=(q[4]+p)*u[j]
        viscous=q*0;work=p*0
        for i in range(3):
            stress=mu*(gradient[i][j]+gradient[j][i]-(2/3)*divergence*(i==j))
            viscous[1+i]=stress;work=work+u[i]*stress
        viscous[4]=work+kappa*spatial_derivative(temperature,config,j,coefficients=D6)
        euler_fluxes.append(euler);viscous_fluxes.append(viscous)
    kinetic=.5*(u*u).sum(axis=0)
    fields=_stack([u[0],u[1],u[2],kinetic,temperature],q)
    return _stack(euler_fluxes,q),_stack(viscous_fluxes,q),fields,mu


def prepare_energy_hyper(fields,config,direction):
    """Materialize B4/B5/B6 of the five hyper fields, without h factors."""
    axis=-1-direction
    return _stack([_difference(fields,order,axis,-1) for order in HYPER_ORDERS],fields)


def finish_energy_hyper(g,mu,config,direction):
    """Return conservative momentum/K/thermal hyper responses.

    Each correction is -c/h^2 B.T diag(mu_mid) B. Midpoint weights are
    nonnegative; odd-order midpoint viscosity uses the two adjacent centers.
    Their O(h^2) interpolation error multiplies an O(h^8) or higher term.
    """
    axis=-1-direction;response=g[0]*0
    if getattr(config,"mesh",None) is not None:
        # Stretched mesh: -c/(h m_i) B.T diag(mu_mid/(h m_mid)) B, i.e. the uniform form with the
        # inner 1/h at the B midpoint and the outer 1/h at the output cell. In the metric-weighted
        # norm sum(u v h m) the quadratic form stays -c/h sum (Bu)^2 mu_mid/m_mid <= 0.
        from .mesh import metric_spacing
        local=metric_spacing(config,direction,mu)
        for index,(order,weight) in enumerate(zip(HYPER_ORDERS,HYPER_WEIGHTS)):
            midpoint=_roll(mu,-(order//2),axis);mid_local=_roll(local,-(order//2),axis)
            if order%2:
                midpoint=.5*(midpoint+_roll(mu,-(order//2+1),axis))
                mid_local=.5*(mid_local+_roll(local,-(order//2+1),axis))
            weighted=g[index]*(midpoint/mid_local)
            weighted[4]=weighted[4]/((config.gamma-1)*config.prandtl)
            response=response-weight*_difference(weighted,order,axis,1)/local
        result=response*0
        result[1:4]=response[:3];result[4]=response[3]+response[4]
        return _freeze_physical_rim(result,config,direction)
    for index,(order,weight) in enumerate(zip(HYPER_ORDERS,HYPER_WEIGHTS)):
        midpoint=_roll(mu,-(order//2),axis)
        if order%2:midpoint=.5*(midpoint+_roll(mu,-(order//2+1),axis))
        weighted=g[index]*midpoint
        # Last field is temperature, with its physical heat-conduction scale.
        weighted[4]=weighted[4]/((config.gamma-1)*config.prandtl)
        response=response-weight*_difference(weighted,order,axis,1)/config.spacing[direction]**2
    result=response*0
    result[1:4]=response[:3];result[4]=response[3]+response[4]
    return _freeze_physical_rim(result,config,direction)


def energy_direction(euler_flux,viscous_flux,g,mu,config,direction):
    """One directional RHS, retaining DRP7 inviscid transport and D6 viscosity."""
    return (-spatial_derivative(euler_flux,config,direction)+
        spatial_derivative(viscous_flux,config,direction,coefficients=D6)+
        finish_energy_hyper(g,mu,config,direction))


def config_viscous_mask(config,like):
    """Boolean (nz, ny, nx) mask of config.viscous_bounds on the device of ``like`` (None without bounds)."""
    bounds=getattr(config,'viscous_bounds',None)
    if bounds is None:return None
    import numpy as np
    import torch
    if getattr(config,'mesh',None) is not None:
        from .mesh import physical_axes
        axes=physical_axes(config)
    else:
        origin=config.origin or (-config.length_x/2,-config.length_y/2,-config.length_z/2)
        axes=[o+(np.arange(n)+.5)*h for o,n,h in zip(origin,(config.nx,config.ny,config.nz),config.spacing)]
    inside=[(np.asarray(a)>=bounds[2*i])&(np.asarray(a)<=bounds[2*i+1]) for i,a in enumerate(axes)]
    box=inside[2][:,None,None]&inside[1][None,:,None]&inside[0][None,None,:]
    return torch.as_tensor(box,device=getattr(like,'device',None))


def _with_bounds(viscous_mask,config,like):
    box=config_viscous_mask(config,like)
    if box is None:return viscous_mask
    if viscous_mask is None:return box
    return viscous_mask&box if viscous_mask.dtype==box.dtype else viscous_mask*box


def energy_rhs(q,config,viscous_mask=None):
    viscous_mask=_with_bounds(viscous_mask,config,q)
    if getattr(config,'streamed_energy_rhs',False):
        from .energy_streaming import streamed_energy_rhs
        return streamed_energy_rhs(q,config,viscous_mask)
    inviscid,viscous,fields,mu=prepare_energy_fields(q,config,viscous_mask)
    result=q*0
    for j in range(3):
        g=prepare_energy_hyper(fields,config,j)
        result=result+energy_direction(inviscid[j],viscous[j],g,mu,config,j)
    return result


def make_compiled_energy_rhs(config,viscous_mask=None):
    """Compile materialized preparation/hyper/direction kernels with no fallback."""
    if config.ns_flag!=1 or config.viscous_scheme!="energy_stable":
        raise ValueError("The compiled energy-stable path requires its explicit NS scheme")
    import torch
    viscous_mask=_with_bounds(viscous_mask,config,torch.empty(0,device=config.device))
    if getattr(config,'streamed_energy_rhs',False):
        from .energy_streaming import make_compiled_streamed_energy_rhs
        return make_compiled_streamed_energy_rhs(config,viscous_mask)
    import torch
    if getattr(config, 'mesh', None) is not None:
        # Stretched mesh: fill the device metric cache before tracing (compiled code only looks it up).
        from .mesh import prepare_mesh_metrics
        prepare_mesh_metrics(config, torch.empty(0, dtype=torch.float64, device=config.device))
    # CPU Inductor in the supported Torch build miscompiles fusion
    # of rolled five-component slice-scatter buffers (internal Expr assertion).
    # Limit that CPU optimization explicitly; every kernel remains compiled.
    # CUDA uses the original options and identical arithmetic.
    options={"cpp.max_horizontal_fusion_size":1,"max_fusion_size":1} if str(config.device).startswith("cpu") else None
    prepare=torch.compile(lambda q:prepare_energy_fields(q,config,viscous_mask),fullgraph=True)
    hyper=(torch.compile(lambda f:prepare_energy_hyper(f,config,0),fullgraph=True),
           torch.compile(lambda f:prepare_energy_hyper(f,config,1),fullgraph=True),
           torch.compile(lambda f:prepare_energy_hyper(f,config,2),fullgraph=True))
    finish=(torch.compile(lambda e,v,g,m:energy_direction(e,v,g,m,config,0),fullgraph=True,options=options),
            torch.compile(lambda e,v,g,m:energy_direction(e,v,g,m,config,1),fullgraph=True,options=options),
            torch.compile(lambda e,v,g,m:energy_direction(e,v,g,m,config,2),fullgraph=True,options=options))
    def evaluate(q):
        inviscid,viscous,fields,mu=prepare(q);result=q*0
        for j in range(3):result=result+finish[j](inviscid[j],viscous[j],hyper[j](fields),mu)
        return result
    return evaluate
