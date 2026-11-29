"""Nonlinear, time-domain PML, thesis appendix D (A20--A23).

For each Cartesian direction j, with conservative auxiliary a_j,

    S_j = sigma_j * (a_j + beta_j * (F_j(Q)-F_j(Qbar)))
    Q_t = sum_j (L_j(Q)-S_j),     a_j,t = L_j(Q)-S_j.

L_j is minus the directional flux divergence. Only a_j where sigma_j>0
participates; its complement is kept exactly zero. Auxiliaries have no spatial
derivatives and need no MPI halo. beta is nonzero only along an axis-aligned
uniform subsonic mean flow. Axis permutation covers x, y and z inflow.

The thesis selects its Euler-form layer for N-S calculations (section 3.2.1),
as does the original 2D implementation: mu and thermal conductivity vanish in
the layer. This is not a full viscous-coordinate PML. The physical interior
retains the configured conservative stresses, heat flux and direct Laplacian.
At the interface, directional divergence of the masked viscous flux is included
in both equations, consistent with the original 2D discrete auxiliary update.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .state import primitive
from .numerics import spatial_derivative, viscosity
from .numerics_gpu import prepare_fluxes
from .viscous_laplacian import weighted_laplacian_axis

MODEL_ID = "hu-li-lin-2008-thesis-A20-A23-euler-form-3d-v1"


def pml_enabled(config):
    return (config.boundary_condition == "nonlinear_pml" and
            config.absorbing_cells > 0 and config.pml_sigma_max > 0 and
            len(config.periodic_axes) < 3)


def reference_vector(config):
    return np.array([1., *config.velocity,
        1/(config.gamma*(config.gamma-1))+.5*sum(v*v for v in config.velocity)])


def pml_metadata(config):
    speed2=sum(v*v for v in config.velocity)
    beta=[v/(1-speed2) for v in config.velocity] if pml_enabled(config) else [0.,0.,0.]
    return {"model_id":MODEL_ID,"enabled":pml_enabled(config),
        "boundary_condition":config.boundary_condition,"formulation":config.pml_formulation,
        "cells":config.absorbing_cells,"sigma_max":config.pml_sigma_max,
        "exponent":config.pml_exponent,"beta_xyz":beta,
        "reference_conservative":reference_vector(config).tolist(),
        "reference_sound_speed":1.,"periodic_axes":list(config.periodic_axes),
        "viscosity_policy":"physical-interior-only; mu=kappa=0 where any sigma>0",
        "physical_viscous_scheme":config.viscous_scheme,
        "auxiliary_layout":"direction,conservative,z,y,x; 3*5 FP64 fields",
        "auxiliary_outside_directional_layer":"identically zero",
        "terminal_boundary":"outer three cells included in configured layer width; fixed uniform reference",
        "terminal_rim_cells":3,"active_layer_cells_per_face":max(0,config.absorbing_cells-3),
        "matching":"nonlinear PML; finite discretization and terminal reflections require measurement"}


@dataclass
class PMLCoefficients:
    sigma: tuple
    viscosity_mask: object
    reference: object
    beta: tuple
    source_rate: float
    metadata: dict

    @classmethod
    def build(cls, config, backend, *, z_start=0, z_stop=None):
        """Build from GLOBAL physical configuration, including for padded slabs.

        Global z indices may extend into ghost planes. Never pass the locally
        periodic slab configuration: internal MPI seams are not boundaries.
        Arrays for individual sigma directions remain broadcastable 1D axes.
        """
        b=config.absorbing_cells
        sigma=[]; enabled=pml_enabled(config)
        if z_stop is None:z_stop=config.nz
        maxima=[]
        from .mesh import mesh_axes
        stretched=mesh_axes(config)
        for j,(n,name) in enumerate(zip((config.nx,config.ny,config.nz),("x","y","z"))):
            index=np.arange(z_start,z_stop) if j==2 else np.arange(n)
            if enabled and name not in config.periodic_axes:
                if b<4 or 2*b>=n:
                    raise ValueError("A PML needs >=4 cells including its three-cell terminal rim and a nonempty physical interior")
                if stretched is not None:
                    # Physical depth from the face coordinates (as core2d.pml), ghost cells clamped.
                    depth=stretched[j].pml_depth(b)[np.clip(index,0,n-1)]
                    profile=config.pml_sigma_max*depth**config.pml_exponent
                else:
                    distance=np.minimum(index,n-1-index)
                    profile=config.pml_sigma_max*np.clip(1-distance/b,0.,1.)**config.pml_exponent
            else:profile=np.zeros(len(index))
            shape=[1,1,1];shape[2-j]=len(index)
            sigma.append(backend.asarray(profile.reshape(shape)))
            maxima.append(float(profile.max(initial=0.)))
        # Physical viscosity exists exactly where all directional sigma vanish.
        mask=(sigma[0]==0)&(sigma[1]==0)&(sigma[2]==0)
        speed2=sum(v*v for v in config.velocity)
        beta=tuple(v/(1-speed2) for v in config.velocity) if enabled else (0.,0.,0.)
        # Conservative explicit source-rate allowance for the coupled Q/a system.
        rate=2*sum(s*(1+abs(be)*(1+abs(u))) for s,be,u in zip(maxima,beta,config.velocity))
        return cls(tuple(sigma),mask,backend.asarray(reference_vector(config)).reshape(5,1,1,1),
                   beta,float(rate),pml_metadata(config))


def _stack(values, like):
    if type(like).__module__.startswith("torch"):
        import torch
        return torch.stack(values,dim=0)
    return np.stack(values,axis=0)


def _owned(field, owned_slice):
    return field if owned_slice is None else field[...,owned_slice,:,:]


def _lap_axis(field, coefficient, config, j):
    term=weighted_laplacian_axis(field,coefficient,config.spacing[j],-1-j,
                                 ("x","y","z")[j] in config.periodic_axes)
    if j==2 and hasattr(config,"global_z_first") and not config.global_z_periodic:
        n=field.shape[-3]
        if type(field).__module__.startswith("torch"):
            import torch
            index=torch.arange(n,device=field.device)+config.global_z_first
        else:index=np.arange(n)+config.global_z_first
        shape=[1]*field.ndim;shape[-3]=n
        term=term*((index>=3)&(index<config.global_nz-3)).reshape(shape)
    return term


def prepare_pml_fields(q, config, coefficients):
    """Materialize flux/thermodynamic fields before shifted stencil reads."""
    flux=prepare_fluxes(q,config,coefficients.viscosity_mask)
    rho,u,p=primitive(q,config.gamma)
    temperature=config.gamma*p/rho
    mu=viscosity(temperature,config)*coefficients.viscosity_mask
    return flux,u,temperature,mu,.5*(u*u).sum(axis=0),mu/((config.gamma-1)*config.prandtl)


def finish_pml_rhs(flux,q,aux,u,temperature,mu,kinetic,kappa,config,coefficients,owned_slice=None):
    """Apply directional flux divergences and the SAME source to Q and a_j."""
    result=_owned(q,owned_slice)*0
    daux=[]
    _,_,p=primitive(q,config.gamma)
    reference=coefficients.reference
    _,uref,pref=primitive(reference,config.gamma)
    for j in range(3):
        directional=-spatial_derivative(flux[j],config,j)
        if config.ns_flag and config.viscous_scheme=="direct_laplacian":
            # Complete the direct scheme direction by direction, including in
            # auxiliary updates wherever its interface stencil crosses the layer.
            directional[1:4]+=_lap_axis(u,mu,config,j)
            directional[4]+=_lap_axis(kinetic,mu,config,j)+_lap_axis(temperature,kappa,config,j)
        sigma=_owned(coefficients.sigma[j],owned_slice) if j==2 else coefficients.sigma[j]
        correction=0.
        if coefficients.beta[j]:
            inv=q*0;inv[0]=q[1+j]
            inv[1:4]=q[1:4]*u[j][None,...];inv[1+j]+=p
            inv[4]=(q[4]+p)*u[j]
            ref=reference*0;ref[0]=reference[1+j]
            ref[1:4]=reference[1:4]*uref[j][None,...];ref[1+j]+=pref
            ref[4]=(reference[4]+pref)*uref[j]
            correction=coefficients.beta[j]*(_owned(inv,owned_slice)-ref)
        source=sigma*(aux[j]+correction)
        contribution=_owned(directional,owned_slice)-source
        result=result+contribution
        daux.append(contribution*(sigma>0))
    return result,_stack(daux,q)


def _require_streamed(config,out,stage):
    if (out is not None or stage is not None) and not getattr(config,'streamed_energy_rhs',False):
        raise ValueError('Caller-owned RHS outputs and fused auxiliary stages require the streamed energy-stable operator')


def pml_rhs(q,aux,config,coefficients,*,owned_slice=None,out=None,stage=None):
    if config.ns_flag and config.viscous_scheme=="energy_stable":
        return energy_pml_rhs(q,aux,config,coefficients,owned_slice=owned_slice,out=out,stage=stage)
    _require_streamed(config,out,stage)
    fields=prepare_pml_fields(q,config,coefficients)
    return finish_pml_rhs(fields[0],q,aux,*fields[1:],config,coefficients,owned_slice)


def make_compiled_pml_rhs(config,coefficients,*,owned_slice=None):
    """Float64 Torch path with materialization boundaries and no silent fallback."""
    import torch
    if config.ns_flag and config.viscous_scheme=="energy_stable":
        return make_compiled_energy_pml_rhs(config,coefficients,owned_slice=owned_slice)
    prepare=torch.compile(lambda q:prepare_pml_fields(q,config,coefficients),fullgraph=True)
    finish=torch.compile(lambda f,q,a,u,t,mu,k,kappa:finish_pml_rhs(
        f,q,a,u,t,mu,k,kappa,config,coefficients,owned_slice),fullgraph=True)
    def evaluate(q,aux):
        fields=prepare(q)
        return finish(fields[0],q,aux,*fields[1:])
    return evaluate


def _reference_flux(config,coefficients,j):
    reference=coefficients.reference
    _,uref,pref=primitive(reference,config.gamma)
    ref=reference*0;ref[0]=reference[1+j]
    ref[1:4]=reference[1:4]*uref[j][None,...];ref[1+j]+=pref
    ref[4]=(reference[4]+pref)*uref[j]
    return ref


def _inviscid_flux(q,config,j,inviscid_flux=None):
    if inviscid_flux is not None:return inviscid_flux
    _,u,p=primitive(q,config.gamma)
    inv=q*0;inv[0]=q[1+j]
    inv[1:4]=q[1:4]*u[j][None,...];inv[1+j]+=p
    inv[4]=(q[4]+p)*u[j]
    return inv


def _couple_energy_direction(directional,q,aux_direction,config,coefficients,j,owned_slice,inviscid_flux=None):
    """A20 source stays Euler-form, independent of the physical viscous scheme."""
    sigma=_owned(coefficients.sigma[j],owned_slice) if j==2 else coefficients.sigma[j]
    correction=0.
    if coefficients.beta[j]:
        inv=_inviscid_flux(q,config,j,inviscid_flux)
        correction=coefficients.beta[j]*(_owned(inv,owned_slice)-_reference_flux(config,coefficients,j))
    contribution=_owned(directional,owned_slice)-sigma*(aux_direction+correction)
    return contribution,contribution*(sigma>0)


def _axis_index(j,lo,hi,ndim=4):
    """Slice tuple along spatial direction j of a (..., z, y, x) array."""
    index=[slice(None)]*ndim;index[-1-j]=slice(lo,hi)
    return tuple(index)


def _couple_energy_boxes(directional,q,boxes,config,coefficients,j,owned_slice,inviscid_flux=None):
    """Layer-compact form of :func:`_couple_energy_direction`.

    ``boxes`` are (lo, hi, view) slabs along axis j (owned coordinates) holding
    a_j where sigma_j>0. Returns disjoint regions covering the owned axis as
    (index, contribution, box_number or None, value): outside every box the
    contribution is the directional RHS itself (sigma_j=0 there), inside it is
    the same A20 expression as the dense operator on the same values.
    """
    owned=_owned(directional,owned_slice)
    n=owned.shape[-1-j]
    sigma=_owned(coefficients.sigma[j],owned_slice) if j==2 else coefficients.sigma[j]
    beta=coefficients.beta[j]
    if beta:
        inv=_owned(_inviscid_flux(q,config,j,inviscid_flux),owned_slice)
        ref=_reference_flux(config,coefficients,j)
    regions=[];cursor=0
    for number,(lo,hi,view) in enumerate(boxes):
        if not cursor<=lo<hi<=n:raise ValueError('Compact PML boxes must be sorted, disjoint and inside the owned axis')
        if cursor<lo:
            index=_axis_index(j,cursor,lo)
            regions.append((index,owned[index],None,None))
        index=_axis_index(j,lo,hi)
        local_sigma=sigma[index[1:]]
        correction=beta*(inv[index]-ref) if beta else 0.
        contribution=owned[index]-local_sigma*(view+correction)
        regions.append((index,contribution,number,contribution*(local_sigma>0)))
        cursor=hi
    if cursor<n:
        index=_axis_index(j,cursor,n)
        regions.append((index,owned[index],None,None))
    return regions


def energy_pml_rhs(q,aux,config,coefficients,*,owned_slice=None,out=None,stage=None):
    if getattr(config,'streamed_energy_rhs',False):
        from .energy_streaming import streamed_energy_rhs
        return streamed_energy_rhs(q,config,coefficients=coefficients,aux=aux,owned_slice=owned_slice,
                                   out=out,stage=stage)
    _require_streamed(config,out,stage)
    from .energy_viscosity import prepare_energy_fields,prepare_energy_hyper,energy_direction
    inv,visc,fields,mu=prepare_energy_fields(q,config,coefficients.viscosity_mask)
    result=_owned(q,owned_slice)*0;daux=[]
    for j in range(3):
        gradients=prepare_energy_hyper(fields,config,j)
        directional=energy_direction(inv[j],visc[j],gradients,mu,config,j)
        contribution,memory=_couple_energy_direction(directional,q,aux[j],config,coefficients,j,owned_slice,inv[j])
        result=result+contribution;daux.append(memory)
    return result,_stack(daux,q)


def make_compiled_energy_pml_rhs(config,coefficients,*,owned_slice=None):
    """Materialize high differences before adjoints; never expand nested rolls."""
    if getattr(config,'streamed_energy_rhs',False):
        from .energy_streaming import make_compiled_streamed_energy_rhs
        return make_compiled_streamed_energy_rhs(config,coefficients=coefficients,owned_slice=owned_slice)
    import torch
    from .energy_viscosity import prepare_energy_fields,prepare_energy_hyper,energy_direction
    prepare=torch.compile(lambda q:prepare_energy_fields(q,config,coefficients.viscosity_mask),fullgraph=True)
    # The CPU C++ backend currently miscompiles horizontally fused roll/view
    # scatter indexing. Keep every operation compiled with explicit boundaries.
    # CUDA uses its unchanged default fusion policy.
    finish_options=({'cpp.max_horizontal_fusion_size':1,'max_fusion_size':1}
                    if str(config.device).startswith('cpu') else None)
    def finish(inv,visc,g,mu,q,aux,j):
        directional=energy_direction(inv[j],visc[j],g,mu,config,j)
        return _couple_energy_direction(directional,q,aux,config,coefficients,j,owned_slice,inv[j])
    # Distinct code objects avoid consuming three cache entries per case for
    # the same lambda frame when validating multiple mean-flow configurations.
    gradients=(
        torch.compile(lambda f:prepare_energy_hyper(f,config,0),fullgraph=True),
        torch.compile(lambda f:prepare_energy_hyper(f,config,1),fullgraph=True),
        torch.compile(lambda f:prepare_energy_hyper(f,config,2),fullgraph=True))
    finishes=(
        torch.compile(lambda inv,v,g,mu,q,a:finish(inv,v,g,mu,q,a,0),fullgraph=True,options=finish_options),
        torch.compile(lambda inv,v,g,mu,q,a:finish(inv,v,g,mu,q,a,1),fullgraph=True,options=finish_options),
        torch.compile(lambda inv,v,g,mu,q,a:finish(inv,v,g,mu,q,a,2),fullgraph=True,options=finish_options))
    operators=tuple(zip(gradients,finishes))
    def evaluate(q,aux):
        inv,visc,fields,mu=prepare(q)
        result=_owned(q,owned_slice)*0;daux=[]
        for j,(gradient,finish) in enumerate(operators):
            contribution,memory=finish(inv,visc,gradient(fields),mu,q,aux[j])
            result=result+contribution;daux.append(memory)
        return result,torch.stack(daux,dim=0)
    return evaluate
