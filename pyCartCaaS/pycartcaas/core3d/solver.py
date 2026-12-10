"""Compressible 3D direct-noise integration on a Cartesian volume grid."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Callable
import json
import os
import math
import numpy as np
from .config import CaseConfig3D
from .state import State3D,primitive
from .numerics import rhs,viscosity,selective_filter,diffusion_rate_factor
from .nvtx import nvtx_range


def _torch_valid(q,gamma):
    rho,_,p=primitive(q,gamma)
    return (rho>0).all() & (p>0).all() & q.isfinite().all()



def _can_release_rejected_registers(q, aux):
    """Finish submitted work before dropping local references to a completed rejected attempt."""
    import torch
    from .pml_compact import CompactPMLAux

    if type(q) is not torch.Tensor:
        return False
    data = aux.data if type(aux) is CompactPMLAux else aux
    if data is not None and (type(data) is not torch.Tensor or data.device != q.device):
        return False
    if q.is_cuda:
        with torch.cuda.device(q.device):
            if torch.cuda.is_current_stream_capturing():
                return False
            # Private halo and wall streams may still read the rejected result.
            torch.cuda.synchronize(q.device)
    return True


def _torch_cfl_rate(q,config,sponge_max,les_diffusivity=None,spacing=None):
    """les_diffusivity: max (mu + mu_t) / rho of an LES run (evaluated every config.les_dt_interval steps by
    the caller); never below the current molecular value (mu_t >= 0, so with a fresh value the maximum is exactly
    that value)."""
    spacing = config.spacing if spacing is None else spacing
    rho,u,p=primitive(q,config.gamma)
    sound=(config.gamma*p/rho).sqrt()
    rate=sum(((u[i].abs()+sound)/h).max() for i,h in enumerate(spacing))
    if config.ns_flag:
        temperature=config.gamma*p/rho
        diffusion=(viscosity(temperature,config)/rho).max()
        if les_diffusivity is not None:
            diffusion=diffusion.maximum(les_diffusivity)
        diffusion=diffusion*max(4/3,config.gamma/config.prandtl)
        factor=diffusion_rate_factor(config)
        rate+=factor*diffusion*sum(1/h**2 for h in spacing)
    return rate+sponge_max


class Solver3D:
    def __init__(self,state,ib=None):
        self.state=state
        self.config=state.config
        from .mesh import cfl_spacings
        self._cfl_spacing=cfl_spacings(self.config)
        self.ib=ib
        if getattr(self.config,"mesh",None) is not None and state.backend.is_torch:
            # Stretched mesh: device metric tensors exist before any torch.compile trace.
            from .mesh import prepare_mesh_metrics
            prepare_mesh_metrics(self.config,state.q)
        from .pml import PMLCoefficients,pml_enabled,pml_rhs
        self.pml_coefficients=None
        self._pml_rhs=None
        self._compiled_aux_valid=None
        if pml_enabled(self.config):
            self.pml_coefficients=PMLCoefficients.build(self.config,state.backend)
            self.reference=self.pml_coefficients.reference
            self.sponge=None
            self._sponge_max=self.pml_coefficients.source_rate
            if state.pml_aux is None:
                state.pml_aux=state.backend.zeros((3,*state.q.shape))
            if self.config.compact_pml_aux:
                from .pml_compact import CompactPMLAux,is_compact
                if not is_compact(state.pml_aux):
                    state.pml_aux=CompactPMLAux.from_dense(state.pml_aux,self.config)
            if tuple(state.pml_aux.shape)!=(3,*state.q.shape):
                raise ValueError("PML auxiliary shape must be (3,5,nz,ny,nx)")
            if state.pml_aux.dtype!=state.q.dtype:
                raise ValueError("PML auxiliaries must share the conservative-state dtype")
            self._pml_rhs=lambda q,aux:pml_rhs(q,aux,self.config,self.pml_coefficients)
        else:
            if state.pml_aux is not None:
                raise ValueError("Auxiliary PML state requires an active nonlinear PML")
            self.reference=state.q.clone() if state.backend.is_torch else state.q.copy()
            sponge=self._make_sponge()
            self._sponge_max=float(sponge.max())
            self.sponge=state.backend.asarray(sponge)
        self.last_ib={}
        self.last_dt=0.
        self.history=[]
        self.initial_integrals=self._integrals()
        self._rhs=lambda q:rhs(q,self.config,self.sponge,self.reference)
        self._filter=lambda q:selective_filter(q,self.config.filter_sigma,self.config)
        self._compiled_valid=None
        self._compiled_cfl=None
        self._dc_filter=None
        if self.config.compile_rhs:
            import torch
            from .numerics_gpu import make_compiled_rhs,make_compiled_filter
            # Opt-in: compilation errors propagate rather than switching paths.
            # Dynamic tensors are arguments, keeping the compiled operator valid
            # after every RK update and immersed-boundary projection.
            if self.pml_coefficients is not None:
                from .pml import make_compiled_pml_rhs
                self._pml_rhs=make_compiled_pml_rhs(self.config,self.pml_coefficients)
                self._compiled_aux_valid=torch.compile(lambda aux:aux.isfinite().all(),fullgraph=True)
            elif self.config.ns_flag and self.config.viscous_scheme=="energy_stable":
                from .energy_viscosity import make_compiled_energy_rhs
                physical=make_compiled_energy_rhs(self.config)
                self._rhs=lambda q:physical(q)-self.sponge[None,...]*(q-self.reference)
            elif self.config.ns_flag and self.config.viscous_scheme=="direct_laplacian":
                from .viscous_gpu import make_compiled_direct_rhs
                self._rhs=make_compiled_direct_rhs(self.config,self.sponge,self.reference)
            else:
                self._rhs=make_compiled_rhs(self.config,self.sponge,self.reference) if self.config.ns_flag else torch.compile(self._rhs,fullgraph=True)
            self._filter=make_compiled_filter(self.config)
            cfg=self.config
            sponge_max=self._sponge_max
            self._compiled_valid=torch.compile(lambda q:_torch_valid(q,cfg.gamma),fullgraph=True)
            if getattr(cfg,'les_model','none')!='none':
                self._compiled_cfl=torch.compile(lambda q,d:_torch_cfl_rate(q,cfg,sponge_max,d,self._cfl_spacing),fullgraph=True)
            else:
                self._compiled_cfl=torch.compile(lambda q:_torch_cfl_rate(q,cfg,sponge_max,spacing=self._cfl_spacing),fullgraph=True)
        self._pml_stage_rhs=self._make_stage_operator(self.config)
        self.channel_closure=None
        if getattr(self.config,"channel_wall_planes",None) is not None:
            from .channel_planes import ChannelPlaneClosure
            self.channel_closure=ChannelPlaneClosure(self.config,(state.x,state.y,state.z),*self.config.channel_wall_planes)
            self._filter=self.channel_closure.make_filter(self.config.compile_rhs)
        from .mesh import is_wall_mesh
        wall_grid = is_wall_mesh(self.config.mesh)
        if wall_grid:
            from .mesh import wall_grid_filter
            self._filter=wall_grid_filter(self.config,state.q,self.channel_closure)
        if self.config.dc_filter_enabled:
            from .adaptive_filter import adaptive_filter_axis, channel_filter_pass
            cfg=self.config
            passes=[
                lambda q:adaptive_filter_axis(q,cfg.gamma,-1,"x" in cfg.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
                lambda q:adaptive_filter_axis(q,cfg.gamma,-2,"y" in cfg.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
                lambda q:adaptive_filter_axis(q,cfg.gamma,-3,"z" in cfg.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
            ]
            if self.channel_closure is not None:
                j=self.channel_closure.direction
                passes[j]=channel_filter_pass(passes[j], self.channel_closure)
            if wall_grid:
                from .mesh import wall_filter_pass
                passes=[wall_filter_pass(cfg,j,op,state.q) for j,op in enumerate(passes)]
            if cfg.compile_rhs:
                if wall_grid:
                    from .mesh import compile_wall_passes
                    passes=compile_wall_passes(passes,cfg)
                else:
                    import torch
                    passes=tuple(torch.compile(run,fullgraph=True) for run in passes)
            def filter_stages(q):
                for run in passes:q=run(q)
                return q
            self._dc_filter=filter_stages

    @classmethod
    def initialize(cls,config=None,mesh=None,ib=None):
        config=config or CaseConfig3D()
        if config.wall_refinement is not None:
            from .mesh import wall_config
            config=wall_config(config,mesh.vertices if mesh is not None else getattr(ib,"points",None))
        state=State3D.initialize(config)
        if mesh is not None and ib is not None:
            raise ValueError("Supply mesh or ib, not both")
        if mesh is not None:
            from .ib import ImmersedBoundary3D
            from .mesh import ib_reference_axes,wall_ib_spacing
            axes=ib_reference_axes(config,(state.x,state.y,state.z),mesh.vertices)
            local_spacing=wall_ib_spacing(config)
            ib=ImmersedBoundary3D(mesh,axes=axes,ns_flag=config.ns_flag,local_spacing=local_spacing,
                                  periodic_axes=config.periodic_axes if local_spacing is not None else ())
        elif ib is not None and config.wall_refinement:
            from .ib import ImmersedBoundary3D
            from .mesh import wall_ib_spacing
            if isinstance(ib,ImmersedBoundary3D):
                axes=(state.x,state.y,state.z)
                spacing=wall_ib_spacing(config)
                if ib.local_spacing!=spacing or any(not np.array_equal(a,b) for a,b in zip(ib.axes,axes)):
                    ib=ib.on_grid(axes,spacing,state.time,config)
        return cls(state,ib)

    def regrid_walls(self, points=None, *, wall_refinement=None):
        """Rebuild wall bands and their IB/PML operators at a completed physical time step."""
        from dataclasses import replace
        from ..conservative_remap import transfer
        from .mesh import is_wall_mesh, mesh_axes, wall_config, wall_ib_spacing
        from .pml_compact import is_compact, CompactPMLAux
        cfg=self.config
        if self.ib is not None and points is None:
            points=self.ib.geometry(self.state.time)[0]
        if is_wall_mesh(cfg.mesh):
            previous=json.loads(cfg.mesh)
            parent=previous.get("parent_mesh")
            if parent:
                from .mesh import build_mesh
                axes=build_mesh(parent,cfg.pml_cells)
                cfg=replace(cfg,mesh=parent,nx=axes[0].n,ny=axes[1].n,nz=axes[2].n)
            else:
                cfg=replace(cfg,mesh=None,**{"n"+a:previous[a]["n"] for a in "xyz"})
        if wall_refinement is not None:
            cfg=replace(cfg,wall_refinement=wall_refinement)
        if cfg.wall_refinement is None:
            raise ValueError("provide a wall_refinement request to enable refinement")
        cfg=wall_config(cfg,points)
        if cfg.mesh==self.config.mesh and cfg.wall_refinement==self.config.wall_refinement:
            return False
        def widths(config):
            if config.mesh:
                return [a.h*a.metric for a in mesh_axes(config)]
            return [np.full(n,h) for n,h in zip((config.nx,config.ny,config.nz),config.spacing)]
        source,target=widths(self.config),widths(cfg)
        def remap(q,linear=True):
            return transfer(q,source,target,cfg.periodic_axes,linear=linear)
        new=Solver3D.initialize(cfg)
        state=new.state
        for linear in (True,False):
            state.q[:]=remap(self.state.q,linear)
            try:
                new._validate(state.q)
                break
            except FloatingPointError:
                if not linear: raise
        state.time,state.iteration=self.state.time,self.state.iteration
        if self.state.pml_aux is not None:
            aux=self.state.pml_aux
            dense=remap(aux.to_dense() if is_compact(aux) else aux)
            state.pml_aux=CompactPMLAux.from_dense(dense,cfg) if is_compact(aux) else dense
        elif self.reference.shape==self.state.q.shape:
            new.reference[:]=remap(self.reference)
        if self.ib is not None:
            new.ib=self.ib.on_grid((state.x,state.y,state.z),wall_ib_spacing(cfg),state.time,cfg)
        new.initial_integrals=self.initial_integrals
        new.history,new.last_dt,new.last_ib=self.history,self.last_dt,self.last_ib
        incident=getattr(self,"incident",None)
        if incident is not None:
            from .incident import PlaneWaveIncidence
            if not isinstance(incident,PlaneWaveIncidence):
                raise TypeError("regridding a prescribed incident field requires the native plane-wave specification")
            new.set_incident_field(PlaneWaveIncidence(new,incident.waves))
        self.__dict__=new.__dict__
        if getattr(self,"incident",None) is not None:
            self.incident.solver=self
        return True

    def _make_sponge(self):
        c=self.config
        sigma=np.zeros(c.shape)
        if c.boundary_condition!="sponge":return sigma
        for i,(n,name) in enumerate(zip((c.nx,c.ny,c.nz),("x","y","z"))):
            if name in c.periodic_axes or not c.sponge_cells:continue
            if 2*c.sponge_cells>=n:
                raise ValueError("Sponge must leave a nonempty physical interior")
            distance=np.minimum(np.arange(n),np.arange(n)[::-1])
            profile=c.sponge_strength*np.maximum(0.,1-distance/c.sponge_cells)**4
            shape=[1,1,1];shape[2-i]=n
            sigma+=profile.reshape(shape)
        return sigma

    def _farfield(self,q):
        for i,name in enumerate(("x","y","z")):
            if name in self.config.periodic_axes: continue
            sl=[slice(None)]*4
            uniform_reference=tuple(self.reference.shape)==(5,1,1,1)
            sl[-1-i]=slice(0,3); q[tuple(sl)]=self.reference if uniform_reference else self.reference[tuple(sl)]
            sl[-1-i]=slice(-3,None); q[tuple(sl)]=self.reference if uniform_reference else self.reference[tuple(sl)]
        self._incident_pml_rim(q)
        return q

    def _incident_pml_rim(self,q):
        if self.pml_coefficients is not None and self.pml_coefficients.incident is not None:
            for face in self.pml_coefficients.incident.faces.values():
                face.impose_rim(q)

    def _rhs_coupled(self,q,aux):
        """One method-of-lines evaluation for the physical and PML states."""
        if aux is None:
            if self.pml_coefficients is not None:
                raise ValueError("An active nonlinear PML requires its auxiliary state")
            return self._add_body_force(q,self._rhs(q)),None
        dq,da=self._pml_rhs(q,aux)
        return self._add_body_force(q,dq),da

    def _body_force_terms(self,like):
        """(f, mask) of config.body_force on the device of ``like`` (mask None: everywhere)."""
        key=str(getattr(like,'device','cpu'))
        cache=getattr(self,'_body_force_cache',{})
        if key in cache:return cache[key]
        c=self.config;s=self.state
        f=tuple(float(v) for v in c.body_force)
        mask=None
        if c.body_force_bounds is not None:
            b=c.body_force_bounds
            coords=[np.asarray(a,dtype=np.float64) for a in (s.x,s.y,s.z)]
            inside=[(a>=b[2*i])&(a<=b[2*i+1]) for i,a in enumerate(coords)]
            box=(inside[2][:,None,None]&inside[1][None,:,None]&inside[0][None,None,:]).astype(np.float64)
            mask=s.backend.asarray(box) if hasattr(s.backend,'asarray') else box
            if type(like).__module__.startswith('torch'):
                import torch
                mask=torch.as_tensor(box,dtype=like.dtype,device=like.device)
        cache[key]=(f,mask)
        self._body_force_cache=cache
        return f,mask

    def _add_body_force(self,q,dq):
        """dq += (0, rho f, m . f) [masked]; unchanged without config.body_force."""
        if getattr(self,"channel_closure",None) is not None:
            self.channel_closure.apply_rhs(q,dq)
        if getattr(self.config,'body_force',None) is None:return dq
        f,mask=self._body_force_terms(q)
        work=None
        for i,fi in enumerate(f):
            if fi==0.0:continue
            momentum=q[0]*fi if mask is None else q[0]*fi*mask
            dq[1+i]+=momentum
            power=q[1+i]*fi if mask is None else q[1+i]*fi*mask
            work=power if work is None else work+power
        if work is not None:dq[4]+=work
        return dq

    def _make_stage_operator(self,config,owned_slice=None):
        """PML operator accepting ``out=``/``stage=`` (streamed energy-stable only)."""
        if self.pml_coefficients is None or not getattr(config,'streamed_energy_rhs',False):
            return None
        if getattr(self._pml_rhs,'supports_fused_stage',False):
            return self._pml_rhs
        from .pml import pml_rhs
        coefficients=self.pml_coefficients
        return lambda q,aux,*,out,stage:pml_rhs(q,aux,config,coefficients,owned_slice=owned_slice,
                                                 out=out,stage=stage)

    def _rhs_stage(self,q,aux,out,stage):
        """Conservative RHS into ``out`` and the fused auxiliary stage update."""
        result=self._pml_stage_rhs(q,aux,out=out,stage=stage)
        self._add_body_force(q,out)
        return result

    def _persistent_rhs_buffer(self,like):
        buffer=getattr(self,'_rk_rhs_buffer',None)
        if (buffer is None or buffer.shape!=like.shape or buffer.dtype!=like.dtype
                or buffer.device!=like.device):
            buffer=self._rk_rhs_buffer=like.new_empty(like.shape)
        return buffer

    def _private_register(self,q,protected):
        """Stage registers are updated in place: never alias persistent buffers."""
        pointer=q.untyped_storage().data_ptr()
        return q.clone() if any(pointer==p.untyped_storage().data_ptr() for p in protected if p is not None) else q

    def _farfield_aux(self,aux):
        """Keep the terminal physical rim at zero auxiliary perturbation."""
        if aux is None:return None
        from .pml_compact import is_compact
        if is_compact(aux):return aux.zero_physical_rim(self.config.periodic_axes)
        for i,name in enumerate(("x","y","z")):
            if name in self.config.periodic_axes:continue
            sl=[slice(None)]*aux.ndim
            sl[-1-i]=slice(0,3);aux[tuple(sl)]=0.
            sl[-1-i]=slice(-3,None);aux[tuple(sl)]=0.
        return aux

    def _validate_coupled(self,q,aux):
        self._validate(q)
        if aux is None:
            if self.pml_coefficients is not None:
                raise ValueError("An active nonlinear PML requires its auxiliary state")
            return
        if tuple(aux.shape)!=(3,*q.shape):
            raise ValueError("PML auxiliary shape must match the owned flow state")
        if aux.dtype!=q.dtype:
            raise ValueError("PML auxiliaries must share the conservative-state dtype")
        from .pml_compact import is_compact
        if is_compact(aux):
            # One fused pass over the compact storage when the compiled predicate exists.
            finite=bool(self._compiled_aux_valid(aux.data) if self._compiled_aux_valid is not None and aux.data.numel()
                        else aux.isfinite_all())
        elif self._compiled_aux_valid is not None:
            finite=bool(self._compiled_aux_valid(aux))
        elif self.state.backend.is_torch:
            import torch
            finite=bool(torch.isfinite(aux).all())
        else:finite=bool(np.isfinite(aux).all())
        if not finite:raise FloatingPointError("Nonfinite nonlinear-PML auxiliary state")

    @staticmethod
    def _aux_abs_max(aux):
        from .pml_compact import is_compact
        return aux.abs_max() if is_compact(aux) else abs(aux).max()

    def _integrals(self):
        q=self.state.q
        if getattr(self.config,"mesh",None) is not None:
            from .mesh import weighted_sums
            return np.asarray(self.state.backend.to_numpy(weighted_sums(q,self.config)))
        sums=q.sum(axis=(1,2,3))
        return self.state.backend.to_numpy(sums)*math.prod(self.config.spacing)

    def _les_diffusivity(self):
        """max (mu + mu_t) / rho for the time-step limit of an LES run, re-evaluated every les_dt_interval steps
        (one velocity-gradient pass); None without LES."""
        c=self.config;s=self.state
        if getattr(c,'les_model','none')=='none' or not c.ns_flag:
            return None
        cached=getattr(self,'_les_dt_cache',None)
        if cached is None or abs(s.iteration-cached[0])>=int(getattr(c,'les_dt_interval',1)):
            from .sgs import maximum_effective_diffusivity
            cached=(s.iteration,maximum_effective_diffusivity(s.q,c))
            self._les_dt_cache=cached
        return cached[1]

    def estimate_dt(self):
        c=self.config;s=self.state;b=s.backend
        les=self._les_diffusivity()
        if self._compiled_cfl is not None:
            rate=float(self._compiled_cfl(s.q) if les is None else self._compiled_cfl(s.q,les))
        else:
            rho,u,p=primitive(s.q,c.gamma)
            if b.is_torch:
                sound=(c.gamma*p/rho).sqrt()
                rate=sum(float(((u[i].abs()+sound)/h).max()) for i,h in enumerate(self._cfl_spacing))
            else:
                sound=np.sqrt(c.gamma*p/rho)
                rate=sum(float(np.max((np.abs(u[i])+sound)/h)) for i,h in enumerate(self._cfl_spacing))
            if c.ns_flag:
                temp=c.gamma*p/rho
                max_diff=float((viscosity(temp,c)/rho).max())
                if les is not None:
                    max_diff=max(max_diff,float(les))
                max_diff*=max(4/3,c.gamma/c.prandtl)
                factor=diffusion_rate_factor(c)
                rate+=factor*max_diff*sum(1/h**2 for h in self._cfl_spacing)
            rate+=self._sponge_max
        if self.ib is not None and hasattr(self.ib,"maximum_wall_speed"):
            speed=self.ib.maximum_wall_speed(s.time)
            rate+=float(speed)/min(self._cfl_spacing)
        dt=c.cfl/rate
        return min(dt,c.dt_max) if c.dt_max is not None else dt

    def _validate_stage(self,q,aux):
        """Validation after an intermediate RK stage.  PCC_VALIDATE=step defers it to the validation that
        ends every step (a failure is then reported up to two stages later; the step still rolls back to
        its initial state, and a valid run is unchanged bit for bit).  Default 'stage': every stage."""
        mode=os.environ.get('PCC_VALIDATE','stage')
        if mode not in ('stage','step'):raise ValueError('PCC_VALIDATE must be stage or step')
        if mode=='stage':self._validate_coupled(q,aux)

    def _validate(self,q):
        if self._compiled_valid is not None:
            if not bool(self._compiled_valid(q)):
                raise FloatingPointError("Nonpositive/nonfinite density or pressure; refine grid or reduce CFL")
            return
        rho,_,p=primitive(q,self.config.gamma)
        if not bool((rho>0).all()) or not bool((p>0).all()):
            raise FloatingPointError("Nonpositive/nonfinite density or pressure; refine grid or reduce CFL")
        # Comparisons catch NaN, but positive infinity also needs rejection.
        if self.state.backend.is_torch:
            import torch
            finite=bool(torch.isfinite(q).all())
        else: finite=bool(np.isfinite(q).all())
        if not finite:raise FloatingPointError("Nonfinite conservative state")

    def set_incident_field(self,incident):
        """Attach stage-resolved incident waves. A side PML uses prescribed Euler fluxes on the
        incident face. A sponge relaxes towards the incident field in its absorbing cells."""
        from .incident import PlaneWaveIncidence
        if isinstance(incident, PlaneWaveIncidence) and incident.solver is not self:
            raise ValueError("Construct the incident field for this solver")
        if self.pml_coefficients is not None and incident is not None and not isinstance(incident, PlaneWaveIncidence):
            raise ValueError("Incident PML requires a PlaneWaveIncidence constructed for this solver")
        previous = getattr(self, 'incident', None)
        if isinstance(previous, PlaneWaveIncidence):
            previous.release()
        if incident is not None:
            incident.update(getattr(self,'_sponge_incident_reference',self.reference),self.state.time)
        self.incident=incident
        if self.pml_coefficients is not None:
            self.pml_coefficients.incident=incident
        if previous is not None or incident is not None:
            self._farfield(self.state.q)

    def _update_incident(self,time):
        incident=getattr(self,'incident',None)
        if incident is not None:
            incident.update(getattr(self,'_sponge_incident_reference',self.reference),time)

    # Explicit sources applied inside the stage projections (the immersed-boundary wall model's shear impulse) take
    # the SSPRK3 stage increment: the stage results enter the step with weights 1/6, 2/3, 1, so stage k adds
    # c_k dt S with c = (1, 1/4, 2/3) and the step integrates dt (S1 + S2 + 4 S3) / 6, the scheme's own quadrature.
    STAGE_SOURCE_WEIGHTS=(1.0,0.25,2.0/3.0)

    def _project(self,q,dt,time, *, owned_dc=None):
        # stage index of this projection within the current step (1, 2, 3; reset by step() for every attempt)
        stage=getattr(self,'_projection_stage',None)
        if stage is not None:
            stage+=1
            self._projection_stage=stage
        self._update_incident(time)
        with nvtx_range('fluid:farfield'):self._farfield(q)
        if self._dc_filter is not None:
            with nvtx_range('fluid:dc_filter'):
                q = (owned_dc.apply_owned_register(q) if self._dc_filter is owned_dc
                     else self._dc_filter(q))
            with nvtx_range('fluid:farfield'):self._farfield(q)
        if self.ib is None:return q,{}
        timer=getattr(self,'section_timer',None)
        if timer is not None:
            self.ib._section_timer=timer;timer.push('ib_local')
        try:
            if getattr(self.ib,'wall_model',None) is not None:
                if stage is None or not 1<=stage<=3:
                    raise RuntimeError('wall-model projections must run inside Solver3D.step (stage weights)')
                diagnostic=self.ib.apply(q,dt,time,source_weight=self.STAGE_SOURCE_WEIGHTS[stage-1])
            else:
                diagnostic=self.ib.apply(q,dt,time)
        finally:
            if timer is not None:timer.pop()
        self._farfield(q)
        return q,diagnostic

    def project_initial_boundary(self,dt=None):
        """Establish the initial wall constraint explicitly; exclude startup load from history."""
        if self.ib is not None:
            step=dt or self.estimate_dt()
            if getattr(self.ib,'wall_model',None) is not None:   # a constraint only: no wall-model shear impulse
                self.last_ib=self.ib.apply(self.state.q,step,self.state.time,source_weight=0.0)
            else:
                self.last_ib=self.ib.apply(self.state.q,step,self.state.time)
            self._validate(self.state.q)
        return self.last_ib

    def _advance_persistent(self,q0,aux0,dt,t,filter_scale):
        """Projected SSPRK3 on persistent registers (``persistent_rk_buffers``).

        Same stage expressions, projections, filters and validation order as
        the low-memory path. One fresh register pair per step becomes the new
        state, so pre-step aliases and the rollback q0/aux0 are only read. The
        conservative RHS reuses one persistent buffer; a fused PML operator
        consumes the auxiliary RHS inside its stage update (never stored).
        """
        import torch
        from .low_memory_rk import DeviceScalarScratch,make_register_updates,make_updates
        if not hasattr(self,'_register_updates'):
            self._register_updates=make_register_updates(compiled=self.config.compile_rhs)
        if not hasattr(self,'_low_rk_updates'):
            self._low_rk_updates=make_updates(compiled=self.config.compile_rhs)
        first_into,second_inplace,third_inplace=self._register_updates
        blend=self._low_rk_updates[3]
        scratch=getattr(self,'_rk_scalar_scratch',None)
        if scratch is None or not scratch.compatible(q0):
            scratch=self._rk_scalar_scratch=DeviceScalarScratch(q0)
        scalar_dt,scalar_scale=scratch.fill(q0,dt,filter_scale)
        dq=self._persistent_rhs_buffer(q0)
        fused=aux0 is not None and self._pml_stage_rhs is not None
        from .pml_compact import aux_empty_like
        qs=torch.empty_like(q0)
        can_flow=getattr(self,'_can_flow_rk',None)
        # Z writes the new conservative register, while X/Y accumulate into a
        # separate tile workspace or the matching destination cells. q0 is
        # read-only; stage two borrows dq and the accepted stage three owns qs.
        flow=(qs,dq,qs) if fused and can_flow and can_flow(q0,dq) else None
        aux_check=getattr(self,'_stage_aux_check',None) if flow else None
        protected=(None if flow else dq,q0,aux0,getattr(self,'padded_q',None))
        exclusive=getattr(self,'_project_exclusive_rk',None)
        project=exclusive or self._project
        owned_id=id(qs)
        aux=None if aux0 is None else aux_empty_like(aux0)
        def evaluate(k,q,a):
            with nvtx_range('fluid:rhs'):
                if fused:
                    stage=(k,aux0,aux,scalar_dt)
                    if flow:
                        ahead=getattr(self,"_wall_rhs_ahead",None)
                        if getattr(ahead,"fused",False):
                            ahead.planned=(q0,flow[k]) if k<3 else None
                        self._rhs_stage_into_flow(q,a,flow[k-1],stage,q0)
                    else:
                        self._rhs_stage(q,a,dq,stage)
                    return None
                value,da=self._rhs_coupled(q,a)
                dq.copy_(value)
                return da
        da=evaluate(1,q0,aux0)
        with nvtx_range('fluid:rk_update'):
            if not flow:first_into(q0,dq,scalar_dt,qs)
            if da is not None:first_into(aux0,da,scalar_dt,aux)
        del da
        if aux_check is not None:
            with nvtx_range('fluid:farfield_aux'):aux=self._farfield_aux(aux)
            aux_check.start(aux,self._aux_finite)
        qs,d1=project(qs,dt,t+dt)
        qs=self._private_register(qs,protected)
        if exclusive and id(qs)!=owned_id:
            project=self._project
        if aux_check is None:
            with nvtx_range('fluid:farfield_aux'):aux=self._farfield_aux(aux)
        with nvtx_range('fluid:validate'):self._validate_stage(qs,aux)
        da=evaluate(2,qs,aux)
        with nvtx_range('fluid:rk_update'):
            if flow:
                qs=flow[1]
                owned_id=id(qs)
            else:
                second_inplace(q0,qs,dq,scalar_dt)
            if da is not None:second_inplace(aux0,aux,da,scalar_dt)
        del da
        if aux_check is not None:
            with nvtx_range('fluid:farfield_aux'):aux=self._farfield_aux(aux)
            aux_check.start(aux,self._aux_finite)
        qs,d2=project(qs,dt,t+.5*dt)
        qs=self._private_register(qs,protected)
        if exclusive and id(qs)!=owned_id:
            project=self._project
        if aux_check is None:
            with nvtx_range('fluid:farfield_aux'):aux=self._farfield_aux(aux)
        with nvtx_range('fluid:validate'):self._validate_stage(qs,aux)
        da=evaluate(3,qs,aux)
        with nvtx_range('fluid:rk_update'):
            if flow:
                qs=flow[2]
            else:
                third_inplace(q0,qs,dq,scalar_dt)
            if da is not None:third_inplace(aux0,aux,da,scalar_dt)
        del da
        with nvtx_range('fluid:farfield_aux'):aux=self._farfield_aux(aux)
        if aux_check is not None:aux_check.start(aux,self._aux_finite)
        with nvtx_range('fluid:filter'):
            if filter_scale==1.0:
                if exclusive:
                    qs,owned=self._filter_exclusive_rk(qs, project is exclusive)
                    project=exclusive if owned else self._project
                else:
                    qs=self._filter(qs)
            elif filter_scale>0.0:
                filtered=self._filter(qs)
                qs=blend(qs,filtered,scalar_scale)
                project=self._project
                del filtered
        qs,d3=project(qs,dt,t+dt)
        with nvtx_range('fluid:validate'):self._validate_coupled(qs,aux)
        return qs,aux,d1,d2,d3

    def _advance_low_memory(self,q0,aux0,dt,t,filter_scale):
        """Same three projected SSPRK3 stages, releasing each dead state.

        q0/aux0 are the rollback state: internal RHS, halo exchange and update
        kernels must only read them. Projection and filtering operate on fresh
        stage outputs. The default legacy path retains its original copies.
        """
        if self.config.persistent_rk_buffers:
            return self._advance_persistent(q0,aux0,dt,t,filter_scale)
        if not hasattr(self,'_low_rk_updates'):
            from .low_memory_rk import make_updates
            self._low_rk_updates=make_updates(compiled=self.config.compile_rhs)
        first,second,third,blend=self._low_rk_updates
        scalar_dt,scalar_scale=dt,filter_scale
        if self.state.backend.is_torch:
            from .low_memory_rk import DeviceScalarScratch
            scratch=getattr(self,'_rk_scalar_scratch',None)
            if scratch is None or not scratch.compatible(q0):
                scratch=self._rk_scalar_scratch=DeviceScalarScratch(q0)
            scalar_dt,scalar_scale=scratch.fill(q0,dt,filter_scale)
        dq,da=self._rhs_coupled(q0,aux0)
        q1,aux1=first(q0,dq,aux0,da,scalar_dt)
        del dq,da
        q1,d1=self._project(q1,dt,t+dt)
        aux1=self._farfield_aux(aux1)
        self._validate_stage(q1,aux1)
        dq,da=self._rhs_coupled(q1,aux1)
        q2,aux2=second(q0,q1,dq,aux0,aux1,da,scalar_dt)
        del q1,aux1,dq,da
        q2,d2=self._project(q2,dt,t+.5*dt)
        aux2=self._farfield_aux(aux2)
        self._validate_stage(q2,aux2)
        dq,da=self._rhs_coupled(q2,aux2)
        q3,aux3=third(q0,q2,dq,aux0,aux2,da,scalar_dt)
        del q2,aux2,dq,da
        aux3=self._farfield_aux(aux3)
        if filter_scale==1.0:
            q3=self._filter(q3)
        elif filter_scale>0.0:
            filtered=self._filter(q3)
            q3=blend(q3,filtered,scalar_scale)
            del filtered
        q3,d3=self._project(q3,dt,t+dt)
        self._validate_coupled(q3,aux3)
        return q3,aux3,d1,d2,d3

    def step(self,dt=None,*,diagnostics=True,filter_scale=1.0):
        if self.config.wall_refinement is not None:
            from ..wall_refinement import should_regrid
            if should_regrid(self.config.wall_refinement,self.state.iteration):
                self.regrid_walls()
        s=self.state;c=self.config
        dt=self.estimate_dt() if dt is None else float(dt)
        if not math.isfinite(dt) or dt<=0:raise ValueError("dt must be positive and finite")
        filter_scale=float(filter_scale)
        if not math.isfinite(filter_scale) or not 0<=filter_scale<=1:
            raise ValueError("filter_scale must be finite and between zero and one")
        q0=s.q if c.low_memory_rk else s.q.clone() if s.backend.is_torch else s.q.copy()
        aux0=(s.pml_aux if c.low_memory_rk else
              None if s.pml_aux is None else s.pml_aux.clone() if s.backend.is_torch else s.pml_aux.copy())
        t=s.time
        timer=getattr(self,'section_timer',None)
        if timer is not None:timer.begin_step()
        xfast=self._fast_division_setup()
        if xfast:
            from . import energy_cute
            energy_cute.step_fast_division()
            fast=energy_cute.fast_division_active()
        else:
            fast=False

        guess_history=getattr(self.ib,'normal_guess_history',None)
        def attempt():
            if guess_history is not None:
                guess_history.begin(t)
            self._projection_stage=0
            self._update_incident(t)
            if c.low_memory_rk:
                return self._advance_low_memory(q0,aux0,dt,t,filter_scale)
            dq,da=self._rhs_coupled(q0,aux0)
            q1,d1=self._project(q0+dt*dq,dt,t+dt)
            aux1=None if aux0 is None else self._farfield_aux(aux0+dt*da)
            self._validate_stage(q1,aux1)
            dq,da=self._rhs_coupled(q1,aux1)
            q2,d2=self._project(.75*q0+.25*(q1+dt*dq),dt,t+.5*dt)
            aux2=None if aux0 is None else self._farfield_aux(.75*aux0+.25*(aux1+dt*da))
            self._validate_stage(q2,aux2)
            dq,da=self._rhs_coupled(q2,aux2)
            q3=q0/3+(2/3)*(q2+dt*dq)
            aux3=None if aux0 is None else self._farfield_aux(aux0/3+(2/3)*(aux2+dt*da))
            # Filter before the final wall constraint so the saved state obeys it.
            if filter_scale==1.0:
                q3=self._filter(q3)
            elif filter_scale>0.0:
                q3=q3+filter_scale*(self._filter(q3)-q3)
            q3,d3=self._project(q3,dt,t+dt)
            self._validate_coupled(q3,aux3)
            return q3,aux3,d1,d2,d3

        try:
            prepare=getattr(self.ib,'prepare_step',None)
            if callable(prepare):
                with nvtx_range('ib:prepare_step'):prepare(t,dt)
            try:
                q3,aux3,d1,d2,d3=attempt()
            except FloatingPointError:
                if not fast:raise
                # A fast-mode quotient may have met a rare numerator: retry once with exact divisions.
                self._rare_division_raised()
                self._redo_exact()
                q3,aux3,d1,d2,d3=attempt()
            else:
                if fast and self._rare_division_raised():
                    # Fast X divisions met a rare (subnormal / huge / non-finite) numerator: the attempt is not
                    # guaranteed bit-identical, so redo the step from the unchanged rollback registers exactly.
                    self._redo_exact()
                    if (os.getenv("PCC_RK_RELEASE_REJECTED") == "1" and c.low_memory_rk
                            and c.persistent_rk_buffers and s.backend.is_torch
                            and _can_release_rejected_registers(q3, aux3)):
                        # Only the completed attempt's local references are dead. q0, aux0, wall
                        # history, externally owned registers and the exception path stay live.
                        del q3, aux3
                        self.early_rejected_register_drops = getattr(self, "early_rejected_register_drops", 0) + 1
                    q3,aux3,d1,d2,d3=attempt()
        except Exception:
            if guess_history is not None:
                guess_history.abort()
            wall_reads=getattr(self.ib,"_read_history",None)
            if wall_reads is not None:
                wall_reads.reset()
            s.q=q0
            self._update_incident(t)
            s.pml_aux=aux0
            if timer is not None:timer.abort_step()
            raise
        finally:
            scratch=getattr(self,'_rk_scalar_scratch',None)
            if c.low_memory_rk and s.backend.is_torch and scratch is not None:
                scratch.record_use(q0)
        s.q=q3;s.pml_aux=aux3;s.time+=dt;s.iteration+=1;self.last_dt=dt
        if guess_history is not None:
            guess_history.commit(s.time)
        if timer is not None:timer.end_step()
        self.last_ib=dict(d3)
        for name in ("force","torque","work_rate","surface_work_rate","projection_dissipation_rate",
                     "body_force","body_torque"):
            if name in d3:
                values=[np.asarray(d.get(name,0.)) for d in (d1,d2,d3)]
                value=values[0]/6+(2/3)*values[1]+values[2]
                self.last_ib[name]=value.tolist() if value.ndim else float(value)
        if all(name in self.last_ib for name in ("work_rate","surface_work_rate","projection_dissipation_rate")):
            self.last_ib["exact_energy_identity_error"]=abs(self.last_ib["work_rate"]-
                self.last_ib["surface_work_rate"]+self.last_ib["projection_dissipation_rate"])
        # Keep aliases on the exact stage-weighted load, not the final solve.
        for original,alias in (("force","force_on_body"),("torque","torque_on_body")):
            if original in self.last_ib:self.last_ib[alias]=self.last_ib[original]
        return self.diagnostics() if diagnostics else self.last_ib

    def stable_dt(self):
        """Alias for callers using the common CFL-helper name."""
        return self.estimate_dt()

    # ------------------------------------------------------------------ X fast mode (energy_cute redo protocol)
    def _fast_division_setup(self):
        """Enable the CuTe energy kernels' fast reciprocal-division mode once (schedule letter X): only the step
        driver may, because it reads the rare-numerator flag every step and redoes a raised step exactly.
        PCC_CUTE_ENERGY_XFAST=0 keeps X's exact in-kernel rare path instead."""
        on=getattr(self,'_xfast',None)
        if on is not None:return on
        import os
        c=self.config
        on=bool(c.ns_flag and getattr(c,'fused_energy_kernels',False)
                and getattr(c,'energy_kernel_backend','triton')=='cute_dsl' and self.state.backend.is_torch
                and os.environ.get('PCC_CUTE_ENERGY_XFAST','1') not in ('','0'))
        if on:
            from . import energy_cute
            energy_cute.enable_fast_division(True)
            energy_cute.take_rare_flag(self.state.q.device)
        elif getattr(c,'energy_kernel_backend','triton')=='cute_dsl':
            # (the module-level mode may have been enabled by another solver of this process)
            from . import energy_cute
            energy_cute.enable_fast_division(False)
        self._xfast=on
        self.fast_division_redos=0
        return on

    def _rare_division_raised(self):
        """Read and clear the rare-numerator flag (collective in the distributed solver)."""
        from . import energy_cute
        return bool(energy_cute.take_rare_flag(self.state.q.device))

    def _redo_exact(self):
        from . import energy_cute
        energy_cute.suspend_fast_division()
        self.fast_division_redos=getattr(self,'fast_division_redos',0)+1

    def diagnostics(self):
        s=self.state;c=self.config;b=s.backend
        rho,vel,p=primitive(s.q,c.gamma)
        integrals=self._integrals()
        result={"iteration":s.iteration,"time":s.time,"dt":self.last_dt,
                "density_min":float(rho.min()),"pressure_min":float(p.min()),
                "pressure_max":float(p.max()),"mass":float(integrals[0]),
                "momentum":integrals[1:4].tolist(),"total_energy":float(integrals[4]),
                "mass_relative_drift":float((integrals[0]-self.initial_integrals[0])/self.initial_integrals[0]),
                "pressure_perturbation_linf":float(abs(p-1/c.gamma).max()),
                "ib":self.last_ib}
        if self.pml_coefficients is not None:
            result["pml"]={**self.pml_coefficients.metadata,
                "auxiliary_maximum_absolute_value":float(self._aux_abs_max(s.pml_aux)),
                "source_rate_bound":self._sponge_max}
        return result

    def sample_pressure(self,points,perturbation=True):
        """Trilinear direct pressure samples (no acoustic analogy or propagation model)."""
        points=np.asarray(points,dtype=float)
        if points.ndim==1:points=points[None,:]
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError("Probe points must be a finite (N,3) array")
        p=self.state.p
        axes=(self.state.x,self.state.y,self.state.z)
        inds=[];fracs=[]
        for j,a in enumerate(axes):
            if getattr(self.config,"mesh",None) is not None:
                if (points[:,j]<a[0]).any() or (points[:,j]>a[-1]).any():
                    raise ValueError("Pressure probe lies outside grid cell centres")
                from .mesh import fractional_index
                f=fractional_index(a,points[:,j])
            else:f=(points[:,j]-a[0])/self.config.spacing[j]
            if (f<0).any() or (f>len(a)-1).any(): raise ValueError("Pressure probe lies outside grid cell centres")
            idx=np.minimum(np.floor(f).astype(int),len(a)-2)
            inds.append(idx);fracs.append(f-idx)
        values=np.zeros(len(points))
        for dz in (0,1):
            for dy in (0,1):
                for dx in (0,1):
                    idxs=(inds[2]+dz,inds[1]+dy,inds[0]+dx)
                    if self.state.backend.is_torch:
                        import torch
                        idxs=tuple(torch.as_tensor(i,device=p.device) for i in idxs)
                    weight=np.prod([fracs[i] if bit else 1-fracs[i] for i,bit in enumerate((dx,dy,dz))],axis=0)
                    values+=weight*self.state.backend.to_numpy(p[idxs])
        return values-1/self.config.gamma if perturbation else values

    def run(self,steps=None,callback:Callable|None=None):
        count=self.config.total_steps if steps is None else steps
        indices=getattr(self,'_consecutive_step_indices',range) if callback is None else range
        for _ in indices(count):
            d=self.step()
            self.history.append(d)
            if callback is not None:callback(self,d)
        return self.diagnostics()

    def save_checkpoint(self,path):
        from .io import save_checkpoint
        return save_checkpoint(self,path)

    @classmethod
    def load_checkpoint(cls,path,ib=None,backend=None,device=None):
        from .io import load_checkpoint
        return load_checkpoint(path,ib=ib,backend=backend,device=device)

