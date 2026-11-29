"""Compressible 3D direct-noise integration on a Cartesian volume grid."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Callable
import json
import math
import numpy as np
from .config import CaseConfig3D
from .state import State3D,primitive
from .numerics import rhs,viscosity,selective_filter,diffusion_rate_factor


def _torch_valid(q,gamma):
    rho,_,p=primitive(q,gamma)
    return (rho>0).all() & (p>0).all() & q.isfinite().all()


def _torch_cfl_rate(q,config,sponge_max):
    rho,u,p=primitive(q,config.gamma)
    sound=(config.gamma*p/rho).sqrt()
    rate=sum(((u[i].abs()+sound)/h).max() for i,h in enumerate(config.spacing))
    if config.ns_flag:
        temperature=config.gamma*p/rho
        diffusion=(viscosity(temperature,config)/rho).max()*max(4/3,config.gamma/config.prandtl)
        factor=diffusion_rate_factor(config)
        rate+=factor*diffusion*sum(1/h**2 for h in config.spacing)
    return rate+sponge_max


class Solver3D:
    def __init__(self,state,ib=None):
        self.state=state
        self.config=state.config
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
            self._compiled_cfl=torch.compile(lambda q:_torch_cfl_rate(q,cfg,sponge_max),fullgraph=True)
        self._pml_stage_rhs=self._make_stage_operator(self.config)
        if self.config.dc_filter_enabled:
            from .adaptive_filter import adaptive_filter_axis
            cfg=self.config
            passes=(
                lambda q:adaptive_filter_axis(q,cfg.gamma,-1,"x" in cfg.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
                lambda q:adaptive_filter_axis(q,cfg.gamma,-2,"y" in cfg.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
                lambda q:adaptive_filter_axis(q,cfg.gamma,-3,"z" in cfg.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
            )
            if cfg.compile_rhs:
                import torch
                passes=tuple(torch.compile(run,fullgraph=True) for run in passes)
            def filter_stages(q):
                for run in passes:q=run(q)
                return q
            self._dc_filter=filter_stages

    @classmethod
    def initialize(cls,config=None,mesh=None,ib=None):
        config=config or CaseConfig3D()
        state=State3D.initialize(config)
        if mesh is not None and ib is not None:
            raise ValueError("Supply mesh or ib, not both")
        if mesh is not None:
            from .ib import ImmersedBoundary3D
            from .mesh import ib_reference_axes
            axes=ib_reference_axes(config,(state.x,state.y,state.z),mesh.vertices)
            ib=ImmersedBoundary3D(mesh,axes=axes,ns_flag=config.ns_flag)
        return cls(state,ib)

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
        return q

    def _rhs_coupled(self,q,aux):
        """One method-of-lines evaluation for the physical and PML states."""
        if aux is None:
            if self.pml_coefficients is not None:
                raise ValueError("An active nonlinear PML requires its auxiliary state")
            return self._rhs(q),None
        return self._pml_rhs(q,aux)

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
        return self._pml_stage_rhs(q,aux,out=out,stage=stage)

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

    def estimate_dt(self):
        c=self.config;s=self.state;b=s.backend
        if self._compiled_cfl is not None:
            rate=float(self._compiled_cfl(s.q))
        else:
            rho,u,p=primitive(s.q,c.gamma)
            if b.is_torch:
                sound=(c.gamma*p/rho).sqrt()
                rate=sum(float(((u[i].abs()+sound)/h).max()) for i,h in enumerate(c.spacing))
            else:
                sound=np.sqrt(c.gamma*p/rho)
                rate=sum(float(np.max((np.abs(u[i])+sound)/h)) for i,h in enumerate(c.spacing))
            if c.ns_flag:
                temp=c.gamma*p/rho
                max_diff=float((viscosity(temp,c)/rho).max())*max(4/3,c.gamma/c.prandtl)
                factor=diffusion_rate_factor(c)
                rate+=factor*max_diff*sum(1/h**2 for h in c.spacing)
            rate+=self._sponge_max
        if self.ib is not None and hasattr(self.ib,"maximum_wall_speed"):
            speed=self.ib.maximum_wall_speed(s.time)
            rate+=float(speed)/min(c.spacing)
        dt=c.cfl/rate
        return min(dt,c.dt_max) if c.dt_max is not None else dt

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

    def _project(self,q,dt,time):
        self._farfield(q)
        if self._dc_filter is not None:
            q=self._dc_filter(q)
            self._farfield(q)
        if self.ib is None:return q,{}
        diagnostic=self.ib.apply(q,dt,time)
        self._farfield(q)
        return q,diagnostic

    def project_initial_boundary(self,dt=None):
        """Establish the initial wall constraint explicitly; exclude startup load from history."""
        if self.ib is not None:
            self.last_ib=self.ib.apply(self.state.q,dt or self.estimate_dt(),self.state.time)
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
        protected=(dq,q0,aux0,getattr(self,'padded_q',None))
        from .pml_compact import aux_empty_like
        qs=torch.empty_like(q0)
        aux=None if aux0 is None else aux_empty_like(aux0)
        def evaluate(k,q,a):
            if fused:
                self._rhs_stage(q,a,dq,(k,aux0,aux,scalar_dt))
                return None
            value,da=self._rhs_coupled(q,a)
            dq.copy_(value)
            return da
        da=evaluate(1,q0,aux0)
        first_into(q0,dq,scalar_dt,qs)
        if da is not None:first_into(aux0,da,scalar_dt,aux)
        del da
        qs,d1=self._project(qs,dt,t+dt)
        qs=self._private_register(qs,protected)
        aux=self._farfield_aux(aux)
        self._validate_coupled(qs,aux)
        da=evaluate(2,qs,aux)
        second_inplace(q0,qs,dq,scalar_dt)
        if da is not None:second_inplace(aux0,aux,da,scalar_dt)
        del da
        qs,d2=self._project(qs,dt,t+.5*dt)
        qs=self._private_register(qs,protected)
        aux=self._farfield_aux(aux)
        self._validate_coupled(qs,aux)
        da=evaluate(3,qs,aux)
        third_inplace(q0,qs,dq,scalar_dt)
        if da is not None:third_inplace(aux0,aux,da,scalar_dt)
        del da
        aux=self._farfield_aux(aux)
        if filter_scale==1.0:
            qs=self._filter(qs)
        elif filter_scale>0.0:
            filtered=self._filter(qs)
            qs=blend(qs,filtered,scalar_scale)
            del filtered
        qs,d3=self._project(qs,dt,t+dt)
        self._validate_coupled(qs,aux)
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
        self._validate_coupled(q1,aux1)
        dq,da=self._rhs_coupled(q1,aux1)
        q2,aux2=second(q0,q1,dq,aux0,aux1,da,scalar_dt)
        del q1,aux1,dq,da
        q2,d2=self._project(q2,dt,t+.5*dt)
        aux2=self._farfield_aux(aux2)
        self._validate_coupled(q2,aux2)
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
        try:
            prepare=getattr(self.ib,'prepare_step',None)
            if callable(prepare):prepare(t,dt)
            if c.low_memory_rk:
                q3,aux3,d1,d2,d3=self._advance_low_memory(q0,aux0,dt,t,filter_scale)
            else:
                dq,da=self._rhs_coupled(q0,aux0)
                q1,d1=self._project(q0+dt*dq,dt,t+dt)
                aux1=None if aux0 is None else self._farfield_aux(aux0+dt*da)
                self._validate_coupled(q1,aux1)
                dq,da=self._rhs_coupled(q1,aux1)
                q2,d2=self._project(.75*q0+.25*(q1+dt*dq),dt,t+.5*dt)
                aux2=None if aux0 is None else self._farfield_aux(.75*aux0+.25*(aux1+dt*da))
                self._validate_coupled(q2,aux2)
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
        except Exception:
            s.q=q0
            s.pml_aux=aux0
            raise
        finally:
            scratch=getattr(self,'_rk_scalar_scratch',None)
            if c.low_memory_rk and s.backend.is_torch and scratch is not None:
                scratch.record_use(q0)
        s.q=q3;s.pml_aux=aux3;s.time+=dt;s.iteration+=1;self.last_dt=dt
        self.last_ib=dict(d3)
        for name in ("force","torque","work_rate","surface_work_rate","projection_dissipation_rate"):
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
        for _ in range(self.config.total_steps if steps is None else steps):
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

