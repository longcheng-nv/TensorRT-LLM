"""Torch distributed z-slab execution of the existing 3D fluid equations.

One process owns one contiguous volume slab.  Six q ghost planes cover the
nested radius-three viscous derivatives.  Communication consists of halos,
scalar diagnostics and compact probe arrays; the solver never gathers a full
volume.  The same SSPRK3, pressure-preserving IB hook and filters are used by
:class:`Solver3D`.  Distributed IB adapters must return global loads already.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
import json
import math
import numpy as np
import torch
import torch.distributed as dist
from ..backend import get_backend
from .config import CaseConfig3D
from .state import State3D,primitive
from .solver import Solver3D,_torch_valid
from .numerics import rhs,viscosity,diffusion_rate_factor
from .halo import SlabLayout,HaloWorkspace,exchange_halos,owned_physical_rim


@dataclass(frozen=True)
class _SlabConfig(CaseConfig3D):
    global_z_first: int = 0
    global_nz: int = 0
    global_z_periodic: bool = False
    global_spacing: tuple = (1.,1.,1.)
    @property
    def spacing(self):return self.global_spacing


@dataclass
class DistributedState3D(State3D):
    @property
    def shape(self):return tuple(self.q.shape[1:])


def _cartesian_layout(config, grid, rank, world, block, cuts, mapping, group):
    from functools import partial
    import os
    import socket
    from .brick_halo import BrickLayout, node_block_from_hosts, normalize_brick_rank_map

    shape = (config.nx, config.ny, config.nz)
    host = os.environ.get("PCC_ALLOCATED_HOST") or os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    # Every participant enters the same startup collective even when a peer
    # accidentally omits the map. Fail before sending incompatible halo shapes.
    error = None
    try:
        mapping = normalize_brick_rank_map(mapping, world)
        if cuts is not None:
            cuts = tuple(tuple(axis) for axis in cuts)
        block = block if isinstance(block, str) else tuple(block)
    except (TypeError, ValueError) as exc:
        error = str(exc)
        mapping, cuts, block = None, None, None
    use_physical = os.getenv("PCC_CARTESIAN_PHYSICAL_HOSTS")=="1"
    reference_faces=os.getenv("PCC_RHS_REFERENCE_FACES")
    certificate=(reference_faces,os.getenv("PCC_RHS_TRANSPORT"),os.getenv("PCC_RHS_PIPELINE_FACES"),os.getenv("PCC_RHS_REFERENCE_VERDICT")) if reference_faces in ("wan","all") else None
    dc_band = os.getenv("PCC_DC_FACE_SUMMARY") == "band"
    dc_prefetch = os.getenv("PCC_DC_FACE_PREFETCH")
    placement = (grid, block, cuts, mapping, use_physical, certificate, dc_band, dc_prefetch,
                 os.getenv("PCC_CFL_STAGE_VERDICT")=="1", os.getenv("PCC_FILTER_TRANSPORT"))
    record = (host, placement, error)
    records = [record]
    if world > 1:
        records = [None] * world
        dist.all_gather_object(records, record, group=group)
    for _, other, error in records:
        if error is not None:
            raise ValueError(error)
        if other != placement:
            raise ValueError("All Cartesian ranks must use the same process grid, node block, cuts and brick_rank_map")
    factory = BrickLayout
    if cuts is not None:
        from .brick_cuts import ExplicitBrickLayout
        factory = partial(ExplicitBrickLayout, cuts_xyz=cuts)
    if mapping is not None:
        factory = partial(factory, brick_rank_map=mapping)
    hosts = [r[0] for r in records]
    if block == "auto":
        block = node_block_from_hosts(shape, grid, config.periodic_axes, hosts, layout_factory=factory,
                                     allow_unequal=use_physical)
    if use_physical:
        from .rhs_host_groups import RhsHostGroups
        factory=partial(factory,physical_host_ids=RhsHostGroups.from_labels(hosts).nodes)
    layout = factory(shape, grid, rank, config.periodic_axes, block)
    if mapping is not None or use_physical:
        size = math.prod(layout.ranks_per_node_xyz)
        groups = [hosts[start:start + size] for start in range(0, world, size)]
        if any(len(set(chunk)) != 1 for chunk in groups) or (not use_physical and len(set(hosts)) != len(groups)):
            raise ValueError("brick_rank_map requires contiguous physical ranks per host matching ranks_per_node_xyz")
    return layout


class DistributedSolver3D(Solver3D):
    """Global configuration, owned ``state.q``, and collective solver methods.

    All ranks must call step/estimate_dt/diagnostics/sample_pressure in the same
    order.  Set the CUDA device before initialization; Gloo CPU tensors are also
    supported for reproducible small-grid verification.  Compilation remains
    opt-in and failures propagate.  A process group is not initialized here.
    """
    @classmethod
    def initialize(cls,config=None,*,process_group=None,ib=None,halo_width=6,z_bounds=None,
                   process_grid=None,ranks_per_node_xyz=(1,1,1),compress_inter_node=False,rhs_tile_depth=None,sparse_brick_dc=False,overlap_brick_rhs=False,pressure_gated_dc=False,reuse_cfl_halo=False,owned_pressure_dc=False,operator_rhs_halo=False,process_cuts_xyz=None,trim_rhs_tiles=False,brick_rank_map=None):
        config=config or CaseConfig3D(backend='torch')
        if config.backend!='torch':raise ValueError('DistributedSolver3D requires backend=torch')
        if process_group is not None and not dist.is_initialized():
            raise RuntimeError('Initialize torch.distributed before supplying a process group')
        if config.wall_refinement is not None:
            from .mesh import wall_config
            config=wall_config(config,getattr(ib,"points",None))
        rank=dist.get_rank(process_group) if dist.is_initialized() else 0
        world=dist.get_world_size(process_group) if dist.is_initialized() else 1
        if process_grid is not None:
            from .cartesian import CartesianSolver3D
            if math.prod(process_grid)!=world or z_bounds is not None or halo_width!=6:
                raise ValueError("Cartesian process grid must use all ranks with six-cell halos and no z-slab bounds")
            layout = _cartesian_layout(config, tuple(process_grid), rank, world, ranks_per_node_xyz,
                                       process_cuts_xyz, brick_rank_map, process_group)
            return CartesianSolver3D(config,layout,process_group,ib,compress_inter_node=compress_inter_node,rhs_tile_depth=rhs_tile_depth,sparse_brick_dc=sparse_brick_dc,overlap_brick_rhs=overlap_brick_rhs,pressure_gated_dc=pressure_gated_dc,reuse_cfl_halo=reuse_cfl_halo,owned_pressure_dc=owned_pressure_dc,operator_rhs_halo=operator_rhs_halo,trim_rhs_tiles=trim_rhs_tiles)
        if compress_inter_node or rhs_tile_depth is not None or sparse_brick_dc or overlap_brick_rhs or pressure_gated_dc or reuse_cfl_halo or owned_pressure_dc or operator_rhs_halo or process_cuts_xyz is not None or trim_rhs_tiles or brick_rank_map is not None:
            raise ValueError("Halo compression and RHS tiling require an explicit Cartesian grid")
        if isinstance(ranks_per_node_xyz, str) and ranks_per_node_xyz == "auto":
            raise ValueError("Automatic node selection requires a Cartesian process grid")
        # z_bounds (optional): an explicit, execution-only z decomposition (same on every rank).
        layout=SlabLayout(config.nz,config.ny,config.nx,rank,world,halo_width,config.device,
                          None if z_bounds is None else tuple(z_bounds))
        return cls(config,layout,process_group=process_group,ib=ib)

    def __init__(self,config,layout,*,process_group=None,ib=None):
        if getattr(config,'body_force',None) is not None:
            raise NotImplementedError('body_force is supported by the serial Solver3D only (not yet the z slabs)')
        if getattr(config,'viscous_bounds',None) is not None:
            raise NotImplementedError('viscous_bounds is supported by the serial Solver3D only (not yet the z slabs)')
        from .mesh import cfl_spacings,is_wall_mesh
        self._cfl_spacing=cfl_spacings(config)
        self._wall_mesh=is_wall_mesh(config.mesh)
        if config.channel_wall_planes is not None:
            raise NotImplementedError("two-sided channel flux closure currently requires a single-volume solver")
        if config.wall_refinement and json.loads(config.wall_refinement).get("regrid_every",0):
            raise NotImplementedError("online repartitioning of a moving wall grid is available on the single-volume solver")
        self.config=self.global_config=config;self.layout=layout
        self.rank=layout.rank;self.world_size=layout.world_size;self.device=config.device
        self.process_group=process_group;self.ib=ib
        b=get_backend('torch',config.device)
        if config.mesh is not None:
            from .mesh import physical_axes
            axes=physical_axes(config)
        else:
            origin=config.origin or (-config.length_x/2,-config.length_y/2,-config.length_z/2)
            axes=tuple(o+(np.arange(n)+.5)*h for o,n,h in zip(
                origin,(config.nx,config.ny,config.nz),config.spacing))
        self.global_axes=axes
        reference=np.array([1.,*config.velocity,1/(config.gamma*(config.gamma-1))+
                            .5*sum(u*u for u in config.velocity)])
        self.reference=b.asarray(reference).reshape(5,1,1,1)
        q=self.reference.expand(layout.owned_shape).clone()
        self.state=DistributedState3D(config,b,q,axes[0],axes[1],axes[2][layout.z_start:layout.z_stop])
        values=asdict(config);values.update(nz=layout.local_nz+2*layout.halo_width,
            length_z=(layout.local_nz+2*layout.halo_width)*config.spacing[2],
            periodic_axes=tuple(dict.fromkeys((*config.periodic_axes,'z'))))
        self.local_config=_SlabConfig(**values,global_z_first=layout.z_start-layout.halo_width,
            global_nz=config.nz,global_z_periodic='z' in config.periodic_axes,
            global_spacing=config.spacing)
        self.padded_q=q.new_empty(layout.padded_shape)
        if config.mesh is not None:
            # Stretched mesh: global and slab-local metric tensors exist before any compiled trace.
            from .mesh import prepare_mesh_metrics
            prepare_mesh_metrics(config,q);prepare_mesh_metrics(self.local_config,q)
        self._halo_workspace=HaloWorkspace(q,layout,out=self.padded_q)
        self._overlap_filter_regions=None
        self._filtered_reference_xy=None
        self._filtered_reference_key=None
        self.sponge=self._local_sponge()
        sponge_owned=self.sponge[layout.owned_slice] if config.boundary_condition=='sponge' else self.sponge
        self._sponge_max=float(self._reduce(sponge_owned.max(),dist.ReduceOp.MAX))
        self.pml_coefficients=None
        from .pml import pml_enabled,PMLCoefficients
        if pml_enabled(config):
            g=layout.halo_width
            self.pml_coefficients=PMLCoefficients.build(config,b,
                z_start=layout.z_start-g,z_stop=layout.z_stop+g)
            self.pml_coefficients.auxiliary_z_halo=self._auxiliary_z_halo
            if config.compact_pml_aux:
                from .pml_compact import CompactPMLAux
                self.state.pml_aux=CompactPMLAux.zeros(config,layout.owned_shape,z_start=layout.z_start,like=q)
            else:self.state.pml_aux=b.zeros((3,5)+self.state.shape)
            self._sponge_max=float(self._reduce(q.new_tensor(self.pml_coefficients.source_rate),dist.ReduceOp.MAX))
        self.last_ib={};self.last_dt=0.;self.history=[]
        self.initial_integrals=self._integrals()
        cfg=self.local_config
        self._local_rhs=lambda q:rhs(q,cfg,self.sponge,self.reference)
        from .numerics_gpu import filter_axis
        filters=(
            lambda q:filter_axis(q,cfg.filter_sigma,-1,'x' in cfg.periodic_axes),
            lambda q:filter_axis(q,cfg.filter_sigma,-2,'y' in cfg.periodic_axes),
            lambda q:filter_axis(q,cfg.filter_sigma,-3,True),
        )
        if self._wall_mesh:
            from .mesh import wall_filter_pass
            filters=tuple(wall_filter_pass(cfg,j,op,q) for j,op in enumerate(filters))
        self._local_valid=lambda q:_torch_valid(q,config.gamma)
        self._local_cfl=self._cfl_components
        self._aux_finite=None
        if config.compile_rhs:
            from .numerics_gpu import make_compiled_rhs
            if config.ns_flag and config.viscous_scheme=='direct_laplacian':
                from .viscous_gpu import make_compiled_direct_rhs
                self._local_rhs=make_compiled_direct_rhs(cfg,self.sponge,self.reference)
            else:self._local_rhs=make_compiled_rhs(cfg,self.sponge,self.reference)
            if self._wall_mesh:
                from .mesh import compile_wall_passes
                filters=compile_wall_passes(filters,cfg)
            else:
                filters=tuple(torch.compile(f,fullgraph=True) for f in filters)
            self._local_valid=torch.compile(self._local_valid,fullgraph=True)
            self._local_cfl=torch.compile(self._local_cfl,fullgraph=True)
            # Same predicate as the eager check, fused into one pass over the auxiliary storage.
            self._aux_finite=torch.compile(lambda data:data.isfinite().all(),fullgraph=True)
        self._filter_passes=filters
        self._rhs=self._rhs_owned;self._filter=self._filter_owned
        self._pml_rhs=None
        if self.pml_coefficients is not None:
            from .pml import pml_rhs,make_compiled_pml_rhs
            coeff=self.pml_coefficients
            self._pml_rhs=(make_compiled_pml_rhs(cfg,coeff,owned_slice=layout.owned_slice)
                if config.compile_rhs else
                lambda padded,aux:pml_rhs(padded,aux,cfg,coeff,owned_slice=layout.owned_slice))
        self._pml_stage_rhs=self._make_stage_operator(cfg,owned_slice=layout.owned_slice)
        self._dc_filter=None
        if config.dc_filter_enabled:
            if not self._wall_mesh and getattr(config,'dc_filter_backend','torch')=='cute_dsl' and not set(config.periodic_axes)&{'y','z'}:
                # In-place sensor-gated CuTe passes directly on the owned stage register: x and y
                # need no halo; the z pass reads 3 exchanged face planes per side (its reach), so no
                # padded copy or owned extraction is made. Owned results equal the padded passes.
                self._dc_passes=None;self._dc_filter=self._dc_owned_cute
            else:
                from .adaptive_filter import adaptive_filter_axis
                dc=(
                    lambda q:adaptive_filter_axis(q,cfg.gamma,-1,'x' in config.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
                    lambda q:adaptive_filter_axis(q,cfg.gamma,-2,'y' in config.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale),
                    lambda q:adaptive_filter_axis(q,cfg.gamma,-3,'z' in config.periodic_axes,cfg.dc_filter_threshold,cfg.dc_filter_scale,
                        index_offset=cfg.global_z_first,global_length=config.nz),
                )
                if self._wall_mesh:
                    dc=tuple(wall_filter_pass(cfg,j,op,q) for j,op in enumerate(dc))
                if config.compile_rhs:
                    dc=(compile_wall_passes(dc,cfg) if self._wall_mesh else
                        tuple(torch.compile(f,fullgraph=True) for f in dc))
                self._dc_passes=dc;self._dc_filter=self._dc_owned

    def _rare_division_raised(self):
        """Collective: did any rank's fast X division meet a rare numerator this step? (flag cleared)"""
        from . import energy_cute
        flag=energy_cute.rare_flag(self.state.q.device)
        raised=self._reduce(flag[:1].to(torch.float64),dist.ReduceOp.MAX)
        flag.zero_()
        return bool(float(raised)>0)

    def _reduce(self,value,operation):
        value=value.clone()
        if self.world_size>1:dist.all_reduce(value,op=operation,group=self.process_group)
        return value

    def _auxiliary_z_halo(self, view):
        """Exchange the two z halos of one oblique-PML strip on a periodic tangent."""
        from dataclasses import replace
        strip = replace(self.layout, nx=view.shape[-1], ny=view.shape[-2])
        return exchange_halos(view.contiguous(), strip, periodic=True, group=self.process_group)

    def _local_sponge(self):
        c=self.config;l=self.layout;g=l.halo_width
        if c.boundary_condition!='sponge':
            return self.state.q.new_zeros((1,1,1))
        sigma=np.zeros((l.local_nz+2*g,c.ny,c.nx))
        for i,(n,name) in enumerate(zip((c.nx,c.ny,c.nz),('x','y','z'))):
            if name in c.periodic_axes or not c.sponge_cells:continue
            if 2*c.sponge_cells>=n:raise ValueError('Sponge must leave a nonempty physical interior')
            index=np.arange(n) if i!=2 else np.arange(l.z_start-g,l.z_stop+g)
            distance=np.minimum(index,n-1-index)
            profile=c.sponge_strength*np.maximum(0.,1-distance/c.sponge_cells)**4
            shape=[1,1,1];shape[2-i]=len(index)
            sigma+=profile.reshape(shape)
        return self.state.backend.asarray(sigma)

    def refresh_halos(self,q=None):
        """Collectively refresh and return local padded q; owned state is unchanged.

        The returned workspace is overwritten by the next operator/refresh.
        Diagnostics or frame capture must consume it before advancing the solver.
        A custom consumer that switches CUDA streams must enqueue its reads and
        call ``_halo_workspace.record_output_use()`` before the next refresh.
        """
        timer=getattr(self,'section_timer',None)
        if timer is not None:timer.push('halo')
        try:
            return exchange_halos(self.state.q if q is None else q,self.layout,
                periodic='z' in self.config.periodic_axes,reference=self.reference,
                group=self.process_group,out=self.padded_q,workspace=self._halo_workspace)
        finally:
            if timer is not None:timer.pop()

    def _rhs_owned(self,q):
        out=self._local_rhs(self.refresh_halos(q))
        owned=out[:,self.layout.owned_slice].contiguous()
        self._halo_workspace.record_output_use()
        target=getattr(self,'_sponge_incident_reference',None)
        if target is not None and self.config.boundary_condition=='sponge':
            owned.add_(self.sponge[self.layout.owned_slice]*(target-self.reference))
        return owned

    def _rhs_coupled(self,q,aux):
        if self._pml_rhs is not None:
            shape_ok=aux is not None and tuple(aux.shape)==(3,*q.shape)
            valid=self._reduce(q.new_tensor(int(shape_ok),dtype=torch.int32),dist.ReduceOp.MIN)
            if not bool(valid):raise ValueError('Distributed nonlinear-PML RHS requires all owned auxiliary fields on every rank')
        elif aux is None:return self._rhs(q),None
        if self._pml_rhs is None:raise ValueError('PML auxiliary state has no matching nonlinear-PML operator')
        dq,da=self._pml_rhs(self.refresh_halos(q),aux)
        dq,da=dq.contiguous(),da.contiguous()
        self._halo_workspace.record_output_use()
        return dq,da

    def _rhs_stage(self,q,aux,out,stage):
        """Halo-refreshed fused PML stage: owned RHS into ``out``, aux register updated."""
        shape_ok=aux is not None and tuple(aux.shape)==(3,*q.shape)
        # The shapes are static: the collective check (an all_reduce plus a host sync) runs once per
        # (q, aux) shape pair; a changed shape repeats it.
        key=(tuple(q.shape),None if aux is None else tuple(aux.shape))
        if not (shape_ok and getattr(self,'_rhs_stage_shapes_ok',None)==key):
            valid=self._reduce(q.new_tensor(int(shape_ok),dtype=torch.int32),dist.ReduceOp.MIN)
            if not bool(valid):raise ValueError('Distributed nonlinear-PML RHS requires all owned auxiliary fields on every rank')
            self._rhs_stage_shapes_ok=key
        result=self._pml_stage_rhs(self.refresh_halos(q),aux,out=out,stage=stage)
        self._halo_workspace.record_output_use()
        return result

    def _filter_owned(self,q):
        if not self.config.filter_sigma:return q
        if not self._wall_mesh and getattr(self.config,'filter_backend','torch')=='cute_dsl':return self._filter_owned_cute(q)
        # Every rank must take the same filter path (they exchange different halo contents), so
        # the choice depends on the smallest slab of the whole decomposition, not on this rank's.
        if not self._wall_mesh and self.config.overlap_halo and self.layout.min_local_nz>2*self.layout.halo_width:
            return self._filter_owned_overlap(q)
        padded=self.refresh_halos(q)
        for run in self._filter_passes:padded=run(padded)
        owned=padded[:,self.layout.owned_slice].contiguous()
        self._halo_workspace.record_output_use()
        return owned

    def _filter_owned_cute(self,q):
        """The padded path's Fz(Fy(Fx(.))) in one CuTe kernel: a 3-plane raw face exchange (the
        filter reaches +-3 planes; reference planes at a physical face, as refresh_halos) replaces
        the 6-plane refresh, its padded copy and the owned extraction."""
        from .filter_cute import filter_owned_cute
        from .halo import exchange_face_planes
        l=self.layout;g=3;shape=(5,g,l.ny,l.nx)
        buffers=getattr(self,'_filter_face_buffers',None)
        if buffers is None or tuple(buffers[0].shape)!=shape or buffers[0].device!=q.device:
            buffers=self._filter_face_buffers=(q.new_empty(shape),q.new_empty(shape))
        periodic=self.config.periodic_axes
        lower,upper=exchange_face_planes(q,l,g,periodic='z' in periodic,reference=self.reference,
            group=self.process_group,lower=buffers[0],upper=buffers[1])
        return filter_owned_cute(q.contiguous(),lower,upper,self.config.filter_sigma,
            periodic_x='x' in periodic,periodic_y='y' in periodic)

    def _filter_owned_overlap(self,q):
        """Same Fx,Fy,Fz; hide pending z halo behind the independent Fz interior.

        X/Y commute with neighbour exchange because they never read z. At a
        physical face the external reference must undergo those same X/Y
        passes too, including their floating-point rounding and frozen rims.
        """
        if self._overlap_filter_regions is None:
            from .filter_overlap import make_z_filter_regions
            self._overlap_filter_regions=make_z_filter_regions(self.layout,
                self.config.filter_sigma,compiled=self.config.compile_rhs)
        xy=self._filter_passes[1](self._filter_passes[0](q)).contiguous()
        reference=self.reference
        physical='z' not in self.config.periodic_axes and self.rank in (0,self.world_size-1)
        if physical:
            try:key=(id(reference),reference._version)
            except RuntimeError:key=None  # inference tensors have no version counter
            if key is None or self._filtered_reference_key!=key:
                plane=reference.expand(5,1,self.layout.ny,self.layout.nx).contiguous()
                self._filtered_reference_xy=self._filter_passes[1](self._filter_passes[0](plane))
                self._filtered_reference_key=key
            reference=self._filtered_reference_xy
        interior,lower,upper=self._overlap_filter_regions
        result=torch.empty_like(xy)
        # The context drains both posted rounds if local compiled work fails.
        with self._halo_workspace.begin(xy,periodic='z' in self.config.periodic_axes,
                reference=reference,group=self.process_group) as pending:
            interior(xy,result)
            padded=pending.finish()
            lower(padded,result)
            upper(padded,result)
        return result

    @property
    def halo_workspace_metadata(self):
        owned=self.state.q.numel()*self.state.q.element_size()
        ref=self._filtered_reference_xy
        overlap=not self._wall_mesh and self.config.overlap_halo and self.layout.min_local_nz>2*self.layout.halo_width
        return {'staging_nbytes':self._halo_workspace.staging_nbytes,
                'padded_output_nbytes':self._halo_workspace.output_nbytes,
                'overlap_background_filter_active':overlap,
                'overlap_xy_owned_nbytes':owned if overlap else 0,
                'overlap_result_owned_nbytes':owned if overlap else 0,
                'filtered_reference_xy_nbytes':0 if ref is None else ref.numel()*ref.element_size(),
                'scope':'Persistent halos plus named filter outputs; eager/compiled kernel temporaries remain separate.'}

    def _dc_pressure(self,q):
        """PCC_DC_SPARSE=2: the (nz, ny, nx) pressure scratch shared by the sparse x -> y -> z passes, else None."""
        from .dc_filter_cute import sparse_pressure_enabled
        if not sparse_pressure_enabled():return None
        shape=tuple(q.shape[1:])
        scratch=getattr(self,'_dc_pressure_scratch',None)
        if scratch is None or tuple(scratch.shape)!=shape or scratch.device!=q.device:
            scratch=self._dc_pressure_scratch=q.new_empty(shape)
        return scratch

    def _dc_owned_cute(self,q):
        """Adaptive DC filter x -> y -> z passes in place on the owned register (CuTe DSL)."""
        from .dc_filter_cute import adaptive_filter_axis_inplace,adaptive_filter_z_halo_inplace
        from .halo import exchange_face_planes
        from .nvtx import nvtx_range
        c=self.local_config;l=self.layout;g=3;pressure=self._dc_pressure(q)
        with nvtx_range('fluid:dc_x'):
            adaptive_filter_axis_inplace(q,c.gamma,-1,'x' in self.config.periodic_axes,c.dc_filter_threshold,c.dc_filter_scale,
                pressure=pressure)
        with nvtx_range('fluid:dc_y'):
            adaptive_filter_axis_inplace(q,c.gamma,-2,False,c.dc_filter_threshold,c.dc_filter_scale,pressure=pressure)
        buffers=getattr(self,'_dc_face_buffers',None)
        shape=(5,g,l.ny,l.nx)
        if buffers is None or tuple(buffers[0].shape)!=shape or buffers[0].device!=q.device:
            buffers=self._dc_face_buffers=(q.new_empty(shape),q.new_empty(shape))
        lower,upper=exchange_face_planes(q,l,g,periodic=False,reference=self.reference,
            group=self.process_group,lower=buffers[0],upper=buffers[1])
        with nvtx_range('fluid:dc_z'):
            adaptive_filter_z_halo_inplace(q,lower,upper,c.gamma,c.dc_filter_threshold,c.dc_filter_scale,
                index_offset=l.z_start-g,global_length=self.config.nz,pressure=pressure)
        return q

    def _dc_split_buffers(self,q):
        l=self.layout;key=(tuple(q.shape),q.device)
        buffers=getattr(self,'_dc_split',None)
        if buffers is None or buffers[0]!=key:
            face=(5,3,l.ny,l.nx);band=(5,6,l.ny,l.nx)
            placeholder=self.reference.expand(face).contiguous()   # finite stand-in faces
            buffers=self._dc_split=(key,q.new_empty(face),q.new_empty(face),q.new_empty(band),q.new_empty(band),
                                   placeholder,placeholder.clone())
        return buffers[1:]

    def _dc_owned_cute_begin(self,q):
        """_dc_owned_cute up to the face planes, without waiting for them: x and y passes, the six
        original (post x/y) planes at each slab face saved, the 3-plane face exchange posted (its
        sends copy the same post x/y planes), and the z pass with stand-in faces, which is exact on
        planes [3, n-3) (a plane reaches +-3). _dc_owned_cute_finish redoes the three planes at
        each face from the saved planes and the received faces: the same kernel on the same
        values, so the result equals _dc_owned_cute bit for bit."""
        from .dc_filter_cute import adaptive_filter_axis_inplace,adaptive_filter_z_halo_inplace
        from .halo import begin_face_planes
        from .nvtx import nvtx_range
        c=self.local_config;l=self.layout;g=3;pressure=self._dc_pressure(q)
        with nvtx_range('fluid:dc_x'):
            adaptive_filter_axis_inplace(q,c.gamma,-1,'x' in self.config.periodic_axes,c.dc_filter_threshold,c.dc_filter_scale,
                pressure=pressure)
        with nvtx_range('fluid:dc_y'):
            adaptive_filter_axis_inplace(q,c.gamma,-2,False,c.dc_filter_threshold,c.dc_filter_scale,pressure=pressure)
        lower,upper,band_lo,band_hi,stand_lo,stand_hi=self._dc_split_buffers(q)
        n=l.local_nz
        band_lo.copy_(q[:,:6]);band_hi.copy_(q[:,n-6:])
        pending=begin_face_planes(q,l,g,periodic=False,reference=self.reference,group=self.process_group,
                                  lower=lower,upper=upper)
        with nvtx_range('fluid:dc_z'):
            adaptive_filter_z_halo_inplace(q,stand_lo,stand_hi,c.gamma,c.dc_filter_threshold,c.dc_filter_scale,
                index_offset=l.z_start-g,global_length=self.config.nz,pressure=pressure)
        return pending,band_lo,band_hi

    def _dc_owned_cute_finish(self,q,state):
        from .dc_filter_cute import adaptive_filter_z_halo_inplace
        from .nvtx import nvtx_range
        pending,band_lo,band_hi=state
        c=self.local_config;l=self.layout;g=3;n=l.local_nz
        lower,upper=pending.finish()
        _,_,_,_,stand_lo,stand_hi=self._dc_split_buffers(q)
        with nvtx_range('fluid:dc_z_faces'):
            # [lower | original planes 0..5 | stand-in]: planes 0..2 exact
            adaptive_filter_z_halo_inplace(band_lo,lower,stand_hi,c.gamma,c.dc_filter_threshold,c.dc_filter_scale,
                index_offset=l.z_start-g,global_length=self.config.nz)
            # [stand-in | original planes n-6..n-1 | upper]: planes n-3..n-1 exact
            adaptive_filter_z_halo_inplace(band_hi,stand_lo,upper,c.gamma,c.dc_filter_threshold,c.dc_filter_scale,
                index_offset=l.z_start+n-6-g,global_length=self.config.nz)
            q[:,:3]=band_lo[:,:3]
            q[:,n-3:]=band_hi[:,3:]
        return q

    def _ib_dc_overlap_active(self):
        return (bool(getattr(self,'ib_dc_overlap',False)) and self.ib is not None
                and self._dc_filter==self._dc_owned_cute and self.layout.local_nz>=6
                and hasattr(self.ib,'support_clear_of_faces'))

    def _project(self,q,dt,time):
        """With ib_dc_overlap: F, DC (x, y, interior z), IB, DC face planes, F instead of
        F, DC, F, IB, F. A rank whose support reaches its three face planes or the x/y rims
        finishes the DC first. Otherwise the IB, the face planes and the rim reset touch disjoint
        cells, so the state is the same bit for bit while the IB root no longer waits for its
        neighbours' DC faces before projecting."""
        if not self._ib_dc_overlap_active() or getattr(self,'incident',None) is not None:
            return super()._project(q,dt,time)
        self._farfield(q)
        state=[self._dc_owned_cute_begin(q)]
        def finish():
            if state[0] is not None:
                pending,state[0]=state[0],None
                self._dc_owned_cute_finish(q,pending)
        # The IB calls this (local, non-collective) right before it reads support cells of the
        # current pose, if that support is not clear of the face planes / rims.
        self.ib._support_read_hook=(finish,self.layout,tuple(self.config.periodic_axes))
        timer=getattr(self,'section_timer',None)
        if timer is not None:
            self.ib._section_timer=timer;timer.push('ib_local')
        try:
            diagnostic=self.ib.apply(q,dt,time)
        finally:
            if timer is not None:timer.pop()
            self.ib._support_read_hook=None
            finish()   # every rank posted the exchange, so waiting cannot strand a peer
        self._farfield(q)
        return q,diagnostic

    def _dc_owned(self,q):
        padded=self.refresh_halos(q)
        for run in self._dc_passes:padded=run(padded)
        owned=padded[:,self.layout.owned_slice].contiguous()
        self._halo_workspace.record_output_use()
        return owned

    def set_incident_field(self,incident):
        if self.pml_coefficients is None:
            if incident is not None:
                if not hasattr(self,'_sponge_incident_reference'):
                    self._sponge_incident_reference=self.reference.expand_as(self.state.q).clone()
            elif hasattr(self,'_sponge_incident_reference'):
                del self._sponge_incident_reference
        super().set_incident_field(incident)

    def _farfield(self,q):
        value=getattr(self,'_sponge_incident_reference',self.reference)
        owned_physical_rim(q,self.layout,self.config.periodic_axes,value=value)
        self._incident_pml_rim(q)
        return q

    def _farfield_aux(self,aux):
        from .pml_compact import is_compact
        if aux is not None and is_compact(aux):return aux.zero_physical_rim(self.config.periodic_axes)
        return None if aux is None else owned_physical_rim(aux,self.layout,self.config.periodic_axes)

    def _validate_coupled(self,q,aux):
        wall=getattr(self,'ib',None)
        pending=getattr(wall,'_pending_stage_verdict',None) is not None
        proof=getattr(wall,'_flow_proof',None) if pending else None
        certificate=proof.result(q) if proof is not None else None
        if certificate is None:
            owner = getattr(self, "_validated_owner", None)
            valid = self._local_valid(q) if owner is None else owner.local(q, self._local_valid)
        else:
            valid = certificate
        aux_valid=(aux is not None)==(self.pml_coefficients is not None)
        if aux is not None:
            from .pml_compact import aux_isfinite_all
            check=getattr(self,'_stage_aux_check',None)
            finite=check.take(aux) if check is not None else None
            if finite is None:finite=aux_isfinite_all(aux,getattr(self,'_aux_finite',None))
            aux_valid=aux_valid&(tuple(aux.shape)==(3,*q.shape))&finite
        valid=valid&aux_valid
        face_check = getattr(self, "_reference_verdict", None)
        batch=getattr(self,'_consecutive_cfl',None)
        cfl=batch.local(self,q) if batch is not None else None
        following=[]
        if pending:
            ahead = getattr(wall, "_rhs_lookahead", None)
            if (getattr(ahead, "during_validation", False) and getattr(wall,"_stage_loads",None) is None
                    and wall._mixed_collective is None and wall._pending_stage_verdict[3] is None
                    and (wall.stage_scalar_observer is None or getattr(wall.stage_scalar_observer,"reads_only_stage_scalars",False))):
                try:
                    ok=wall.finish_stage_validation(valid,provisional=certificate is not None,
                                                    kickoff=lambda:ahead.after_projection(q))
                except BaseException:
                    ahead.clear()
                    raise
                if not ok:
                    ahead.clear()
            elif cfl is not None and wall._stage_loads is None and wall._mixed_collective is None:
                ok=wall.finish_stage_validation(valid,provisional=certificate is not None,
                                                following_cfl=(cfl,following))
            elif face_check is not None and wall._stage_loads is None and wall._mixed_collective is None:
                ok=wall.finish_stage_validation(valid,provisional=certificate is not None,reference_faces=(face_check,q))
            else:
                ok=wall.finish_stage_validation(valid,provisional=certificate is not None)
            if not ok and wall._retry_flow_verdict:
                # The conservative bounds only prove admissibility. A weak
                # certificate or a repaired pre-wall cell is decided exactly
                # on the final post-rim flow using the original global check.
                if proof is not None:
                    proof.fallbacks+=1
                exact=(self._local_valid(q)&aux_valid).to(dtype=torch.int32)
                ok=bool(self._reduce(exact,dist.ReduceOp.MIN))
        elif cfl is not None:
            packet=torch.cat((valid.logical_not().to(cfl.dtype).reshape(1),cfl))
            reduced=self._reduce(packet,dist.ReduceOp.MAX)
            ok=not bool(reduced[0])
            following.append(reduced[1:])
        elif face_check is not None:
            mask = face_check.control_mask(q, maximum=False)
            packet = torch.cat((valid.reshape(1).int(), mask))
            verdict = self._reduce(packet,dist.ReduceOp.MIN).tolist()
            ok = bool(verdict[0])
            if ok:
                face_check.remember(q,verdict[1:])
        else:
            ok=bool(self._reduce(valid.to(dtype=torch.int32),dist.ReduceOp.MIN))
        if not ok:
            raise FloatingPointError('Distributed conservative/PML state is invalid; no rank advanced')
        if following:batch.remember(self,q,following[0])

    def _validate(self,q):
        valid=self._local_valid(q).to(dtype=torch.int32)
        if not bool(self._reduce(valid,dist.ReduceOp.MIN)):
            raise FloatingPointError('Distributed state has nonpositive/nonfinite density or pressure; no rank advanced')

    def _cfl_components(self,q):
        c=self.config;rho,u,p=primitive(q,c.gamma);sound=(c.gamma*p/rho).sqrt()
        terms=[((u[i].abs()+sound)/h).max() for i,h in enumerate(self._cfl_spacing)]
        terms.append((viscosity(c.gamma*p/rho,c)/rho).max() if c.ns_flag else rho.new_zeros(()))
        return torch.stack(terms)

    def estimate_dt(self):
        c=self.config
        rates=self._reduce(self._local_cfl(self.state.q),dist.ReduceOp.MAX)
        rate=float(rates[:3].sum())+self._sponge_max
        if c.ns_flag:
            factor=diffusion_rate_factor(c)
            diffusivity=float(rates[3])
            if getattr(c,'les_model','none')!='none':
                # LES: (mu + mu_t) / rho from the velocity gradient on fresh halos (collective), owned planes only,
                # re-evaluated every les_dt_interval steps (every rank has the same iteration: lockstep collectives).
                cached=getattr(self,'_les_dt_cache',None)
                if cached is None or abs(self.state.iteration-cached[0])>=int(getattr(c,'les_dt_interval',1)):
                    from .sgs import effective_diffusivity
                    padded=self.refresh_halos()
                    local=effective_diffusivity(padded,self.local_config)[self.layout.owned_slice].max()
                    cached=(self.state.iteration,float(self._reduce(local.reshape(1),dist.ReduceOp.MAX)))
                    self._les_dt_cache=cached
                diffusivity=max(diffusivity,cached[1])
            rate+=factor*diffusivity*max(4/3,c.gamma/c.prandtl)*sum(1/h**2 for h in self._cfl_spacing)
        if self.ib is not None and hasattr(self.ib,'maximum_wall_speed'):
            speed=torch.tensor(float(self.ib.maximum_wall_speed(self.state.time)),device=self.state.q.device,dtype=torch.float64)
            rate+=float(self._reduce(speed,dist.ReduceOp.MAX))/min(self._cfl_spacing)
        dt=c.cfl/rate
        return min(dt,c.dt_max) if c.dt_max is not None else dt

    def _integrals(self):
        if self.config.mesh is not None:
            from .mesh import weighted_sums
            sums=self._reduce(weighted_sums(self.state.q,self.config,self.layout.z_start),dist.ReduceOp.SUM)
            return sums.detach().cpu().numpy()
        sums=self._reduce(self.state.q.sum(dim=(1,2,3)),dist.ReduceOp.SUM)
        return sums.detach().cpu().numpy()*math.prod(self.config.spacing)

    def diagnostics(self):
        s=self.state;c=self.config;rho,_,p=primitive(s.q,c.gamma)
        minima=self._reduce(torch.stack((rho.min(),p.min())),dist.ReduceOp.MIN)
        maxima=self._reduce(torch.stack((p.max(),(p-1/c.gamma).abs().max())),dist.ReduceOp.MAX)
        integrals=self._integrals()
        result={'iteration':s.iteration,'time':s.time,'dt':self.last_dt,
            'density_min':float(minima[0]),'pressure_min':float(minima[1]),'pressure_max':float(maxima[0]),
            'mass':float(integrals[0]),'momentum':integrals[1:4].tolist(),'total_energy':float(integrals[4]),
            'mass_relative_drift':float((integrals[0]-self.initial_integrals[0])/self.initial_integrals[0]),
            'pressure_perturbation_linf':float(maxima[1]),'ib':self.last_ib}
        if self.pml_coefficients is not None:
            from .pml_compact import aux_abs_max
            from .pml import transported_axes
            maximum=self._reduce(aux_abs_max(s.pml_aux),dist.ReduceOp.MAX)
            result['pml']={**self.pml_coefficients.metadata,
                'auxiliary_maximum_absolute_value':float(maximum),
                'auxiliary_halo_exchange':self.world_size>1 and 2 in transported_axes(self.config)}
        return result

    def sample_pressure(self,points,perturbation=True):
        """Collective trilinear probes, each owned by its lower z cell's rank."""
        points=np.asarray(points,dtype=float)
        if points.ndim==1:points=points[None,:]
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError('Probe points must be a finite (N,3) array')
        indices=[];fractions=[]
        for j,a in enumerate(self.global_axes):
            if self.config.mesh is not None:
                if (points[:,j]<a[0]).any() or (points[:,j]>a[-1]).any():raise ValueError('Pressure probe lies outside grid cell centres')
                from .mesh import fractional_index
                f=fractional_index(a,points[:,j])
            else:f=(points[:,j]-a[0])/self.config.spacing[j]
            if (f<0).any() or (f>len(a)-1).any():raise ValueError('Pressure probe lies outside grid cell centres')
            idx=np.minimum(np.floor(f).astype(int),len(a)-2);indices.append(idx);fractions.append(f-idx)
        l=self.layout;selected=(indices[2]>=l.z_start)&(indices[2]<l.z_stop)
        p=primitive(self.refresh_halos(),self.config.gamma)[2]
        values=p.new_zeros(len(points))
        if selected.any():
            target=torch.as_tensor(np.flatnonzero(selected),device=p.device)
            for dz in (0,1):
                for dy in (0,1):
                    for dx in (0,1):
                        idxs=(indices[2][selected]-l.z_start+l.halo_width+dz,
                              indices[1][selected]+dy,indices[0][selected]+dx)
                        idxs=tuple(torch.as_tensor(i,device=p.device) for i in idxs)
                        weight=np.prod([fractions[i][selected] if bit else 1-fractions[i][selected]
                                        for i,bit in enumerate((dx,dy,dz))],axis=0)
                        values[target]+=torch.as_tensor(weight,device=p.device)*p[idxs]
        values=self._reduce(values,dist.ReduceOp.SUM).detach().cpu().numpy()
        return values-1/self.config.gamma if perturbation else values

    def save_checkpoint(self,path):
        raise NotImplementedError('Use the distributed harness per-rank checkpoint manifest; full-volume checkpoints are forbidden')

    @classmethod
    def load_checkpoint(cls,*args,**kwargs):
        raise NotImplementedError('Use the distributed harness to load rank-owned checkpoint shards')


__all__=['DistributedSolver3D','DistributedState3D','SlabLayout']
