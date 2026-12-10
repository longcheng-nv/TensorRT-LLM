"""One-process-per-GPU 3D case, benchmark, sliced animation and report harness."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .config import CaseConfig3D
from .harness import _provenance, _validate_setup, write_json
from .nvtx import ENABLED as nvtx_enabled, profile_window


def _config(values, device):
    return CaseConfig3D.from_dict(values,backend='torch',device=device)


def _root_gpu_options(spec):
    """Expose existing exact-solver resource choices without changing defaults."""
    options = {}
    for name, default, minimum in (
        ('dense_limit', 2048, 0), ('block_size', 256, 1),
        ('max_block_bytes', 512 * 1024**2, 1), ('graph_batch_size', 0, 0),
    ):
        value = spec.get('ib_root_gpu_' + name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError('Invalid ib_root_gpu_' + name)
        options['root_gpu_' + name] = value
    coalesced = spec.get('ib_root_gpu_coalesced_blocks', False)
    if type(coalesced) is not bool:
        raise ValueError('ib_root_gpu_coalesced_blocks must be a boolean')
    # Keep the default constructor call compatible with existing adapters.
    if coalesced:
        if (spec.get('ib_linear_solver') != 'root_gpu' or
                spec.get('config', {}).get('ns_flag') != 1 or
                options['root_gpu_graph_batch_size'] != 8):
            raise ValueError('Coalesced blocks require root_gpu Navier-Stokes graph8')
        options['root_gpu_coalesced_blocks'] = True
    return options


def _ib_execution_options(spec):
    """Execution-only scheduling; identical poses, operators and acceptance."""
    prefetch = spec.get('ib_geometry_prefetch', False)
    if type(prefetch) is not bool:
        raise ValueError('ib_geometry_prefetch must be a boolean')
    workers = spec.get('ib_geometry_prefetch_workers', 1)
    if type(workers) is not int or not 1 <= workers <= 2:
        raise ValueError('ib_geometry_prefetch_workers must be 1 or 2')
    options = {'geometry_prefetch': prefetch}
    if 'ib_max_compact_exchange_bytes' in spec:
        compact_limit = spec['ib_max_compact_exchange_bytes']
        if type(compact_limit) is not int or compact_limit < 1:
            raise ValueError('ib_max_compact_exchange_bytes must be a positive integer')
        options['max_compact_exchange_bytes'] = compact_limit
    if workers != 1:
        options['geometry_prefetch_workers'] = workers
    gpu_projection = spec.get('ib_gpu_projection', False)
    if type(gpu_projection) is not bool:
        raise ValueError('ib_gpu_projection must be a boolean')
    if gpu_projection:
        # Device-resident apply: identical corrected state (see DistributedImmersedBoundary3D).
        options['gpu_projection'] = True
    return options


def _ib_root(spec, solver, mesh, world):
    """IB root rank: an explicit rank, or 'auto' = the rank whose owned z planes cover most of the
    body's (swept) z extent plus the delta support.  Execution only: the root solves the same
    influence system; it changes which GPU/host does the root work and removes the support
    gather/scatter when the root owns the support."""
    import torch.distributed as dist
    value = spec.get('ib_root', 0)
    if value == 'auto':
        omega = np.asarray(spec.get('omega', (0., 0., 0.)), float)
        center = np.asarray(spec.get('rotation_center') or mesh.metadata.get('center', [0., 0., 0.]), float)
        vertices = np.asarray(mesh.vertices, float)
        from .bodies import mesh_bodies, swept_bounds
        if mesh_bodies(mesh):
            lo, hi = swept_bounds(mesh)
            zmin, zmax = float(lo[2]), float(hi[2])
        elif np.allclose(omega[:2], 0.):
            zmin, zmax = float(vertices[:, 2].min()), float(vertices[:, 2].max())
        else:
            radius = float(np.linalg.norm(vertices - center, axis=1).max())
            zmin, zmax = float(center[2] - radius), float(center[2] + radius)
        axis = np.asarray(solver.global_axes[2], float)
        lo = max(int(np.searchsorted(axis, zmin)) - 4, 0)
        hi = min(int(np.searchsorted(axis, zmax)) + 4, len(axis))
        layouts = [None] * world
        dist.all_gather_object(layouts, (int(solver.layout.z_start), int(solver.layout.z_stop)))
        overlaps = [max(0, min(hi, b) - max(lo, a)) for a, b in layouts]
        return int(np.argmax(overlaps))
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < world:
        raise ValueError('ib_root must be "auto" or a rank index within the world')
    return value


def _grouped_ib(spec, solver, mesh, world, ib_axes, ib_options, spacing):
    """``ib_root: per_body`` - one DistributedImmersedBoundary3D per root rank (see distributed_ib_groups)."""
    import torch.distributed as dist
    from .bodies import has_bodies, motion_list, submesh
    from .distributed_ib import DistributedImmersedBoundary3D
    from .distributed_ib_groups import GroupedImmersedBoundary3D, per_body_groups
    if not has_bodies(spec):
        raise ValueError('ib_root per_body requires a case with bodies')
    layouts = [None] * world
    dist.all_gather_object(layouts, (int(solver.layout.z_start), int(solver.layout.z_stop)))
    roots, groups = per_body_groups(mesh, layouts, solver.global_axes[2], spacing,
                                    ib_options['distribution_flag'], ib_options['periodic_axes'], axes=ib_axes)
    members = []
    for root, indices in zip(roots, groups):
        part = submesh(mesh, indices)
        members.append(DistributedImmersedBoundary3D(part, ib_axes, owned_z_start=solver.layout.z_start,
                                                     owned_z_stop=solver.layout.z_stop, root=root,
                                                     bodies=motion_list(part), **ib_options))
    return GroupedImmersedBoundary3D(members, groups)


def _z_bounds(spec, cfg, world):
    """Optional explicit z decomposition ``z_slab_planes`` (one plane count per rank).

    Execution only: every cell is computed from the same stencil inputs on any slab, so the
    state does not depend on it; e.g. a smaller slab for the IB root rank balances its IB work.
    """
    planes = spec.get('z_slab_planes')
    if planes is None:
        return None
    if (not isinstance(planes, (list, tuple)) or len(planes) != world
            or any(isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in planes)):
        raise ValueError('z_slab_planes must list one positive plane count per rank summing to nz')
    from .mesh import refined_slab_counts
    planes=refined_slab_counts(cfg,planes)
    if sum(planes)!=cfg.nz:
        raise ValueError('z_slab_planes must list one positive plane count per rank summing to nz')
    return tuple(int(b) for b in np.concatenate(([0], np.cumsum(planes))))


def _acoustic_capture_settings(spec):
    """Optional diagnostic sampling only; no change to the CFD time step."""
    value = spec.get('acoustic_capture')
    if value is None:
        return None
    if not isinstance(value, dict) or not isinstance(value.get('enabled', False), bool):
        raise ValueError('acoustic_capture must be a dictionary with a boolean enabled')
    if not value.get('enabled', False):
        return None
    interval = value.get('frame_interval', .1)
    maximum_axis = value.get('maximum_axis', 128)
    if isinstance(interval, bool) or not math.isfinite(float(interval)) or float(interval) <= 0:
        raise ValueError('acoustic frame_interval must be finite and positive')
    if isinstance(maximum_axis, bool) or not isinstance(maximum_axis, int) or maximum_axis < 2:
        raise ValueError('acoustic maximum_axis must be an integer >=2')
    return {'frame_interval': float(interval), 'maximum_axis': maximum_axis,
            'planes': value.get('planes')}


class AcousticCaptureClock:
    """Count actual CFD snapshots at threshold crossings and the exact end."""
    def __init__(self, start, interval):
        if not math.isfinite(start) or not math.isfinite(interval) or interval <= 0:
            raise ValueError('Invalid acoustic capture clock')
        self.next_time = float(start)
        self.interval = float(interval)
        self.frames = 0
        self.last_time = None

    def due(self, time_value):
        return self.last_time != time_value and time_value + 1e-12 >= self.next_time

    def mark(self, time_value):
        if not math.isfinite(time_value) or (self.last_time is not None and time_value <= self.last_time):
            raise ValueError('Acoustic snapshots must have strictly increasing actual times')
        self.last_time = float(time_value)
        self.frames += 1
        while self.next_time <= time_value + 1e-12:
            self.next_time += self.interval


def initialize_owned_flow(solver, spec, mesh):
    """Initialize owned cells in bounded z blocks; no global meshgrid exists."""
    import torch
    cfg, state = solver.global_config, solver.state
    condition = spec.get('initial_condition','uniform')
    if condition not in ('uniform','stokes_sphere','compact_stokes_sphere'):
        raise ValueError('Unsupported initial condition')
    if condition in ('stokes_sphere','compact_stokes_sphere') and mesh.metadata.get('type')!='sphere':
        raise ValueError('stokes_sphere needs an analytic sphere')
    # Temporary CPU/GPU analytic fields are bounded, including on a huge grid.
    depth = max(1, min(16, 2_000_000//(cfg.nx*cfg.ny)))
    radius = mesh.metadata.get('radius',.5)
    center = np.asarray(mesh.metadata.get('center',[0.,0.,0.]))
    amplitude = float(spec.get('seed_relative_amplitude',.002)) if spec.get('seed_wake',False) else 0.
    if not math.isfinite(amplitude) or not 0<=amplitude<=.1:
        raise ValueError('Invalid seed amplitude')
    compact=condition=='compact_stokes_sphere'
    seed_type=spec.get('seed_type','compact_solenoidal' if compact else 'gaussian')
    if seed_type not in ('gaussian','compact_solenoidal'):
        raise ValueError('Unsupported seed_type')
    if compact and amplitude and seed_type!='compact_solenoidal':
        raise ValueError('The compact initial condition needs a compact solenoidal seed or seed_wake=False')
    if seed_type=='compact_solenoidal' and mesh.metadata.get('type')!='sphere':
        raise ValueError('compact_solenoidal seed needs an analytic sphere')
    inner=float(spec.get('initial_transition_inner',.9));outer=float(spec.get('initial_transition_outer',1.5))
    if compact or (amplitude and seed_type=='compact_solenoidal'):
        if not 0<radius<inner<outer or not math.isfinite(inner+outer):
            raise ValueError('Require radius < initial_transition_inner < initial_transition_outer')
        origin=cfg.origin or (-cfg.length_x/2,-cfg.length_y/2,-cfg.length_z/2)
        for axis in range(3):
            if ('x','y','z')[axis] in cfg.periodic_axes:continue
            h=cfg.spacing[axis];rim=max(3,cfg.absorbing_cells)*h
            lo=origin[axis]+rim;hi=origin[axis]+(cfg.length_x,cfg.length_y,cfg.length_z)[axis]-rim
            if cfg.mesh is not None:
                from .mesh import mesh_axes
                a=mesh_axes(cfg)[axis];lo,hi=a.faces[a.physical[0]],a.faces[a.physical[1]]
            if center[axis]-outer-6*h<=lo or center[axis]+outer+6*h>=hi:
                layer='sponge' if cfg.boundary_condition=='sponge' else 'PML'
                raise ValueError(f'Compact initial field and derivative support must end before {layer}/frozen rim')
    seed_peak=0.
    for first in range(0,state.q.shape[1],depth):
        last = min(state.q.shape[1],first+depth)
        z,y,x = np.meshgrid(state.z[first:last],state.y,state.x,indexing='ij')
        if compact:
            from .initial import compact_stokes_velocity
            velocity=compact_stokes_velocity(x,y,z,cfg.velocity,radius=radius,center=center,
                        transition_inner=inner,transition_outer=outer)
            state.q[1:4,first:last]=torch.as_tensor(velocity,device=state.q.device)
            state.q[4,first:last]=1/(cfg.gamma*(cfg.gamma-1))+.5*torch.sum(state.q[1:4,first:last]**2,dim=0)
        elif condition=='stokes_sphere':
            rvec = np.stack((x-center[0],y-center[1],z-center[2]))
            distance = np.sqrt(np.sum(rvec*rvec,axis=0))
            exterior = distance>radius
            safe = np.maximum(distance,radius)
            unit = rvec/safe[None]
            ratio = radius/safe
            a = 1-.75*ratio-.25*ratio**3
            b = -.75*ratio+.75*ratio**3
            velocity = a[None]*np.asarray(cfg.velocity)[:,None,None,None]
            velocity += b[None]*np.sum(unit*np.asarray(cfg.velocity)[:,None,None,None],axis=0)[None]*unit
            velocity *= exterior[None]
            state.q[1:4,first:last] = torch.as_tensor(velocity,device=state.q.device)
            state.q[4,first:last] = 1/(cfg.gamma*(cfg.gamma-1))+.5*torch.sum(state.q[1:4,first:last]**2,dim=0)
        if amplitude and seed_type=='compact_solenoidal':
            from .initial import compact_wake_perturbation
            delta=compact_wake_perturbation(x,y,z,radius=radius,center=center,transition_inner=inner,transition_outer=outer)
            seed_peak=max(seed_peak,float(np.sqrt(np.sum(delta*delta,axis=0)).max()))
        if amplitude and seed_type=='gaussian':
            envelope = np.exp(-((x-.8)**2/.7**2+y*y/.5**2+z*z/.5**2))
            if condition=='stokes_sphere':
                distance = np.sqrt((x-center[0])**2+(y-center[1])**2+(z-center[2])**2)
                envelope *= np.where(distance>radius,1-np.exp(-np.maximum(0.,distance-radius)**2/.15**2),0.)
            dv = torch.as_tensor(amplitude*cfg.viscosity_velocity*envelope,device=state.q.device)
            q = state.q[:,first:last]
            # Exact kinetic-energy increment, preserving the initial pressure.
            q[4] += q[2]*dv+q[3]*(.37*dv)+.5*q[0]*(1+.37**2)*dv*dv
            q[2] += q[0]*dv
            q[3] += q[0]*(.37*dv)
    if amplitude and seed_type=='compact_solenoidal':
        import torch.distributed as dist
        seed_peak=float(solver._reduce(torch.tensor(seed_peak,device=state.q.device,dtype=torch.float64),dist.ReduceOp.MAX))
        if seed_peak<=0:raise ValueError('Compact wake seed has no supported cells on this grid')
        scale=amplitude*cfg.viscosity_velocity/seed_peak
        from .initial import compact_wake_perturbation
        for first in range(0,state.q.shape[1],depth):
            last=min(state.q.shape[1],first+depth)
            z,y,x=np.meshgrid(state.z[first:last],state.y,state.x,indexing='ij')
            delta=compact_wake_perturbation(x,y,z,radius=radius,center=center,transition_inner=inner,transition_outer=outer)
            change=torch.as_tensor(delta*scale,device=state.q.device)
            q=state.q[:,first:last]
            q[4]+=torch.sum(q[1:4]*change,dim=0)+.5*q[0]*torch.sum(change*change,dim=0)
            q[1:4]+=q[0:1]*change
    solver._farfield(state.q)
    solver._validate(state.q)
    solver.initial_integrals=solver._integrals()
    solver.initialization_diagnostics={'initial_condition':condition,'seed_type':seed_type if amplitude else 'none',
            'seed_maximum_speed':amplitude*cfg.viscosity_velocity if seed_type=='compact_solenoidal' else None,
            'seed_normalization_raw_peak':seed_peak if amplitude and seed_type=='compact_solenoidal' else None,
            'transition_inner':inner if compact else None,'transition_outer':outer if compact else None,
            'pressure_policy':'initial uniform pressure; exact kinetic-energy increment for seed; no steady-NS or acoustically quiet initialization claim'}


def _plots(out, history, pressure, spectrum):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,6),constrained_layout=True)
    for j,name in enumerate(('Fx','Fy','Fz')):axes[0].plot(history[:,1],history[:,3+j],label=name)
    for j in range(pressure.shape[1]):axes[1].plot(history[:,1],pressure[:,j]-pressure[0,j],label=f'probe {j}')
    axes[0].set(ylabel='Force on body');axes[1].set(xlabel='Simulation time',ylabel='Static pressure variation')
    for axis in axes:axis.legend(ncol=5);axis.grid(alpha=.2)
    fig.savefig(out/'history.png',dpi=140);plt.close(fig)
    if spectrum.get('status')=='computed':
        frequency=np.asarray(spectrum['frequency']);psd=np.asarray(spectrum['psd'])
        fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
        if psd.ndim==1:psd=psd[:,None]
        for j in range(psd.shape[1]):ax.semilogy(frequency[1:],np.maximum(psd[1:,j],1e-30),label=f'probe {j}')
        ax.set(xlabel='Frequency',ylabel='Static pressure PSD');ax.legend();ax.grid(alpha=.2)
        fig.savefig(out/'spectrum.png',dpi=140);plt.close(fig)


def _bounded_output_call(torch_module,trim_cache,function,*args,**kwargs):
    """Keep allocator-only compute caches from overlapping collective I/O.

    Only unused Torch blocks are returned; live flow/PML/IB tensors remain.
    CUDA graph PCG uses its separate CuPy pools. No field values are changed.
    """
    def trim():
        if trim_cache:
            torch_module.cuda.synchronize()
            torch_module.cuda.empty_cache()
    trim()
    try:
        return function(*args,**kwargs)
    finally:
        trim()


def execute(args):
    import torch
    import torch.distributed as dist
    from .distributed import DistributedSolver3D
    from .distributed_ib import DistributedImmersedBoundary3D
    from .distributed_io import save_checkpoint,load_checkpoint,capture_frame,_collective_error
    from ..geometry3d import generate_surface,load_geometry,save_mesh,plot_mesh
    from .acoustics import pressure_spectrum,harmonic_fit

    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    if not torch.cuda.is_available() or local>=torch.cuda.device_count():
        raise RuntimeError('The multigpu case harness requires one visible CUDA GPU per local rank')
    torch.cuda.set_device(local);torch.set_num_threads(1)
    collective_timeout=float(getattr(args,'collective_timeout_seconds',240.))
    if not math.isfinite(collective_timeout) or collective_timeout<=0:
        raise ValueError('collective_timeout_seconds must be finite and positive')
    dist.init_process_group('nccl',timeout=timedelta(seconds=collective_timeout),device_id=torch.device('cuda',local))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    may_write_output=False
    try:
        existing_error='Use a fresh output directory; continuation must preserve the original segment in its original directory' if rank==0 and (out/'case.json').exists() else ''
        decision=[existing_error];dist.broadcast_object_list(decision,src=0)
        if decision[0]:raise FileExistsError(decision[0])
        may_write_output=True
        spec=json.loads(Path(args.config).read_text())
        trim_output_cache=bool(getattr(args,'trim_cuda_cache_for_output',False))
        acoustic_settings = _acoustic_capture_settings(spec)
        root_gpu_options = _root_gpu_options(spec)
        ib_execution_options = _ib_execution_options(spec)
        if args.frame_interval is None:args.frame_interval=float(spec.get('animation_interval',.1))
        if args.frame_size is None:args.frame_size=int(spec.get('visualization_max_axis',192))
        long_capture=spec.get('capture_mode','slices')=='long3d'
        if np.linalg.norm(spec.get('translation_velocity',[0.,0.,0.])) or any(
                np.linalg.norm(body.get('translation_velocity',[0.,0.,0.])) for body in spec.get('bodies') or ()):
            raise ValueError('This case harness supports stationary or rotating geometry; translating geometry needs an explicit swept-domain setup')
        from .bodies import (resolve_case_paths, build_case_mesh, has_bodies, ib_motion_kwargs, mesh_bodies,
                             signature as bodies_signature, write_bodies_json, body_load_header, body_load_row, rotor_rows)
        multi_body=has_bodies(spec)
        resolve_case_paths(spec,args.config)
        if args.end_time is not None:spec['end_time']=args.end_time
        if args.compile_rhs:spec['config']['compile_rhs']=True
        if not math.isfinite(float(spec['end_time'])) or float(spec['end_time'])<=0:
            raise ValueError('end_time must be finite and positive')
        spec['config']['backend']='torch';spec['config']['device']='cuda:0'
        cfg=_config(spec['config'],f'cuda:{local}')
        mesh=build_case_mesh(spec)
        if cfg.wall_refinement is not None:
            from .mesh import case_wall_config
            cfg=case_wall_config(cfg,mesh,spec)
            if spec.get("z_slab_planes") is not None:
                spec["z_slab_planes"]=np.diff(_z_bounds(spec,cfg,world)).tolist()
        # Record explicit boundary semantics, including for old dictionaries
        # interpreted as legacy sponge by from_dict. Rank device is portable.
        spec['config']={**asdict(cfg),'device':'cuda:0'}
        hardware_local={'rank':rank,'index':local,'name':torch.cuda.get_device_name(local),
                        'free_bytes':torch.cuda.mem_get_info(local)[0],'total_bytes':torch.cuda.mem_get_info(local)[1]}
        hardware=[None]*world
        dist.all_gather_object(hardware,hardware_local)
        from .resource_plan import plan_resources
        plan=None;plan_error=''
        if rank==0:
            try:
                plan=plan_resources(spec,world_size=world,hardware={'source':'torch.cuda.mem_get_info per LOCAL_RANK','gpus':hardware},measure_surface=True)
            except Exception as exc:plan_error=f'{type(exc).__name__}: {exc}'
        box=[plan,plan_error];dist.broadcast_object_list(box,src=0);plan,plan_error=box
        if plan_error:raise RuntimeError('Resource planning failed: '+plan_error)
        # The resource module exposes a conservative preflight gate. It does
        # not promise OOM immunity if another job consumes memory afterwards.
        if rank==0:
            write_json(out/'case.json',spec);write_json(out/'resource_plan.json',plan)
            provenance=_provenance(spec)
            write_json(out/'provenance.json',provenance)
            # Preserve the actual numerical source, not only hashes, for long
            # experiments that may outlive subsequent development turns.
            import shutil
            package=Path(__file__).resolve().parents[1]
            for relative in provenance['source_sha256']:
                destination=out/'source_snapshot'/'pycartcaas'/relative
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(package/relative,destination)
        if plan.get('launch_allowed') is False or plan.get('eligible_to_launch') is False:
            raise MemoryError('Memory preflight refused this decomposition; see resource_plan.json')
        setup=_validate_setup(cfg,mesh,spec)
        solver=DistributedSolver3D.initialize(cfg,z_bounds=_z_bounds(spec,cfg,world))
        from .pml import pml_metadata
        boundary={'surface_sha256':hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest(),
                  'omega':spec.get('omega',[0.,0.,0.]),'rotation_center':spec.get('rotation_center',mesh.metadata.get('center',[0.,0.,0.])),
                  'density_mode':spec.get('ib_density_mode','exact'),'distribution_flag':spec.get('ib_distribution_flag',3),
                  'filter_reference_dt':spec.get('filter_reference_dt'),'pml':pml_metadata(cfg)}
        if multi_body:
            # Every body's vertex range and rigid motion are part of the restart signature.
            boundary['bodies']=bodies_signature(mesh)
            if 'sampled_exterior_sha256' in mesh.metadata:
                boundary['sampled_exterior_sha256']=mesh.metadata['sampled_exterior_sha256']
        wall_spec = spec.get('ib_wall_model')
        wall_model = None
        if wall_spec is not None:
            from .wall_model import EquilibriumWallModel
            if not isinstance(wall_spec, dict) or wall_spec.get('law') != 'spalding' or cfg.ns_flag != 1:
                raise ValueError('ib_wall_model requires a viscous case and law=spalding')
            if 'height' not in wall_spec or set(wall_spec) - {'law','height','stress_offset','kappa','b'}:
                raise ValueError('Specify wall-model height and optional stress_offset, kappa and b')
            if spec.get('ib_dc_overlap', False):
                raise ValueError('Distributed wall stress requires sequential filtering')
            wall_model = EquilibriumWallModel(cfg, **{k:v for k,v in wall_spec.items() if k != 'law'})
            boundary['ib_wall_model'] = dict(law='spalding', height=wall_model.height,
                stress_offset=wall_model.stress_offset, kappa=wall_model.kappa, b=wall_model.b)
        solver.boundary_signature=boundary
        use_ib=not args.benchmark or args.benchmark_with_ib
        if use_ib:
            from .mesh import ib_reference_axes, wall_ib_spacing
            ib_axes=ib_reference_axes(cfg,solver.global_axes,mesh.vertices,omega=spec.get('omega',(0.,0.,0.)),
                rotation_center=spec.get('rotation_center') or mesh.metadata.get('center',[0.,0.,0.]),
                translation_velocity=spec.get('translation_velocity',(0.,0.,0.)),
                distribution_flag=int(spec.get('ib_distribution_flag',3)),bodies=mesh_bodies(mesh))
            ib_options=dict(ns_flag=cfg.ns_flag if wall_model is None else 0,local_spacing=wall_ib_spacing(cfg),distribution_flag=int(spec.get('ib_distribution_flag',3)),
                density_mode=spec.get('ib_density_mode','exact'),linear_solver=spec.get('ib_linear_solver','direct'),
                **ib_execution_options,**root_gpu_options,
                tolerance=float(spec.get('ib_tolerance',1e-9)),periodic_axes=cfg.periodic_axes)
            if spec.get('ib_root')=='per_body':
                # One IB group per root rank (bodies whose swept support bands lie on different ranks):
                # block-diagonal influence system, the roots solve concurrently.
                support_spacing=wall_ib_spacing(cfg) or cfg.spacing
                solver.ib=_grouped_ib(spec,solver,mesh,world,ib_axes,ib_options,support_spacing)
            else:
                ib_root=_ib_root(spec,solver,mesh,world)
                solver.ib=DistributedImmersedBoundary3D(mesh,ib_axes,
                    owned_z_start=solver.layout.z_start,owned_z_stop=solver.layout.z_stop,root=ib_root,
                    **ib_motion_kwargs(spec,mesh),**ib_options)
            if wall_model is not None:
                from .distributed_wall import DistributedWallModelBoundary
                solver.ib = DistributedWallModelBoundary(solver.ib, wall_model)
            overlap=spec.get('ib_dc_overlap',False)
            if type(overlap) is not bool:raise ValueError('ib_dc_overlap must be a boolean')
            if overlap and getattr(cfg,'dc_filter_backend','torch')!='cute_dsl':
                raise ValueError('ib_dc_overlap requires dc_filter_backend=cute_dsl')
            # Execution order only (DistributedSolver3D._project): identical state.
            solver.ib_dc_overlap=overlap
        if not getattr(args,'no_rank_timing',False):
            # Per-rank fluid / halo / IB section times on the GPU timeline (CUDA events, no extra
            # synchronisation); see section_timing.
            from .section_timing import SectionTimer
            solver.section_timer=SectionTimer(solver.state.q.device)
        if args.restart:
            location=Path(args.restart)
            manifest_path=location/'manifest.json' if location.is_dir() else location
            source_case_path=manifest_path.parent.parent/'case.json'
            companion_error=''
            migration_provenance_sha256=None
            try:
                old_manifest=json.loads(manifest_path.read_text())
                if not source_case_path.is_file():raise ValueError('Harness restart needs the original case.json beside the checkpoint directory')
                source_case=json.loads(source_case_path.read_text())
                saved_cfg=CaseConfig3D.from_dict(old_manifest['config'],legacy=True)
                if saved_cfg.boundary_condition!=cfg.boundary_condition:
                    raise ValueError('Restart cannot reinterpret the saved sponge/PML boundary model')
                if source_case.get('filter_reference_dt')!=spec.get('filter_reference_dt'):
                    raise ValueError('Restart filter_reference_dt differs from the original numerical configuration')
                saved_signature=old_manifest.get('boundary_signature')
                missing_filter=saved_signature is not None and 'filter_reference_dt' not in saved_signature
                missing_pml=saved_signature is not None and 'pml' not in saved_signature
                if missing_pml and cfg.boundary_condition!='sponge':
                    raise ValueError('Only an explicitly selected legacy sponge may migrate a pre-PML signature')
                if missing_filter or missing_pml:
                    provenance_path=source_case_path.with_name('provenance.json')
                    if not provenance_path.is_file():
                        raise ValueError('Legacy restart migration requires the original provenance.json')
                    provenance_bytes=provenance_path.read_bytes()
                    provenance=json.loads(provenance_bytes)
                    companion_hash=hashlib.sha256(json.dumps(source_case,sort_keys=True).encode()).hexdigest()
                    if provenance.get('case_sha256')!=companion_hash:
                        raise ValueError('Legacy restart companion case checksum differs from original provenance')
                    migration_provenance_sha256=hashlib.sha256(provenance_bytes).hexdigest()
            except Exception as exc:companion_error=f'{type(exc).__name__}: {exc}'
            _collective_error(solver,companion_error,'restart numerical signature')
            old_signature=old_manifest.get('boundary_signature')
            migrated=old_signature is not None and 'filter_reference_dt' not in old_signature
            pml_migrated=old_signature is not None and 'pml' not in old_signature
            if migrated or pml_migrated:
                # Older manifests did not bind this numerical rate. The saved
                # companion case provides an explicit migration check above.
                excluded=({'filter_reference_dt'} if migrated else set())|({'pml'} if pml_migrated else set())
                solver.boundary_signature={k:v for k,v in boundary.items() if k not in excluded}
            initialization=load_checkpoint(solver,args.restart)
            solver.boundary_signature=boundary
            initialization={'type':'distributed_checkpoint','time':solver.state.time,'iteration':solver.state.iteration,
                            'writer_world_size':initialization['writer_world_size'],'new_world_size':world,
                            'source_case_sha256':hashlib.sha256(source_case_path.read_bytes()).hexdigest(),
                            'migration_provenance_sha256':migration_provenance_sha256,
                            'legacy_filter_signature_migrated_from_case':migrated,
                            'legacy_sponge_pml_signature_migrated_from_case':pml_migrated}
        else:
            initialize_owned_flow(solver,spec,mesh)
            setup['initial_projection']=solver.project_initial_boundary()
            for key in ('force','force_on_body','torque','torque_on_body'):solver.last_ib[key]=[0.,0.,0.]
            for key in ('body_force','body_torque'):
                if key in solver.last_ib:solver.last_ib[key]=[[0.,0.,0.] for _ in solver.last_ib[key]]
            initialization={'type':spec.get('initial_condition','uniform'),'seed_relative_amplitude':spec.get('seed_relative_amplitude',.002) if spec.get('seed_wake') else 0.,
                            'no_sustained_forcing':True,'time':solver.state.time,'iteration':solver.state.iteration,
                            'diagnostics':getattr(solver,'initialization_diagnostics',{})}
        if not args.benchmark and solver.state.time>=float(spec['end_time']):
            raise ValueError('end_time must exceed the restarted state time')
        layouts=[None]*world
        dist.all_gather_object(layouts,{'rank':rank,'z_start':solver.layout.z_start,'z_stop':solver.layout.z_stop,
                                     'owned_shape':list(solver.state.q.shape),'halo_width':solver.layout.halo_width,'device':str(solver.state.q.device)})
        if rank==0:
            write_json(out/'decomposition.json',{'schema':'pycartcaas.z-slab-decomposition.v1','world_size':world,'ranks':layouts,
                        'state_dtype':'float64','full_flow_replication':False,
                        'collective_timeout_seconds':collective_timeout,
                        'trim_cuda_cache_for_output':trim_output_cache,
                        'ib':('root GPU exact influence solve' if spec.get('ib_linear_solver')=='root_gpu' else 'root compact-support sparse solve') if use_ib else 'disabled for fluid-only benchmark',
                        'ib_root':getattr(solver.ib,'root',None)})
            save_mesh(mesh,out/'surface.obj');save_mesh(mesh,out/'surface.stl')
            if not (args.no_render and 'sampled_exterior_sha256' in mesh.metadata):
                plot_mesh(mesh,out/'surface.png')
            write_json(out/'mesh_quality.json',mesh.quality_report())
            if multi_body:write_bodies_json(out/'bodies.json',mesh)
        dist.barrier()
        points=np.asarray(spec['probe_points'],float)
        rows=[];pressures=[];frame=0;dt_previous=0.
        body_names=[entry['name'] for entry in mesh_bodies(mesh)] if multi_body else []
        body_rows=[]
        acoustic_clock = (AcousticCaptureClock(solver.state.time, acoustic_settings['frame_interval'])
                          if acoustic_settings is not None and not args.benchmark else None)
        if acoustic_clock is not None:
            from .acoustic_io import capture_acoustic_frame, plane_layout
            # Reject invalid/duplicate requested planes before any time advance.
            plane_layout(solver.global_axes, acoustic_settings['planes'], acoustic_settings['maximum_axis'])
        def record_acoustic():
            _bounded_output_call(torch,trim_output_cache,capture_acoustic_frame,solver, out, acoustic_clock.frames, geometry=mesh.metadata,
                planes=acoustic_settings['planes'], maximum_axis=acoustic_settings['maximum_axis'])
            acoustic_clock.mark(solver.state.time)
        def root_io(function,phase):
            error=''
            if rank==0:
                try:function()
                except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            _collective_error(solver,error,phase)
        def save_history():
            def write():
                hist=np.asarray(rows);pressure=np.asarray(pressures)
                temporary=out/'history.csv.tmp'
                np.savetxt(temporary,hist,delimiter=',',comments='',header='step,time,dt,fx_body,fy_body,fz_body,tx_body,ty_body,tz_body,wall_error_max,linear_relative_residual,rho_min,p_min')
                temporary.replace(out/'history.csv')
                if multi_body:
                    temporary=out/'body_loads.csv.tmp'
                    np.savetxt(temporary,np.asarray(body_rows),delimiter=',',comments='',header=body_load_header(body_names))
                    temporary.replace(out/'body_loads.csv')
                temporary=out/'probes.npz.tmp'
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream,time=hist[:,1],pressure=pressure,points=points,pressure_inf=1/cfg.gamma)
                temporary.replace(out/'probes.npz')
            root_io(write,'history write')
        def record_frame(number):
            if long_capture:
                from .longrun_io import capture_long_frame
                return _bounded_output_call(torch,trim_output_cache,capture_long_frame,solver,out,number,geometry=mesh.metadata,maximum_axis=args.frame_size,
                    vortex_maximum_axis=int(spec.get('vortex_max_axis',128)),vortex_bounds=spec.get('vortex_bounds'))
            return _bounded_output_call(torch,trim_output_cache,capture_frame,solver,out,number,maximum_axis=args.frame_size)
        def sample():
            diagnostic=solver.diagnostics()
            pressure=np.asarray(solver.sample_pressure(points,perturbation=False))
            if rank==0:
                ib=diagnostic.get('ib',{})
                rows.append([solver.state.iteration,solver.state.time,dt_previous,
                             *ib.get('force',[0.,0.,0.]),*ib.get('torque',[0.,0.,0.]),
                             ib.get('wall_error_max',0.),ib.get('linear_relative_residual',0.),
                             diagnostic['density_min'],diagnostic['pressure_min']])
                if multi_body:body_rows.append(body_load_row(solver.state.iteration,solver.state.time,ib,len(body_names)))
                pressures.append(pressure)
            return diagnostic
        last=sample()
        start_iteration=solver.state.iteration;start_time=solver.state.time
        reference_dt=spec.get('filter_reference_dt')
        def advance():
            nonlocal dt_previous
            nominal=solver.estimate_dt()
            dt=nominal if args.benchmark else min(nominal,float(spec['end_time'])-solver.state.time)
            scale=dt/(reference_dt if reference_dt is not None else nominal)
            if not math.isfinite(scale) or not 0<scale<=1+1e-12:
                raise ValueError('Time step exceeds background filter_reference_dt; reduce CFL or revise the explicit reference interval')
            solver.step(dt,diagnostics=False,filter_scale=min(scale,1.))
            dt_previous=dt
        if args.benchmark:
            for _ in range(args.warmup):advance()
        elif args.frame_interval>0:
            record_frame(frame);frame+=1
        if acoustic_clock is not None:
            record_acoustic()
        next_frame=solver.state.time+args.frame_interval
        checkpoint_interval=float(spec.get('checkpoint_interval',0.))
        if not math.isfinite(checkpoint_interval) or checkpoint_interval<0:
            raise ValueError('checkpoint_interval must be finite and nonnegative')
        next_checkpoint=solver.state.time+checkpoint_interval if checkpoint_interval else math.inf
        torch.cuda.synchronize();dist.barrier()
        startup_allocated=torch.cuda.max_memory_allocated()
        startup_reserved=torch.cuda.max_memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        if getattr(solver,'section_timer',None) is not None:solver.section_timer.reset()
        timing_start=time.perf_counter();timed_start_iteration=solver.state.iteration
        maximum_steps=args.steps if args.steps is not None else (20 if args.benchmark else None)
        checkpoint_deadline = getattr(args, 'checkpoint_at_unix_time', None)
        stop_flag = None
        if checkpoint_deadline is not None:
            if args.benchmark or not math.isfinite(checkpoint_deadline) or checkpoint_deadline <= 0:
                raise ValueError('A checkpoint deadline requires a positive Unix timestamp and a production run')
            stop_flag = torch.zeros((), device=solver.state.q.device, dtype=torch.int32)
        stopped_for_checkpoint = False
        sample_every=int(spec.get('sample_every',10))
        if sample_every<1:raise ValueError('sample_every must be positive')
        progress_every=spec.get('progress_every',100)
        if type(progress_every) is not int or progress_every<1:
            raise ValueError('progress_every must be a positive step count')
        # PCC_PROFILE_STEPS=a:b: an nsys --capture-range=cudaProfilerApi capture of timed steps a <= step < b.
        profile_steps=profile_window();profiling=False
        while True:
            completed=solver.state.iteration-timed_start_iteration
            if profile_steps is not None and completed==profile_steps[int(profiling)]:
                torch.cuda.synchronize()
                (torch.cuda.cudart().cudaProfilerStop if profiling else torch.cuda.cudart().cudaProfilerStart)()
                profiling=not profiling
                if not profiling:profile_steps=None
            if args.benchmark:
                if completed>=maximum_steps:break
            else:
                if solver.state.time>=float(spec['end_time'])-1e-12 or (maximum_steps is not None and completed>=maximum_steps):break
                if stop_flag is not None:
                    if rank == 0:
                        stop_flag.fill_(int(time.time() >= checkpoint_deadline))
                    dist.broadcast(stop_flag, src=0)
                    if stop_flag.item():
                        if completed == 0:
                            raise RuntimeError('Allocation checkpoint deadline passed before advancing the simulation')
                        stopped_for_checkpoint = True
                        break
            advance()
            if solver.state.iteration%sample_every==0:last=sample()
            if not args.benchmark and args.frame_interval>0 and solver.state.time+1e-12>=next_frame:
                record_frame(frame);frame+=1
                while next_frame<=solver.state.time+1e-12:next_frame+=args.frame_interval
            if acoustic_clock is not None and acoustic_clock.due(solver.state.time):
                record_acoustic()
            if not args.benchmark and solver.state.time+1e-12>=next_checkpoint:
                if solver.state.iteration%sample_every!=0:last=sample()
                save_history()
                _bounded_output_call(torch,trim_output_cache,save_checkpoint,solver,out/'checkpoint')
                while next_checkpoint<=solver.state.time+1e-12:next_checkpoint+=checkpoint_interval
            if not args.benchmark and completed%progress_every==0:
                save_history()
                def write_progress():
                    print(f'{spec["case"]}: {world}GPU step={solver.state.iteration} t={solver.state.time:.6g}/{spec["end_time"]}',flush=True)
                    write_json(out/'progress.json',{'time':solver.state.time,'iteration':solver.state.iteration,'world_size':world,'elapsed_seconds':time.perf_counter()-started,
                        'timed_steps':solver.state.iteration-timed_start_iteration,
                        'timed_elapsed_seconds':time.perf_counter()-timing_start,
                        'diagnostics':last,'completed_frames':frame,
                        'completed_acoustic_frames':acoustic_clock.frames if acoustic_clock is not None else 0})
                root_io(write_progress,'progress write')
        torch.cuda.synchronize();duration=time.perf_counter()-timing_start
        if profiling:torch.cuda.cudart().cudaProfilerStop()
        duration_tensor=torch.tensor(duration,device=solver.state.q.device,dtype=torch.float64)
        dist.all_reduce(duration_tensor,op=dist.ReduceOp.MAX);duration=float(duration_tensor)
        # Exactly one collective call on every rank, even when the final
        # timestamp was sampled by the regular cadence; drop its duplicate.
        last=sample()
        if rank==0 and len(rows)>1 and rows[-1][1]==rows[-2][1]:
            rows.pop();pressures.pop()
            if multi_body:body_rows.pop()
        if not args.benchmark and args.frame_interval>0:
            # Last-time snapshots are recorded even when the cadence does not
            # land on the exact requested stop time; remove a duplicate below.
            record_frame(frame);frame+=1
            if rank==0:
                previous=out/'frames'/f'frame_{frame-2:06d}.npz'
                final=out/'frames'/f'frame_{frame-1:06d}.npz'
                if previous.exists():
                    with np.load(previous,allow_pickle=False) as f:previous_time=float(f['time'])
                    if previous_time==solver.state.time:final.unlink();frame-=1
        if acoustic_clock is not None and acoustic_clock.last_time != solver.state.time:
            record_acoustic()
        if not args.benchmark:_bounded_output_call(torch,trim_output_cache,save_checkpoint,solver,out/'checkpoint')
        torch.cuda.synchronize()
        memory_local={'rank':rank,'max_memory_allocated_bytes':max(startup_allocated,torch.cuda.max_memory_allocated()),
                      'max_memory_reserved_bytes':max(startup_reserved,torch.cuda.max_memory_reserved()),
                      'startup_max_memory_allocated_bytes':startup_allocated,'startup_max_memory_reserved_bytes':startup_reserved,
                      'timed_max_memory_allocated_bytes':torch.cuda.max_memory_allocated(),
                      'timed_max_memory_reserved_bytes':torch.cuda.max_memory_reserved(),
                      'owned_state_bytes':solver.state.q.numel()*solver.state.q.element_size(),
                      'free_after_compute_bytes':torch.cuda.mem_get_info()[0],
                      'includes_final_checkpoint_IO':not args.benchmark}
        memory=[None]*world;dist.all_gather_object(memory,memory_local)
        section_local=None
        if getattr(solver,'section_timer',None) is not None:
            section_local=dict(solver.section_timer.summary(),rank=rank,planes=int(solver.layout.z_stop-solver.layout.z_start),
                               z_start=int(solver.layout.z_start),z_stop=int(solver.layout.z_stop))
        sections=[None]*world;dist.all_gather_object(sections,section_local)
        dist.barrier()
        # All collective work is complete. Other workers can release their GPU
        # state while rank0 renders actual frames on the CPU.
        dist.destroy_process_group()
        if rank==0:
            hist=np.asarray(rows);pressure=np.asarray(pressures)
            np.savetxt(out/'history.csv',hist,delimiter=',',comments='',header='step,time,dt,fx_body,fy_body,fz_body,tx_body,ty_body,tz_body,wall_error_max,linear_relative_residual,rho_min,p_min')
            if multi_body:
                np.savetxt(out/'body_loads.csv',np.asarray(body_rows),delimiter=',',comments='',header=body_load_header(body_names))
            np.savez_compressed(out/'probes.npz',time=hist[:,1],pressure=pressure,points=points,pressure_inf=1/cfg.gamma)
            np.savez_compressed(out/'flow.npz',x=solver.global_axes[0],y=solver.global_axes[1],z=solver.global_axes[2],time=solver.state.time,
                                volume_storage='checkpoint/manifest.json',layout='distributed_owned_chunks')
            spectrum=pressure_spectrum(hist[:,1],pressure,pressure_scale_pa=spec.get('pressure_scale_pa'))
            write_json(out/'spectrum.json',spectrum)
            checks={'finite_fields':True,'positive_density':last['density_min']>0,'positive_pressure':last['pressure_min']>0,
                    'wall_constraint':max(hist[:,9])<1e-6,'influence_solve':max(hist[:,10])<1e-8,
                    'halo_partition':all(item['z_stop']-item['z_start']>=6 for item in layouts)}
            from .resource_plan import assess_measured_peaks,calibrate_peak_model
            memory_gate=assess_measured_peaks(plan,memory)
            write_json(out/'measured_memory.json',memory_gate)
            write_json(out/'memory_calibration.json',calibrate_peak_model(plan,memory))
            checks['memory_budget']=memory_gate['status']=='measured_budget_passed'
            reached=solver.state.time>=float(spec['end_time'])-1e-12
            completed_steps=solver.state.iteration-timed_start_iteration
            status='passed' if all(checks.values()) and (reached or args.benchmark) else ('incomplete' if not reached else 'failed')
            report={'schema':'pycartcaas.distributed-run.v1','case':spec['case'],'status':status,'requested_end_reached':reached,
                    'world_size':world,'steps':solver.state.iteration-start_iteration,'time':solver.state.time,
                    'collective_timeout_seconds':collective_timeout,
                    'trim_cuda_cache_for_output':trim_output_cache,
                    'elapsed_seconds':time.perf_counter()-started,'setup':setup,'initialization':initialization,
                    'final_diagnostics':last,'checks':checks,'memory':memory,
                    'timing':{'timed_steps':completed_steps,'seconds_max_rank':duration,
                              'milliseconds_per_step':1000*duration/max(1,completed_steps),
                              'warmup_steps_excluded':args.warmup if args.benchmark else 0,
                              'includes_cfl_and_validation':True,'includes_frame_io':not args.benchmark,
                              'includes_compile':not args.benchmark,'includes_checkpoint_and_render':not args.benchmark and checkpoint_interval>0,
                              'includes_periodic_checkpoint_io':not args.benchmark and checkpoint_interval>0,
                              'includes_final_checkpoint_and_render':False,
                              'sample_every':sample_every,'includes_configured_probe_and_diagnostic_samples':True,
                              'scope':'coupled CFD+IB' if use_ib else 'fluid-only, no immersed boundary',
                              'profiler_capture_steps':list(profile_window()) if profile_window() else None,
                              'fast_division':{'enabled':bool(getattr(solver,'_xfast',False)),
                                               'redone_steps':int(getattr(solver,'fast_division_redos',0))},
                              'nvtx_ranges':nvtx_enabled},
                    'validation_level':('long-duration refined-grid experiment' if long_capture else 'short-time refined-grid demonstration') if not args.benchmark else 'performance benchmark',
                    'physical_validation':'not_established_by_single_run',
                    'physical_evidence':{'initial_time':start_time,'grid_cells_per_reference_length':cfg.reference_length/min(cfg.spacing),
                                         'rotations':np.linalg.norm(spec.get('omega',[0.,0.,0.]))*(solver.state.time-start_time)/(2*math.pi),
                                         'maximum_saved_wall_error':float(max(hist[:,9])),'maximum_saved_linear_residual':float(max(hist[:,10]))},
                    'artifacts':{'sharded_volume':'checkpoint/manifest.json' if not args.benchmark else None,'frames':'frames','html':'index.html'}}
            if multi_body:
                rows_info=rotor_rows(mesh)
                loads=np.asarray(body_rows)[len(body_rows)//2:,2:].reshape(-1,len(body_names),6)
                for k,info in enumerate(rows_info):
                    info['rotations']=info['omega_norm']*(solver.state.time-start_time)/(2*math.pi)
                    info['late_mean_force_on_body']=loads[:,k,0:3].mean(axis=0).tolist()
                    info['late_mean_torque_on_body']=loads[:,k,3:6].mean(axis=0).tolist()
                report['physical_evidence']['bodies']=rows_info
                report['physical_evidence']['rotations']=max((info['rotations'] for info in rows_info),default=0.)
                report['artifacts'].update(bodies='bodies.json',body_loads='body_loads.csv')
            if all(item is not None for item in sections):
                from .section_timing import rank_timing_report
                roots=getattr(solver.ib,'root',None) if use_ib else None
                roots=[] if roots is None else (list(roots) if isinstance(roots,(list,tuple)) else [roots])
                rank_timing=rank_timing_report(sections,roots=roots)
                write_json(out/'rank_timing.json',rank_timing)
                report['timing']['per_rank_sections']={k:rank_timing[k] for k in ('ib_roots','median_fluid_ms_per_plane',
                    'max_work_rank','max_work_ms_per_step','mean_work_ms_per_step','work_imbalance','ib_planes_equivalent')}
                report['artifacts']['rank_timing']='rank_timing.json'
            if acoustic_clock is not None:
                report['acoustic_capture'] = {
                    'enabled': True, 'frames': acoustic_clock.frames,
                    'frame_interval': acoustic_settings['frame_interval'],
                    'maximum_axis': acoustic_settings['maximum_axis'],
                    'requested_planes': acoustic_settings['planes'],
                    'time_start': start_time, 'time_end': acoustic_clock.last_time,
                    'directory': 'acoustic_frames', 'actual_threshold_crossing_times': True,
                    'fields': ['pressure_minus_p_inf', 'density', 'velocity', 'native_DRP7_divergence'],
                    'meaning': 'Compressibility/acoustic diagnostics; no claim of pure acoustic separation',
                }
                report['artifacts']['acoustic_frames'] = 'acoustic_frames'
                report['timing']['includes_acoustic_capture'] = True
            if checkpoint_deadline is not None:
                report['stopped_for_checkpoint'] = stopped_for_checkpoint
            write_json(out/'report.json',report)
            _plots(out,hist,pressure,spectrum)
            if not args.benchmark and not args.no_render and frame>=2:
                if long_capture:
                    from .render_long3d import render_long_animations
                    render_long_animations(out,iso_level=spec.get('vortex_isovalue'))
                else:
                    from .render3d import render_animation
                    render_animation(out)
            from .render3d import write_run_html
            write_run_html(out)
            if long_capture and (out/'animations_long3d.json').exists():
                from .render_long3d import write_long_run_html
                write_long_run_html(out)
            print(json.dumps({'output':str(out),'status':status,'world_size':world,'time':solver.state.time,'timing':report['timing'],'memory':memory},indent=2),flush=True)
            clean_segment = stopped_for_checkpoint and all(checks.values())
            exit_status=0 if status=='passed' or clean_segment else 2
        else:exit_status=0
        return exit_status
    except Exception as exc:
        if may_write_output:
            write_json(out/f'failure_rank{rank:05d}.json',{'rank':rank,'error_type':type(exc).__name__,'error':str(exc),'elapsed_seconds':time.perf_counter()-started})
        raise
    finally:
        # Geometry workers never perform collectives, but their bounded CPU
        # tasks must be joined/cancelled before this run relinquishes ownership.
        try:
            owner = getattr(locals().get('solver'), 'ib', None)
            close = getattr(owner, 'close', None)
            if close is not None:
                close()
        finally:
            if dist.is_initialized():dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--end-time',type=float);parser.add_argument('--steps',type=int);parser.add_argument('--restart',type=Path)
    parser.add_argument('--frame-interval',type=float);parser.add_argument('--frame-size',type=int)
    parser.add_argument('--no-render',action='store_true');parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--compile-rhs',action='store_true')
    parser.add_argument('--collective-timeout-seconds',type=float,default=240.,
        help='Positive collective watchdog timeout; large sharded checkpoint I/O may need a longer interval (default240).')
    parser.add_argument('--checkpoint-at-unix-time', type=float,
        help='Finish the active steps and write a restartable segment when rank zero reaches this UTC epoch.')
    parser.add_argument('--trim-cuda-cache-for-output',action='store_true',
        help='Synchronize and release unused Torch allocator caches around frame/checkpoint output; live FP64 states are unchanged.')
    parser.add_argument('--benchmark-with-ib',action='store_true');parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--no-rank-timing',action='store_true',
        help='Do not record the per-rank fluid/halo/IB section times (rank_timing.json).')
    args=parser.parse_args()
    if args.steps is not None and args.steps<1:parser.error('--steps must be positive')
    if args.warmup<0:parser.error('--warmup must be nonnegative')
    if args.frame_interval is not None and (not math.isfinite(args.frame_interval) or args.frame_interval<0):parser.error('--frame-interval must be finite/nonnegative')
    return execute(args)


if __name__=='__main__':raise SystemExit(main())
