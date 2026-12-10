"""Bounded-size slice gathering and per-rank portable checkpoint chunks.

Neither animation output nor checkpoints gather the full CFD volume on a GPU
or the coordinator. Checkpoint readers load only overlapping z chunks, allowing
a different valid number of slabs on restart without a global field buffer.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from .numerics import DRP
from .state import primitive


def _group(solver):
    return getattr(solver, 'process_group', None)


def _root(solver):
    import torch.distributed as dist
    group = _group(solver)
    return dist.get_global_rank(group, 0) if group is not None else 0


def _collective_error(solver, error, operation):
    """Propagate rank-local I/O failures before the next field collective."""
    import torch.distributed as dist
    world = solver.layout.world_size
    errors = [None] * world
    if world > 1:
        if not dist.is_initialized():
            raise RuntimeError('Distributed I/O requires initialized torch.distributed')
        dist.all_gather_object(errors, error, group=_group(solver))
    else:
        errors[0] = error
    for rank, message in enumerate(errors):
        if message:
            raise RuntimeError(f'Distributed {operation} failed on rank {rank}: {message}')


def _gather(solver, value):
    import torch.distributed as dist
    if solver.layout.world_size == 1:
        return [value]
    gathered = [None] * solver.layout.world_size if solver.layout.rank == 0 else None
    dist.gather_object(value, gathered, dst=_root(solver), group=_group(solver))
    return gathered


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def _pml_configuration(solver):
    from .pml import pml_enabled,pml_metadata
    cfg=getattr(solver,'global_config',solver.config)
    auxiliary=getattr(solver.state,'pml_aux',None)
    if pml_enabled(cfg)!=(auxiliary is not None):
        raise ValueError('Nonlinear-PML checkpoint requires its complete auxiliary state')
    if auxiliary is not None:
        if tuple(auxiliary.shape)!=(3,*solver.state.q.shape) or auxiliary.dtype!=solver.state.q.dtype:
            raise ValueError('PML auxiliary state must be [3,5,nlocal,ny,nx] float64')
        return auxiliary,pml_metadata(cfg)
    return None,None


def _validate_auxiliary(chunk,part,cfg,direction):
    """Auxiliaries are signed; only their inactive support/rim must be zero."""
    names=('x','y','z');name=names[direction]
    width=cfg.get('pml_cells')
    width=cfg['sponge_cells'] if width is None else width
    if name in cfg['periodic_axes']:
        if np.any(chunk!=0):raise ValueError('PML auxiliary is nonzero in a periodic direction')
    elif direction==0:
        if np.any(chunk[...,width:cfg['nx']-width]!=0):
            raise ValueError('PML auxiliary is nonzero outside its directional layer')
    elif direction==1:
        if np.any(chunk[...,width:cfg['ny']-width,:]!=0):
            raise ValueError('PML auxiliary is nonzero outside its directional layer')
    else:
        first=max(part['z_start'],width);last=min(part['z_stop'],cfg['nz']-width)
        if first<last and np.any(chunk[:,first-part['z_start']:last-part['z_start']]!=0):
            raise ValueError('PML auxiliary is nonzero outside its directional layer')
    if 'x' not in cfg['periodic_axes'] and (np.any(chunk[...,:3]!=0) or np.any(chunk[...,-3:]!=0)):
        raise ValueError('PML auxiliary terminal physical rim is nonzero')
    if 'y' not in cfg['periodic_axes'] and (np.any(chunk[...,:3,:]!=0) or np.any(chunk[...,-3:,:]!=0)):
        raise ValueError('PML auxiliary terminal physical rim is nonzero')
    if 'z' not in cfg['periodic_axes']:
        left=max(0,min(part['z_stop'],3)-part['z_start'])
        right=max(0,cfg['nz']-3-part['z_start'])
        if (left and np.any(chunk[:,:left]!=0)) or (right<chunk.shape[1] and np.any(chunk[:,right:]!=0)):
            raise ValueError('PML auxiliary terminal physical rim is nonzero')


def _validate_chunk(chunk,part,cfg,member,direction=None):
    expected=(5,part['z_stop']-part['z_start'],cfg['ny'],cfg['nx'])
    if chunk.shape!=expected or chunk.dtype!=np.float64 or not np.isfinite(chunk).all():
        raise ValueError('Invalid checkpoint chunk shape/dtype/values')
    if member=='q':
        if np.any(chunk[0]<=0):raise ValueError('Checkpoint chunk has nonpositive density or pressure')
        # Pressure temporaries are bounded to one Cartesian plane.
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            for z in range(chunk.shape[1]):
                internal=chunk[4,z]-.5*np.sum(chunk[1:4,z]**2,axis=0)/chunk[0,z]
                if not np.isfinite(internal).all() or np.any(internal<=0):
                    raise ValueError('Checkpoint chunk has nonpositive density or pressure')
    else:_validate_auxiliary(chunk,part,cfg,direction)


def save_checkpoint(solver, directory, *, maximum_chunk_bytes=64*1024**2):
    from .brick_halo import BrickLayout
    if isinstance(solver.layout,BrickLayout):
        from .brick_io import slab_view
        solver=slab_view(solver,with_aux=True)
    directory=Path(directory);layout=solver.layout
    rank,world=layout.rank,layout.world_size;iteration=solver.state.iteration
    q=solver.state.q;plane_bytes=5*q.shape[2]*q.shape[3]*q.element_size()
    auxiliary=pml=None;error=''
    try:
        if type(maximum_chunk_bytes) is not int or maximum_chunk_bytes<plane_bytes:
            raise ValueError(f'maximum_chunk_bytes must be an integer allowing at least one z plane ({plane_bytes} bytes)')
        auxiliary,pml=_pml_configuration(solver)
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'checkpoint arguments')
    cfg=asdict(getattr(solver,'global_config',solver.config))
    target=directory/f'step_{iteration:09d}'/f'rank_{rank:05d}'
    depth=maximum_chunk_bytes//plane_bytes;parts=[];aux_parts=[]
    from .pml_compact import aux_direction_chunk
    fields=[('q',None,lambda first,last:q[:,first:last])]
    if auxiliary is not None:
        # Dense chunks also for layer-compact storage (zeros outside the layer),
        # so the on-disk v2 layout and its validation are unchanged.
        fields.extend(('pml_aux',direction,
                       lambda first,last,direction=direction:aux_direction_chunk(auxiliary,direction,first,last))
                      for direction in range(3))
    try:
        for member,direction,field in fields:
            folder=target if direction is None else target/('pml_'+('x','y','z')[direction])
            folder.mkdir(parents=True,exist_ok=True)
            for first in range(0,q.shape[1],depth):
                last=min(q.shape[1],first+depth)
                start,stop=layout.z_start+first,layout.z_start+last
                part={'z_start':start,'z_stop':stop}
                # Each direction is transferred independently; no global or
                # whole-owned auxiliary copy is staged on the coordinator.
                chunk=field(first,last).detach().cpu().numpy()
                _validate_chunk(chunk,part,cfg,member,direction)
                path=folder/f'z_{start:07d}_{stop:07d}.npz';temporary=path.with_suffix('.tmp')
                with temporary.open('wb') as stream:np.savez_compressed(stream,**{member:chunk})
                temporary.replace(path)
                part.update(path=str(path.relative_to(directory)),sha256=_hash(path),
                    bytes=path.stat().st_size,uncompressed_state_bytes=int(chunk.nbytes))
                if direction is None:parts.append(part)
                else:part['direction']=direction;aux_parts.append(part)
                del chunk
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'checkpoint chunk write')
    gathered=_gather(solver,{'parts':parts,'aux_parts':aux_parts})
    if rank==0:
        try:
            manifest={'schema':'pycartcaas.distributed-checkpoint.v2' if auxiliary is not None else 'pycartcaas.distributed-checkpoint.v1',
                'config':cfg,'time':solver.state.time,'iteration':iteration,'last_dt':solver.last_dt,
                'initial_integrals':solver.initial_integrals.tolist(),'last_ib':solver.last_ib,
                'writer_world_size':world,'repartition_on_restart':True,
                'boundary_signature':getattr(solver,'boundary_signature',None),
                'parts':[part for group in gathered for part in group['parts']],
                'maximum_requested_chunk_bytes':maximum_chunk_bytes,
                'meaning':'Owned cells only. Independent q/PML direction chunks; no full-volume coordinator gather.'}
            if auxiliary is not None:
                manifest.update(pml=pml,pml_auxiliary_layout=[3,5,cfg['nz'],cfg['ny'],cfg['nx']],
                    aux_parts=[part for group in gathered for part in group['aux_parts']])
            cache=getattr(solver,'_les_dt_cache',None)
            if cache is not None:manifest['les_dt_cache']=[int(cache[0]),float(cache[1])]
            from .incident import PlaneWaveIncidence
            if isinstance(getattr(solver,'incident',None), PlaneWaveIncidence):
                manifest['incident_waves'] = solver.incident.wave_data()
            _write(directory/'manifest.json',manifest)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'checkpoint manifest write')
    return directory/'manifest.json'


def _check_partition(parts,cfg,label):
    cursor=0
    for part in sorted(parts,key=lambda item:item['z_start']):
        first,last=part['z_start'],part['z_stop']
        if type(first) is not int or type(last) is not int or not 0<=first<last<=cfg['nz']:
            raise ValueError('Invalid checkpoint chunk z bounds')
        if first!=cursor:raise ValueError(f'{label} checkpoint chunks have an overlap or gap')
        cursor=last
    if cursor!=cfg['nz']:raise ValueError(f'{label} checkpoint chunks do not cover the global z axis')


def _check_manifest(solver, manifest):
    from .config import CaseConfig3D
    from .pml import pml_enabled,pml_metadata
    schema=manifest.get('schema')
    if schema not in ('pycartcaas.distributed-checkpoint.v1','pycartcaas.distributed-checkpoint.v2'):
        raise ValueError('Expected a distributed checkpoint manifest')
    if getattr(solver,'boundary_signature',None)!=manifest.get('boundary_signature'):
        raise ValueError('Distributed restart geometry, motion, boundary or IB definition differs')
    cfg=asdict(getattr(solver,'global_config',solver.config))
    # A historical missing boundary name means sponge, never the changed new
    # constructor default. The source JSON itself is left untouched.
    saved=asdict(CaseConfig3D.from_dict(manifest['config'],legacy=True))
    for key in cfg:
        # These switches schedule the same operators. Checkpoints store only
        # physical q/Au, so their execution layout need not match on restart.
        # All stencil, time, filter, viscosity and boundary choices remain bound.
        if key in ('backend','device','compile_rhs','overlap_halo','streamed_energy_rhs',
                   'persistent_rk_buffers','compact_pml_aux','fused_energy_kernels',
                   'energy_kernel_backend','dc_filter_backend','filter_backend'):continue
        if json.dumps(cfg[key],sort_keys=True)!=json.dumps(saved.get(key),sort_keys=True):
            raise ValueError(f'Distributed restart configuration differs in {key}')
    if not math.isfinite(float(manifest['time'])) or not math.isfinite(float(manifest['last_dt'])) or float(manifest['last_dt'])<0:
        raise ValueError('Invalid checkpoint clock or dt')
    if type(manifest['iteration']) is not int or manifest['iteration']<0:raise ValueError('Invalid checkpoint iteration')
    cache=manifest.get('les_dt_cache')
    if cache is not None and (not isinstance(cache,list) or len(cache)!=2 or type(cache[0]) is not int or
               not 0<=cache[0]<=manifest['iteration'] or not math.isfinite(float(cache[1])) or cache[1]<0):
        raise ValueError('Invalid LES timestep cache')
    initial=np.asarray(manifest['initial_integrals'],dtype=np.float64)
    if initial.shape!=(5,) or not np.isfinite(initial).all():raise ValueError('Invalid initial conserved integrals')
    if not isinstance(manifest.get('last_ib',{}),dict):raise ValueError('Invalid checkpoint IB diagnostics')
    if type(manifest.get('maximum_requested_chunk_bytes')) is not int or manifest['maximum_requested_chunk_bytes']<5*cfg['nx']*cfg['ny']*8:
        raise ValueError('Invalid checkpoint chunk memory bound')
    _check_partition(manifest['parts'],cfg,'q')
    active=pml_enabled(getattr(solver,'global_config',solver.config))
    if active:
        if schema!='pycartcaas.distributed-checkpoint.v2':
            raise ValueError('A nonlinear-PML restart requires v2 stored auxiliary state; no zero initialization')
        if getattr(solver.state,'pml_aux',None) is None:raise ValueError('Target solver has no nonlinear-PML auxiliary allocation')
        if manifest.get('pml')!=pml_metadata(getattr(solver,'global_config',solver.config)):
            raise ValueError('Checkpoint nonlinear-PML model, reference or coefficients differ')
        if manifest.get('pml_auxiliary_layout')!=[3,5,cfg['nz'],cfg['ny'],cfg['nx']]:
            raise ValueError('Invalid checkpoint PML auxiliary layout')
        groups=[[] for _ in range(3)]
        for part in manifest.get('aux_parts',[]):
            direction=part.get('direction')
            if type(direction) is not int or direction not in (0,1,2):raise ValueError('Invalid PML auxiliary direction')
            groups[direction].append(part)
        for direction,parts in enumerate(groups):_check_partition(parts,cfg,'PML '+str(direction))
    elif schema=='pycartcaas.distributed-checkpoint.v2' or manifest.get('aux_parts'):
        raise ValueError('Checkpoint PML auxiliary state cannot be ignored by a non-PML boundary')
    return cfg


def _read_part(manifest_path, part, cfg, *, member='q',direction=None,maximum_bytes=None):
    import zipfile
    path=(manifest_path.parent/part['path']).resolve()
    if not path.is_relative_to(manifest_path.parent.resolve()):
        raise ValueError('Checkpoint chunk must remain inside the manifest directory')
    expected=(5,part['z_stop']-part['z_start'],cfg['ny'],cfg['nx'])
    expected_bytes=math.prod(expected)*8
    if expected_bytes<=0 or (maximum_bytes is not None and expected_bytes>maximum_bytes):
        raise ValueError('Checkpoint chunk exceeds its declared memory bound')
    if path.stat().st_size>expected_bytes+65536:raise ValueError('Checkpoint ZIP exceeds its bounded state payload')
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=part['sha256']:
        raise ValueError(f'Checkpoint checksum differs: {path}')
    if part.get('bytes',len(payload))!=len(payload) or part.get('uncompressed_state_bytes',expected_bytes)!=expected_bytes:
        raise ValueError('Checkpoint chunk byte metadata differs from its payload')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.namelist()!=[member+'.npy']:raise ValueError('Unexpected checkpoint dataset members')
        record=archive.getinfo(member+'.npy')
        if not expected_bytes<=record.file_size<=expected_bytes+65536:
            raise ValueError('Checkpoint NPY exceeds its bounded state size')
        with archive.open(record) as stream:
            version=np.lib.format.read_magic(stream)
            if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
            elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
            else:raise ValueError('Unsupported checkpoint NPY version')
        if shape!=expected or dtype!=np.float64 or fortran:
            raise ValueError('Checkpoint NPY header shape/dtype differs from owned field')
    with np.load(io.BytesIO(payload),allow_pickle=False) as data:chunk=data[member]
    _validate_chunk(chunk,part,cfg,member,direction)
    return chunk


def load_checkpoint(solver, location):
    from .brick_halo import BrickLayout
    if isinstance(solver.layout,BrickLayout):
        from .brick_io import slab_view,import_slab
        view=slab_view(solver,with_aux=True,read_into=True)
        manifest=load_checkpoint(view,location)
        import_slab(solver,view)
        history=getattr(getattr(solver,'ib',None),'normal_guess_history',None)
        if history is not None:
            history.reset()
        return manifest
    import torch
    import torch.distributed as dist
    location=Path(location);manifest_path=location/'manifest.json' if location.is_dir() else location
    manifest,error=None,''
    if solver.layout.rank==0:
        try:manifest=json.loads(manifest_path.read_text())
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'checkpoint manifest read')
    if solver.layout.world_size>1:
        box=[manifest];dist.broadcast_object_list(box,src=_root(solver),group=_group(solver));manifest=box[0]
    layout=solver.layout;local_parts=[]
    try:
        cfg=_check_manifest(solver,manifest)
        from .incident import PlaneWaveIncidence
        incident = (PlaneWaveIncidence.restore(solver,manifest['incident_waves'])
                    if 'incident_waves' in manifest else None)
        fields=[('q',None,part) for part in manifest['parts']]
        fields.extend(('pml_aux',part['direction'],part) for part in manifest.get('aux_parts',[]))
        for member,direction,part in fields:
            if max(layout.z_start,part['z_start'])>=min(layout.z_stop,part['z_stop']):continue
            _read_part(manifest_path,part,cfg,member=member,direction=direction,
                maximum_bytes=manifest['maximum_requested_chunk_bytes'])
            local_parts.append((member,direction,part))
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    # All groups on every rank pass before overwriting q OR any auxiliary.
    _collective_error(solver,error,'checkpoint validation')
    try:
        for member,direction,part in local_parts:
            first,last=max(layout.z_start,part['z_start']),min(layout.z_stop,part['z_stop'])
            chunk=_read_part(manifest_path,part,cfg,member=member,direction=direction,
                maximum_bytes=manifest['maximum_requested_chunk_bytes'])
            piece=chunk[:,first-part['z_start']:last-part['z_start']]
            from .pml_compact import is_compact
            auxiliary=getattr(solver.state,'pml_aux',None)
            if member!='q' and is_compact(auxiliary):
                auxiliary.load_dense_direction(direction,torch.as_tensor(piece,device=auxiliary.device,
                    dtype=auxiliary.dtype),first-layout.z_start)
            else:
                target=solver.state.q if member=='q' else auxiliary[direction]
                target[:,first-layout.z_start:last-layout.z_start]=torch.as_tensor(piece,device=target.device,dtype=target.dtype)
            del chunk,piece
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'checkpoint load')
    solver._validate_coupled(solver.state.q,getattr(solver.state,'pml_aux',None))
    solver.state.time=float(manifest['time']);solver.state.iteration=int(manifest['iteration'])
    solver._les_dt_cache=tuple(manifest['les_dt_cache']) if 'les_dt_cache' in manifest else None
    solver.last_dt=float(manifest['last_dt']);solver.last_ib=dict(manifest.get('last_ib',{}))
    solver.initial_integrals=np.asarray(manifest['initial_integrals'],float)
    if incident is not None or getattr(solver,'incident',None) is not None:
        solver.set_incident_field(incident)
    return manifest


def _frame_payload(solver, number, maximum_axis):
    import torch
    layout = solver.layout
    cfg = getattr(solver,'global_config',solver.config)
    x,y,z = solver.global_axes
    index = lambda n:np.unique(np.linspace(0,n-1,min(n,maximum_axis)).round().astype(np.int64))
    ix,iy,iz = index(len(x)),index(len(y)),index(len(z))
    kxy,jxz = int(np.argmin(np.abs(z))),int(np.argmin(np.abs(y)))
    qpad = solver.refresh_halos()
    device = solver.state.q.device
    ti = torch.as_tensor(ix,device=device)
    tj = torch.as_tensor(iy,device=device)
    payload = {'xz_rows':np.where((iz>=layout.z_start)&(iz<layout.z_stop))[0],
               'number':number,'sample_shape':(len(iz),len(iy),len(ix)),
               'time':solver.state.time,'iteration':solver.state.iteration}
    chosen = iz[payload['xz_rows']]-layout.z_start
    tz = torch.as_tensor(chosen,device=device)
    line = solver.state.q[:,tz[:,None],jxz,ti[None,:]]
    _,velocity,pressure = primitive(line,cfg.gamma)
    payload['pressure_xz'] = (pressure-1/cfg.gamma).detach().cpu().numpy()
    payload['velocity_xz'] = velocity.detach().cpu().numpy()
    if layout.z_start<=kxy<layout.z_stop:
        k = kxy-layout.z_start+layout.halo_width
        def sampled_velocity(zoffset=0,xoffset=0,yoffset=0):
            # Wrapped reads are harmless on a nonperiodic frozen rim, whose
            # derivative is explicitly zeroed below, as in the CFD operator.
            s = qpad[:,k+zoffset,(tj[:,None]+yoffset)%len(y),(ti[None,:]+xoffset)%len(x)]
            return s[1:4]/s[0:1]
        central = qpad[:,k,tj[:,None],ti[None,:]]
        payload['pressure_xy'] = (primitive(central,cfg.gamma)[2]-1/cfg.gamma).detach().cpu().numpy()
        gradient = []
        for axis in range(3):
            value = 0.
            for offset,weight in enumerate(DRP,1):
                shifts = [0,0,0]; shifts[axis]=offset
                # helper parameter order is z,x,y, physical axis order x,y,z.
                plus = sampled_velocity(shifts[2],shifts[0],shifts[1])
                minus = sampled_velocity(-shifts[2],-shifts[0],-shifts[1])
                value = value+weight*(plus-minus)/cfg.spacing[axis]
            if cfg.mesh is not None:
                # Stretched mesh: (1/dx/dxi) at the sampled cells (the sum above used h).
                from .mesh import mesh_axes
                metric = mesh_axes(cfg)[axis].metric
                if axis==0:value = value/torch.as_tensor(np.array(metric[ti]),dtype=value.dtype,device=value.device)[None,None,:]
                if axis==1:value = value/torch.as_tensor(np.array(metric[tj]),dtype=value.dtype,device=value.device)[None,:,None]
                if axis==2:value = value/float(metric[kxy])
            if ('x','y','z')[axis] not in cfg.periodic_axes:
                if axis==0:value = value*(((ti>=3)&(ti<len(x)-3))[None,None,:])
                if axis==1:value = value*(((tj>=3)&(tj<len(y)-3))[None,:,None])
                if axis==2 and not 3<=kxy<len(z)-3:value = value*0
            gradient.append(value)
        curl = torch.stack((gradient[1][2]-gradient[2][1], gradient[2][0]-gradient[0][2],
                            gradient[0][1]-gradient[1][0]))
        payload['vorticity_xy'] = torch.linalg.vector_norm(curl,dim=0).detach().cpu().numpy()
    return payload,(x,y,z),(ix,iy,iz),(kxy,jxz)


def _write_frame(solver, directory, number, gathered, axes, indices, planes):
    x,y,z = axes
    ix,iy,iz = indices
    kxy,jxz = planes
    pressure_xz = np.empty((len(iz),len(ix)))
    velocity_xz = np.empty((3,len(iz),len(ix)))
    seen = np.zeros(len(iz),dtype=bool)
    xy = None
    for item in gathered:
        if (item['number']!=number or item['time']!=solver.state.time or
                item['iteration']!=solver.state.iteration or item['sample_shape']!=(len(iz),len(iy),len(ix))):
            raise ValueError('Frame sampling indices, number or physical clock differ across ranks')
        rows = item['xz_rows']
        if seen[rows].any() or item['pressure_xz'].shape!=(len(rows),len(ix)) or item['velocity_xz'].shape!=(3,len(rows),len(ix)):
            raise ValueError('Overlapping or invalid xz frame rows')
        seen[rows] = True
        pressure_xz[rows] = item['pressure_xz']
        velocity_xz[:,rows] = item['velocity_xz']
        if 'pressure_xy' in item:
            if xy is not None:raise RuntimeError('Multiple owners of xy visualization plane')
            xy = item
    if xy is None:raise RuntimeError('No owner of xy visualization plane')
    if not seen.all():raise RuntimeError('Missing xz visualization rows')
    if xy['pressure_xy'].shape!=(len(iy),len(ix)) or xy['vorticity_xy'].shape!=(len(iy),len(ix)):
        raise ValueError('Invalid xy frame shape')
    if not all(np.isfinite(a).all() for a in (pressure_xz,velocity_xz,xy['pressure_xy'],xy['vorticity_xy'])):
        raise FloatingPointError('Nonfinite visualization data')
    target = Path(directory)/'frames'
    target.mkdir(parents=True,exist_ok=True)
    path = target/f'frame_{number:06d}.npz'
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,time=solver.state.time,iteration=solver.state.iteration,
                        x=x[ix],y=y[iy],z=z[iz],xy_z=z[kxy],xz_y=y[jxz],
                        pressure_xy=xy['pressure_xy'],vorticity_xy=xy['vorticity_xy'],
                        pressure_xz=pressure_xz,velocity_xz=velocity_xz,
                        simulation_dtype='float64',visualization_only=True,
                        vorticity_method='DRP7 curl from original cell velocities, with current z halos and original directional rim closure')
    temporary.replace(path)
    return path


def capture_frame(solver, directory, number, *, maximum_axis=192):
    """Collect bounded-size actual xy/xz slices; return path only on rank0.

    Curl is differentiated on the original grid before sampling. In particular
    its z derivatives use freshly exchanged neighboring slab planes, never
    finite differences of the downsampled visualization arrays.
    """
    from .brick_halo import BrickLayout
    if isinstance(solver.layout,BrickLayout):
        from .brick_io import slab_view
        solver=slab_view(solver,with_aux=False)
    error = ''
    if not isinstance(maximum_axis,int) or maximum_axis<8:
        error = 'Visualization maximum_axis must be an integer of at least eight'
    elif not isinstance(number,int) or number<0:
        error = 'Frame number must be a nonnegative integer'
    _collective_error(solver,error,'frame arguments')
    try:
        payload,axes,indices,planes = _frame_payload(solver,number,maximum_axis)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'frame sampling')
    gathered = _gather(solver,payload)
    path = None
    if solver.layout.rank==0:
        try:
            path = _write_frame(solver,directory,number,gathered,axes,indices,planes)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'frame write')
    return path


__all__=['save_checkpoint','load_checkpoint','capture_frame']
