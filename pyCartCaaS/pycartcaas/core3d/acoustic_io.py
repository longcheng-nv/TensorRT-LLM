"""Bounded actual multi-plane p/rho/u/div(u) capture for acoustic diagnostics.

This changes output only. Divergence uses original DRP7 samples/current halos,
before display stride. It is not calculated on a downsampled volume. No full
conservative field or global visualization volume is gathered.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .distributed_io import _collective_error,_gather
from .longrun_io import GridSampler,sample_indices,solid_mask

DEFAULT_PLANES={name:[-1.5,0.,1.5] for name in ('xy','xz','yz')}
ORIENTATIONS={'xy':(0,1,2),'xz':(0,2,1),'yz':(1,2,0)}


def plane_layout(axes,planes=None,maximum_axis=128):
    """Return explicit native index sets and nearest actual plane positions."""
    axes=[np.asarray(axis,dtype=float) for axis in axes]
    planes=DEFAULT_PLANES if planes is None else planes
    if not isinstance(planes,dict) or not planes or any(k not in ORIENTATIONS for k in planes):
        raise ValueError('planes must map xy/xz/yz to finite requested coordinates')
    sampled=[sample_indices(axis,maximum_axis) for axis in axes]
    result=[]
    for orientation in ('xy','xz','yz'):
        coordinates=planes.get(orientation,[])
        if not isinstance(coordinates,(list,tuple)) or len(coordinates)>16:
            raise ValueError('Each orientation accepts at most 16 explicit planes')
        ha,va,na=ORIENTATIONS[orientation];seen=set()
        for number,requested in enumerate(coordinates):
            requested=float(requested)
            if not np.isfinite(requested) or not axes[na][0]<=requested<=axes[na][-1]:
                raise ValueError('Requested acoustic plane is outside the actual domain')
            index=int(np.argmin(np.abs(axes[na]-requested)))
            if index in seen:raise ValueError('Requested acoustic planes map to a duplicate native plane')
            seen.add(index)
            result.append({'id':f'{orientation}_{number:02d}','orientation':orientation,
                'horizontal_axis':'xyz'[ha],'vertical_axis':'xyz'[va],'normal_axis':'xyz'[na],
                'requested_coordinate':requested,'actual_coordinate':float(axes[na][index]),
                'normal_grid_index':index,'horizontal_indices':sampled[ha],
                'vertical_indices':sampled[va]})
    if not result:raise ValueError('At least one actual acoustic plane is required')
    return result


def capture_acoustic_frame(solver,directory,number,*,geometry,planes=None,maximum_axis=128):
    """Collective, FP64 nine-plane diagnostics; return root file or None."""
    from .brick_halo import BrickLayout
    if isinstance(solver.layout,BrickLayout):
        from .brick_io import slab_view
        solver=slab_view(solver,with_aux=False)
    error='';layout=solver.layout;axes=solver.global_axes
    try:
        if isinstance(number,bool) or not isinstance(number,int) or number<0:
            raise ValueError('Invalid acoustic frame number')
        records=plane_layout(axes,planes,maximum_axis)
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'acoustic plane arguments')
    sampler=GridSampler(solver,solver.refresh_halos())
    signature=json.dumps([{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in row.items()} for row in records],sort_keys=True)
    payload={'number':number,'time':solver.state.time,'iteration':solver.state.iteration,'plane_layout_signature':signature,'planes':{}}
    try:
        for record in records:
            orientation=record['orientation'];ha,va,na=ORIENTATIONS[orientation]
            hi,vi=record['horizontal_indices'],record['vertical_indices'];ni=record['normal_grid_index']
            if orientation=='xy':
                if not layout.z_start<=ni<layout.z_stop:continue
                rows=np.arange(len(vi));ix,iy,iz=hi,vi,np.array([ni])
            else:
                rows=np.flatnonzero((vi>=layout.z_start)&(vi<layout.z_stop))
                if not len(rows):continue
                ix,iy,iz=(hi,np.array([ni]),vi[rows]) if orientation=='xz' else (np.array([ni]),hi,vi[rows])
            rho,velocity,pressure=sampler.values(ix,iy,iz)
            gradient=sampler.velocity_gradient(ix,iy,iz)
            divergence=gradient[0][0]+gradient[1][1]+gradient[2][2]
            def scalar(value):
                value=value[0] if orientation=='xy' else (value[:,0,:] if orientation=='xz' else value[:,:,0])
                return value.detach().cpu().numpy()
            vel=velocity[:,0] if orientation=='xy' else (velocity[:,:,0,:] if orientation=='xz' else velocity[:,:,:,0])
            payload['planes'][record['id']]={'rows':rows,'density':scalar(rho),'pressure':scalar(pressure)-1/solver.global_config.gamma,
                'velocity':vel.detach().cpu().numpy(),'divergence':scalar(divergence)}
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'acoustic plane sampling')
    gathered=_gather(solver,payload);path=None
    if layout.rank==0:
        try:
            metadata=[];result={'time':solver.state.time,'iteration':solver.state.iteration,
                'schema':'pycartcaas.native-acoustic-planes.v1','simulation_dtype':'float64',
                'pressure_definition':'instantaneous thermodynamic static pressure minus p_inf=1/gamma; not separated sound',
                'divergence_method':'original DRP7/current halo before display stride',
                'no_global_cfd_field_gather':True,'CFD_state_modified':False,
                'original_shape_xyz':np.array([solver.global_config.nx,solver.global_config.ny,solver.global_config.nz]),
                'original_spacing_xyz':np.asarray(solver.global_config.spacing)}
            for record in records:
                key=record['id'];hi,vi=record['horizontal_indices'],record['vertical_indices']
                ha,va,na=ORIENTATIONS[record['orientation']];horizontal,vertical=axes[ha][hi],axes[va][vi]
                metadata.append({k:v for k,v in record.items() if not k.endswith('_indices')})
                metadata[-1]['source_fields']=['pressure','density','velocity','divergence']
                for name,value in [('horizontal',horizontal),('vertical',vertical),('horizontal_indices',hi),('vertical_indices',vi)]:
                    result[key+'_'+name]=value
                values={name:np.empty((len(vi),len(hi)),dtype=np.float64) for name in ('pressure','density','divergence')}
                values['velocity']=np.empty((3,len(vi),len(hi)),dtype=np.float64);seen=np.zeros(len(vi),bool)
                for item in gathered:
                    if any(item[k]!=payload[k] for k in ('number','time','iteration','plane_layout_signature')):raise ValueError('Acoustic frame clocks or requested plane coordinates differ across ranks')
                    if key not in item['planes']:continue
                    local=item['planes'][key];rows=local['rows']
                    if seen[rows].any():raise ValueError('Duplicate acoustic plane row ownership')
                    seen[rows]=True
                    for name in ('pressure','density','divergence'):values[name][rows]=local[name]
                    values['velocity'][:,rows]=local['velocity']
                if not seen.all():raise ValueError('Missing acoustic plane rows')
                if any(not np.isfinite(value).all() for value in values.values()):raise FloatingPointError('Nonfinite acoustic source planes')
                for name,value in values.items():result[key+'_'+name]=value
                coords=[None]*3;coords[ha]=horizontal;coords[va]=vertical;coords[na]=np.array([record['actual_coordinate']])
                mask=solid_mask(*coords,geometry)
                result[key+'_solid_mask']=mask[0] if record['orientation']=='xy' else (mask[:,0,:] if record['orientation']=='xz' else mask[:,:,0])
            result['planes_json']=json.dumps(metadata,sort_keys=True)
            target=Path(directory)/'acoustic_frames';target.mkdir(parents=True,exist_ok=True)
            path=target/f'frame_{number:06d}.npz';temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as stream:np.savez_compressed(stream,**result)
            temporary.replace(path)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'acoustic frame write')
    return path


__all__=['DEFAULT_PLANES','plane_layout','capture_acoustic_frame']
