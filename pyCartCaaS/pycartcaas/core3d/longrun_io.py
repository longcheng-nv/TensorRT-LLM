"""Three pressure/speed planes and bounded true 3D vortex diagnostics.

Velocity derivatives are evaluated with the original DRP7 stencil and current
halo cells BEFORE visualization sampling. Only fixed-size scalar visualization
volumes are gathered, never the global conservative CFD field.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .distributed_io import _collective_error, _gather
from .numerics import DRP
from .state import primitive


def sample_indices(axis, maximum, bounds=None):
    """Uniform integer strides retain actual Cartesian geometry for isosurfaces."""
    axis=np.asarray(axis)
    if not isinstance(maximum,int) or maximum<8:
        raise ValueError('Visualization axis limit must be an integer >=8')
    if bounds is None:first,last=0,len(axis)
    else:
        low,high=map(float,bounds)
        if not math.isfinite(low+high) or high<=low:
            raise ValueError('Invalid visualization bounds')
        first=int(np.searchsorted(axis,low,'left'));last=int(np.searchsorted(axis,high,'right'))
    if last-first<2:
        raise ValueError('Visualization region must contain at least two original cells per direction')
    stride=max(1,math.ceil((last-first)/maximum))
    return np.arange(first,last,stride,dtype=np.int64)


def solid_mask(x,y,z,geometry):
    """Analytic solid occupancy for display only; thin rotor sheets have no interior."""
    x,y,z=map(np.asarray,(x,y,z))
    center=np.asarray(geometry.get('center',geometry.get('centre',[0.,0.,0.])),float)
    kind=geometry.get('type')
    if kind=='sphere':
        r=float(geometry.get('radius',.5))
        return ((x[None,None,:]-center[0])**2+(y[None,:,None]-center[1])**2+
                (z[:,None,None]-center[2])**2<=r*r)
    if kind in ('car','simplified_car'):
        from matplotlib.path import Path as Polygon
        length,width,height=[float(geometry.get(k,d)) for k,d in [('length',2.8),('width',1.2),('height',1.)]]
        profile=np.array([[-.5,-.5],[.5,-.5],[.5,-.02],[.29,.04],[.14,.5],[-.16,.5],[-.29,.03],[-.5,-.02]])
        profile*=np.array([length,height]);profile+=center[[0,2]]
        xx,zz=np.meshgrid(x,z)
        inside=Polygon(np.vstack([profile,profile[0]]),closed=True).contains_points(
            np.column_stack([xx.ravel(),zz.ravel()]),radius=1e-12).reshape(len(z),len(x))
        return inside[:,None,:] & (np.abs(y[None,:,None]-center[1])<=width/2)
    return np.zeros((len(z),len(y),len(x)),dtype=bool)


class GridSampler:
    def __init__(self,solver,padded):
        import torch
        self.solver=solver;self.q=padded;self.cfg=solver.global_config;self.layout=solver.layout;self.torch=torch

    def _indices(self,ix,iy,iz):
        t=self.torch;device=self.q.device
        return tuple(t.as_tensor(a,device=device,dtype=t.int64) for a in (ix,iy,iz))

    def values(self,ix,iy,iz,offset=(0,0,0)):
        x,y,z=self._indices(ix,iy,iz)
        dx,dy,dz=offset
        values=self.q[:,(z[:,None,None]-self.layout.z_start+self.layout.halo_width+dz),
                      ((y[None,:,None]+dy)%self.cfg.ny),((x[None,None,:]+dx)%self.cfg.nx)]
        return primitive(values,self.cfg.gamma)

    def velocity_gradient(self,ix,iy,iz):
        gradient=[]
        for axis in range(3):
            value=0.
            for distance,weight in enumerate(DRP,1):
                shift=[0,0,0];shift[axis]=distance
                plus=self.values(ix,iy,iz,shift)[1]
                minus=self.values(ix,iy,iz,tuple(-v for v in shift))[1]
                value=value+weight*(plus-minus)/self.cfg.spacing[axis]
            if self.cfg.mesh is not None:
                # Stretched mesh: (1/dx/dxi) at the sampled cells (the sum above used h).
                from .mesh import mesh_axes
                indices=np.asarray((ix,iy,iz)[axis]);shape=[1,1,1,1];shape[3-axis]=len(indices)
                metric=mesh_axes(self.cfg)[axis].metric[indices]
                value=value/self.torch.as_tensor(np.array(metric),dtype=value.dtype,device=value.device).reshape(shape)
            if ('x','y','z')[axis] not in self.cfg.periodic_axes:
                indices=np.asarray((ix,iy,iz)[axis]);n=(self.cfg.nx,self.cfg.ny,self.cfg.nz)[axis]
                shape=[1,1,1,1];shape[3-axis]=len(indices)
                mask=self.torch.as_tensor((indices>=3)&(indices<n-3),device=self.q.device).reshape(shape)
                value=value*mask
            gradient.append(value)
        return gradient

    def vortex_fields(self,ix,iy,iz):
        g=self.velocity_gradient(ix,iy,iz)
        curl=self.torch.stack((g[1][2]-g[2][1],g[2][0]-g[0][2],g[0][1]-g[1][0]))
        omega=self.torch.linalg.vector_norm(curl,dim=0)
        q=-.5*(g[0][0]**2+g[1][1]**2+g[2][2]**2+
                2*(g[0][1]*g[1][0]+g[0][2]*g[2][0]+g[1][2]*g[2][1]))
        return q,omega


def capture_long_frame(solver,directory,number,*,geometry,maximum_axis=320,
                       vortex_maximum_axis=128,vortex_bounds=None):
    """Collective snapshot, bounded by display sizes rather than CFD volume."""
    from .brick_halo import BrickLayout
    if isinstance(solver.layout,BrickLayout):
        from .brick_io import slab_view
        solver=slab_view(solver,with_aux=False)
    import torch
    layout=solver.layout;axes=solver.global_axes
    error=''
    try:
        if not isinstance(number,int) or number<0:raise ValueError('Invalid frame number')
        plane_indices=[sample_indices(a,maximum_axis) for a in axes]
        # Keep the actual three intersection lines in every plane even when a
        # display stride would skip the cell nearest zero. Plane renderers use
        # their recorded coordinates; vortex-volume axes remain uniform below.
        for axis,indices in zip(axes,plane_indices):
            center_index=int(np.argmin(np.abs(axis)))
            if center_index not in indices:
                indices[int(np.argmin(np.abs(indices-center_index)))]=center_index
                indices.sort()
        bounds=vortex_bounds or [(float(a[0]),float(a[-1])) for a in axes]
        if len(bounds)!=3:raise ValueError('vortex_bounds must contain x/y/z intervals')
        volume_indices=[sample_indices(a,vortex_maximum_axis,b) for a,b in zip(axes,bounds)]
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'long frame arguments')
    padded=solver.refresh_halos()
    sampler=GridSampler(solver,padded)
    x,y,z=axes;ix,iy,iz=plane_indices
    kxy,jxz,iyz=(int(np.argmin(np.abs(a))) for a in (z,y,x))
    payload={'number':number,'time':solver.state.time,'iteration':solver.state.iteration}
    try:
        local_rows=np.flatnonzero((iz>=layout.z_start)&(iz<layout.z_stop))
        local_z=iz[local_rows]
        payload['plane_z_rows']=local_rows
        def host(value):return value.detach().cpu().numpy()
        # Full-grid sampling first, only then conversion for visualization.
        for name,sx,sy in [('xz',ix,np.array([jxz])),('yz',np.array([iyz]),iy)]:
            _,velocity,pressure=sampler.values(sx,sy,local_z)
            if name=='xz':
                velocity=velocity[:,:,0,:];pressure=pressure[:,0,:]
            else:
                velocity=velocity[:,:,:,0];pressure=pressure[:,:,0]
            payload['pressure_'+name]=host(pressure-1/solver.config.gamma)
            payload['velocity_'+name]=host(velocity)
            payload['speed_'+name]=host(torch.linalg.vector_norm(velocity,dim=0))
        if layout.z_start<=kxy<layout.z_stop:
            _,velocity,pressure=sampler.values(ix,iy,np.array([kxy]))
            payload['pressure_xy']=host(pressure[0]-1/solver.config.gamma)
            payload['velocity_xy']=host(velocity[:,0])
            payload['speed_xy']=host(torch.linalg.vector_norm(velocity[:,0],dim=0))
            _,vorticity=sampler.vortex_fields(ix,iy,np.array([kxy]))
            payload['vorticity_xy']=host(vorticity[0])
        vx,vy,vz=volume_indices
        volume_rows=np.flatnonzero((vz>=layout.z_start)&(vz<layout.z_stop))
        payload['volume_z_rows']=volume_rows
        selected_z=vz[volume_rows]
        qcriterion,omega=sampler.vortex_fields(vx,vy,selected_z)
        velocity=sampler.values(vx,vy,selected_z)[1]
        payload['q_criterion_3d']=host(qcriterion.to(torch.float32))
        payload['vorticity_magnitude_3d']=host(omega.to(torch.float32))
        payload['speed_3d']=host(torch.linalg.vector_norm(velocity,dim=0).to(torch.float32))
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'long frame sampling')
    gathered=_gather(solver,payload)
    path=None
    if layout.rank==0:
        try:
            result={'time':solver.state.time,'iteration':solver.state.iteration,
                    'x':x[ix],'y':y[iy],'z':z[iz], 'xy_z':z[kxy],'xz_y':y[jxz],'yz_x':x[iyz],
                    'vortex_x':x[vx],'vortex_y':y[vy],'vortex_z':z[vz],
                    'simulation_dtype':'float64','volume_visualization_dtype':'float32',
                    'original_grid_spacing_xyz':np.asarray(solver.config.spacing),
                    'original_shape_xyz':np.array([solver.config.nx,solver.config.ny,solver.config.nz]),
                    'vortex_stride_cells_xyz':np.array([a[1]-a[0] for a in volume_indices]),
                    'visualization_only':True,
                    'vortex_method':'DRP7 velocity gradients on original grid/current halos, before uniform integer-stride sampling',
                    'q_definition':'0.5*(||Omega||_F^2-||S||_F^2)=-0.5*trace(grad(u)^2)',
                    'no_global_cfd_field_gather':True}
            for name in ('xz','yz'):
                horizontal=len(ix) if name=='xz' else len(iy)
                result['pressure_'+name]=np.empty((len(iz),horizontal))
                result['speed_'+name]=np.empty((len(iz),horizontal))
                result['velocity_'+name]=np.empty((3,len(iz),horizontal))
            for name in ('q_criterion_3d','vorticity_magnitude_3d','speed_3d'):
                result[name]=np.empty((len(vz),len(vy),len(vx)),dtype=np.float32)
            seen_plane=np.zeros(len(iz),bool);seen_volume=np.zeros(len(vz),bool);has_xy=False
            for item in gathered:
                if any(item[k]!=payload[k] for k in ('number','time','iteration')):
                    raise ValueError('Frame clock/number differs across ranks')
                rows=item['plane_z_rows'];vr=item['volume_z_rows']
                if seen_plane[rows].any() or seen_volume[vr].any():raise ValueError('Duplicate frame ownership')
                seen_plane[rows]=True;seen_volume[vr]=True
                for name in ('xz','yz'):
                    for field in ('pressure','speed'):result[field+'_'+name][rows]=item[field+'_'+name]
                    result['velocity_'+name][:,rows]=item['velocity_'+name]
                for name in ('q_criterion_3d','vorticity_magnitude_3d','speed_3d'):result[name][vr]=item[name]
                if 'pressure_xy' in item:
                    if has_xy:raise ValueError('Duplicate xy owner')
                    has_xy=True
                    for name in ('pressure_xy','speed_xy','velocity_xy','vorticity_xy'):result[name]=item[name]
            if not has_xy or not seen_plane.all() or not seen_volume.all():raise ValueError('Missing frame ownership')
            for key,value in result.items():
                if isinstance(value,np.ndarray) and value.dtype.kind=='f' and not np.isfinite(value).all():
                    raise FloatingPointError('Invalid visualization data: '+key)
            # Geometry masks are display metadata only; unmasked fields above
            # are retained exactly. Closed-solid interior is not external flow.
            import json
            cache_key=(tuple(tuple(a.tolist()) for a in (*plane_indices,*volume_indices)),json.dumps(geometry,sort_keys=True))
            cached=getattr(solver,'_long_visualization_masks',None)
            if cached is None or cached[0]!=cache_key:
                cache={'solid_mask_3d':solid_mask(x[vx],y[vy],z[vz],geometry),
                       'solid_mask_xy':solid_mask(x[ix],y[iy],np.array([z[kxy]]),geometry)[0],
                       'solid_mask_xz':solid_mask(x[ix],np.array([y[jxz]]),z[iz],geometry)[:,0],
                       'solid_mask_yz':solid_mask(np.array([x[iyz]]),y[iy],z[iz],geometry)[:,:,0]}
                solver._long_visualization_masks=(cache_key,cache)
            else:cache=cached[1]
            result.update(cache)
            target=Path(directory)/'frames';target.mkdir(parents=True,exist_ok=True)
            path=target/f'frame_{number:06d}.npz';temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as stream:np.savez_compressed(stream,**result)
            temporary.replace(path)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    _collective_error(solver,error,'long frame write')
    return path


__all__=['sample_indices','solid_mask','GridSampler','capture_long_frame']
