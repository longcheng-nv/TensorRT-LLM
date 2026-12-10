"""Offline pressure-fluctuation diagnostics, not a flow/acoustic separation.

Temporal mean removal retains unsteady hydrodynamic pressure. The optional
linear characteristic formula applies to plane waves on a uniform background;
a vortical velocity fluctuation can contaminate it. No CFD equation is solved.
"""
from __future__ import annotations
import math
import numpy as np


def _times(times):
    times=np.asarray(times,dtype=np.float64)
    if times.ndim!=1 or len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('At least two finite, strictly increasing actual times are required')
    return times


def time_window_weights(times,start,end):
    """Normalized trapezoid weights for piecewise-linear actual-time samples.

Only the integral's endpoints are linearly interpolated; this function neither
invents CFD samples nor changes the stored times used by animations.
"""
    times=_times(times);start,end=float(start),float(end)
    if not math.isfinite(start+end) or not times[0]<=start<end<=times[-1]:
        raise ValueError('The averaging window must lie inside the actual record')
    weights=np.zeros(len(times),dtype=np.float64)
    for i,(left,right) in enumerate(zip(times[:-1],times[1:])):
        a,b=max(left,start),min(right,end)
        if b<=a:continue
        dt=right-left
        upper=((b-left)**2-(a-left)**2)/(2*dt)
        weights[i]+=(b-a)-upper;weights[i+1]+=upper
    weights/=end-start
    if (weights<0).any() or not np.isclose(weights.sum(),1.,rtol=0,atol=2e-14):
        raise ArithmeticError('Invalid temporal quadrature')
    return weights


def trapezoidal_time_mean(times,values,start,end):
    values=np.asarray(values)
    weights=time_window_weights(times,start,end)
    if values.shape[:1]!=weights.shape or not np.isfinite(values).all():
        raise ValueError('Values must be finite and have their actual-time axis first')
    return np.tensordot(weights,values,axes=(0,0))


def linear_characteristic_candidates(p_fluct,velocity_fluct,normal,*,rho0=1.,c0=1.):
    """Return (p+rho*c*u_n)/2 and (p-rho*c*u_n)/2, in pressure units.

These are only directional acoustic candidates. Oblique sound waves and
non-acoustic velocity components do not give a pure outgoing/incoming split.
"""
    pressure=np.asarray(p_fluct,dtype=np.float64);velocity=np.asarray(velocity_fluct,dtype=np.float64)
    normal=np.asarray(normal,dtype=np.float64)
    if (velocity.shape!=(3,*pressure.shape) or normal.shape!=(3,)
        or not np.isfinite(pressure).all() or not np.isfinite(velocity).all()
        or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal),1.,rtol=0,atol=1e-12)
        or not math.isfinite(rho0+c0) or rho0<=0 or c0<=0):
        raise ValueError('Finite compatible fields, a unit normal, and positive rho0/c0 are required')
    normal_velocity=np.tensordot(normal,velocity,axes=(0,0))
    return .5*(pressure+rho0*c0*normal_velocity),.5*(pressure-rho0*c0*normal_velocity)


def sampling_summary(times,blades,omega,start,end):
    times=_times(times)
    time_window_weights(times,start,end)
    if isinstance(blades,bool) or int(blades)!=blades or blades<1 or not math.isfinite(float(omega)):
        raise ValueError('Positive integer blade count and finite angular speed are required')
    dt=np.diff(times);bpf=int(blades)*abs(float(omega))/(2*np.pi)
    return {'actual_time_range':[float(times[0]),float(times[-1])],
        'mean_window':[float(start),float(end)],'window_duration':float(end-start),
        'actual_dt_min_median_max':[float(dt.min()),float(np.median(dt)),float(dt.max())],
        'nominal_nyquist_frequency':float(.5/np.median(dt)),
        'maximum_gap_half_sampling_frequency':float(.5/dt.max()),
        'finite_window_frequency_spacing':float(1/(end-start)),
        'kinematic_BPF':float(bpf),'BPF_cycles_in_window':float(bpf*(end-start)),
        'median_samples_per_BPF_period':float(1/(bpf*np.median(dt))) if bpf else None,
        'meaning':'Sampling descriptors and a kinematic reference; neither acoustic separation nor spectral convergence.'}


def core_exterior_mask(horizontal,vertical,coordinate,orientation,config,*,center=(0,0,0),radius=1.35):
    """Display/metric subset: core outside a stated sphere, not an acoustic filter."""
    if orientation not in ('xy','xz','yz') or not math.isfinite(radius) or radius<0:
        raise ValueError('Invalid plane orientation or exterior radius')
    horizontal,vertical=np.asarray(horizontal),np.asarray(vertical)
    center=np.asarray(center,dtype=float)
    if center.shape!=(3,) or not np.isfinite(center).all():raise ValueError('Invalid center')
    hh,vv=np.meshgrid(horizontal,vertical)
    axes={'xy':(0,1,2),'xz':(0,2,1),'yz':(1,2,0)}[orientation]
    xyz=[None]*3;xyz[axes[0]]=hh;xyz[axes[1]]=vv;xyz[axes[2]]=np.full(hh.shape,float(coordinate))
    origin=config.get('origin')
    if origin is None:origin=[-.5*config['length_'+a] for a in 'xyz']
    boundary=config.get('boundary_condition','sponge')
    if boundary=='nonlinear_pml':
        width=config.get('pml_cells')
        if width is None:width=config.get('sponge_cells',0)
    elif boundary=='sponge':width=config.get('sponge_cells',0)
    else:width=0
    width=int(width or 0)
    inside=np.ones(hh.shape,dtype=bool)
    for i,a in enumerate('xyz'):
        h=config['length_'+a]/config['n'+a]
        band=0 if a in config.get('periodic_axes',[]) else width
        inside&=(xyz[i]>=origin[i]+band*h)&(xyz[i]<=origin[i]+config['length_'+a]-band*h)
    outside=sum((xyz[i]-center[i])**2 for i in range(3))>=radius**2
    return inside&outside


def reconstruct_axis_divergence(frame,config):
    """Recover DRP7 3-D divergence on three actual intersecting saved lines.

    Requires all three original native, unstrided p/u planes. Derivatives in the
    missing normal direction come from the other intersecting plane, not a 2-D
    approximation. No off-line field is inferred away from these three lines.
    """
    from .numerics import DRP
    coordinates=[np.asarray(frame[a],dtype=float) for a in 'xyz']
    spacing=[config['length_'+a]/config['n'+a] for a in 'xyz']
    origin=config.get('origin')
    if origin is None:origin=[-.5*config['length_'+a] for a in 'xyz']
    if config.get("mesh"):
        from .mesh import build_mesh
        axes=build_mesh(config["mesh"],config.get("pml_cells"))
        reference=[a.centers for a in axes]
        spacing=[a.h*a.metric for a in axes]
    else:
        reference=[o+(np.arange(config["n"+name])+.5)*h for name,o,h in zip("xyz",origin,spacing)]
    for axis,expected in zip(coordinates,reference):
        if axis.shape!=expected.shape:
            raise ValueError("3-D axis divergence requires complete native stride-one planes")
        if not np.allclose(axis,expected,rtol=0,atol=1e-12):
            raise ValueError("Saved plane coordinates do not match the recorded native configuration")
    fixed=np.array([float(frame['yz_x']),float(frame['xz_y']),float(frame['xy_z'])])
    index=[int(np.argmin(np.abs(axis-value))) for axis,value in zip(coordinates,fixed)]
    if any(abs(axis[i]-value)>1e-12 for axis,i,value in zip(coordinates,index,fixed)):
        raise ValueError('Saved planes do not contain the same actual intersection lines')
    ix,iy,iz=index
    if any(i<3 or i>=len(axis)-3 for i,axis in zip(index,coordinates)):
        raise ValueError('The plane intersection is too close to the derivative boundary')
    xy,xz,yz=[np.asarray(frame['velocity_'+p],dtype=float) for p in ('xy','xz','yz')]
    if (xy.shape!=(3,len(coordinates[1]),len(coordinates[0])) or
        xz.shape!=(3,len(coordinates[2]),len(coordinates[0])) or
        yz.shape!=(3,len(coordinates[2]),len(coordinates[1]))):
        raise ValueError('Native velocity planes have incompatible dimensions')
    pairs=[(xy[:,iy,:],xz[:,iz,:]),(xy[:,:,ix],yz[:,iz,:]),(xz[:,:,ix],yz[:,:,iy])]
    if any(not np.allclose(a,b,rtol=0,atol=2e-13) for a,b in pairs):
        raise ValueError('Native velocity values disagree at saved plane intersections')
    pxy,pxz,pyz=[np.asarray(frame['pressure_'+p],dtype=float) for p in ('xy','xz','yz')]
    if any(not np.isfinite(value).all() for value in (xy,xz,yz,pxy,pxz,pyz)):
        raise ValueError('Nonfinite native plane values')
    pressure_pairs=[(pxy[iy,:],pxz[iz,:]),(pxy[:,ix],pyz[iz,:]),(pxz[:,ix],pyz[:,iy])]
    if any(not np.allclose(a,b,rtol=0,atol=2e-13) for a,b in pressure_pairs):
        raise ValueError('Native pressure values disagree at saved plane intersections')
    def fixed_derivative(field,axis,at,h):
        h=h[at] if np.ndim(h) else h
        return sum(weight*(np.take(field,at+d,axis=axis)-np.take(field,at-d,axis=axis))/h
            for d,weight in enumerate(DRP,1))
    def line_derivative(values,h):
        h=h[3:-3] if np.ndim(h) else h
        result=np.full(values.shape,np.nan)
        result[3:-3]=sum(weight*(values[3+d:len(values)-3+d]-values[3-d:len(values)-3-d])/h
            for d,weight in enumerate(DRP,1))
        return result
    divergence=[
        line_derivative(xy[0,iy,:],spacing[0])+fixed_derivative(xy[1],0,iy,spacing[1])+fixed_derivative(xz[2],0,iz,spacing[2]),
        fixed_derivative(xy[0],1,ix,spacing[0])+line_derivative(xy[1,:,ix],spacing[1])+fixed_derivative(yz[2],0,iz,spacing[2]),
        fixed_derivative(xz[0],1,ix,spacing[0])+fixed_derivative(yz[1],1,iy,spacing[1])+line_derivative(xz[2,:,ix],spacing[2])]
    pressure=[np.asarray(frame['pressure_xy'])[iy,:],np.asarray(frame['pressure_xy'])[:,ix],np.asarray(frame['pressure_xz'])[:,ix]]
    return {a:{'coordinate':axis.copy(),'fixed_xyz':fixed.copy(),'divergence':div,
        'pressure_perturbation':p.copy(),'native_valid':np.isfinite(div)}
        for a,axis,div,p in zip('xyz',coordinates,divergence,pressure)}


__all__=['time_window_weights','trapezoidal_time_mean','linear_characteristic_candidates','sampling_summary','core_exterior_mask','reconstruct_axis_divergence']
