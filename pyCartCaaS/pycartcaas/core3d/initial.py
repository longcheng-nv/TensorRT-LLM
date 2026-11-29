"""Analytic sphere initial velocities with explicit farfield compatibility.

The compact field modifies the radial streamfunction/vector potential, rather
than multiplying a velocity perturbation by a cutoff. It is divergence-free
in the continuum, zero inside the sphere and exactly uniform outside its
transition radius. Uniform initial pressure is still an impulsive finite-Re
initial condition; acoustic stationarity or a well-prepared steady NS state is
not asserted.
"""
from __future__ import annotations
import math
import numpy as np


def stokes_velocity(x,y,z,velocity=(.3,0.,0.),*,radius=.5,center=(0.,0.,0.)):
    """Classical incompressible creeping-flow sphere field, zero inside."""
    x,y,z=np.broadcast_arrays(x,y,z)
    rvec=np.stack((x-center[0],y-center[1],z-center[2]))
    distance=np.sqrt(np.sum(rvec*rvec,axis=0));safe=np.maximum(distance,radius)
    n=rvec/safe[None];a=radius/safe
    aa=1-.75*a-.25*a**3;bb=-.75*a+.75*a**3
    u=np.asarray(velocity,dtype=float).reshape((3,)+(1,)*x.ndim)
    result=aa[None]*u+bb[None]*np.sum(u*n,axis=0)[None]*n
    return result*(distance>radius)[None]


def stokes_sphere_velocity(points,velocity=(.2,0.,0.),radius=.5,center=(0.,0.,0.)):
    """Legacy ``points[...,3] -> velocity[...,3]`` sphere-field interface."""
    points=np.asarray(points,dtype=float)
    velocity=np.asarray(velocity,dtype=float)
    center=np.asarray(center,dtype=float)
    if (points.shape[-1:]!=(3,) or velocity.shape!=(3,) or center.shape!=(3,) or
            not np.isfinite(points).all() or not np.isfinite(velocity).all() or not np.isfinite(center).all()):
        raise ValueError('Finite points[...,3], velocity[3], center[3] required')
    if not np.isfinite(radius) or radius<=0:
        raise ValueError('radius must be positive')
    result=stokes_velocity(points[...,0],points[...,1],points[...,2],velocity,radius=radius,center=center)
    return np.moveaxis(result,0,-1)


def compact_stokes_velocity(x,y,z,velocity=(.3,0.,0.),*,radius=.5,center=(0.,0.,0.),
                            transition_inner=.9,transition_outer=1.5):
    """Divergence-free radial vector-potential transition to uniform flow.

    F_stokes=1/2-3a/(4r)+a^3/(4r^3), F=1/2+f(F_stokes-1/2),
    u=(2F+rF')U-rF'(U.n)n. The C3 seventh-order smoothstep f equals
    one for r<=transition_inner and zero for r>=transition_outer.
    Coordinates broadcast, allowing bounded z-chunk initialization. All
    returned values are float64. At r>=transition_outer the result equals U
    exactly, not just asymptotically. The caller must keep that radius clear
    of the physical sponge and the full derivative support.
    """
    parameters=(radius,transition_inner,transition_outer,*center,*velocity)
    if len(center)!=3 or len(velocity)!=3 or not all(math.isfinite(float(v)) for v in parameters):
        raise ValueError('Finite radius, transition radii, xyz center and xyz velocity required')
    if not 0<radius<transition_inner<transition_outer:
        raise ValueError('Require 0 < sphere radius < transition_inner < transition_outer')
    x,y,z=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float),np.asarray(z,dtype=float))
    rvec=np.stack((x-center[0],y-center[1],z-center[2]))
    distance=np.sqrt(np.sum(rvec*rvec,axis=0));safe=np.maximum(distance,radius)
    n=rvec/safe[None];ratio=radius/safe
    f_stokes=.5-.75*ratio+.25*ratio**3
    derivative_stokes=.75*radius/safe**2-.75*radius**3/safe**4
    t=np.clip((distance-transition_inner)/(transition_outer-transition_inner),0.,1.)
    cutoff=1-t**4*(35+t*(-84+t*(70-20*t)))
    cutoff_prime=-140*t**3*(1-t)**3/(transition_outer-transition_inner)
    f=.5+cutoff*(f_stokes-.5)
    fprime=cutoff*derivative_stokes+cutoff_prime*(f_stokes-.5)
    u=np.asarray(velocity,dtype=float).reshape((3,)+(1,)*x.ndim)
    result=(2*f+safe*fprime)[None]*u-(safe*fprime)[None]*np.sum(u*n,axis=0)[None]*n
    return result*(distance>radius)[None]


__all__=['stokes_velocity','stokes_sphere_velocity','compact_stokes_velocity']


def compact_wake_perturbation(x,y,z,*,radius=.5,center=(0.,0.,0.),wake_center=(.8,0.,0.),
                              widths=(.7,.5,.5),wall_width=.15,
                              transition_inner=.9,transition_outer=1.5,transverse_ratio=.37):
    """Unnormalized divergence-free compact wake seed from an analytic curl.

    phi=Gaussian*W(r)*cutoff(r), W=1-exp(-((r-a)/wall_width)^2) outside
    and zero inside. W=W'=0 at the wall. For A=(0,-b*phi,phi), return
    curl(A)=(phi_y+b*phi_z,-phi_x,-b*phi_x). The seed is exactly zero
    outside transition_outer and on/inside the sphere. A caller may normalize
    its global maximum speed once and add the exact kinetic-energy increment,
    preserving pressure. This is a one-time initial perturbation, not forcing.
    """
    parameters=(radius,*center,*wake_center,*widths,wall_width,transition_inner,transition_outer,transverse_ratio)
    if len(center)!=3 or len(wake_center)!=3 or len(widths)!=3 or not all(math.isfinite(float(v)) for v in parameters):
        raise ValueError('Finite xyz seed and sphere parameters required')
    if min(widths)<=0 or wall_width<=0 or not 0<radius<transition_inner<transition_outer:
        raise ValueError('Require positive widths and radius < transition_inner < transition_outer')
    x,y,z=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float),np.asarray(z,dtype=float))
    xyz=np.stack((x,y,z));shape=(3,)+(1,)*x.ndim
    relative=xyz-np.asarray(center).reshape(shape);r=np.sqrt(np.sum(relative*relative,axis=0));safe=np.maximum(r,radius)
    normal=relative/safe[None]
    wake_relative=xyz-np.asarray(wake_center).reshape(shape)
    inv_width2=1/np.asarray(widths,dtype=float).reshape(shape)**2
    gaussian=np.exp(-np.sum(wake_relative*wake_relative*inv_width2,axis=0))
    grad_gaussian=-2*wake_relative*inv_width2*gaussian[None]
    wall_distance=np.maximum(r-radius,0.)
    exponent=np.exp(-(wall_distance/wall_width)**2)
    wall=np.where(r>radius,1-exponent,0.)
    wall_prime=np.where(r>radius,2*wall_distance/wall_width**2*exponent,0.)
    t=np.clip((r-transition_inner)/(transition_outer-transition_inner),0.,1.)
    cutoff=1-t**4*(35+t*(-84+t*(70-20*t)))
    cutoff_prime=-140*t**3*(1-t)**3/(transition_outer-transition_inner)
    grad=grad_gaussian*(wall*cutoff)[None]+gaussian[None]*(wall_prime*cutoff+wall*cutoff_prime)[None]*normal
    return np.stack((grad[1]+transverse_ratio*grad[2],-grad[0],-transverse_ratio*grad[0]))


__all__.append('compact_wake_perturbation')


def initialize_stokes_sphere(solver,radius=.5,center=(0.,0.,0.)):
    """Initialize the legacy global Stokes field on an existing solver.

    Retained public API for the original harness and external callers. Density
    and thermodynamic pressure in the physical interior are preserved; the
    original frozen farfield is reapplied afterwards. Momentum and total energy
    are rebuilt in bounded chunks, with no whole-field pressure copy. This
    global asymptotic Stokes field does not satisfy
    a finite uniform farfield, so the original startup-boundary inconsistency
    remains explicit. New compatible runs use compact_stokes_velocity instead.
    """
    if not math.isfinite(float(radius)) or radius<=0 or len(center)!=3 or not all(math.isfinite(float(v)) for v in center):
        raise ValueError('Sphere radius must be positive and center must be finite xyz')
    state=solver.state;backend=state.backend;gamma=solver.config.gamma
    depth=max(1,min(16,2_000_000//(len(state.x)*len(state.y))))
    for first in range(0,len(state.z),depth):
        stop=min(first+depth,len(state.z))
        z,y,x=np.meshgrid(state.z[first:stop],state.y,state.x,indexing='ij')
        velocity=backend.asarray(stokes_velocity(x,y,z,solver.config.velocity,radius=radius,center=center))
        rho=state.q[0,first:stop]
        internal=state.q[4,first:stop]-.5*(state.q[1:4,first:stop]**2).sum(axis=0)/rho
        state.q[1:4,first:stop]=rho[None]*velocity
        state.q[4,first:stop]=internal+.5*rho*(velocity*velocity).sum(axis=0)
    solver._farfield(state.q)
    solver.initial_integrals=solver._integrals()


__all__.append('initialize_stokes_sphere')
