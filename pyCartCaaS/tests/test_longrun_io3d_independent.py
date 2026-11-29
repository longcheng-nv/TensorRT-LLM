"""Nonlinear full-grid DRP oracle distinguishes sampling from differentiation."""
import numpy as np
import torch

from pycartcaas.core3d import CaseConfig3D,conservative
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.longrun_io import capture_long_frame,sample_indices,solid_mask
from pycartcaas.core3d.numerics import derivative


def test_nonlinear_q_uses_original_grid_before_decimation_and_all_planes(tmp_path):
    cfg=CaseConfig3D(nx=24,ny=24,nz=24,length_x=3.,length_y=3.,length_z=3.,
        backend='torch',device='cpu',periodic_axes=('x','y','z'),sponge_cells=0)
    solver=DistributedSolver3D.initialize(cfg)
    z,y,x=np.meshgrid(solver.state.z,solver.state.y,solver.state.x,indexing='ij');k=2*np.pi/3
    rho=1.+.025*np.cos(k*(x+y+z))
    velocity=np.stack((.11*np.sin(k*(3*x+2*z)),.07*np.cos(k*(2*y-z)),.05*np.sin(k*(3*z+x+y))))
    pressure=1/cfg.gamma+.002*np.cos(k*(x+2*y+z))
    solver.state.q=conservative(torch.as_tensor(rho),torch.as_tensor(velocity),torch.as_tensor(pressure),cfg.gamma,solver.state.backend)
    actual_velocity=solver.state.velocity.numpy()
    # A_ij=du_i/dx_j. Compute the invariant with a tensor contraction rather
    # than copying the writer's hand-expanded component expression.
    gradient=np.stack([derivative(actual_velocity,cfg.spacing[j],-1-j,True) for j in range(3)],axis=1)
    q=-.5*np.einsum('ij...,ji...->...',gradient,gradient)
    curl=np.stack((gradient[2,1]-gradient[1,2],gradient[0,2]-gradient[2,0],gradient[1,0]-gradient[0,1]))
    omega=np.sqrt(np.sum(curl*curl,axis=0))
    ix,iy,iz=[sample_indices(a,8) for a in solver.global_axes]
    path=capture_long_frame(solver,tmp_path,0,geometry={'type':'sphere','radius':.2},maximum_axis=8,vortex_maximum_axis=8)
    with np.load(path) as frame:
        np.testing.assert_allclose(frame['q_criterion_3d'],q[np.ix_(iz,iy,ix)].astype(np.float32),rtol=2e-6,atol=1e-7)
        np.testing.assert_allclose(frame['vorticity_magnitude_3d'],omega[np.ix_(iz,iy,ix)].astype(np.float32),rtol=2e-6,atol=1e-7)
        kxy,jxz,iyz=[int(np.argmin(abs(a))) for a in (solver.state.z,solver.state.y,solver.state.x)]
        # Plane sampling may preserve the exact three-plane intersection by
        # replacing a nearby display node. Use recorded physical coordinates,
        # independently of the uniform vortex-volume sampling above.
        plane_ix,plane_iy,plane_iz=[np.array([np.argmin(abs(axis-value)) for value in frame[key]])
            for axis,key in zip(solver.global_axes,('x','y','z'))]
        assert iyz in plane_ix and jxz in plane_iy and kxy in plane_iz
        p=solver.state.p.numpy()-1/cfg.gamma
        np.testing.assert_allclose(frame['pressure_xy'],p[kxy][np.ix_(plane_iy,plane_ix)],atol=2e-16,rtol=0)
        np.testing.assert_allclose(frame['pressure_xz'],p[:,jxz][np.ix_(plane_iz,plane_ix)],atol=2e-16,rtol=0)
        np.testing.assert_allclose(frame['pressure_yz'],p[:,:,iyz][np.ix_(plane_iz,plane_iy)],atol=2e-16,rtol=0)
        assert frame['q_criterion_3d'].dtype==np.float32 and frame['pressure_xy'].dtype==np.float64
        assert bool(frame['no_global_cfd_field_gather'])
    decimated=actual_velocity[:,iz][:,:,iy][:,:,:,ix]
    wrong=np.stack([derivative(decimated,3*cfg.spacing[j],-1-j,True) for j in range(3)],axis=1)
    wrong_q=-.5*np.einsum('ij...,ji...->...',wrong,wrong)
    assert np.max(abs(wrong_q-q[np.ix_(iz,iy,ix)]))>.05


def test_closed_car_display_mask_matches_known_profile_and_thin_rotor_has_no_volume():
    x=np.array([-.8,0.,.8]);y=np.array([-.6,0.,.6]);z=np.array([-.4,0.,.4])
    car=solid_mask(x,y,z,dict(type='car',length=2.,width=1.,height=1.))
    assert car[1,1,1]
    assert not car[:,0].any() and not car[:,2].any()
    assert not car[2,1,2]  # above the front hood, outside the cabin roof
    assert car[0,1,2]      # lower front body
    assert not solid_mask(x,y,z,dict(type='rotor')).any()
