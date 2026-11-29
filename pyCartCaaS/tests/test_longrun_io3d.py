"""Original-grid derivatives, real 3D Q and collective snapshot ownership."""
from pathlib import Path
import numpy as np
import pytest

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.longrun_io import capture_long_frame,sample_indices
from pycartcaas.core3d.state import conservative


def manufactured(solver):
    import torch
    s=solver.state
    zz,yy,xx=np.meshgrid(s.z,s.y,s.x,indexing='ij')
    coordinates=np.stack((xx,yy,zz),axis=-1)
    omega=np.array([.2,-.1,.3])
    velocity=np.moveaxis(np.cross(omega,coordinates),-1,0)
    pressure=1/solver.config.gamma+1e-3*(xx+2*yy+3*zz)
    s.q=conservative(torch.ones_like(s.q[0]),torch.as_tensor(velocity),torch.as_tensor(pressure),
                     solver.config.gamma,s.backend).contiguous()
    return omega


def configuration():
    return CaseConfig3D(nx=24,ny=20,nz=24,length_x=3,length_y=2.5,length_z=3,
                        backend='torch',device='cpu',sponge_cells=0,ns_flag=0)


def test_q_and_curl_from_original_velocity_before_visualization_stride(tmp_path):
    import torch
    solver=DistributedSolver3D.initialize(configuration())
    omega=manufactured(solver);before=solver.state.q.clone()
    path=capture_long_frame(solver,tmp_path,0,geometry={'type':'sphere','radius':.2},
                maximum_axis=12,vortex_maximum_axis=8,vortex_bounds=[[-.5,.5]]*3)
    assert torch.equal(before,solver.state.q)
    with np.load(path,allow_pickle=False) as f:
        assert f['q_criterion_3d'].ndim==3 and min(f['q_criterion_3d'].shape)>2
        np.testing.assert_allclose(f['q_criterion_3d'],np.dot(omega,omega),rtol=1e-6)
        np.testing.assert_allclose(f['vorticity_magnitude_3d'],2*np.linalg.norm(omega),rtol=1e-6)
        assert f['solid_mask_3d'].any()
        # Stored field is untouched even inside display-only solid masking.
        assert (f['q_criterion_3d'][f['solid_mask_3d']]>0).all()
        x,y,z=f['x'],f['y'],f['z']
        expected=1e-3*(x[None,:]+2*y[:,None]+3*float(f['xy_z']))
        np.testing.assert_allclose(f['pressure_xy'],expected,atol=3e-16)
        expected=1e-3*(float(f['yz_x'])+2*y[None,:]+3*z[:,None])
        np.testing.assert_allclose(f['pressure_yz'],expected,atol=3e-16)
        assert f['pressure_yz'].shape==(len(z),len(y))
        assert f['velocity_yz'].shape==(3,len(z),len(y))
        for name in ('vortex_x','vortex_y','vortex_z'):
            delta=np.diff(f[name]);np.testing.assert_allclose(delta,delta[0],rtol=0,atol=1e-15)


def _worker(rank,world,init_file,directory):
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method='file://'+str(init_file),rank=rank,world_size=world)
    try:
        solver=DistributedSolver3D.initialize(configuration());manufactured(solver)
        capture_long_frame(solver,directory,0,geometry={'type':'sphere','radius':.2},maximum_axis=12,
                           vortex_maximum_axis=8,vortex_bounds=[[-.5,.5]]*3)
    finally:dist.destroy_process_group()


def test_two_rank_snapshot_matches_one_rank_across_z_halo(tmp_path):
    import torch.multiprocessing as mp
    solver=DistributedSolver3D.initialize(configuration());manufactured(solver)
    reference=capture_long_frame(solver,tmp_path/'single',0,geometry={'type':'sphere','radius':.2},
        maximum_axis=12,vortex_maximum_axis=8,vortex_bounds=[[-.5,.5]]*3)
    mp.spawn(_worker,args=(2,tmp_path/'group',tmp_path/'distributed'),nprocs=2,join=True)
    with np.load(reference,allow_pickle=False) as a,np.load(tmp_path/'distributed/frames/frame_000000.npz',allow_pickle=False) as b:
        for key in ('pressure_xy','pressure_xz','pressure_yz','speed_xy','speed_xz','speed_yz',
                    'q_criterion_3d','vorticity_magnitude_3d','speed_3d'):
            np.testing.assert_array_equal(a[key],b[key])


def test_sampling_limits_are_uniform_original_integer_strides():
    axis=-3+(np.arange(800)+.5)*.0125
    indices=sample_indices(axis,128,[-.75,5.5])
    assert len(indices)<=128 and (np.diff(indices)==np.diff(indices)[0]).all()
    with pytest.raises(ValueError):sample_indices(axis,7)
