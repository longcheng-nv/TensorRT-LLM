import json
import numpy as np
import pytest
from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.acoustic_io import capture_acoustic_frame,plane_layout
from pycartcaas.core3d.state import conservative

PLANES={name:[-.5,0.,.5] for name in ('xy','xz','yz')}


def config():
    return CaseConfig3D(nx=24,ny=20,nz=24,length_x=3,length_y=2.5,length_z=3,
        backend='torch',device='cpu',sponge_cells=0,ns_flag=0)


def manufactured(solver):
    import torch
    zz,yy,xx=np.meshgrid(solver.state.z,solver.state.y,solver.state.x,indexing='ij')
    rho=1+.01*(xx+yy+zz);pressure=1/solver.config.gamma+.001*(xx+2*yy+3*zz)
    velocity=np.array([.07*xx,-.02*yy,.05*zz])
    solver.state.q=conservative(torch.as_tensor(rho),torch.as_tensor(velocity),
        torch.as_tensor(pressure),solver.config.gamma,solver.state.backend).contiguous()


def test_nine_real_planes_capture_pressure_density_and_native_divergence(tmp_path):
    import torch
    solver=DistributedSolver3D.initialize(config());manufactured(solver);before=solver.state.q.clone()
    path=capture_acoustic_frame(solver,tmp_path,0,geometry={'type':'sphere','radius':.2},planes=PLANES,maximum_axis=12)
    assert torch.equal(before,solver.state.q)
    with np.load(path,allow_pickle=False) as data:
        records=json.loads(str(data['planes_json']));assert len(records)==9
        assert bool(data['no_global_cfd_field_gather'])
        for row in records:
            key=row['id'];h,v=np.meshgrid(data[key+'_horizontal'],data[key+'_vertical'])
            xyz={row['horizontal_axis']:h,row['vertical_axis']:v,row['normal_axis']:row['actual_coordinate']}
            np.testing.assert_allclose(data[key+'_pressure'],.001*(xyz['x']+2*xyz['y']+3*xyz['z']),atol=5e-16)
            np.testing.assert_allclose(data[key+'_density'],1+.01*(xyz['x']+xyz['y']+xyz['z']),atol=5e-16)
            # Verify original-grid differentiation in cells clear of the rim.
            clear=np.ones(h.shape,dtype=bool)
            for a in 'xyz':clear&=np.abs(xyz[a])<.85
            np.testing.assert_allclose(data[key+'_divergence'][clear],.1,rtol=2e-6,atol=1e-12)
            assert data[key+'_pressure'].dtype==np.float64


def _worker(rank,world,init_file,directory):
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method='file://'+str(init_file),rank=rank,world_size=world)
    try:
        solver=DistributedSolver3D.initialize(config());manufactured(solver)
        capture_acoustic_frame(solver,directory,0,geometry={'type':'rotor'},planes=PLANES,maximum_axis=12)
    finally:dist.destroy_process_group()


def test_two_rank_multi_plane_capture_matches_serial_native_values(tmp_path):
    import torch.multiprocessing as mp
    solver=DistributedSolver3D.initialize(config());manufactured(solver)
    path=capture_acoustic_frame(solver,tmp_path/'single',0,geometry={'type':'rotor'},planes=PLANES,maximum_axis=12)
    mp.spawn(_worker,args=(2,tmp_path/'group',tmp_path/'two'),nprocs=2,join=True)
    with np.load(path,allow_pickle=False) as a,np.load(tmp_path/'two/acoustic_frames/frame_000000.npz',allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        for key in a.files:np.testing.assert_array_equal(a[key],b[key])


def test_invalid_or_duplicate_native_plane_requests_rejected():
    axes=[np.linspace(-1,1,20)]*3
    with pytest.raises(ValueError):plane_layout(axes,{'xy':[2.]})
    with pytest.raises(ValueError):plane_layout(axes,{'xy':[0.,.000001]})
