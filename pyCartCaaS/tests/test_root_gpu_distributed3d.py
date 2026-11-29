"""Actual two-rank coupled stepping with root-only GPU influence solvers."""
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank,filename):
    from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.ib import ImmersedBoundary3D
    from pycartcaas.geometry3d import generate_surface
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',init_method='file://'+filename,rank=rank,world_size=2,timeout=timedelta(seconds=120))
    try:
        for kind,ns,large in [('sphere',1,False),('car',1,False),('rotor',0,False),('rotor',1,False),('sphere',1,True)]:
            if large:
                import cupy
            cfg = CaseConfig3D(nx=18,ny=18,nz=26,length_x=1.8,length_y=1.8,length_z=2.6,
                ns_flag=ns,reference_velocity=.2,reynolds=100,viscous_scheme='direct_laplacian',
                periodic_axes=('x','y','z'),sponge_cells=0,filter_sigma=.01,dc_filter_enabled=True,
                backend='torch',device=f'cuda:{rank}')
            solver,reference = DistributedSolver3D.initialize(cfg),Solver3D.initialize(cfg)
            specifications = {'sphere':dict(type='sphere',radius=.23),
                'car':dict(type='car',length=.8,width=.5,height=.35),
                'rotor':dict(type='rotor',blades=3,radius=.4,root_radius=.12,chord=.16,pitch_degrees=18.)}
            mesh = generate_surface(specifications[kind],.2 if kind=='sphere' else .16)
            options = dict(ns_flag=ns,density_mode='exact',tolerance=1e-12,
                omega=(.4,.1,.2) if kind=='rotor' else (0.,0.,0.))
            solver.ib = DistributedImmersedBoundary3D(mesh,solver.global_axes,
                owned_z_start=solver.layout.z_start,owned_z_stop=solver.layout.z_stop,
                linear_solver='root_gpu',root_gpu_dense_limit=0 if large else 2048,
                root_gpu_block_size=8,**options)
            reference.ib = ImmersedBoundary3D(mesh,(reference.state.x,reference.state.y,reference.state.z),**options)
            z,y,x = np.meshgrid(reference.state.z,reference.state.y,reference.state.x,indexing='ij')
            backend = reference.state.backend
            rho = 1.+.02*np.sin(x+2*y+z)
            velocity = np.stack([cfg.velocity[i]+.01*np.cos(x+i*y+2*z) for i in range(3)])
            pressure = 1/cfg.gamma+.006*np.cos(7*z+2*x)
            reference.state.q = conservative(backend.asarray(rho),backend.asarray(velocity),backend.asarray(pressure),cfg.gamma,backend)
            layout = solver.layout
            solver.state.q = reference.state.q[:,layout.z_start:layout.z_stop].clone()
            solver.project_initial_boundary(.001)
            reference.project_initial_boundary(.001)
            for step in range(3):
                actual,expected = solver.step(.001),reference.step(.001)
                torch.testing.assert_close(solver.state.q,reference.state.q[:,layout.z_start:layout.z_stop],rtol=0.,atol=5e-12)
                for name in ('force','torque','work_rate','surface_work_rate','projection_dissipation_rate'):
                    np.testing.assert_allclose(actual['ib'][name],expected['ib'][name],rtol=1e-9,atol=3e-10)
                assert actual['ib']['wall_error_max']<1e-10
                assert actual['ib']['exact_energy_identity_error']<1e-11
                assert actual['ib']['root_gpu_strategy']==('spatial_block_pcg' if large else 'small_dense')
                assert actual['ib']['root_gpu_allocated_ranks']==[0]
                if rank==0:
                    assert solver.ib._root_gpu_solver is not None
                    assert solver.ib._factor is None
                else:
                    assert solver.ib._root_gpu_solver is None
                    assert solver.ib.matrix is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Needs two CUDA GPUs and NCCL')
def test_two_gpu_root_only_strategies_full_coupled_ssprk(tmp_path):
    pytest.importorskip('cupy')
    mp.spawn(_worker,args=(str(tmp_path/'init'),),nprocs=2,join=True)
