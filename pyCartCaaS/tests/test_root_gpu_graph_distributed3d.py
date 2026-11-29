"""Real two-rank NS SSPRK comparison of graph and original root execution."""
from datetime import timedelta
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank,filename,boundary,scheme):
    from pycartcaas.core3d import CaseConfig3D,conservative
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.geometry3d import generate_surface
    torch.set_num_threads(1);torch.cuda.set_device(rank)
    dist.init_process_group('nccl',init_method='file://'+filename,rank=rank,world_size=2,
        timeout=timedelta(seconds=120))
    try:
        cfg=CaseConfig3D(nx=18,ny=18,nz=26,length_x=1.8,length_y=1.8,length_z=2.6,
            ns_flag=1,reference_velocity=.2,reynolds=100,viscous_scheme=scheme,
            periodic_axes=('x','y','z') if boundary=='periodic' else (),
            boundary_condition='nonlinear_pml',pml_cells=4,sponge_cells=0,filter_sigma=.01,dc_filter_enabled=True,
            backend='torch',device=f'cuda:{rank}',compile_rhs=scheme=='energy_stable')
        reference=DistributedSolver3D.initialize(cfg);actual=DistributedSolver3D.initialize(cfg)
        mesh=generate_surface(dict(type='sphere',radius=.23),.2)
        for solver,batch in [(reference,0),(actual,8)]:
            solver.ib=DistributedImmersedBoundary3D(mesh,solver.global_axes,
                owned_z_start=solver.layout.z_start,owned_z_stop=solver.layout.z_stop,
                ns_flag=1,density_mode='exact',distribution_flag=3,linear_solver='root_gpu',
                root_gpu_dense_limit=0,root_gpu_graph_batch_size=batch,tolerance=1e-10)
            z,y,x=np.meshgrid(solver.state.z,solver.state.y,solver.state.x,indexing='ij')
            rho=1.+.02*np.sin(x+2*y+z)
            velocity=np.stack([cfg.velocity[i]+.01*np.cos(x+i*y+2*z) for i in range(3)])
            pressure=1/cfg.gamma+.006*np.cos(7*z+2*x)
            backend=solver.state.backend
            solver.state.q=conservative(backend.asarray(rho),backend.asarray(velocity),
                backend.asarray(pressure),cfg.gamma,backend)
            solver.project_initial_boundary(.001)
        for _ in range(4):
            expected,observed=reference.step(.001),actual.step(.001)
            torch.testing.assert_close(actual.state.q,reference.state.q,rtol=0.,atol=5e-12)
            if boundary=='nonlinear_pml':
                torch.testing.assert_close(actual.state.pml_aux,reference.state.pml_aux,rtol=0.,atol=5e-12)
            for name in ('force','torque','work_rate','surface_work_rate','projection_dissipation_rate'):
                np.testing.assert_allclose(observed['ib'][name],expected['ib'][name],rtol=1e-9,atol=3e-10)
            assert observed['ib']['root_gpu_execution']=='cuda_graph_raw_fp64'
            assert observed['ib']['root_gpu_graph_batch_size']==8
            assert observed['ib']['wall_error_max']<1e-9
            assert observed['ib']['exact_energy_identity_error']<1e-11
            if rank:
                assert actual.ib._root_gpu_solver is None and actual.ib.matrix is None
            else:
                assert actual.ib._root_gpu_solver._graph_execution.graph is not None
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Needs two idle CUDA GPUs')
@pytest.mark.parametrize('boundary,scheme',[('periodic','direct_laplacian'),
    ('nonlinear_pml','direct_laplacian'),('nonlinear_pml','energy_stable')])
def test_two_rank_four_complete_ns_ssprk_steps_match_original_execution(tmp_path,boundary,scheme):
    pytest.importorskip('cupy')
    mp.spawn(_worker,args=(str(tmp_path/'init'),boundary,scheme),nprocs=2,join=True)
