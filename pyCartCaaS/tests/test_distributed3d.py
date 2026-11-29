"""Real process-group verification; no fake rank emulation or global q gather."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
from dataclasses import replace
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.halo import SlabLayout


def _worker(rank,world,init_file,backend,result_file,compiled=False):
    torch.set_num_threads(1)
    if backend=='nccl':torch.cuda.set_device(rank)
    device=f'cuda:{rank}' if backend=='nccl' else 'cpu'
    dist.init_process_group(backend,init_method='file://'+init_file,rank=rank,world_size=world)
    errors=[]
    try:
        combinations=[(0,'composed',True,False),(1,'composed',True,True),
                      (1,'composed',False,True),(1,'direct_laplacian',False,True),
                      (1,'direct_laplacian',True,True)]
        if compiled:combinations=[(1,'composed',False,True),(1,'direct_laplacian',False,True)]
        for ns,scheme,periodic,adaptive in combinations:
            # Uneven slabs exercise indexing; the z=0 cell and probe straddle
            # different rank boundaries in the 1/2/4-rank decompositions.
            c=CaseConfig3D(boundary_condition='sponge',nx=12,ny=11,nz=max(25,world*7+1),length_x=3.,length_y=2.75,length_z=6.25,
                ns_flag=ns,viscous_scheme=scheme,reference_velocity=.2,reynolds=50,
                periodic_axes=('x','y','z') if periodic else (),sponge_cells=0 if periodic else 4,
                sponge_strength=3.,filter_sigma=.03,dc_filter_enabled=adaptive,dc_filter_threshold=1e-6,
                backend='torch',device=device,compile_rhs=compiled,cfl=.2,
                freestream_velocity=(.15,-.04,.06))
            solver=DistributedSolver3D.initialize(c)
            # A small independent single-volume reference exists ONLY in this
            # numerical test, never in DistributedSolver3D or its runner.
            reference=Solver3D.initialize(replace(c,compile_rhs=False))
            b=reference.state.backend;z,y,x=np.meshgrid(reference.state.z,reference.state.y,reference.state.x,indexing='ij')
            phase=1.3*x+.6*y+.8*z
            rho=1+.025*np.sin(phase)+.005*np.cos(5*z)
            velocity=np.stack([c.velocity[i]+.018*np.sin((i+1)*phase)+.006*np.cos(7*z+i) for i in range(3)])
            pressure=1/c.gamma+.02*np.cos(phase)+.006*np.cos(9*z+2*x)
            reference.state.q=conservative(b.asarray(rho),b.asarray(velocity),b.asarray(pressure),c.gamma,b)
            reference._farfield(reference.state.q)
            l=solver.layout
            solver.state.q=reference.state.q[:,l.z_start:l.z_stop].clone()
            np.testing.assert_allclose(solver.initial_integrals,reference.initial_integrals,rtol=3e-15)
            dt_ref=reference.estimate_dt();dt_distributed=solver.estimate_dt()
            assert abs(dt_ref-dt_distributed)<2e-15
            got=solver._rhs(solver.state.q);want=reference._rhs(reference.state.q)[:,l.z_start:l.z_stop]
            rhs_error=float((got-want).abs().max())
            assert rhs_error<2e-13,(rank,ns,scheme,periodic,'rhs',rhs_error)
            probes=np.array([[0.,0.,0.],[reference.state.x[3],reference.state.y[4],reference.state.z[l.z_start]],
                [reference.state.x[-1],reference.state.y[-1],reference.state.z[-1]]])
            # Identical collective point lists on all ranks.
            probes[1,2]=reference.state.z[c.nz//2]-.03
            np.testing.assert_allclose(solver.sample_pressure(probes),reference.sample_pressure(probes),atol=1e-15)
            for iteration in range(3):
                dt=min(solver.estimate_dt(),reference.estimate_dt())*.8
                d=solver.step(dt,filter_scale=.37 if iteration==2 else 1.)
                r=reference.step(dt,filter_scale=.37 if iteration==2 else 1.)
                difference=float((solver.state.q-reference.state.q[:,l.z_start:l.z_stop]).abs().max())
                assert difference<4e-13,(rank,ns,scheme,periodic,iteration,difference)
                for key in ('mass','total_energy','pressure_min','pressure_max','density_min'):
                    assert abs(d[key]-r[key])<5e-12,(key,d[key],r[key])
                np.testing.assert_allclose(d['momentum'],r['momentum'],atol=4e-13)
            # Global validation propagates one rank's invalid state to EVERY rank.
            saved=solver.state.q.clone()
            if rank==world-1:solver.state.q[0,4,4,4]=-1.
            caught=False
            try:solver._validate(solver.state.q)
            except FloatingPointError:caught=True
            assert caught
            solver.state.q=saved
            padded=solver.refresh_halos()
            assert padded.shape==(5,l.local_nz+12,c.ny,c.nx)
            assert solver.state.q.is_contiguous()
            maximum=torch.tensor([rhs_error,difference],device=device,dtype=torch.float64)
            dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
            errors.append(dict(ns_flag=ns,scheme=scheme,periodic=periodic,adaptive=adaptive,
                               rhs_max_error=float(maximum[0]),step_max_error=float(maximum[1])))
        dist.barrier()
        if rank==0:Path(result_file).write_text(json.dumps({'backend':backend,'world_size':world,'compiled':compiled,'cases':errors},indent=2))
    finally:dist.destroy_process_group()


def _run(tmp_path,backend,world=2,compiled=False):
    filename=str(tmp_path/'init');result=str(tmp_path/'result.json')
    mp.spawn(_worker,args=(world,filename,backend,result,compiled),nprocs=world,join=True)
    report=json.loads(Path(result).read_text());assert len(report['cases'])>=2
    return report


def test_layout_balanced_ownership_and_no_thin_fallback():
    layouts=[SlabLayout(53,12,13,r,8) for r in range(8)]
    assert [l.z_start for l in layouts]==[0,7,14,21,28,35,41,47]
    assert layouts[-1].z_stop==53
    assert sum(l.local_nz for l in layouts)==53
    with pytest.raises(ValueError,match='at least halo_width'):SlabLayout(40,12,13,0,8)
    with pytest.raises(ValueError,match='six q halo'):SlabLayout(40,12,13,0,2,3)


def test_two_process_gloo_full_step_parity(tmp_path):_run(tmp_path,'gloo')


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Needs two CUDA GPUs and NCCL')
def test_two_gpu_nccl_full_step_parity(tmp_path):_run(tmp_path,'nccl')


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Needs two CUDA GPUs and NCCL')
def test_two_gpu_compiled_full_step_parity(tmp_path):_run(tmp_path,'nccl',compiled=True)



def _coupled_worker(rank,world,filename,backend):
    torch.set_num_threads(1)
    if backend=='nccl':torch.cuda.set_device(rank)
    device=f'cuda:{rank}' if backend=='nccl' else 'cpu'
    dist.init_process_group(backend,init_method='file://'+filename,rank=rank,world_size=world)
    try:
        from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
        from pycartcaas.core3d.ib import ImmersedBoundary3D
        from pycartcaas.geometry3d import generate_surface
        for kind,ns in [('sphere',1),('car',1),('rotor',0),('rotor',1)]:
            c=CaseConfig3D(boundary_condition='sponge',nx=18,ny=18,nz=26,length_x=1.8,length_y=1.8,length_z=2.6,
                ns_flag=ns,viscous_scheme='direct_laplacian',reference_velocity=.2,reynolds=100,
                periodic_axes=('x','y','z'),sponge_cells=0,filter_sigma=.02,
                dc_filter_enabled=True,backend='torch',device=device)
            s=DistributedSolver3D.initialize(c);r=Solver3D.initialize(c)
            specs={'sphere':dict(type='sphere',radius=.23),
                   'car':dict(type='car',length=.8,width=.5,height=.35),
                   'rotor':dict(type='rotor',blades=3,radius=.4,root_radius=.12,chord=.16,pitch_degrees=18.)}
            mesh=generate_surface(specs[kind],.2 if kind=='sphere' else .16)
            options=dict(ns_flag=ns,density_mode='exact',tolerance=1e-11,
                omega=(.4,.1,.2) if kind=='rotor' else (0.,0.,0.))
            s.ib=DistributedImmersedBoundary3D(mesh,s.global_axes,owned_z_start=s.layout.z_start,
                                              owned_z_stop=s.layout.z_stop,**options)
            r.ib=ImmersedBoundary3D(mesh,(r.state.x,r.state.y,r.state.z),**options)
            z,y,x=np.meshgrid(r.state.z,r.state.y,r.state.x,indexing='ij')
            b=r.state.backend
            rho=1+.02*np.sin(x+2*y+z)
            velocity=np.stack([c.velocity[i]+.01*np.cos(x+i*y+2*z) for i in range(3)])
            pressure=1/c.gamma+.006*np.cos(9*z+2*x)
            r.state.q=conservative(b.asarray(rho),b.asarray(velocity),b.asarray(pressure),c.gamma,b)
            l=s.layout;s.state.q=r.state.q[:,l.z_start:l.z_stop].clone()
            s.project_initial_boundary(.001);r.project_initial_boundary(.001)
            for step in range(3):
                actual=s.step(.001);expected=r.step(.001)
                torch.testing.assert_close(s.state.q,r.state.q[:,l.z_start:l.z_stop],rtol=0.,atol=3e-13)
                for name in ('force','torque','work_rate','surface_work_rate','projection_dissipation_rate'):
                    np.testing.assert_allclose(actual['ib'][name],expected['ib'][name],rtol=2e-10,atol=5e-11)
                assert actual['ib']['force_on_body']==actual['ib']['force']
                assert actual['ib']['exact_energy_identity_error']<1e-10
                assert actual['ib']['wall_slip_linf']<1e-9
    finally:dist.destroy_process_group()


def test_two_process_gloo_real_body_coupled_ssprk(tmp_path):
    mp.spawn(_coupled_worker,args=(2,str(tmp_path/'init-coupled'),'gloo'),nprocs=2,join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Needs two CUDA GPUs and NCCL')
def test_two_gpu_real_body_coupled_ssprk(tmp_path):
    mp.spawn(_coupled_worker,args=(2,str(tmp_path/'init-coupled'),'nccl'),nprocs=2,join=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Small-grid real-process distributed fluid parity')
    parser.add_argument('--backend',choices=('gloo','nccl'),default='gloo')
    parser.add_argument('--world-size',type=int,default=2)
    parser.add_argument('--compiled',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='pycart-distributed-parity-') as directory:
        report=_run(Path(directory),args.backend,args.world_size,args.compiled)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
