"""Real rank-owned nonlinear-PML coupling, seams, and portable full-state I/O."""
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.distributed_io import save_checkpoint,load_checkpoint
from pycartcaas.core3d.halo import SlabLayout,owned_physical_rim


def configuration(axis=0,ns=0,scheme='composed',device='cpu',compiled=False):
    velocity=[0.,0.,0.];velocity[axis]=.15
    return CaseConfig3D(nx=30,ny=32,nz=31,length_x=3.,length_y=3.2,length_z=3.1,
        boundary_condition='nonlinear_pml',pml_cells=11,pml_sigma_max=20.,
        freestream_velocity=tuple(velocity),reference_velocity=.2,ns_flag=ns,reynolds=100.,
        viscous_scheme=scheme,filter_sigma=.01,dc_filter_enabled=True,
        backend='torch',device=device,compile_rhs=compiled)


def initialize_test_state(solver):
    state=solver.state;cfg=solver.config;b=state.backend
    z,y,x=np.meshgrid(state.z,state.y,state.x,indexing='ij');phase=1.2*x+.7*y+.8*z
    rho=1.+.012*np.sin(phase)
    velocity=np.stack([cfg.velocity[j]+.006*np.cos((j+1)*phase) for j in range(3)])
    pressure=1/cfg.gamma+.004*np.cos(phase)
    state.q=conservative(b.asarray(rho),b.asarray(velocity),b.asarray(pressure),cfg.gamma,b)
    solver._farfield(state.q)
    # Signed auxiliary data in active bands exercise restart/coupled dynamics;
    # they are not an extra forcing in the production initialization.
    for j in range(3):
        sigma=solver.pml_coefficients.sigma[j]
        if hasattr(solver,'layout') and j==2:sigma=sigma[solver.layout.owned_slice]
        state.pml_aux[j]=b.asarray(np.stack([.0002*(j+1)*(i+1)*np.sin(phase+.3) for i in range(5)]))*(sigma>0)
    solver._farfield_aux(state.pml_aux)


def _source_hashes():
    root=Path(__file__).resolve().parents[1]/'pycartcaas/core3d'
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
        'config.py','pml.py','numerics.py','numerics_gpu.py','solver.py','state.py',
        'distributed.py','halo.py','distributed_io.py','energy_viscosity.py',
        'viscous_laplacian.py')}


def _worker(rank,world,init_file,directory,backend='gloo',compiled=False):
    torch.set_num_threads(1)
    if backend=='nccl':torch.cuda.set_device(rank)
    device=f'cuda:{rank}' if backend=='nccl' else 'cpu'
    dist.init_process_group(backend,init_method='file://'+init_file,rank=rank,world_size=world,
        timeout=timedelta(seconds=180))
    output=Path(directory);reports=[]
    try:
        cases=[(0,0,'composed'),(1,0,'composed'),(2,0,'composed'),(0,1,'composed'),
               (2,1,'direct_laplacian'),(0,1,'energy_stable'),(2,1,'energy_stable')]
        if compiled:cases=[(0,1,'energy_stable')]
        for number,(axis,ns,scheme) in enumerate(cases):
            cfg=configuration(axis,ns,scheme,device,compiled)
            actual=DistributedSolver3D.initialize(cfg)
            # A full small-volume oracle exists only in this verification test.
            values=asdict(cfg);values['compile_rhs']=False
            reference=Solver3D.initialize(CaseConfig3D(**values))
            initialize_test_state(reference)
            l=actual.layout
            actual.state.q=reference.state.q[:,l.z_start:l.z_stop].clone()
            actual.state.pml_aux=reference.state.pml_aux[:,:,l.z_start:l.z_stop].clone()
            with pytest.raises(ValueError):
                actual._rhs_coupled(actual.state.q,None if rank==world-1 else actual.state.pml_aux)
            torch.testing.assert_close(actual.pml_coefficients.viscosity_mask[l.owned_slice],
                reference.pml_coefficients.viscosity_mask[l.z_start:l.z_stop],rtol=0.,atol=0.)
            assert abs(actual.estimate_dt()-reference.estimate_dt())<3e-15
            dq,da=actual._rhs_coupled(actual.state.q,actual.state.pml_aux)
            rq,ra=reference._rhs_coupled(reference.state.q,reference.state.pml_aux)
            rhs_q=float((dq-rq[:,l.z_start:l.z_stop]).abs().max())
            rhs_aux=float((da-ra[:,:,l.z_start:l.z_stop]).abs().max())
            assert rhs_q<4e-13 and rhs_aux<4e-13
            qerror=aerror=0.
            for step in range(4):
                observed=actual.step(.0001);expected=reference.step(.0001)
                qerror=max(qerror,float((actual.state.q-reference.state.q[:,l.z_start:l.z_stop]).abs().max()))
                aerror=max(aerror,float((actual.state.pml_aux-reference.state.pml_aux[:,:,l.z_start:l.z_stop]).abs().max()))
                assert qerror<8e-13 and aerror<8e-13
                assert observed['pml']['auxiliary_halo_exchange'] is False
            if rank>0:
                # x/y PML variables remain dynamic on internal z faces. The
                # right z-layer itself crosses a seam in the3-rank geometry.
                assert bool((actual.state.pml_aux[0,:,0,4,4]!=0).any())
            maximum=torch.tensor([rhs_q,rhs_aux,qerror,aerror],device=device,dtype=torch.float64)
            dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
            record={'axis_mean':('x','y','z')[axis],'ns_flag':ns,'viscous_scheme':scheme,
                'rhs_q_linf':float(maximum[0]),'rhs_aux_linf':float(maximum[1]),
                'q_linf':float(maximum[2]),'aux_linf':float(maximum[3]),'steps':4,
                'internal_seams_are_not_boundaries':True,'auxiliary_halo_exchange':False}
            if ns and scheme=='direct_laplacian':
                record['stability_scope']='Legacy discrete equivalence only; binary-mu PML interface is not stability-qualified'
            reports.append(record)
            if number==0 and not compiled:
                folder=output/'restart';plane_bytes=5*cfg.nx*cfg.ny*8
                manifest=save_checkpoint(actual,folder,maximum_chunk_bytes=2*plane_bytes)
                before_q=actual.state.q.clone();before_a=actual.state.pml_aux.clone()
                actual.state.q.copy_(actual.reference);actual.state.pml_aux.zero_()
                load_checkpoint(actual,manifest)
                torch.testing.assert_close(actual.state.q,before_q,rtol=0.,atol=0.)
                torch.testing.assert_close(actual.state.pml_aux,before_a,rtol=0.,atol=0.)
                actual.step(.0001)
                np.savez_compressed(output/f'continued_rank{rank}.npz',q=actual.state.q.cpu().numpy(),
                    pml_aux=actual.state.pml_aux.cpu().numpy())
            saved_q=actual.state.q.clone();saved_a=actual.state.pml_aux.clone();clock=actual.state.time
            if rank==world-1:actual.state.pml_aux[0,0,0,4,4]=float('nan')
            with pytest.raises(FloatingPointError):actual.step(.0001)
            assert actual.state.time==clock
            torch.testing.assert_close(actual.state.q,saved_q,rtol=0.,atol=0.)
            restored=saved_a.clone()
            if rank==world-1:restored[0,0,0,4,4]=float('nan')
            torch.testing.assert_close(actual.state.pml_aux,restored,rtol=0.,atol=0.,equal_nan=True)
            # Failed-stage rollback restores the actual supplied initial state;
            # this diagnostic fault is cleared explicitly for the next case.
            actual.state.q=saved_q;actual.state.pml_aux=saved_a
        if rank==0:
            (output/'report.json').write_text(json.dumps({'status':'passed','backend':backend,
                'world_size':world,'compiled':compiled,'cases':reports,'source_sha256':_source_hashes(),
                'auxiliary_validation_failure_propagates':True},indent=2))
    finally:dist.destroy_process_group()


def test_real_three_rank_gloo_pml_q_aux_stage_parity_and_restart(tmp_path):
    mp.spawn(_worker,args=(3,str(tmp_path/'group'),str(tmp_path)),nprocs=3,join=True)
    report=json.loads((tmp_path/'report.json').read_text());assert len(report['cases'])==7
    manifest=json.loads((tmp_path/'restart/manifest.json').read_text())
    assert manifest['schema']=='pycartcaas.distributed-checkpoint.v2'
    assert {part['direction'] for part in manifest['aux_parts']}=={0,1,2}
    assert all(part['uncompressed_state_bytes']<=manifest['maximum_requested_chunk_bytes'] for part in manifest['aux_parts'])
    cfg=CaseConfig3D.from_dict(manifest['config'])
    single=DistributedSolver3D.initialize(cfg)
    load_checkpoint(single,tmp_path/'restart')
    single.step(.0001)
    pieces=[];auxpieces=[]
    for rank in range(3):
        with np.load(tmp_path/f'continued_rank{rank}.npz') as data:
            pieces.append(data['q']);auxpieces.append(data['pml_aux'])
    np.testing.assert_allclose(single.state.q.numpy(),np.concatenate(pieces,axis=1),rtol=0.,atol=8e-13)
    np.testing.assert_allclose(single.state.pml_aux.numpy(),np.concatenate(auxpieces,axis=2),rtol=0.,atol=8e-13)
    mp.spawn(_repartition_worker,args=(2,str(tmp_path/'repartition_group'),str(tmp_path)),nprocs=2,join=True)
    newq=[];newa=[]
    for rank in range(2):
        with np.load(tmp_path/f'repartitioned_rank{rank}.npz') as data:
            newq.append(data['q']);newa.append(data['pml_aux'])
    np.testing.assert_allclose(np.concatenate(newq,axis=1),np.concatenate(pieces,axis=1),rtol=0.,atol=8e-13)
    np.testing.assert_allclose(np.concatenate(newa,axis=2),np.concatenate(auxpieces,axis=2),rtol=0.,atol=8e-13)


def _incident_worker(rank, directory, backend):
    from pycartcaas.core3d.incident import PlaneWaveIncidence, acoustic_wave
    torch.set_num_threads(1)
    root = Path(directory)
    device = 'cpu'
    if backend=='nccl':
        torch.cuda.set_device(rank)
        device=f'cuda:{rank}'
    dist.init_process_group(backend, init_method='file://'+str(root/'group'), rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        for boundary in ('nonlinear_pml', 'sponge'):
            cfg = CaseConfig3D(nx=30, ny=16, nz=19, length_x=3., length_y=2., length_z=2.,
                               freestream_velocity=(.3,.15,-.1), periodic_axes=('y','z'),
                               pml_cells=7, sponge_cells=7, boundary_condition=boundary,
                               ns_flag=1, viscous_scheme='energy_stable', reynolds=200.,
                               backend='torch', device=device, filter_sigma=.01)
            reference = Solver3D.initialize(cfg)
            local = DistributedSolver3D.initialize(cfg)
            kz = 2*np.pi/cfg.length_z
            for solver in (reference,local):
                modes = []
                for kx in (-3.,3.):
                    k = (kx,0.,kz)
                    modes.append(acoustic_wave(cfg.velocity, np.dot(cfg.velocity,k)+np.linalg.norm(k), k, 1.e-3j))
                solver.set_incident_field(PlaneWaveIncidence(solver,modes))
            slab = slice(local.layout.z_start,local.layout.z_stop)
            for step in range(4):
                reference.step(.001)
                report = local.step(.001)
                torch.testing.assert_close(local.state.q, reference.state.q[:,slab], atol=2.e-13, rtol=0.)
                if boundary=='nonlinear_pml':
                    torch.testing.assert_close(local.state.pml_aux,reference.state.pml_aux[:,:,slab],atol=2.e-13,rtol=0.)
                    assert report['pml']['auxiliary_halo_exchange']
                if step==1:
                    save_checkpoint(local,root/boundary)
                    local = DistributedSolver3D.initialize(cfg)
                    load_checkpoint(local,root/boundary)
                    assert len(local.incident.waves)==2
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('backend',['gloo',pytest.param('nccl',marks=pytest.mark.skipif(
    torch.cuda.device_count()<2,reason='requires two CUDA GPUs'))])
def test_oblique_incident_faces_distributed_sponge_and_pml_restart(tmp_path,backend):
    mp.spawn(_incident_worker,args=(str(tmp_path),backend),nprocs=2,join=True)


def _repartition_worker(rank,world,init_file,directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+init_file,rank=rank,world_size=world,
        timeout=timedelta(seconds=90))
    try:
        root=Path(directory);manifest=json.loads((root/'restart/manifest.json').read_text())
        solver=DistributedSolver3D.initialize(CaseConfig3D.from_dict(manifest['config']))
        load_checkpoint(solver,root/'restart');solver.step(.0001)
        np.savez_compressed(root/f'repartitioned_rank{rank}.npz',q=solver.state.q.numpy(),
            pml_aux=solver.state.pml_aux.numpy())
    finally:dist.destroy_process_group()


def test_owned_aux_rim_does_not_freeze_internal_slab_faces():
    for rank in range(3):
        layout=SlabLayout(31,32,30,rank,3)
        aux=torch.ones((3,5,layout.local_nz,32,30),dtype=torch.float64)
        owned_physical_rim(aux,layout)
        if rank>0:assert bool((aux[:,:,0,4,4]==1).all())
        if rank<2:assert bool((aux[:,:,-1,4,4]==1).all())
        assert not bool(aux[...,:3].any())


@pytest.mark.parametrize('damage',['hash','nonfinite','out_of_band','terminal_rim','missing_group','gap','model','header'])
def test_auxiliary_checkpoint_faults_do_not_overwrite_any_target_field(tmp_path,damage):
    import io,zipfile
    solver=DistributedSolver3D.initialize(configuration());initialize_test_state(solver)
    solver.step(.0001)
    path=save_checkpoint(solver,tmp_path,maximum_chunk_bytes=2*5*solver.config.nx*solver.config.ny*8)
    metadata=json.loads(path.read_text())
    part=next(item for item in metadata['aux_parts'] if item['direction']==0 and item['z_start']==4)
    if damage=='model':metadata['pml']['sigma_max']+=1
    elif damage=='missing_group':metadata['aux_parts']=[item for item in metadata['aux_parts'] if item['direction']!=1]
    elif damage=='gap':metadata['aux_parts'].remove(part)
    else:
        payload=path.parent/part['path']
        if damage=='hash':payload.write_bytes(payload.read_bytes()+b'bad')
        elif damage=='header':
            header=io.BytesIO();np.lib.format.write_array_header_1_0(header,
                {'descr':'<f8','fortran_order':False,'shape':(5,1000000,32,30)})
            with zipfile.ZipFile(payload,'w') as archive:archive.writestr('pml_aux.npy',header.getvalue())
        else:
            with np.load(payload) as archive:aux=archive['pml_aux']
            if damage=='nonfinite':aux[0,0,4,4]=np.nan
            elif damage=='out_of_band':aux[0,0,4,15]=.1
            else:aux[0,0,4,0]=.1
            np.savez_compressed(payload,pml_aux=aux)
        if damage!='hash':
            part['sha256']=hashlib.sha256(payload.read_bytes()).hexdigest();part['bytes']=payload.stat().st_size
    path.write_text(json.dumps(metadata))
    solver.state.q.copy_(solver.reference);solver.state.pml_aux.zero_()
    beforeq=solver.state.q.clone();beforea=solver.state.pml_aux.clone();clock=solver.state.time
    with pytest.raises(RuntimeError):load_checkpoint(solver,path)
    torch.testing.assert_close(solver.state.q,beforeq,rtol=0.,atol=0.)
    torch.testing.assert_close(solver.state.pml_aux,beforea,rtol=0.,atol=0.)
    assert solver.state.time==clock


def test_legacy_missing_boundary_is_sponge_and_cannot_become_pml(tmp_path):
    from dataclasses import replace
    legacy=replace(configuration(),boundary_condition='sponge',sponge_cells=4,pml_cells=None)
    solver=DistributedSolver3D.initialize(legacy)
    path=save_checkpoint(solver,tmp_path)
    manifest=json.loads(path.read_text())
    for name in ('boundary_condition','pml_cells','pml_sigma_max','pml_exponent','pml_formulation'):
        manifest['config'].pop(name,None)
    path.write_text(json.dumps(manifest))
    assert CaseConfig3D.from_dict(manifest['config']).boundary_condition=='sponge'
    load_checkpoint(solver,path)
    nonlinear=DistributedSolver3D.initialize(configuration())
    with pytest.raises(RuntimeError,match='boundary_condition'):
        load_checkpoint(nonlinear,path)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Needs two idle CUDA GPUs')
@pytest.mark.parametrize('compiled',[False,True])
def test_two_rank_nccl_pml_q_and_aux_eager_compiled_parity(tmp_path,compiled):
    mp.spawn(_worker,args=(2,str(tmp_path/'group'),str(tmp_path),'nccl',compiled),nprocs=2,join=True)
