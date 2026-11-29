"""Real Gloo capture/checkpoint tests, including a 2->1 rank restart."""
from __future__ import annotations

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

from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.distributed_io import capture_frame, load_checkpoint, save_checkpoint
from pycartcaas.core3d.numerics import derivative


def _config(periodic):
    return CaseConfig3D(boundary_condition='sponge',nx=20, ny=18, nz=26, length_x=2., length_y=1.8, length_z=2.6,
        backend='torch', device='cpu', ns_flag=0, periodic_axes=('x','y','z') if periodic else (),
        sponge_cells=0, filter_sigma=.01, cfl=.2)


def _analytic(axes, cfg):
    z,y,x = np.meshgrid(axes[2],axes[1],axes[0],indexing='ij')
    rho = 1.+.025*np.sin(2*x+y+3*z)
    velocity = np.stack((.12+.025*np.sin(9*z+x), .03*np.cos(4*z+2*y),
                         .02*np.sin(3*x-y)+.015*np.cos(5*z)))
    pressure = 1/cfg.gamma+.015*np.cos(x+2*y+3*z)
    q = np.empty((5,)+rho.shape)
    q[0],q[1:4] = rho,rho*velocity
    q[4] = pressure/(cfg.gamma-1)+.5*rho*np.sum(velocity**2,axis=0)
    return q


def _full_analytic(axes, cfg):
    q = _analytic(axes,cfg)
    reference = np.array([1.,*cfg.velocity,1/(cfg.gamma*(cfg.gamma-1))+.5*sum(v*v for v in cfg.velocity)])
    for axis,name in ((-1,'x'),(-2,'y'),(-3,'z')):
        if name in cfg.periodic_axes:
            continue
        for rim in (slice(0,3),slice(-3,None)):
            select = [slice(None)]*4
            select[axis] = rim
            q[tuple(select)] = reference[:,None,None,None]
    return q


def _attach_rotor(solver):
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.geometry3d import generate_surface
    mesh = generate_surface(dict(type='rotor',blades=3,radius=.35,root_radius=.12,
        chord=.15,pitch_degrees=15.),.16)
    omega = (.2,.1,.4)
    solver.boundary_signature = {'surface_sha256':hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest(),
        'omega':list(omega),'density_mode':'exact'}
    solver.ib = DistributedImmersedBoundary3D(mesh,solver.global_axes,
        owned_z_start=solver.layout.z_start,owned_z_stop=solver.layout.z_stop,
        ns_flag=0,omega=omega,density_mode='exact',distribution_flag=3,tolerance=1e-12)


def _check_frame(path, q, axes, cfg, maximum_axis):
    index = lambda n: np.unique(np.linspace(0,n-1,min(n,maximum_axis)).round().astype(np.int64))
    ix,iy,iz = (index(len(axis)) for axis in axes)
    k,j = int(np.argmin(abs(axes[2]))),int(np.argmin(abs(axes[1])))
    velocity = q[1:4]/q[0]
    pressure = (cfg.gamma-1)*(q[4]-.5*np.sum(q[1:4]**2,axis=0)/q[0])
    gradient = [derivative(velocity,cfg.spacing[axis],-1-axis,('x','y','z')[axis] in cfg.periodic_axes) for axis in range(3)]
    curl = np.stack((gradient[1][2]-gradient[2][1],gradient[2][0]-gradient[0][2],gradient[0][1]-gradient[1][0]))
    norm = np.sqrt(np.sum(curl**2,axis=0))
    with np.load(path,allow_pickle=False) as frame:
        np.testing.assert_array_equal(frame['x'],axes[0][ix])
        np.testing.assert_array_equal(frame['y'],axes[1][iy])
        np.testing.assert_array_equal(frame['z'],axes[2][iz])
        np.testing.assert_allclose(frame['vorticity_xy'],norm[k][np.ix_(iy,ix)],rtol=0.,atol=3e-15)
        np.testing.assert_allclose(frame['pressure_xy'],(pressure[k]-1/cfg.gamma)[np.ix_(iy,ix)],rtol=0.,atol=3e-16)
        np.testing.assert_allclose(frame['pressure_xz'],(pressure[:,j]-1/cfg.gamma)[np.ix_(iz,ix)],rtol=0.,atol=3e-16)
        np.testing.assert_allclose(frame['velocity_xz'],velocity[:,:,j][:,iz][:,:,ix],rtol=0.,atol=3e-16)
        assert frame['vorticity_xy'].shape==(len(iy),len(ix))
        assert frame['pressure_xz'].shape==(len(iz),len(ix))
        assert int(frame['iteration'])==7 and float(frame['time'])==.37
        assert 'DRP7' in str(frame['vorticity_method'])


def _worker(rank, init_method, directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=init_method,rank=rank,world_size=2,timeout=timedelta(seconds=90))
    output = Path(directory)
    reports = []
    try:
        for name,periodic,rotor in (('periodic',True,False),('rim',False,False),('rotor',True,True)):
            cfg = _config(periodic)
            solver = DistributedSolver3D.initialize(cfg)
            solver.state.q.copy_(torch.as_tensor(_analytic((solver.state.x,solver.state.y,solver.state.z),cfg)))
            solver._farfield(solver.state.q)
            solver.state.time,solver.state.iteration,solver.last_dt = .37,7,.003
            if rotor:
                _attach_rotor(solver)
                solver.project_initial_boundary(.001)
            solver.initial_integrals = solver._integrals()
            case = output/name
            path = capture_frame(solver,case,0,maximum_axis=9)
            if rank==0:
                if not rotor:
                    _check_frame(path,_full_analytic(solver.global_axes,cfg),solver.global_axes,cfg,9)
                assert solver.layout.z_stop-1==int(np.argmin(abs(solver.global_axes[2])))
            else:
                assert path is None
            plane_bytes = 5*cfg.nx*cfg.ny*8
            manifest = save_checkpoint(solver,case/'checkpoint',maximum_chunk_bytes=2*plane_bytes)
            pristine = solver.state.q.clone()
            solver.state.q.copy_(solver.reference)
            load_checkpoint(solver,manifest)
            torch.testing.assert_close(solver.state.q,pristine,rtol=0.,atol=0.)
            assert solver.state.time==.37 and solver.state.iteration==7 and solver.last_dt==.003
            if name=='periodic':
                # One rank's filesystem failure must reach every rank rather
                # than leaving peers in a metadata gather or the next step.
                blocker = case/'not_a_directory'
                if rank==0:
                    blocker.write_text('block')
                dist.barrier()
                with pytest.raises(RuntimeError,match='frame write'):
                    capture_frame(solver,blocker,1,maximum_axis=9)
                with pytest.raises(RuntimeError,match='checkpoint chunk write'):
                    save_checkpoint(solver,case/'ok_unused' if rank==0 else blocker,
                        maximum_chunk_bytes=2*plane_bytes)
                torch.testing.assert_close(solver.state.q,pristine,rtol=0.,atol=0.)
                # Damage a chunk belonging only to rank1. Validation is done
                # collectively before either rank overwrites its current q.
                data = json.loads(manifest.read_text())
                broken = manifest.parent/data['parts'][-1]['path']
                original = None
                if rank==0:
                    original = broken.read_bytes()
                    broken.write_bytes(original+b'damaged')
                dist.barrier()
                solver.state.q.copy_(solver.reference)
                before_bad_load = solver.state.q.clone()
                with pytest.raises(RuntimeError,match='checksum'):
                    load_checkpoint(solver,manifest)
                torch.testing.assert_close(solver.state.q,before_bad_load,rtol=0.,atol=0.)
                if rank==0:
                    broken.write_bytes(original)
                dist.barrier()
                load_checkpoint(solver,manifest)
            # Save independent rank-owned oracle pieces after a coupled
            # continuation, so a new single-rank solver can verify repartition.
            diagnostic = solver.step(.001)
            np.savez_compressed(case/f'oracle_rank{rank}.npz',q=solver.state.q.numpy())
            if rank==0:
                (case/'oracle_diagnostic.json').write_text(json.dumps(diagnostic))
                data = json.loads(manifest.read_text())
                assert data['writer_world_size']==2
                assert len(data['parts'])==14
                assert all(p['uncompressed_state_bytes']<=2*plane_bytes for p in data['parts'])
                reports.append({'name':name,'periodic':periodic,'rotor':rotor,'config':asdict(cfg),
                    'maximum_axis':9,'frame':str(path),'checkpoint':str(manifest)})
            dist.barrier()
        if rank==0:
            (output/'result.json').write_text(json.dumps(reports,indent=2))
    except Exception:
        import traceback
        (output/f'worker{rank}.error').write_text(traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_capture_and_chunk_restart_repartition(tmp_path):
    torch.set_num_threads(1)
    mp.spawn(_worker,args=('file://'+str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    reports = json.loads((tmp_path/'result.json').read_text())
    assert len(reports)==3
    assert not dist.is_initialized()  # Single-rank recovery needs no group.
    for case in reports:
        values = case['config']
        values['periodic_axes'] = tuple(values['periodic_axes'])
        cfg = CaseConfig3D(**values)
        solver = DistributedSolver3D.initialize(cfg)
        if case['rotor']:
            _attach_rotor(solver)
        metadata = load_checkpoint(solver,case['checkpoint'])
        assert metadata['writer_world_size']==2 and solver.layout.world_size==1
        assert solver.state.time==.37 and solver.state.iteration==7
        # Same physical state yields the same pressure and original-grid curl
        # slices after the process count changes, including the rotating case.
        second = capture_frame(solver,tmp_path/(case['name']+'_single'),0,maximum_axis=9)
        with np.load(case['frame']) as old,np.load(second) as new:
            for key in ('pressure_xy','vorticity_xy','pressure_xz','velocity_xz','time','iteration'):
                np.testing.assert_array_equal(new[key],old[key])
        diagnostic = solver.step(.001)
        pieces = []
        for rank in range(2):
            with np.load(tmp_path/case['name']/f'oracle_rank{rank}.npz') as data:
                pieces.append(data['q'])
        np.testing.assert_allclose(solver.state.q.numpy(),np.concatenate(pieces,axis=1),rtol=0.,atol=5e-14)
        reference = json.loads((tmp_path/case['name']/'oracle_diagnostic.json').read_text())
        np.testing.assert_allclose(diagnostic['momentum'],reference['momentum'],rtol=0.,atol=3e-14)
        if case['rotor']:
            np.testing.assert_allclose(diagnostic['ib']['force'],reference['ib']['force'],rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(solver.ib.points,solver.ib.geometry(.371)[0],rtol=0.,atol=1e-15)


def test_checkpoint_rejects_small_bound_and_invalid_global_coverage(tmp_path):
    solver = DistributedSolver3D.initialize(_config(True))
    plane_bytes = 5*solver.config.nx*solver.config.ny*8
    with pytest.raises(RuntimeError,match='at least one z plane'):
        save_checkpoint(solver,tmp_path,maximum_chunk_bytes=plane_bytes-1)
    manifest = save_checkpoint(solver,tmp_path,maximum_chunk_bytes=2*plane_bytes)
    data = json.loads(manifest.read_text())
    data['parts'].insert(1,data['parts'][0].copy())
    manifest.write_text(json.dumps(data))
    before = solver.state.q.clone()
    with pytest.raises(RuntimeError,match='overlap or gap'):
        load_checkpoint(solver,manifest)
    torch.testing.assert_close(solver.state.q,before,rtol=0.,atol=0.)
