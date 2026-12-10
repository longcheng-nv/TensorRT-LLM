"""Both ends of a skipped face must prove the original six layers and forwarded edges."""
from datetime import timedelta
from types import SimpleNamespace
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.rhs_halo import RhsHaloExchange


def exercise(rank,uri):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=uri,rank=rank,world_size=4,timeout=timedelta(seconds=60))
    try:
        cfg=SimpleNamespace(gamma=1.4,velocity=(0.,0.,.2))
        for periodic in ((),('x','y')):
            layout=BrickLayout((27,29,13),(2,2,1),rank,periodic,brick_rank_map=(0,3,1,2))
            seed=torch.ones(layout.owned_shape,dtype=torch.float64)
            os.environ.pop('PCC_RHS_REFERENCE_FACES',None)
            raw=RhsHaloExchange(layout,seed,flow_config=cfg)
            os.environ['PCC_RHS_REFERENCE_FACES']='all'
            other=RhsHaloExchange(layout,seed,flow_config=cfg)
            policy=other._reference_faces
            assert policy is not None
            saw_partial=False
            for step in range(9):
                q=policy.reference.expand_as(seed).clone()
                if step in (1,5):
                    # Source is quiet on the Y primary face of its X neighbour.
                    # A nonreference word still has to cross the forwarded X/Y edge.
                    if rank==0:q[1,4,-1,-1]=-0.
                elif step in (2,7):
                    if rank in (1,3):q[4,:,0,:]=2.1
                elif step==3:
                    q[2,3:5,3:5,3:5]=float('nan')
                elif step==4:
                    q[1].fill_(rank+1)
                elif step==6:
                    q=q.transpose(1,2).contiguous().transpose(1,2)
                for obj in (other,raw):
                    obj.out.fill_(float('nan'))
                before=policy.skipped
                expected=raw(q).clone()
                obtained=other(q)
                assert torch.equal(expected.view(torch.int64),obtained.view(torch.int64)),(step,rank)
                missed=policy.skipped-before
                if step==0:assert missed==len(policy.requirements)
                if step==4:assert missed==0
                saw_partial |= 0<missed<len(policy.requirements)
            if periodic:
                saw=torch.tensor(int(saw_partial))
                dist.all_reduce(saw,op=dist.ReduceOp.MAX)
                assert bool(saw)
            assert policy.calls==9
        os.environ.pop('PCC_RHS_REFERENCE_FACES',None)
    finally:
        dist.destroy_process_group()


def test_reference_restore_and_edge_transition_including_periodic_peer(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'gloo').as_uri(),),nprocs=4,join=True,start_method='fork')


def validate_exchange(rank,uri):
    from unittest.mock import patch
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.brick_wall import RotorWallOwners

    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=45))
    try:
        cfg=SimpleNamespace(gamma=1.4,velocity=(0.,0.,.2))
        layout=BrickLayout((27,13,11),(2,1,1),rank,("x",))
        q=torch.ones(layout.owned_shape,dtype=torch.float64)
        with patch.dict(os.environ,PCC_RHS_REFERENCE_FACES="all"):
            native=RhsHaloExchange(layout,q,flow_config=cfg)
            merged=RhsHaloExchange(layout,q,flow_config=cfg)
        cert=merged._reference_faces
        solver=SimpleNamespace(ib=None,pml_coefficients=None,_reference_verdict=cert,world_size=2,process_group=None)
        solver._reduce=lambda v,op:DistributedSolver3D._reduce(solver,v,op)
        wall=RotorWallOwners.__new__(RotorWallOwners)
        wall.group=None;wall.world=2;wall.stage_scalar_observer=None
        wall._finish_projection=lambda *args:{}
        wall.combined_stage_verdicts=0
        trials=0
        for wall_check in (False,True):
            for mode in ("uniform","edge","bad","interior"):
                q.copy_(cert.reference.expand_as(q))
                if rank==1 and mode=="edge":q[0,2,3,-4]=1.01
                if rank==0 and mode=="interior":q[1,0,1,6]=-.12
                expected=native(q).clone()
                solver.ib=wall if wall_check else None
                if wall_check:
                    sums=torch.tensor([1.,-2.],dtype=torch.float64)
                    ready=dist.all_reduce(sums,async_op=True)
                    values=torch.tensor([-.25,0.],dtype=torch.float64)
                    wall._pending_stage_verdict=(sums,values,ready,None,None,(),{})
                solver._local_valid=lambda _:torch.tensor(mode!="bad" or rank==0)
                if mode=="bad":
                    try:DistributedSolver3D._validate_coupled(solver,q,None)
                    except FloatingPointError:pass
                    else:raise AssertionError("A peer failed validation")
                    assert cert.report is None
                else:
                    DistributedSolver3D._validate_coupled(solver,q,None)
                    assert cert.stage_q is q
                    with patch.object(dist,"all_gather_into_tensor",side_effect=AssertionError("extra collective")):
                        actual=merged(q)
                    assert cert.report is None and torch.equal(expected.view(torch.int64),actual.view(torch.int64))
                    trials+=1
        assert cert.reused_verdicts==trials
    finally:dist.destroy_process_group()


def test_certificates_share_min_and_wall_max_without_an_extra_collective(tmp_path):
    mp.start_processes(validate_exchange,args=((tmp_path/'control').as_uri(),),nprocs=2,join=True,start_method='fork')
