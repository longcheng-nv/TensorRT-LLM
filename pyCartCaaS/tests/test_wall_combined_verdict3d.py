from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_wall import RotorWallOwners
from pycartcaas.core3d.wall_stage_loads import RKWallLoads


def exercise_load_batch(rank,rendezvous):
    dist.init_process_group("gloo",init_method=rendezvous,rank=rank,world_size=2,timeout=timedelta(seconds=30))
    try:
        w=RotorWallOwners.__new__(RotorWallOwners)
        w.group,w.world=None,2
        w.marker_count,w.surface_owner_count=7,2
        w.body_names=["front"]
        w.wall_model=SimpleNamespace(height=.1)
        w.nic_bytes={"read":0,"returned":0,"full_return":0}
        w.combined_stage_verdicts=0
        seen=[]
        w.stage_scalar_observer=lambda *stats:seen.append(stats)
        w._stage_loads=RKWallLoads(lambda:stage)
        for fail in ("none","flow2","wall3","none"):
            reports=[]
            prior=w.stage_load_reductions
            for stage in (1,2,3):
                prev=len(seen)
                err="failed PCG" if fail=="wall3" and stage==3 and rank else None
                sums=torch.arange(29,dtype=torch.float64)+rank+stage
                extrema=torch.tensor([rank+.25,.01,25+rank,2.,3.,-41.,float(err is not None)],dtype=torch.float64)
                assert w._begin_wall_sum(sums) is None
                d={}
                w._pending_stage_verdict=(sums,extrema,None,err,None,(1,2,3),d)
                if fail=="wall3" and stage==3:
                    try:
                        w.finish_stage_validation(torch.tensor(True))
                        raise AssertionError("missing wall failure")
                    except RuntimeError as e:
                        assert "rank 1: failed PCG" in str(e)
                    assert d=={} and len(seen)==prev
                    break
                fail_here=fail=="flow2" and stage==2
                assert w.finish_stage_validation(torch.tensor(not(fail_here and rank==0)),provisional=fail_here)==(not fail_here)
                assert len(seen)==prev+1 and seen[-1]==(1.25,.01,26)
                reports.append(d)
                if fail_here:
                    assert w._retry_flow_verdict
                    break
            for number,d in enumerate(reports,1):
                assert d["force"]==[1.+2*number,3.+2*number,5.+2*number]
                assert d["linear_iterations"]==26
            assert w.stage_load_reductions==prior+1
            assert not w._stage_loads.records
    finally:
        dist.destroy_process_group()


def test_three_stage_wall_loads_accept_retry_and_projection_error(tmp_path):
    mp.start_processes(exercise_load_batch,args=("file://"+str(tmp_path/"loads"),),
                       nprocs=2,join=True,start_method="fork")


def exercise(rank,rendezvous):
    dist.init_process_group("gloo",init_method=rendezvous,rank=rank,world_size=2,timeout=timedelta(seconds=30))
    try:
        w=RotorWallOwners.__new__(RotorWallOwners)
        w.group,w.world=None,2
        w.marker_count,w.surface_owner_count=7,2
        w.body_names=['front']
        w.wall_model=SimpleNamespace(height=.1)
        w.nic_bytes={'read':0,'returned':0,'full_return':0}
        w.combined_stage_verdicts=0
        calls=[]
        w.stage_scalar_observer=lambda *v:calls.append(v)
        for cause in ("ok","flow","both","wall","ok"):
            msg="failed PCG" if cause in ("wall","both") and rank==1 else None
            valid=not(cause in ("flow","both") and rank==0)
            sums=torch.arange(29,dtype=torch.float64)+rank
            extrema=torch.tensor([.003+rank,.02,35+rank,1.,2.,-120.+rank,float(msg is not None)],
                                 dtype=torch.float64)
            done=dist.all_reduce(sums,async_op=True)
            counter=int(w.combined_stage_verdicts)
            temp={}
            w._pending_stage_verdict=(sums,extrema,done,msg,None,(1,2,3),temp)
            if cause in ("both","wall"):
                try:
                    w.finish_stage_validation(torch.tensor(valid))
                    raise AssertionError('wall failure was lost')
                except RuntimeError as exc:
                    assert str(exc)=='wall correction: rank 1: failed PCG'
                assert len(calls)==counter and not temp
            else:
                cfl=[]
                rates=torch.tensor([rank+1.,4.-rank,2+rank*.5,0.02+0.01*rank],dtype=torch.float64)
                assert w.finish_stage_validation(torch.tensor(valid),following_cfl=(rates,cfl))==(cause=='ok')
                assert len(cfl)==1 and list(cfl[0])==[2.,4.,2.5,.03]
                assert temp['force']==[1.,3.,5.] and temp['linear_iterations']==36
                assert temp['wall_model']['probe_yplus_min']==119.
                assert len(calls)==counter+1
            assert w._pending_stage_verdict is None
    finally: dist.destroy_process_group()


def test_joint_flow_wall_global_verdict(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'gloo').as_uri(),),nprocs=2,start_method='fork')
