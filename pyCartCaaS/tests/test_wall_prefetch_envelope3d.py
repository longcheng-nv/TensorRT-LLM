from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.wall_prefetch_envelope import finish,prepare
from pycartcaas.core3d.wall_route_envelope import WallRouteEnvelope


def exercise(rank,url):
    dist.init_process_group("gloo",init_method=url,rank=rank,world_size=3,timeout=timedelta(seconds=30))
    control=dist.new_group(backend="gloo")
    try:
        env=WallRouteEnvelope(.1)
        def operators(time):
            if time==3 and rank==1:
                raise ValueError("pose error")
            idx=19 if time==2 and rank==2 else 5
            return SimpleNamespace(normal=torch.tensor([0]),stress=torch.tensor([0])),torch.tensor([idx])
        wall=SimpleNamespace(world=3,_operators=operators,_route_envelope=env,route_support_certified=True)
        original=object()
        keys=torch.tensor([3,5,7])
        frozen=((keys,keys),original,None)
        env.select=lambda w,p,ids: (p,"global rebuild")
        ok=prepare(wall,1,frozen,control,lambda:rank==0)
        miss=prepare(wall,2,frozen,control,lambda:False)
        failed=prepare(wall,3,frozen,control,lambda:False)
        # The worker may already be processing a newer envelope when its
        # consumer reaches the RK stage that uses this older snapshot.
        env.route=object()
        pose,route=finish(wall,ok)
        assert route is original and pose.envelope_positions.tolist()==[1]
        assert env.prefetched_reuses==1 and not wall.route_support_certified
        assert finish(wall,miss)[1]=="global rebuild"
        with pytest.raises(RuntimeError,match="rank 1: ValueError: pose error"):
            finish(wall,failed)
    finally:
        dist.destroy_process_group(control)
        dist.destroy_process_group()


def test_all_ranks_use_the_same_envelope_or_rebuild(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'init').as_uri(),),nprocs=3,join=True,start_method="fork")
