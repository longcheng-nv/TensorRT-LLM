from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.rhs_fabric_groups import RhsFabricGroups,rank_groups


def exercise(rank,url):
    dist.init_process_group("gloo",init_method=url,rank=rank,world_size=4,timeout=timedelta(seconds=35))
    hosts=["a","a","b","c"]
    members=rank_groups(hosts,dict(version=1,ib_host_groups=[["a","b"],["x","y"]]))[0]
    group=dist.new_group(ranks=members,backend="gloo")
    fabric=RhsFabricGroups(rank,hosts,dist.group.WORLD,members if rank in members else [],
                           group if rank in members else None)
    try:
        for k in (0,1):
            peers={side:((rank+side)%4 if k==0 else rank^2) for side in (-1,1)}
            def values(src,dst,side):
                n=0 if k and (src+side)%3==0 else 2+src
                return torch.full((n,),100*src+10*dst+side)
            packets={side:(peer,values(rank,peer,side),torch.empty_like(values(peer,rank,-side)))
                     for side,peer in peers.items()}
            fabric.exchange(packets,omit_empty=True)
            for side,(peer,_,received) in packets.items():
                assert torch.equal(received,values(peer,rank,-side))
        if rank<3:assert fabric.bytes["ib_tx"]>0
        if rank==3:assert fabric.bytes["ib_tx"]==0
        assert fabric.bytes["world_tx"]>0
    finally:
        fabric.close()
        dist.destroy_process_group()


def test_multiple_fabrics_empty_tails_and_periodic_twins(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'init').as_uri(),),nprocs=4,join=True,start_method="fork")


def test_intersect_actual_allocation_and_reject_overlapping_groups():
    assert rank_groups(["x","x","z"],dict(version=1,ib_host_groups=[["x","absent"]]))==[]
    with pytest.raises(ValueError,match="disjoint"):
        rank_groups(["x","y","z"],dict(version=1,ib_host_groups=[["x","y"],["z","x"]]))
