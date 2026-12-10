from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.brick_wall import RotorWallOwners
from pycartcaas.core3d.wall_route_control import HostRouteControl
from pycartcaas.core3d.wall_request_delta import DeltaHostRouteControl
from pycartcaas.core3d.wall_gpu_requests import DeviceRequestHistory


def test_gloo_pose_requests_and_collective_failure(tmp_path):
    mp.start_processes(exercise, args=(str(Path(tmp_path)/'init'),), nprocs=2, start_method='fork')


def exercise(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        group=dist.new_group(backend='gloo')
        wall=RotorWallOwners.__new__(RotorWallOwners)
        wall.layout=BrickLayout((32,16,16),(2,1,1),rank,(),(2,1,1))
        wall.rank,wall.world,wall.group=rank,2,None
        wall.sparse_exchange=True
        wall.route_support_certified=True
        wall.support_checks_skipped=0
        for cells in (2**31,2**31+1):
            ctrl=HostRouteControl(cells,group)
            assert ctrl.dtype==(torch.int32 if cells==2**31 else torch.int64)
            signs=torch.tensor([cells-1,~(cells-1)],dtype=torch.int64)
            assert torch.equal(ctrl.query(signs,[0,2] if rank==0 else [2,0],
                                [0,2] if rank==0 else [2,0]),signs)
        for empty in (False,True):
            ids=torch.arange(2+rank,70,4,dtype=torch.int64) if rank==0 or not empty else torch.empty(0,dtype=torch.int64)
            seq=torch.arange(len(ids))
            pose=SimpleNamespace(normal=seq[::3],stress=seq[1::3]) if len(ids) else None
            ctrl=HostRouteControl(32*16*16,group)
            expect=wall._route(ids,pose)
            result=wall._route(ids,pose,ctrl)
            for key in ('order','inverse','write_order'):
                assert torch.equal(getattr(result,key),getattr(expect,key))
            for key in ('indices','write_indices'):
                assert all(torch.equal(a,b) for a,b in zip(getattr(result,key),getattr(expect,key)))
            for key in ('incoming','outgoing','nic_rows'):
                assert getattr(result,key)==getattr(expect,key)
        ctrl = DeltaHostRouteControl(32*16*16,group)
        gpu_history = DeviceRequestHistory(None)
        for epoch in (0,1,2,2,3,0,1):
            ids = torch.arange(rank*2,256,4)
            ids = ids[(ids%13!=epoch) & (ids%11!=epoch)]
            if epoch==3 and rank==1:
                ids = ids[:0]
            singleton = torch.arange(len(ids))
            pose = SimpleNamespace(normal=singleton[(singleton+epoch)%3!=0],stress=singleton[::7])
            expected = wall._route(ids,pose)
            wall._compact_requests = True
            narrowed = wall._route(ids,pose)
            actual = wall._route(ids,pose,ctrl)
            wall._device_requests = gpu_history
            direct = wall._route(ids,pose)
            wall._device_requests = None
            for route in (actual,narrowed,direct):
                for name in ('indices','write_indices'):
                    assert all(torch.equal(i,j) for i,j in zip(getattr(route,name),getattr(expected,name)))
                assert route.incoming==expected.incoming and route.outgoing==expected.outgoing
            wall._compact_requests = False
        assert gpu_history.changed_words < gpu_history.full_words and gpu_history.poses == 7
        assert ctrl.payload_bytes < ctrl.full_bytes
        def local():
            if rank==1:raise ValueError("injected geometry failure")
        try:
            ctrl.checked(local,'wall pose')
            raise AssertionError('missing collective failure')
        except RuntimeError as exc:
            assert str(exc)=='wall pose: rank 1: ValueError: injected geometry failure'
        assert ctrl.checked(lambda: rank,'wall pose',rank==0)==(rank,True)
        dist.destroy_process_group(group)
    finally:
        dist.destroy_process_group()

def test_request_range_permissions_and_differential_frames():
    import numpy as np
    from pycartcaas.core3d.wall_request_delta import (
        EMPTY, ABSOLUTE, TOGGLES, RUNS, request_keys, signed_requests, encode_request, decode_request,
    )
    previous=EMPTY
    ids=np.r_[np.arange(40),np.arange(54,80),np.arange(2**31-36,2**31)].astype(np.int32)
    for i in range(8):
        v=ids.copy()
        if i>=1:
            v[1::31]=~v[1::31]  # permission flips only
        if i>=3:
            v=np.delete(v,[4,7])
        if i==5:
            v=v[::7]
        if i==6:
            v=v[:0]
        keys=request_keys(v)
        mode,packet=encode_request(keys,previous)
        if i==0:assert mode==RUNS
        if i in (1,2,3,4):assert mode==TOGGLES
        if i==6:assert mode==ABSOLUTE
        assert np.array_equal(signed_requests(decode_request(mode,packet,previous,len(keys))),v)
        previous=keys


def _pose_count_worker(rank, directory):
    from pycartcaas.core3d.wall_pose_counts import prepare
    dist.init_process_group(
        "gloo", init_method="file://"+directory, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        wall=RotorWallOwners.__new__(RotorWallOwners)
        wall.group,wall.rank,wall.world,wall.device=None,rank,2,torch.device("cpu")
        wall.sparse_exchange=True
        wall.layout=BrickLayout((56,30,30),(2,1,1),rank)
        wall.route_support_certified=True
        wall.support_checks_skipped=0
        for empty in (False, True):
            ids=torch.arange(rank+1,168,5+rank,dtype=torch.int64)
            # Disjoint volume requests even where two surface ranks overlap a brick.
            ids=2*ids+rank
            if empty and rank==1:ids=ids[:0]
            seq=torch.arange(len(ids))
            pose=SimpleNamespace(normal=seq[::3],stress=seq[1::4]) if len(ids) else None
            wall._take=lambda time:(pose,ids)
            _,_,prepared=prepare(wall,0.,invalidate=rank==1)
            assert not wall.route_support_certified
            a=wall._route(ids,pose,prepared=prepared)
            b=wall._route(ids,pose)
            for field in ("incoming","outgoing","nic_rows"):
                assert getattr(a,field)==getattr(b,field)
            for field in ("indices","write_indices"):
                assert all(torch.equal(u,v) for u,v in zip(getattr(a,field),getattr(b,field)))
            for field in ("order","inverse","write_order"):
                assert torch.equal(getattr(a,field),getattr(b,field))
            for order in ("forward_peers","return_peers"):
                x,y=getattr(a,order),getattr(b,order)
                assert (x.rows,x.self_source,x.self_target,x.packets)==(y.rows,y.self_source,y.self_target,y.packets)
        def fail(time):
            if rank==0:raise ValueError("invalid probe geometry")
            return None,torch.empty(0,dtype=torch.int64)
        wall._take=fail
        try:
            prepare(wall,0.,False)
            raise AssertionError("lost error")
        except RuntimeError as exc:
            assert "rank 0: ValueError: invalid probe geometry" in str(exc)
    finally:
        dist.destroy_process_group()


def test_packed_pose_counts_cover_empty_changes_and_collective_fault(tmp_path):
    mp.start_processes(_pose_count_worker,args=(str(tmp_path/"counts"),),nprocs=2,join=True,start_method="fork")
