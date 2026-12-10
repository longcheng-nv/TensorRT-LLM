"""Match each exact DC pencil and its outer pressure after a predicted or repaired transfer."""
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_dc_owned import OwnedPressureDC
from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.dc_face_prefetch import DCColumnPrefetch


class CPUColumns(OwnedPressureDC):
    """CPU implementation of the physical pressure packing kernels for a Gloo pair."""
    def __init__(self,layout,mode,radius):
        self.layout=layout
        self.group=None
        self.band_only=mode
        self.safe_ratio=.04
        self.offsets=torch.arange(8)
        self.network_tiles=self.raw_network_bytes=self.wire_bytes=0
        self._active_network_tiles=torch.tensor(0)
        self.column_selection = None
        self.column_prefetch=DCColumnPrefetch(radius) if radius is not None else None
        self.peers=[]
        for axis in range(3):
            self.peers.append({side:(peer,axis==0) for side in (-1,1) if (peer:=layout.peer(axis,side)) is not None})

    def _summary(self,strip):
        p=pressure(strip)
        low,high=p.amin(0).numpy(),p.amax(0).numpy()
        good=(low>=.99)&(high<=1.01)
        padding=(-len(good))%8
        bitmap=np.packbits(np.pad(good,(0,padding),constant_values=True),bitorder='little')
        if self.band_only:return torch.from_numpy(bitmap)
        lo=np.pad(low,(0,padding),constant_values=np.inf).reshape(-1,8).min(1).astype(np.float32)
        hi=np.pad(high,(0,padding),constant_values=-np.inf).reshape(-1,8).max(1).astype(np.float32)
        return torch.from_numpy(np.concatenate([lo.view(np.uint8),hi.view(np.uint8),bitmap]))

    def _payload(self,face,indices,side):
        start=int(side>0)
        q=face[:,start:start+2].index_select(2,indices).reshape(10,-1)
        outer=face[:,2 if side<0 else 0].index_select(1,indices)
        return torch.cat([q,pressure(outer)[None,:]],dim=0)


def pressure(q):
    rho,x,y,z,e=q
    return .4*(e-.5*(x*(x/rho)+y*(y/rho)+z*(z/rho)))


def exercise(rank,uri):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=4,timeout=timedelta(seconds=60))
    try:
        layout=BrickLayout((29,23,9),(2,2,1),rank,('x',),brick_rank_map=(0,3,1,2))
        nz,ny,nx=(b-a for a,b in reversed(layout.bounds))
        for band in (False,True):
            native=CPUColumns(layout,band,None)
            forecast=[CPUColumns(layout,band,r) for r in (0,1,2)]
            for step in range(8):
                q=torch.zeros((5,nz,ny,nx),dtype=torch.float64)
                q[0]=1;q[1]=-.0;q[4]=2.5
                if step in (1,2,3,6,7):
                    y=(2*rank+step)%ny
                    q[1,step%nz,y,:]=.5
                    q[4,step%nz,y,:]=3.+rank
                    q[4,0,0,:]=3.5
                if step==5:q[4].add_(rank+2)
                q=q.transpose(1,3).contiguous().transpose(1,3)
                for axis in range(3):
                    quiet=(-1,1) if step==2 and axis==0 else ()
                    native._far_pressure={}
                    expected=native._ghosts(q,axis,quiet)
                    for cand in forecast:
                        cand._far_pressure={}
                        actual=cand._ghosts(q,axis,quiet)
                        assert expected.keys()==actual.keys()
                        for side in expected:
                            assert torch.equal(actual[side].contiguous().view(torch.int64),expected[side].contiguous().view(torch.int64))
                        assert cand._far_pressure.keys()==native._far_pressure.keys()
                        for side,(ids,p) in native._far_pressure.items():
                            their_ids,their_p=cand._far_pressure[side]
                            assert torch.equal(ids,their_ids)
                            assert torch.equal(p.view(torch.int64),their_p.view(torch.int64))
            for cand in forecast:
                probe=cand.column_prefetch
                assert probe.first_flight_hits>0 and probe.repair_frames>0
                assert cand.network_tiles==native.network_tiles and cand.active_network_tiles==native.active_network_tiles
    finally:dist.destroy_process_group()


def test_all_dc_forecasts_recover_new_and_old_columns(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'init').as_uri(),),nprocs=4,join=True,start_method='fork')
