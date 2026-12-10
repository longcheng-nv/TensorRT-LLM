"""A quiet-first DC exchange must select and publish the original directional columns."""
from tempfile import TemporaryDirectory
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from pycartcaas.core3d.brick_dc_exchange import PressureGatedDC
from pycartcaas.core3d.brick_dc_owned import OwnedPressureDC
from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.dc_pair_certificate import DCPairCertificate
from pycartcaas.core3d.dc_resident_certificate import ResidentDCPair


class CPUColumns:
    _ghosts=PressureGatedDC._ghosts
    _select=OwnedPressureDC._select
    _active_flags=OwnedPressureDC._active_flags
    _restore=OwnedPressureDC._restore
    def __init__(self,layout,model):
        self.peers=[]
        for axis in range(3):
            sides={}
            for side in (-1,1):
                peer=layout.peer(axis,side)
                if peer is not None:sides[side]=(peer,True)
            self.peers.append(sides)
        self.pair_certificate=DCPairCertificate(model) if model is not None else None
        self.group=None;self.network_tiles=0;self._active_network_tiles=torch.zeros((),dtype=torch.int64)
        self.column_selection = None
        self.band_only=False;self.offsets=torch.arange(8);self.safe_ratio=.04
        self.wire_bytes=self.raw_network_bytes=0
    def _payload(self,face,indices,side):
        start=int(side>0);outer=2 if side<0 else 0
        near=face[:,start:start+2].index_select(2,indices).reshape(10,-1)
        far=face[:,outer].index_select(1,indices)
        pressure=torch.empty_like(far[0:1])
        self._pressure(far,pressure[0])
        return torch.cat((near,pressure))
    def _pressure(self,q,out):
        rho,mx,my,mz,e=q
        out.copy_(.4*(e-.5*(mx*(mx/rho)+my*(my/rho)+mz*(mz/rho))))
    def _summary(self,q):
        p=torch.empty_like(q[0]);self._pressure(q,p)
        n=p.shape[1];g=(n+7)//8
        ok=torch.isfinite(p).all(dim=0)
        inside=ok&(p.amin(dim=0)>=.98)&(p.amax(dim=0)<=1.02)
        flags=torch.ones(8*g,dtype=torch.uint8);flags[:n]=inside
        bits=(flags.reshape(g,8)<<torch.arange(8)).sum(dim=1).to(torch.uint8)
        lo=torch.full((8*g,),float('inf'),dtype=torch.float64);hi=-lo
        lo[:n]=torch.where(ok,p.amin(dim=0),-torch.inf);hi[:n]=torch.where(ok,p.amax(dim=0),torch.inf)
        low=lo.reshape(g,8).amin(dim=1).float();high=hi.reshape(g,8).amax(dim=1).float()
        return torch.cat((low.view(torch.uint8),high.view(torch.uint8),bits))


def _pairs(rank,path,learn_selected,foreground_radius=0):
    dist.init_process_group('gloo',init_method='file://'+path+'/dist',world_size=4,rank=rank)
    # Both signs on an axis reach the same periodic peer. Unequal normal
    # extents force different treatment on the opposite sides of that peer.
    layout=BrickLayout((27,23,9),(2,2,1),rank,('x','y'))
    shape=layout.owned_shape
    q=torch.zeros(shape,dtype=torch.float64)
    baseline=CPUColumns(layout,None);candidate=CPUColumns(layout,None)
    candidate.pair_certificate=DCPairCertificate(q,learn_selected=learn_selected)
    resident=CPUColumns(layout,None)
    proof=ResidentDCPair(q,1.4,resident.safe_ratio,learn_selected=learn_selected)
    proof.band=(.98,1.02)
    resident.pair_certificate=proof;resident.pressure=torch.empty_like(q[0])
    grouped=None
    if foreground_radius:
        from pycartcaas.core3d.dc_foreground import ForegroundDC
        grouped=CPUColumns(layout,None)
        grouping=ForegroundDC(q,foreground_radius)
    for k in range(15):
        q.zero_();q[0]=1.;q[4]=2.5
        if k in (1,2,5,6,8):
            q[4,::2,::2,0:3]+=1.+rank
            if rank%2:q[4,0,-2:,-2:]=float('nan')
        if k in (2,5):q[4,1,1,-2:]=float('inf')
        if k==6:q[4,1,-2:,::3]+=2
        # Uniform, distant pressure has no selected columns despite its full
        # reference-band certificate failing. Both endpoints must predict alike.
        if k in (10,11,12):q[4]=10.
        for axis in (0,1):
            skipped={-1,1} if k==4 and axis==1 else ()
            outputs=[];pressures=[]
            for op in (baseline,candidate,resident):
                op._far_pressure={}
                if op is resident:
                    op._pressure(q,op.pressure)
                    result=proof.ghosts(op,q,axis,skipped)
                else:
                    result=op._ghosts(q,axis,skipped)
                outputs.append({s:v.contiguous().view(torch.int64) for s,v in result.items()})
                pressures.append({s:(i,v.contiguous().view(torch.int64)) for s,(i,v) in op._far_pressure.items()})
            assert outputs[0].keys()==outputs[1].keys() and pressures[0].keys()==pressures[1].keys()
            for side in outputs[0]:assert torch.equal(outputs[0][side],outputs[1][side])
            for side in pressures[0]:
                for a,b in zip(pressures[0][side],pressures[1][side]):assert torch.equal(a,b)
            for side,field in outputs[2].items():assert torch.equal(field,outputs[0][side])
            assert pressures[2].keys()==pressures[0].keys()
            for side in pressures[2]:
                for a,b in zip(pressures[2][side],pressures[0][side]):assert torch.equal(a,b)
            if grouped is not None:
                grouped._far_pressure={}
                fields=grouping.ghosts(grouped,q,axis,skipped)
                assert set(fields)==set(outputs[0]) and set(grouped._far_pressure)==set(pressures[0])
                for side,field in fields.items():assert torch.equal(field.contiguous().view(torch.int64),outputs[0][side])
                for side,(indices,pressure) in grouped._far_pressure.items():
                    assert torch.equal(indices,pressures[0][side][0])
                    assert torch.equal(pressure.contiguous().view(torch.int64),pressures[0][side][1])
                assert grouped.network_tiles==baseline.network_tiles
                assert torch.equal(grouped._active_network_tiles,baseline._active_network_tiles)
            assert resident.wire_bytes==candidate.wire_bytes
            assert torch.equal(resident._active_network_tiles,candidate._active_network_tiles)
            assert resident.network_tiles==baseline.network_tiles==candidate.network_tiles
            assert torch.equal(baseline._active_network_tiles,candidate._active_network_tiles)
    c=candidate.pair_certificate
    assert c.attempted and c.proven and c.misses
    assert proof.attempted==c.attempted and proof.misses==c.misses and proof.proven==c.proven
    assert proof.resident_sides>=proof.attempted and proof.deferred_summaries>0
    assert baseline.raw_network_bytes==candidate.raw_network_bytes
    assert baseline.wire_bytes-candidate.wire_bytes==c.summary_bytes-c.sent_bytes
    if grouped is not None:
        assert grouping.frames>grouping.active_frames>0 and grouping.quiet_frames>0
        assert grouping.cold_repairs>0 and grouping.complete_active>0 and grouping.repaired_active>0
        assert grouped.wire_bytes==grouping.first_bytes+grouping.repair_bytes
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(),reason="Gloo is needed for periodic rank matching")
@pytest.mark.parametrize("learn_selected",[False,True])
def test_periodic_pair_recovery_and_repeated_actual_columns(learn_selected):
    with TemporaryDirectory() as path:mp.start_processes(_pairs,args=(path,learn_selected),nprocs=4,start_method='fork',join=True)


@pytest.mark.skipif(not dist.is_gloo_available(),reason="Gloo is needed for periodic matching")
@pytest.mark.parametrize("radius",[1,2])
def test_foreground_keeps_all_native_columns_and_fallback_on_both_periodic_twins(radius):
    with TemporaryDirectory() as path:
        mp.start_processes(_pairs,args=(path,True,radius),nprocs=4,start_method='fork',join=True)
