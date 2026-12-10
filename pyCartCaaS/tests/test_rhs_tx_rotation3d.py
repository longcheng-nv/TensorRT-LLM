from types import SimpleNamespace
import pytest
import numpy as np
import torch


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA")
def test_transmit_role_rotation_raw_quiet_retries_and_captured_addresses():
    from pycartcaas.core3d.rhs_relay_halo import _ViewCopies
    from pycartcaas.core3d.halo_sparse_groups import GroupSparseFace
    from pycartcaas.core3d.halo_tx_rotation import RotatingSend
    from pycartcaas.core3d.rhs_cuda_graph import PacketGraphs,GraphCodecBatch
    v=torch.zeros((5,9,67,83),device='cuda',dtype=torch.float64)
    views=[v[:,:3,:55,3:29],v[:,4:7,13:64,7:57]]
    n=sum(view.numel() for view in views)+5
    original=torch.zeros(n,device=v.device,dtype=v.dtype);other=torch.empty_like(original);other.zero_()
    c=GroupSparseFace(original,torch.empty_like(original))
    reference=GroupSparseFace(other,torch.empty_like(other))
    p=SimpleNamespace(send=original,codec=c)
    offset=0;parts=[]
    for view in views:
        end=offset+view.numel();parts.append((view,original[offset:end].view_as(view)));offset=end
    p.early=_ViewCopies(v,original,parts)
    graph=PacketGraphs(v.device);batch=GraphCodecBatch([c],graph);bank=RotatingSend(p,v,parts)
    assert c.predictor.tx_history.data.ptr==bank.buffers[0].data_ptr()
    rng=np.random.default_rng(103104)
    last=torch.zeros_like(original)
    for step in range(12):
        if step==1:views[0][1,0,1,2]=1
        if step in (3,8):v.view(torch.int64).copy_(torch.from_numpy(rng.bit_generator.random_raw(v.numel()).view(np.int64).reshape(v.shape)))
        if step in (5,9):views[1][0,0,2,17]=step
        for view,packed in parts:
            other[packed.storage_offset():packed.storage_offset()+packed.numel()].view_as(view).copy_(view)
        reference.measure();expect=int(reference.count.item());want=reference.pack(expect).clone()
        if step==2:
            # A rejected attempt before pack must still see the previous absolute packet.
            scratch=bank.begin();bank.gather();c.measure()
            assert torch.equal(torch.from_dlpack(c.predictor.tx_history).view(torch.int64),last.view(torch.int64))
            assert scratch==bank.begin()
        slot=bank.begin()
        def measure():
            bank.gather();c.measure()
        graph.run(('measure',slot),measure)
        count=int(c.count.item());assert count==expect
        sent=batch.pack([count])[0];bank.commit()
        assert torch.equal(sent,want)
        assert torch.equal(p.send.view(torch.int64),other.view(torch.int64))
        assert c.predictor.tx_history.data.ptr==p.send.data_ptr()
        if step==3:
            try:c.receive(-5)
            except ValueError:pass
            else:raise AssertionError("invalid literal length")
            assert torch.equal(torch.from_dlpack(c.predictor.tx_history).view(torch.int64),other.view(torch.int64))
        if count:c.receive(count).copy_(sent)
        batch.prepare([count]);assert c.valid.item();batch.commit([count])
        assert torch.equal(torch.from_dlpack(c.target).view(torch.int64),other.view(torch.int64))
        last.copy_(other)
    assert graph.replays>0 and ('measure',0) in graph.graphs and ('measure',1) in graph.graphs
    assert bank.commits==12
    graph.close()


def test_omitted_frame_preserves_private_phase_and_published_host_key():
    from pycartcaas.core3d.halo_tx_rotation import ConditionalTransmitRotation
    class Bank:
        def __init__(self):
            self.write=1;self.prepares=self.commits=0
        def begin(self):
            self.prepares+=1
            return self.write
        def commit(self):
            self.commits+=1;self.write=1-self.write
    a,b=Bank(),Bank()
    plan=ConditionalTransmitRotation(((0,a),(2,b)))
    original=plan.prepare()
    for _ in range(3):
        plan.accepted([0,0,0])
        assert plan.prepare() is original
    assert (a.prepares,b.prepares)==(1,1)
    plan.accepted([32,0,0])
    assert (a.commits,b.commits)==(1,0) and plan.prepare()!=original
    changed=plan.prepare()
    plan.accepted([0,16,0])
    assert plan.prepare() is changed and (a.prepares,b.prepares)==(2,1)
    plan.accepted([-128,0,-96]);new=plan.prepare()
    assert new!=changed and (a.commits,b.commits)==(2,1) and plan.changed==3
