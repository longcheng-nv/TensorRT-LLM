import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA")
def test_final_wire_matches_every_directory_payload_and_padding_byte():
    from pycartcaas.core3d.halo_final_wire import FinalWireFace
    from pycartcaas.core3d.halo_sparse_groups import GroupSparseFace
    from pycartcaas.core3d.rhs_cuda_graph import PacketGraphs,GraphCodecBatch
    n=3*8192+17
    send=torch.zeros(n,dtype=torch.float64,device='cuda')
    options = (None, {}, dict(after_counts=True), dict(after_counts=True,fuse_commit=True))
    output=[torch.full_like(send,73.) for _ in options]
    arms=[GroupSparseFace(send,out) if kw is None else FinalWireFace(send,out,**kw)
          for out,kw in zip(output,options)]
    graphs=[PacketGraphs(send.device) for _ in arms]
    batches=[GraphCodecBatch([c],g) for c,g in zip(arms,graphs)]
    assert arms[1].stride==528 and arms[1].slots.nbytes==528*arms[1].chunks
    assert arms[0].slots.nbytes>80*arms[1].slots.nbytes
    rng=np.random.default_rng(10444)
    signs=[];kinds=set()
    for step in range(12):
        if step==1:send[8192+9:8192+15]=1.
        if step==2:send[2*8192:3*8192].view(torch.int64).copy_(torch.from_numpy(rng.bit_generator.random_raw(8192).view(np.int64)))
        if step==4:send.view(torch.int64).copy_(torch.from_numpy(rng.bit_generator.random_raw(n).view(np.int64)))
        if step==6:send[-11:].view(torch.int64).copy_(torch.from_numpy(rng.bit_generator.random_raw(11).view(np.int64)))
        if step==8:send.zero_()
        results=[]
        for c,g,batch in zip(arms,graphs,batches):
            c.tx[c.header:].fill_(239)
            old_history=torch.from_dlpack(c.predictor.tx_history).clone()
            g.run('physical-measure',c.measure)
            assert torch.equal(old_history,torch.from_dlpack(c.predictor.tx_history))
            if step==2:
                # A stopped control transfer can retry its measurement.
                c.measure()
                assert torch.equal(old_history,torch.from_dlpack(c.predictor.tx_history))
            count=int(c.count.item());frame=batch.pack([count])[0]
            if count>0:
                kinds.update(int(c.slots[i*c.stride].item()) for i in range(c.chunks))
                lengths=frame[:4*c.chunks].view(torch.int32).tolist()
                pos=c.header
                for size in lengths:
                    padded=(size+c.alignment-1)//c.alignment*c.alignment
                    assert not bool(frame[pos+size:pos+padded].any())
                    pos+=padded
                assert pos==count
            if count:c.receive(count).copy_(frame)
            batch.prepare([count]);assert c.valid.item();batch.commit([count])
            assert torch.equal(torch.from_dlpack(c.predictor.tx_history).view(torch.int64),send.view(torch.int64))
            assert torch.equal(torch.from_dlpack(c.predictor.rx_history).view(torch.int64),send.view(torch.int64))
            results.append((count,frame.clone()))
        assert all(n==results[0][0] and torch.equal(f,results[0][1]) for n,f in results[1:])
        count=results[0][0];signs.append((count>0)-(count<0))
        assert all(torch.equal(output[0].view(torch.int64),x.view(torch.int64)) for x in output[1:])
    assert set(signs)=={-1,0,1} and kinds=={0,1,2}
    assert all(g.replays>0 for g in graphs)
    for g in graphs:g.close()

def test_compact_chunk_slots_reject_full_slot_writes_before_dispatch():
    from types import SimpleNamespace
    from pycartcaas.core3d.halo_adaptive import _AdaptiveBlocks
    blocks = _AdaptiveBlocks.__new__(_AdaptiveBlocks)
    blocks.c = SimpleNamespace(compact_metadata=True)
    with pytest.raises(ValueError,match="final indexed wire"):
        blocks.compress_chunks(0, 1)


def test_fused_send_history_requires_count_before_measurement():
    from pycartcaas.core3d.halo_final_wire import FinalWireFace
    with pytest.raises(ValueError,match="accepted positive count"):
        FinalWireFace(None,None,fuse_commit=True)
