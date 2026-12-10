"""Shared reconstructed histories, sparse framing and retries for FP32 RHS transport."""
import numpy as np
import pytest
import torch


def test_cpu_packet_is_rejected_before_allocating_cuda():
    from pycartcaas.core3d.halo_compensated import CompensatedFace
    x=torch.empty(256,dtype=torch.float64)
    with pytest.raises(ValueError,match='CUDA'):
        CompensatedFace(x,x.clone())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
@pytest.mark.parametrize('atol',[0.,1e-12])
def test_sparse_signed_frames_preserve_canonical_sender_receiver_and_retry(atol):
    from pycartcaas.core3d.halo_compensated import CompensatedFace
    n=4*256+11
    rng=np.random.default_rng(309872)
    tx=[torch.zeros(n,dtype=torch.float64,device='cuda') for i in range(2)]
    dst=[torch.full_like(t,31.5) for t in tx]
    codecs=[CompensatedFace(t,r,atol) for t,r in zip(tx,dst)]
    state=[rng.uniform(0.1,2.0,n),rng.uniform(0.1,2.0,n)]
    canonical=[np.zeros(n),np.zeros(n)]
    signs=set()
    def bits(x):return x.view(torch.int64).detach().cpu().numpy().view(np.uint64)
    def exchange(*,bad=False):
        for c,t,x in zip(codecs,tx,state):
            t.copy_(torch.from_numpy(x));c.measure()
        lengths=[int(c.count.item()) for c in codecs]
        packets=[c.pack(s) for c,s in zip(codecs,lengths)]
        for i,c in enumerate(codecs):
            s=lengths[1-i]
            if s:c.receive(s).copy_(packets[1-i])
            if bad and i==0:
                assert s>0
                c.rx[:4].view(torch.int32).fill_(-1)
            c.prepare_unpack(s)
        if bad:
            assert not codecs[0].health.item()
            for i,c in enumerate(codecs):
                assert np.array_equal(bits(c.tx_history),canonical[i].view(np.uint64))
                assert np.array_equal(bits(c.rx_history),canonical[1-i].view(np.uint64))
                assert np.array_equal(bits(dst[i]),canonical[1-i].view(np.uint64))
            return
        assert all(c.health.item() for c in codecs)
        for i,s in enumerate(lengths):
            if s<0:
                canonical[i]=state[i].copy()
            else:
                old=canonical[i];delta=state[i]-old
                change=delta.astype(np.float32)
                change[np.abs(delta)<=atol]=0
                expected=old+change.astype(np.float64)
                changed=(old!=expected)
                mask=np.pad(changed,(0,(-n)%256)).reshape(-1,8,32).any(axis=2)
                words=len(mask)+int(mask.any(axis=1).sum())+int(mask.sum())+int(changed.sum())
                assert s==(4*words if changed.any() else 0)
                canonical[i]=np.where(changed,expected,old)
        for i,c in enumerate(codecs):
            c.commit_unpack(lengths[1-i])
            assert np.array_equal(bits(c.tx_history),canonical[i].view(np.uint64))
            assert np.array_equal(bits(c.rx_history),canonical[1-i].view(np.uint64))
            assert np.array_equal(bits(dst[i]),canonical[1-i].view(np.uint64))
        signs.update((x>0)-(x<0) for x in lengths)
    exchange();exchange()
    state[0][[0,31,32,255,256,-1]]+=np.array([1.e-13,1.e-10,-1.e-4,1.04,-.41,.1])
    state[1][[1,19,1024,-3]]+=.31004
    exchange(bad=True);exchange();exchange()
    for x in state:x[:]+=rng.normal(0,1e-5,n)
    exchange()
    state[0][2]=np.finfo(np.float64).max
    state[1][-1]=np.inf
    exchange()
    state[0][2]=1.;state[1][-1]=1.
    exchange();exchange()
    assert signs=={-1,0,1}
    for c in codecs:
        with pytest.raises(ValueError,match='size'):c.receive(-7)
        with pytest.raises(ValueError,match='size'):c.receive(3)
