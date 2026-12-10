"""Stage identification, history lifetimes and exact combined signed-packet exchange."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def fresh_roles():
    from pycartcaas.core3d.halo_flow_codec import PhysicalFlowFace

    codec = PhysicalFlowFace.__new__(PhysicalFlowFace)
    codec.predictor = SimpleNamespace()
    codec.tx_banks, codec.rx_banks = ('tx0','tx1','tx2'), ('rx0','rx1','rx2')
    codec.previous = 0
    codec.initial = codec.last_stage = None
    codec.accepted_calls = codec.flow_active_calls = codec.flow_skipped_calls = 0
    codec.minimum_duplex_bytes = codec.observed_duplex_bytes = 0
    codec.predict_this_step = True
    return codec


def test_stage_fallback_retry_and_bilateral_restart():
    states = [fresh_roles(), fresh_roles()]
    # A pre-step CFL exchange and a shortened, rejected attempt both enter the
    # normal wire. Subsequent RK attempts can repeat stages or skip an exchange.
    for stage, phase in [(None,0),(1,1),(2,2),(None,0),(0,0),(1,1),(0,0),
                         (1,1),(2,2),(2,0),(0,0),(2,0),(1,0),(2,2)]:
        before = [(s.previous,s.initial,s.last_stage,s.accepted_calls) for s in states]
        roles = [s.begin(stage,0.0001) for s in states]
        assert roles[0] == roles[1]
        assert roles[0][0] == phase
        assert roles[0][1] != roles[0][-1]
        assert not phase or roles[0][2] != roles[0][-1]
        assert states[0].initial != roles[0][-1]
        # Failed frame validation calls no accept. Both endpoints must repeat
        # with their previously committed owners and publicly accepted count.
        assert [(s.previous,s.initial,s.last_stage,s.accepted_calls) for s in states] == before
        assert [s.begin(stage,0.0001) for s in states] == roles
        for s in states:
            s.accept()
    fresh = [fresh_roles(),fresh_roles()]
    assert fresh[0].begin(1,0.0001) == fresh[1].begin(1,0.0001)
    assert fresh[0].context[1] == 0


def test_both_counts_select_one_decision_for_the_whole_rk_pair():
    states = [fresh_roles(), fresh_roles()]
    for s in states:
        s.minimum_duplex_bytes = 100
        s.predict_this_step = False
    # Cover unchanged, compressed, raw, asymmetric and exactly on threshold.
    for stage,sent,received,expected in [(None,0,0,0),(1,1,-999,0),(2,240,4,0),
                                         (0,84,-16,0),(1,0,0,1),(2,0,0,2),
                                         (None,7,22,0),(1,999,850,0),(2,999,850,0)]:
        for i,s in enumerate(states):
            a,b = (sent,received) if not i else (received,sent)
            assert s.begin(stage,0.001)[0] == expected
            s.observed_duplex_bytes = abs(a)+abs(b)
            s.accept()
        assert states[0].predict_this_step == states[1].predict_this_step
    assert all(s.flow_active_calls==2 and s.flow_skipped_calls==4 for s in states)


@pytest.mark.parametrize('parts,periodic', [
    ((1,1,2),()), ((1,2,1),()), ((2,2,2),()),
    ((1,1,2),('z',)), ((2,2,2),('x','y','z')), ((1,1,3),('z',)),
])
def test_both_endpoints_agree_on_packet_primary(parts,periodic):
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.rhs_relay_halo import relay_pieces
    from pycartcaas.core3d.halo_flow_codec import primary_shape

    world = int(np.prod(parts))
    edges = {}
    for rank in range(world):
        layout = BrickLayout((27,33,37),parts,rank,periodic,(1,1,1))
        obs = layout.bounds
        padded = torch.empty((5,*(b-a+12 for a,b in reversed(obs))))
        for peer,(tx,rx) in relay_pieces(layout,padded)[1].items():
            tx,rx = [sorted(es,key=lambda e:e[0]) for es in (tx,rx)]
            edges[rank,peer] = primary_shape(tx,layout), primary_shape(rx,layout)
            if len([k for k,v,f in tx if k[0]==1]) != 1:
                assert edges[rank,peer][0] is None
    for (rank,peer),(left,right) in edges.items():
        assert (right,left) == edges[peer,rank]
        if left and right:
            assert left[1] == -right[1]
            if left[1]:
                assert left[0] == right[0] and left[0][2] == 6


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
@pytest.mark.parametrize('cutoff',[0,65536])
def test_two_endpoint_raw_zero_corrupt_retry_cfl_and_restart(cutoff,monkeypatch):
    monkeypatch.setenv('PCC_RHS_FLOW_MIN_DUPLEX_B',str(cutoff))
    from pycartcaas.core3d.halo_flow_predictor import SharedFaceAdvection
    from pycartcaas.core3d.halo_flow_codec import PhysicalFlowFace,PhysicalFrameGraphs
    from pycartcaas.core3d.rhs_cuda_graph import GraphCodecBatch

    nx,ny,nz = 18,17,6
    n = 5*nx*ny*nz+99
    send = [torch.zeros(n,dtype=torch.float64,device='cuda') for i in range(2)]
    recv = [torch.full_like(x,97.) for x in send]
    dt = send[0].new_tensor(0.000123)
    def setup():
        endpoints = []
        for i,x in enumerate(send):
            shape = (nx,ny,nz)
            ops = [SharedFaceAdvection(x,0,0,shape,sign,np.linspace(0.8,1.2,6)+(sign>0)*0.3,0.47)
                   for sign in ((1,-1) if i==0 else (-1,1))]
            endpoints.append(PhysicalFlowFace(x,recv[i],None,ops))
        graph = PhysicalFrameGraphs(send[0].device)
        return endpoints,graph,GraphCodecBatch(endpoints,graph)
    endpoints,graph,batch = setup()
    signs=set()
    def exact(a,b):
        return torch.equal(a.view(torch.int64),b.view(torch.int64))
    def exchange(stage,corrupt=False):
        graph.prefix=tuple(c.begin(stage,dt) for c in endpoints)
        graph.run('measure',lambda: [c.measure() for c in endpoints])
        sizes=[int(c.count.item()) for c in endpoints]
        for i,c in enumerate(endpoints):
            c.observed_duplex_bytes=abs(sizes[i])+abs(sizes[1-i])
        frames=batch.pack(sizes)
        for i,c in enumerate(endpoints):
            if sizes[1-i]:
                c.receive(sizes[1-i]).copy_(frames[1-i])
        if corrupt:
            assert sizes[1]>0
            endpoints[0].rx[:4].fill_(254)
        batch.prepare(sizes[::-1])
        if not all(bool(c.valid.item()) for c in endpoints):
            return False
        batch.commit(sizes[::-1])
        for i,c in enumerate(endpoints):
            c.accept()
            assert exact(recv[i],send[1-i])
            assert exact(torch.from_dlpack(c.tx_banks[c.previous]),send[i])
            assert exact(torch.from_dlpack(c.rx_banks[c.previous]),send[1-i])
        signs.update((s>0)-(s<0) for s in sizes)
        return True

    assert exchange(None)
    for i,x in enumerate(send):
        x[6*nx*ny:6*nx*ny+48]=3.+i
    assert exchange(0)
    snapshots=[(c.previous,c.initial,c.accepted_calls,recv[i].clone(),
                torch.from_dlpack(c.tx_banks[c.previous]).clone(),
                torch.from_dlpack(c.rx_banks[c.previous]).clone()) for i,c in enumerate(endpoints)]
    for i,x in enumerate(send):
        x[-14:]=1.+i
    assert not exchange(1,corrupt=True)
    for i,(c,(previous,initial,accepted,public,tx,rx)) in enumerate(zip(endpoints,snapshots)):
        assert (c.previous,c.initial,c.accepted_calls)==(previous,initial,accepted)
        assert exact(recv[i],public)
        assert exact(torch.from_dlpack(c.tx_banks[previous]),tx)
        assert exact(torch.from_dlpack(c.rx_banks[previous]),rx)
    assert exchange(1) and exchange(2)
    rng=np.random.default_rng(227643)
    for x in send:
        x.view(torch.int64).copy_(torch.from_numpy(rng.bit_generator.random_raw(n).view(np.int64)))
    assert exchange(None)
    for step in range(16):
        for stage in (0,1,2):
            dt.fill_(0.0001*(1+step%3))
            assert exchange(stage)
    assert signs=={-1,0,1} and graph.replays>0
    graph.close()
    # Restart/migration collectively discards both endpoints' transport storage.
    # The first real frame independently reseeds from zero and publishes exact Q.
    endpoints,graph,batch=setup()
    assert exchange(1) and exchange(2) and exchange(None)
    graph.close()
