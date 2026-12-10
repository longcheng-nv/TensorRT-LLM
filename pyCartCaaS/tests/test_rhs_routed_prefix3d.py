"""A routed rank may have encoded, literal, and one-way tail traffic together."""
from pathlib import Path
from types import SimpleNamespace
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from pycartcaas.core3d.rhs_direct_halo import _transfer
from pycartcaas.core3d.rhs_routed_prefix import exchange


def payload(src,dst,iteration):
    sizes=(0,37,3,82,9,0,121)
    n=sizes[(iteration+src+2*dst)%len(sizes)]
    return ((torch.arange(n,dtype=torch.int64)*17+41*src+9*dst+5*iteration)%251).to(torch.uint8)


class Wire:
    def __init__(self,txcount,rxcount):
        self.frames=[torch.zeros(144,dtype=torch.uint8) for _ in range(2)]
        self.count=txcount;self.peer_count=rxcount
        self.source_cap=self.dest_cap=0

    def prefix(self):
        self.frames[0].zero_()
        self.count.fill_(len(self.bytes))
        self.frames[0][:8].view(torch.int64).copy_(self.count)
        self.frames[0][16:16+len(self.bytes)].copy_(self.bytes)
        return self.frames[0][:16+self.source_cap],self.frames[1][:16+self.dest_cap]

    def tails(self,tx,rx):
        assert tx==len(self.bytes)
        sent=self.frames[0][16+self.source_cap:16+tx]
        received=self.frames[1][16+self.dest_cap:16+rx]
        return sent,received,16+max(tx,self.source_cap)


def exercise(rank,location):
    dist.init_process_group("gloo",init_method=f"file://{location}/rendezvous",rank=rank,world_size=4)
    pairs={(0,1):True,(0,2):True,(1,2):True,(2,3):False}
    neighbors=sorted((b if a==rank else a,kind) for (a,b),kind in pairs.items() if rank in (a,b))
    counts=torch.empty(2*sum(int(kind) for _,kind in neighbors),dtype=torch.int64)
    remote=[];encoded=[]
    for peer,kind in neighbors:
        if kind:
            i=2*len(encoded);c=Wire(counts[i:i+1],counts[i+1:i+2])
            packet=SimpleNamespace(peer=peer,codec=c);encoded.append(packet)
        else:packet=SimpleNamespace(peer=peer,codec=None,send=torch.empty(11),recv=torch.empty(11))
        remote.append(packet)
    literal_bytes=44*sum(not k for _,k in neighbors)
    route=SimpleNamespace(remote=remote,encoded=encoded,counts=counts,raw_bytes=128*len(encoded)+literal_bytes,
                          raw_wire=literal_bytes,routed_prefix_calls=0)
    halo=SimpleNamespace(group=None,raw_network_bytes=0,wire_bytes=0)
    class Group:
        def prefix(self):
            return [packet.codec.prefix() for packet in encoded]

    class HeaderGroup:
        calls=0
        def collect(self):
            for p in encoded:
                p.codec.peer_count.copy_(p.codec.frames[1][:8].view(torch.int64))
            self.calls+=1
            return counts.tolist()
    headers=HeaderGroup()
    for k in range(11):
        route.prefix_control=headers if k%3==1 and encoded else None
        route.prefix_batch=Group() if k%2 and encoded else None
        expected_wire=literal_bytes
        for packet in remote:
            c=packet.codec
            if c is None:
                packet.send.fill_(rank+10*k);continue
            c.bytes=payload(rank,packet.peer,k)
            expected_wire+=16+max(len(c.bytes),c.source_cap)
        before=halo.wire_bytes
        sizes=exchange(route,halo,_transfer)
        assert list(sizes)==[len(payload(p.peer,rank,k)) for p in encoded]
        for packet in remote:
            c=packet.codec
            if c is None:
                assert torch.equal(packet.recv,torch.full_like(packet.recv,packet.peer+10*k));continue
            expected=payload(packet.peer,rank,k);output=c.frames[1][16:16+expected.numel()]
            assert torch.equal(output,expected)
            c.source_cap=len(c.bytes)
            c.dest_cap=len(expected)
        assert halo.wire_bytes-before==expected_wire
    assert headers.calls==(4 if encoded else 0)
    assert route.routed_prefix_calls==(11 if encoded else 0)
    assert halo.raw_network_bytes==11*route.raw_bytes
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(),reason="Gloo is required for the per-peer route")
def test_mixed_multipeer_prefixes():
    with tempfile.TemporaryDirectory() as folder:
        mp.start_processes(exercise,args=(folder,),nprocs=4,start_method="fork",join=True)

def test_batched_measure_respects_source_availability():
    from pycartcaas.core3d.rhs_relay_halo import LocalRelayExchange
    events=[]
    class Batch:
        def measure(self,deferred=False):
            events.append(('measure',deferred))

    def view(tag):
        return SimpleNamespace(copy=lambda unpack:events.append((tag,unpack)))
    route=SimpleNamespace(prefix_batch=Batch(),remote=[
        SimpleNamespace(early=view('first A'),late=view('local strip A')),
        SimpleNamespace(early=view('first B'),late=view('local strip B'))],_early_local_reads=None)
    LocalRelayExchange._prepare_remote(route)
    assert events==[('first A',False),('first B',False),('measure',False)]
    LocalRelayExchange._prepare_late(route)
    assert events[-3:]==[('local strip A',False),('local strip B',False),('measure',True)]
    route._early_local_reads=object()
    events.clear()
    LocalRelayExchange._prepare_late(route)
    assert events==[('measure',True)]


def test_batched_failed_peer_does_not_advance_reservation(monkeypatch):
    from pycartcaas.core3d import rhs_direct_halo
    events=[]
    def reject(*args,**kwargs):
        raise ValueError('invalid directory')
    monkeypatch.setattr(rhs_direct_halo,'validate_routed_frames',reject)
    packet=SimpleNamespace(codec=SimpleNamespace(commit_unpack=lambda n:events.append('history')))
    route=SimpleNamespace(_direct_transport=lambda h:[37],node_bundle=None,encoded=[packet],
                          _codec_graph=None,health=None,implicit_literal_verdict=False,
                          prefix_batch=SimpleNamespace(accept=lambda:events.append('reservation')))
    with pytest.raises(ValueError,match='invalid directory'):
        rhs_direct_halo.DirectNeighborExchange._finish_remote(route,None)
    assert events==[]


def test_ragged_receiver_verdict_precedes_both_history_publications():
    from pycartcaas.core3d.rhs_direct_halo import DirectNeighborExchange
    events=[]
    health=torch.tensor([1,0,1])
    receiver=SimpleNamespace(prepare=lambda sizes:events.append(('validate',tuple(sizes))),
                             commit=lambda sizes:events.append(('publish',tuple(sizes))))
    route=SimpleNamespace(_direct_transport=lambda _: (17,-64,0),node_bundle=None,
        encoded=[object(),object(),object()],health=health,implicit_literal_verdict=False,
        prefix_decoder=receiver,_codec_graph=None,
        prefix_batch=SimpleNamespace(accept=lambda:events.append(('send lengths',))),
        ghost_commit_packets=0,scatter_remote=[])
    with pytest.raises(ValueError,match="Invalid directory"):
        DirectNeighborExchange._finish_remote(route,None)
    assert events==[('validate',(17,-64,0))]
    health.fill_(1)
    DirectNeighborExchange._finish_remote(route,None)
    assert events[1:]==[('validate',(17,-64,0)),('publish',(17,-64,0)),('send lengths',)]
