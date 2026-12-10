"""Exercise the actual gateway offset/copy loops with host-addressable test tensors."""
from ctypes import memmove
from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d import rhs_ipc_bundle
from pycartcaas.core3d.rhs_node_bundle import _Leg


def test_direct_gateway_order_lengths_and_unaligned_fragments(monkeypatch):
    # The real CUDA handshakes have separate hardware tests. All gathers
    # finish before the emulated network, then all returned frames scatter.
    stream=SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda _:stream)
    monkeypatch.setattr(rhs_ipc_bundle,'_transfer',lambda *_:None)
    nodes=3;block=2;world=nodes*block
    edges={(s,d):(512,True) for s in range(world) for d in range(world) if s//block!=d//block}
    bundles=[];sizes=[];slices=[]
    for rank in range(world):
        a=rank//block;legs=[];ns=nr=0
        for b in range(nodes):
            if a==b:continue
            out=tuple(e for e in sorted(edges) if e[0]//block==a and e[1]//block==b)
            inc=tuple(e for e in sorted(edges) if e[0]//block==b and e[1]//block==a)
            slot=(a+b)%block;legs.append(_Leg(b,a*block+slot,b*block+slot,out,inc,ns,nr));ns+=len(out);nr+=len(inc)
        sb,off=rhs_ipc_bundle.arena_layout(legs,edges)
        sizes.append(sb.get(rank,0));slices.append(off);bundles.append(SimpleNamespace(rank=rank,legs=legs,local_gather_bytes=0,local_scatter_bytes=0))
    buffers=[torch.empty(n,dtype=torch.uint8) for n in sizes]
    arenas=[]
    for rank in range(world):
        arena=object.__new__(rhs_ipc_bundle.IpcBundleArena);arena.offsets=slices[rank]
        arena.rank=rank;arena.device='cpu';arena.tensor=buffers[rank];arena.pointers={n:t.data_ptr() for n,t in enumerate(buffers)}
        arena.contributors_ready=arena.gateways_ready=[];arena.group=None;arena.done=SimpleNamespace(record=lambda stream:None)
        arena.gather_calls=arena.scatter_calls=arena.written_over_nvlink=arena.read_over_nvlink=0
        arena._copy=lambda dest,src,n,stream:memmove(dest,src,n) if n else None;arenas.append(arena)
    for sweep in range(3):
        payload={};signed={}
        for s,d in edges:
            mode=(s+d+sweep)%3;n=(0,-512,13+s*7+d)[mode];signed[s,d]=n
            payload[s,d]=((torch.arange(abs(n))+s*73+d*11+sweep)%251).to(torch.uint8)
        gathered=[];receivers=[]
        for r,(b,a) in enumerate(zip(bundles,arenas)):
            out=[signed[e] for leg in b.legs for e in leg.outgoing]
            gathered.append(a.gather(b,{d:v for (s,d),v in payload.items() if s==r},out))
            receivers.append({s:torch.empty_like(v) for (s,d),v in payload.items() if d==r})
        for r,b in enumerate(bundles):
            for leg in b.legs:
                if r==leg.gateway:
                    data=gathered[r][leg.peer_node]
                    arenas[leg.peer_gateway].incoming(r//block,len(data)).copy_(data)
        for r,(b,a) in enumerate(zip(bundles,arenas)):
            inc=[signed[e] for leg in b.legs for e in leg.incoming]
            a.scatter(b,receivers[r],inc)
            for s,v in receivers[r].items():assert torch.equal(v,payload[s,r])
    assert all(a.gather_calls==a.scatter_calls==3 for a in arenas)
    assert sum(b.local_gather_bytes for b in bundles)==sum(a.written_over_nvlink for a in arenas)>0
    assert sum(b.local_scatter_bytes for b in bundles)==sum(a.read_over_nvlink for a in arenas)>0
    wrong=next(l for l in bundles[0].legs if l.gateway!=0)
    with pytest.raises(ValueError,match='Invalid gateway receive span'):arenas[0].incoming(wrong.peer_node,4)
