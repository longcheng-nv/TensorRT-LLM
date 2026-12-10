"""Verify local peer volume offsets without allocating a real CUDA device."""
from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.rhs_ipc_halo import packet_views, source_layout, matching_rectangles
from pycartcaas.core3d.rhs_relay_halo import relay_pieces, _RoutedPacket


@pytest.mark.parametrize('mapping,periodic',[(None,()),((0,4,1,7,3,5,6,2),('x','y','z'))])
def test_ipc_provider_descriptors_match_peer_receive_order(mapping,periodic):
    volumes=[];schedules=[];infos=[]
    for rank in range(8):
        layout=BrickLayout((31,37,39),(2,2,2),rank,periodic,(1,2,2),brick_rank_map=mapping)
        shape=(5,*(b-a for a,b in reversed(layout.padded_bounds(6))))
        size=torch.Size(shape).numel()
        # Exercise a volume whose first element is interior to its allocation.
        storage=torch.arange(size+rank+5,dtype=torch.int64)+10**7*rank
        out=storage[rank+5:].view(shape).view(torch.float64)
        halo=SimpleNamespace(layout=layout,out=out,group=None)
        waves=relay_pieces(layout,out);local=[[ _RoutedPacket(peer,entries,halo,None,False,False)
                for peer,entries in sorted(waves[phase].items())] for phase in (0,2)]
        volumes.append(out);schedules.append(local);infos.append(source_layout(out,local))
    count=0
    for rank,waves in enumerate(schedules):
        for phase,wave in enumerate(waves):
            remote=[v[phase] for v in infos];rows=matching_rectangles(rank,wave,remote)
            by_peer={p.peer:p for p in wave}
            for peer,p in by_peer.items():
                reverse=next(r for r in schedules[peer][phase] if r.peer==rank)
                sources=packet_views(reverse)[0];expected=packet_views(p)[1]
                pieces=[r for r in rows if r[0]==peer]
                assert len(pieces)==len(sources)==len(expected)
                for (_,offset,strides,target),source,dst in zip(pieces,sources,expected):
                    volume=volumes[peer]
                    restored=volume.as_strided(target.shape,strides,volume.storage_offset()+offset//8)
                    assert torch.equal(source.view(torch.int64),restored.view(torch.int64))
                    assert dst.data_ptr()==target.data_ptr()
                    count+=1
    assert count>0


def test_exact_ready_uses_all_received_cells_on_uneven_periodic_hosts():
    from random import Random
    from pycartcaas.core3d.rhs_host_groups import RoutedTileAvailability
    from pycartcaas.core3d.rhs_direct_halo import _neighbor_pieces, _NeighborPacket

    labels=(0,1,0,2,1,0,1,0);mapping=(0,4,1,7,3,5,6,2);rng=Random(104)
    for rank in range(8):
        layout=BrickLayout((31,37,39),(2,2,2),rank,('x','y','z'),(1,1,1),brick_rank_map=mapping)
        padded=layout.padded_bounds(6);shape=(5,*(b-a for a,b in reversed(padded)))
        # Offset within a larger allocation exercises the same origin handling
        # as a slice created by a device allocator.
        raw=torch.empty(torch.Size(shape).numel()+13,dtype=torch.float64)
        volume=raw[13:].view(shape);halo=SimpleNamespace(out=volume,layout=layout,group=None)
        waves=relay_pieces(layout,volume,labels)
        routed=[[_RoutedPacket(p,v,halo,None,False,False) for p,v in w.items()] for w in waves]
        direct=[_NeighborPacket(p,parts,halo,None,False) for p,parts in _neighbor_pieces(layout,volume).items() if labels[p]!=labels[rank]]
        for later,last in ((routed[1],routed[2]),(direct,[])):
            halo._face_pipeline=SimpleNamespace(remote=later,post=last);query=RoutedTileAvailability(halo)
            expected=torch.zeros(volume.shape[1:],dtype=torch.uint8)
            for phase,packets in enumerate((later,last),1):
                for packet in packets:
                    for target in packet_views(packet)[1]:
                        word=target.storage_offset()-volume.storage_offset()
                        dest=expected.as_strided(target.shape[1:],target.stride()[1:],word)
                        assert not torch.any(dest);dest.fill_(phase)
            for _ in range(128):
                starts=tuple(rng.randrange(a,b) for a,b in padded)
                extent=tuple((a,rng.randrange(a+1,b+1)) for a,(_,b) in zip(starts,padded))
                slices=tuple(slice(c-a,d-a) for (a,_),(c,d) in reversed(tuple(zip(padded,extent))))
                assert query(extent)==int(expected[slices].max())


def test_packed_x_columns_are_aligned_disjoint_and_exact_for_odd_widths():
    from pycartcaas.core3d.rhs_ipc_columns import column_offsets

    volume=torch.arange(5*11*13*17,dtype=torch.int64).view(5,11,13,17)
    narrow=volume[:,2:9,2:11,1:4]
    six=volume[:,1:10,1:10,5:11]
    wide=volume[:,1:10,3:6,:]
    def packet(peer,views):
        return SimpleNamespace(peer=peer,pieces=[(v,v,None,None) for v in views])
    waves=[[packet(1,[narrow,wide]),packet(2,[six])],[packet(2,[narrow])]]
    offsets,n=column_offsets(waves);arena=torch.empty(n,dtype=torch.uint8)
    previous=0
    for stage,wave in enumerate(waves):
        for p in wave:
            for src,pos in zip(packet_views(p)[0],offsets[stage][p.peer]):
                if src.shape[-1]>6:
                    assert pos is None
                    continue
                assert pos>=previous and pos%128==0
                stored=arena[pos:pos+src.nbytes].view(torch.int64).view_as(src)
                stored.copy_(src);assert torch.equal(stored,src)
                previous=pos+src.nbytes
    assert previous==n


@pytest.mark.parametrize("mapping,periodic",[(None,()),((0,4,1,7,3,5,6,2),('x','y','z'))])
def test_narrow_source_push_wide_receiver_pull_have_exactly_one_writer(mapping,periodic):
    from collections import Counter
    from pycartcaas.core3d.rhs_ipc_push import push_descriptors

    volumes=[];schedules=[];info=[];hosts=(0,1,0,2,1,0,1,0)
    for rank in range(8):
        layout=BrickLayout((41,37,39),(2,2,2),rank,periodic,(1,1,1),brick_rank_map=mapping)
        shape=(5,*(b-a for a,b in reversed(layout.padded_bounds(6))))
        storage=torch.arange(torch.Size(shape).numel()+11,dtype=torch.int64)
        volume=storage[11:].view(shape).view(torch.float64)
        halo=SimpleNamespace(out=volume,layout=layout,group=None)
        routed=relay_pieces(layout,volume,hosts)
        waves=[[_RoutedPacket(p,e,halo,None,False,False) for p,e in sorted(routed[i].items())] for i in (0,2)]
        volumes.append(volume);schedules.append(waves)
        info.append((None,None,None,source_layout(volume,waves),source_layout(volume,waves,targets=True)))
    for stage in range(2):
        issued=Counter();expected=Counter();counts={};rx=tx=0
        addresses={p:v.data_ptr() for p,v in enumerate(volumes)}
        for rank,waves in enumerate(schedules):
            rows,controls,r,w=push_descriptors(rank,stage,waves[stage],info,addresses)
            rx+=r;tx+=w
            for peer,release,acquire in controls:counts[rank,peer]=release,acquire
            for _,n,nx,ny,src,sc,sz,sy,dst,dc,dz,dy in rows:
                issued[n,nx,ny,src,sc,sz,sy,dst,dc,dz,dy]+=1
            for packet in waves[stage]:
                opposite=next(item for item in schedules[packet.peer][stage] if item.peer==rank)
                for src,dst in zip(packet_views(opposite)[0],packet_views(packet)[1],strict=True):
                    _,nz,ny,nx=src.shape
                    expected[nz*ny*nx,nx,ny,src.data_ptr(),*src.stride()[:3],dst.data_ptr(),*dst.stride()[:3]]+=1
        assert expected==issued
        assert rx+tx==sum(key[0]*40*count for key,count in issued.items())
        assert all(counts[dst,src]==(acquire,release) for (src,dst),(release,acquire) in counts.items())


def test_receiver_owned_contiguous_arenas_recover_each_original_remote_rectangle(monkeypatch):
    from collections import Counter
    from contextlib import nullcontext
    import numpy as np
    from pycartcaas.core3d import rhs_ipc_columns as columns

    hosts=(0,1,0,2,1,0,1,0);mapping=(0,4,1,7,3,5,6,2)
    volumes=[];schedules=[];info=[];tables=[];arenas=[]
    for rank in range(8):
        layout=BrickLayout((41,37,39),(2,2,2),rank,('x','y','z'),(1,1,1),brick_rank_map=mapping)
        volume=torch.empty((5,*(b-a for a,b in reversed(layout.padded_bounds(6)))),dtype=torch.float64)
        halo=SimpleNamespace(out=volume,layout=layout,group=None)
        waves=relay_pieces(layout,volume,hosts)
        local=[[_RoutedPacket(p,v,halo,None,False,False) for p,v in sorted(waves[i].items())] for i in (0,2)]
        table,size=columns.column_offsets(local,targets=True)
        arena=torch.empty(max(size,1),dtype=torch.uint8)
        volumes.append(volume);schedules.append(local);tables.append((table,None,None));arenas.append(arena)
        info.append((None,None,None,source_layout(volume,local)))
    monkeypatch.setattr(columns,'_pack_kernel',lambda _:None)
    all_ranks=[]
    for rank,waves in enumerate(schedules):
        counts=[sum((v[0].numel()+255)//256 for p in wave for v in packet_views(p)[1]) for wave in waves]
        state=SimpleNamespace(cp=np,device=SimpleNamespace(index=0),stream=nullcontext,
                              entries=[(None,None,n,None,0) for n in counts])
        all_ranks.append(columns.IpcColumnPacking(state,rank,waves,tables[rank][0],tables,
                         SimpleNamespace(ptr=arenas[rank].data_ptr()),{i:a.data_ptr() for i,a in enumerate(arenas)},
                         info,{i:v.data_ptr() for i,v in enumerate(volumes)},publish=True))
    for phase in range(2):
        published={};actual=Counter();expected=Counter()
        for rank,columns in enumerate(all_ranks):
            for _,n,x,y,src,*rest in columns.packing[phase][1]:
                addr=int(rest[-1]);assert addr not in published
                assert not (arenas[rank].data_ptr()<=addr<arenas[rank].data_ptr()+arenas[rank].numel())
                published[addr]=(int(src),int(n),int(x),int(y))
        accessed=0
        for rank,columns in enumerate(all_ranks):
            for row in columns.entries[phase][3]:
                _,n,x,y,src,_,_,_,dst,_,_,_=map(int,row)
                if src in published:
                    assert arenas[rank].data_ptr()<=src<arenas[rank].data_ptr()+arenas[rank].numel()
                    src,nn,xx,yy=published[src];assert (n,x,y)==(nn,xx,yy);accessed+=1
                actual[src,dst,n]+=1
            for p in schedules[rank][phase]:
                opposite=next(q for q in schedules[p.peer][phase] if q.peer==rank)
                for src,dst in zip(packet_views(opposite)[0],packet_views(p)[1],strict=True):
                    expected[src.data_ptr(),dst.data_ptr(),src[0].numel()]+=1
        assert accessed==len(published)
        assert actual==expected


@pytest.mark.parametrize("overlap,fail",[(False,False),(True,False),(True,True)])
def test_wan_stream_publication_and_error_fence(monkeypatch,overlap,fail):
    from contextlib import contextmanager
    from pycartcaas.core3d.rhs_direct_halo import DirectNeighborExchange
    sequence=[]
    class Stream:
        def __init__(self,name):self.name=name
        def wait_stream(self,other):sequence.append((self.name,'wait',other.name))
    main=Stream('consumer');network=Stream('network');active=[main]
    @contextmanager
    def use(stream):
        active.append(stream)
        try:yield
        finally:active.pop()
    monkeypatch.setattr(torch.cuda,'stream',use)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda _:active[-1])
    halo=SimpleNamespace(out=SimpleNamespace(device=0))
    route=object.__new__(DirectNeighborExchange)
    route.calls=route.ready_calls=route.wan_overlap_calls=0
    route.wan_overlaps_local=overlap;route.local=route.local_packets=[]
    route.stream=network;route._packet_graphs=None
    route._prepare_remote=lambda:sequence.append(('prepare',active[-1].name))
    route._exchange_local=lambda *args:sequence.append(('local',active[-1].name))
    def finish(_):
        sequence.append(('WAN',active[-1].name))
        if fail:raise ValueError('Malformed frame')
    route._finish_remote=finish
    marked=lambda stage:sequence.append(('stage',stage,active[-1].name))
    if fail:
        with pytest.raises(ValueError,match='Malformed frame'):route(halo,stage_ready=marked)
    else:route(halo,stage_ready=marked)
    expected=[('network','wait','consumer'),('prepare','network'),('local','consumer'),('stage',0,'consumer')]
    join=('consumer','wait','network')
    expected+=([('WAN','network'),join] if overlap else [join,('WAN','consumer')])
    if not fail:expected.append(('stage',1,'consumer'))
    assert sequence==expected
    assert route.wan_overlap_calls==int(overlap and not fail)


@pytest.mark.parametrize("periodic",[(),('x','y','z')])
def test_forwarded_ipc_descriptor_reads_owner_after_its_ready_word(periodic):
    from pycartcaas.core3d.rhs_ipc_forward import forwarded_descriptors
    hosts=(0,1,0,2,1,0,1,0);mapping=(0,4,1,7,3,5,6,2)
    volumes=[];locals_=[];remotes=[];infos=[]
    for rank in range(8):
        layout=BrickLayout((41,37,39),(2,2,2),rank,periodic,(1,1,1),brick_rank_map=mapping)
        shape=(5,*(b-a for a,b in reversed(layout.padded_bounds(6))))
        view=(torch.arange(torch.Size(shape).numel()+7,dtype=torch.int64)+rank*10**8)[7:].view(shape).view(torch.float64)
        halo=SimpleNamespace(out=view,layout=layout,group=None)
        local,remote,_=relay_pieces(layout,view,hosts)
        wave=[_RoutedPacket(p,v,halo,None,False,False) for p,v in sorted(local.items())]
        packets=[_RoutedPacket(p,v,halo,None,True,False) for p,v in sorted(remote.items())]
        volumes.append(view);locals_.append(wave);remotes.append(packets);infos.append(source_layout(view,[wave])[0])
    total=0
    for rank in range(8):
        registered=[]
        for peer,off,strides,target in matching_rectangles(rank,locals_[rank],infos):
            src=volumes[peer];values=src.as_strided(target.shape,strides,src.storage_offset()+off//8)
            target.copy_(values)
            registered.append((peer,src.data_ptr()+off,strides,target))
        rows,nbytes=forwarded_descriptors(volumes[rank],registered,remotes[rank])
        late={dst.data_ptr():src for p in remotes[rank] for src,dst in p.late.parts}
        assert nbytes==sum(v.nbytes for v in late.values());total+=len(rows)
        for peer,row in rows:
            _,cells,nx,ny,addr,sc,sz,sy,dst,*_=row
            owner=volumes[peer];offset=owner.storage_offset()+(addr-owner.data_ptr())//8
            received=owner.as_strided((5,cells//(nx*ny),ny,nx),(sc,sz,sy,1),offset)
            assert torch.equal(received.view(torch.int64),late[dst].view(torch.int64))
    assert total>0
