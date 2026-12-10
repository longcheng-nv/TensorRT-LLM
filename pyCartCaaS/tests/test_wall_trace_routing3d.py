"""The geometry-only trace request must use every contributing volume exactly once."""
import itertools
import numpy as np
import pytest
import torch

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.wall_trace_exchange import PacketOrder, support_keys


@pytest.mark.parametrize("span", [3,5])
@pytest.mark.parametrize("shape,parts,block", [((15,19,23),(2,2,3),(2,1,1)),
    ((7,9,12),(6,3,4),(1,3,2)),((11,13,15),(1,1,1),(1,1,1))])
def test_separable_marker_keys_match_every_nonzero(shape,parts,block,span):
    rng = np.random.default_rng(53)
    layout = BrickLayout(shape,parts,0,(),block,brick_rank_map=tuple(map(int,rng.permutation(np.prod(parts)))))
    boxes = []
    expected = []
    for i in range(220):
        lo = [int(rng.integers(n)) for n in shape]
        hi = [min(n-1,a+int(rng.integers(span+1))) for a,n in zip(lo,shape)]
        boxes.append([v for pair in zip(lo,hi) for v in pair])
        cells = np.array([x+shape[0]*(y+shape[1]*z)
                          for x,y,z in itertools.product(*(range(a,b+1) for a,b in zip(lo,hi)))])
        expected.extend((int(peer)<<32)|i for peer in np.unique(layout.owners(cells)))
    result = support_keys(layout,torch.tensor(boxes,dtype=torch.int32),span)
    assert result.tolist()==sorted(expected)
    assert support_keys(layout,torch.empty((0,6),dtype=torch.int32)).numel()==0


def test_peer_role_packing_inverts_empty_and_asymmetric_packets():
    counts=np.array([[0,2,0,4],[1,0,0,0],[2,5,0,1]])
    plan=PacketOrder(counts,'cpu')
    values=[torch.arange(n)+100*i for i,n in enumerate(counts.sum(axis=1))]
    result=plan.unpack(plan.pack(values))
    assert all(torch.equal(x,y) for x,y in zip(values,result))


def test_rank_major_packet_reduces_each_field_to_its_material_row(monkeypatch):
    from scipy.sparse import csr_matrix
    from pycartcaas.core3d.wall_trace_exchange import _received_fields

    monkeypatch.delenv("PCC_WALL_TRACE_ROW_SUM",raising=False)
    # Three peers contribute to different material rows for each role.
    counts=np.array([[0,2,1],[10,0,5],[0,1,2],[6,3,0]])
    order=PacketOrder(counts,"cpu")
    material_rows=([1,0,1],[0,2,0],[2,2,1])
    matrices=[];values=[torch.arange(3,dtype=torch.float64)]
    expected=[values[0].numpy()]
    for role,(rows,width) in enumerate(zip(material_rows,(5,1,3)),1):
        matrices.append(csr_matrix((np.ones(3),(rows,np.arange(3))),shape=(3,3)))
        v=10*role+torch.arange(3*width,dtype=torch.float64).reshape(3,width)
        values.append(v)
        dst=np.zeros((3,width))
        np.add.at(dst,rows,v.numpy())
        expected.append(dst)
    result=_received_fields(np,order,matrices,order.pack(values))
    for want,actual in zip(expected,result):np.testing.assert_array_equal(want,actual)


def test_packet_segments_cover_every_word_in_rank_and_role_order():
    from pycartcaas.core3d.wall_trace_exchange import _packet_segments
    counts=np.array([[0,8455,1,2],[3,0,0,0],[541,0,4144,2]])
    offsets=np.pad(np.cumsum(counts,axis=1),((0,0),(1,0)))
    base=np.cumsum([0,*counts.sum(axis=1)[:-1]])
    expected=PacketOrder(counts,"cpu")
    order=np.empty(counts.sum(),dtype=np.int64)
    inverse=np.empty_like(order)
    for dst,src,n in _packet_segments(counts,offsets,base):
        assert 1<=n<=4096
        order[dst:dst+n]=np.arange(src,src+n)
        inverse[src:src+n]=np.arange(dst,dst+n)
    np.testing.assert_array_equal(order,expected.order.numpy())
    np.testing.assert_array_equal(inverse,expected.inverse.numpy())
    assert len(_packet_segments(counts*0,offsets*0,base*0))==0


def test_material_trace_cache_requires_all_current_bounds():
    from types import SimpleNamespace
    from pycartcaas.core3d.wall_trace_exchange import _covered_trace_boxes
    from pycartcaas.core3d.ib_normal_envelope import NormalGraphEnvelope
    outer=np.tile(np.array([[2,6,3,8,5,6]]),(6,1))
    cache=SimpleNamespace(boxes=outer)
    wall=SimpleNamespace(cp=np,marker_indices=np.arange(2))
    actual=outer.copy()
    p=SimpleNamespace(trace_boxes=list(actual.reshape(3,2,6)))
    assert _covered_trace_boxes(wall,p,cache)
    actual[5,3]+=1
    assert not _covered_trace_boxes(wall,p,cache)
    assert not _covered_trace_boxes(wall,None,cache)
    assert _covered_trace_boxes(wall,None,SimpleNamespace(boxes=()))
    for bad in (0.,-1.,1.01,float('nan')):
        with pytest.raises(ValueError):
            NormalGraphEnvelope(bad)


@pytest.mark.parametrize("mixed",[False,True])
def test_trace_and_cell_returns_reduce_each_local_load_once(monkeypatch,mixed):
    from types import SimpleNamespace
    from pycartcaas.core3d import brick_wall
    calls=[]
    first=torch.tensor([2.,5.],dtype=torch.float64)
    remote=torch.tensor([3.,7.],dtype=torch.float64)
    extrema=torch.tensor([-2.,13.],dtype=torch.float64)
    def native(tensor,op=None,**kwargs):
        if op is None:
            calls.append('sum')
            tensor.add_(remote)
        else:
            calls.append('max')
            tensor[0]=0.
        return SimpleNamespace(wait=lambda:None)
    def combined(loads,flags):
        calls.append('mixed')
        return np.r_[loads.numpy()+remote.numpy(),[0.,flags[1].item()]]
    monkeypatch.setattr(brick_wall.dist,'all_reduce',native)
    w=brick_wall.RotorWallOwners.__new__(brick_wall.RotorWallOwners)
    w.group=None
    w._mixed_collective=SimpleNamespace(result=combined) if mixed else None
    ticket=w._begin_wall_sum(first)
    answer=w._collect_wall_diagnostics(first,extrema,ticket)
    np.testing.assert_array_equal(answer,[5.,12.,0.,13.])
    assert calls==(['mixed'] if mixed else ['sum','max'])
