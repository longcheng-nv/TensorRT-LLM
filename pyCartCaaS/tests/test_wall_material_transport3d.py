import numpy as np
import torch

from pycartcaas.core3d.wall_material_return import _rows_for_peers
from pycartcaas.core3d.wall_trace_post import _selected_counts, query_markers


def test_normal_queries_tag_only_markers_owned_by_one_volume():
    material=torch.tensor([5,0,17,333,982])
    # A conservative whole-pose envelope may assign the same marker to
    # more volumes than will contribute a positive weight this particular stage.
    rows=[torch.tensor([2]),torch.tensor([0,1,2,0,3,2,4]),torch.tensor([1,3])]
    query,single=query_markers(rows,material,5)
    assert single.tolist()==[False,True,False,False,True,False,True]
    assert query[1].tolist()==[5,-1,17,5,-334,17,-983]
    assert torch.equal(torch.where(query[1]<0,~query[1],query[1]),material[rows[1]])
    assert torch.equal(query[0],material[rows[0]]) and torch.equal(query[2],material[rows[2]])
    assert _selected_counts(single,[0,3,0,2,2]).tolist()==[0,1,0,1,1]


def test_zero_row_and_asymmetric_volume_lists():
    empty=torch.empty(0,dtype=torch.int64)
    query,single=query_markers([empty]*3,empty,0)
    assert all(a.numel()==0 for a in query)
    assert _selected_counts(single,[0,0,0]).tolist()==[0,0,0]
    counts=np.array([0,7,0,2,4,0,1])
    pick=np.array([0,0,1,1,0,0,1],bool)
    assert _rows_for_peers(counts,pick,'cpu').tolist()==[7,8,13]
    assert _rows_for_peers(counts,~pick,'cpu').tolist()==[0,1,2,3,4,5,6,9,10,11,12]


def test_exact_prefix_shape_is_known_to_both_endpoints_without_a_size_fence():
    from pycartcaas.core3d.halo_exact_prefix import capacity
    for n in (1272,32768,1048592):
        assert capacity(None,n)==capacity(0,n)==capacity(-n,n)==0
        for previous in (4,8,200,1000,n-16):
            assert previous<=capacity(previous,n)<=n
            assert capacity(previous,n)%16==0 or capacity(previous,n)==n
