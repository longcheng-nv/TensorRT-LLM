import json
from types import SimpleNamespace

import numpy as np
import pytest

from pycartcaas.core3d.quiet_transverse_rhs import partition_tiles


def test_partition_preserves_each_readiness_region(tmp_path):
    size=(36,24,30)
    bounds=tuple((0,n) for n in size)
    layout=SimpleNamespace(shape_xyz=size,partitions=(1,1,1),coords=(0,0,0),bounds=bounds)
    leaves=[((0,12),(0,24),(0,30)),((12,36),(0,10),(0,30)),((12,36),(10,24),(0,30))]
    path=tmp_path/'partitions.json'
    def save(parts):
        path.write_text(json.dumps(dict(version=1,shape_xyz=size,grid_xyz=(1,1,1),
            regions={'0,0,0':dict(bounds=bounds,leaves=parts)})))
    save(leaves)
    blocks=[(0,((4,32),(0,24),(0,30))),(1,((0,4),(0,24),(0,30))),(2,((32,36),(0,24),(0,30)))]
    output=np.zeros(size,np.int32)
    for index,box in partition_tiles(blocks,layout,path):
        output[tuple(slice(l,h) for l,h in box)]+=index+1
    expected=np.ones(size,np.int32)
    expected[:4]=2
    expected[32:]=3
    np.testing.assert_array_equal(output,expected)
    save([leaves[0],leaves[0],leaves[2]])
    with pytest.raises(ValueError,match='exactly once'):
        list(partition_tiles(blocks,layout,path))


def test_only_marked_leaf_is_peeled_for_overlap(tmp_path):
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.cartesian import _split_shell

    layout=BrickLayout((72,72,72),(3,3,3),13)
    bounds=layout.bounds
    leaves=[((24,36),(24,48),(24,48)),((36,48),(24,48),(24,48))]
    path=tmp_path/'partitions.json'
    doc=dict(version=1,shape_xyz=layout.shape_xyz,grid_xyz=layout.partitions,
             regions={'1,1,1':dict(bounds=bounds,leaves=leaves,overlap_leaves=[0])})
    path.write_text(json.dumps(doc))
    blocks=list(enumerate(_split_shell(layout,6)))
    pieces=list(partition_tiles(blocks,layout,path,overlap_native=True))
    assert [box for index,box in pieces if index<0]==[leaves[1]]
    assert any(index==0 for index,box in pieces)
    visited=np.zeros((24,24,24),np.int8)
    for index,box in pieces:
        local=tuple(slice(l-24,h-24) for l,h in box)
        visited[local]+=1
        if index==0:
            assert all(24<=l-6<h+6<=48 for l,h in box)
    assert (visited==1).all()
    doc['regions']['1,1,1']['overlap_leaves']=[2]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match="distinct leaf"):
        list(partition_tiles(blocks,layout,path,overlap_native=True))
