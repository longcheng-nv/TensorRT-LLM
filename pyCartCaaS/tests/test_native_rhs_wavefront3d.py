"""Native XYZ halo releases are valid for every source word of each output box."""
from math import prod

import numpy as np
import pytest

from pycartcaas.core3d.brick_cuts import ExplicitBrickLayout
from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.rhs_wavefront import native_phase, regions, scheme


@pytest.mark.parametrize("periodic", [(), tuple("xyz")])
@pytest.mark.parametrize("mode", ["faces","z-slab","auto"])
def test_face_releases_cover_disjoint_real_outputs(periodic, mode):
    shape,grid,block=(83,63,77),(2,2,2),(2,2,1)
    cuts=((0,34,83),(0,37,63),(0,41,77))
    for rank in range(prod(grid)):
        layout=ExplicitBrickLayout(shape,grid,rank,periodic,block,
                                  cuts_xyz=cuts,brick_rank_map=(7,5,6,4,2,0,3,1))
        use=scheme(layout,mode)
        if mode=="auto":assert use=="z-slab"
        boxes=regions(layout,6,use)
        owned=layout.bounds
        layers=np.zeros(layout.owned_shape[1:],np.uint8)
        found=set()
        for box in boxes:
            limits=[slice(a-lo,b-lo) for (a,b),(lo,hi) in zip(box,owned)]
            layers[tuple(limits[::-1])]+=1
            ext=tuple((max(a,x-6),min(b,y+6)) for (a,b),(x,y) in zip(layout.padded_bounds(6),box))
            phase=native_phase(ext,owned)
            # Explicitly enumerate corner offsets. Every element in the closed
            # rectangle has at most the largest axis crossed by its corners.
            for mask in range(8):
                corner=[bounds[(mask>>j)&1]-(1 if mask&(1<<j) else 0) for j,bounds in enumerate(ext)]
                ready=max((j+1 for j,(v,(lo,hi)) in enumerate(zip(corner,owned)) if v<lo or v>=hi),default=0)
                assert ready<=phase
            found.add(phase)
        assert np.all(layers==1)
        assert found==({0,1,2,3} if use=="faces" else {2,3})


def test_short_periodic_slab_keeps_existing_fallback():
    layout=BrickLayout((36,36,32),(1,1,2),0,tuple("xyz"))
    assert regions(layout,6,"z-slab") is None


def _inspect_delivered_faces(rank, rendezvous):
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.rhs_halo import RhsHaloExchange
    from pycartcaas.core3d.cartesian import _local_slices
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=rendezvous,rank=rank,world_size=4,timeout=timedelta(seconds=60))
    try:
        shape=(43,47,55)
        for grid in ((2,2,1),(1,2,2),(2,1,2)):
            layout=BrickLayout(shape,grid,rank,tuple("xyz"))
            q=torch.rand(layout.owned_shape,dtype=torch.float64,generator=torch.Generator().manual_seed(43+rank))
            q[0]+=1
            q[4]+=2
            ref=RhsHaloExchange(layout,q)
            ref.out.fill_(-317)
            expected=ref(q)
            candidate=RhsHaloExchange(layout,q)
            candidate.out.fill_(-317)
            for mode in ("faces","z-slab"):
                boxes=regions(layout,6,mode) or (layout.bounds,)
                extents=[tuple((max(lo,x-6),min(hi,y+6)) for (lo,hi),(x,y) in
                              zip(layout.padded_bounds(6),box)) for box in boxes]
                seen=[]
                def verify(phase):
                    seen.append(phase)
                    for ext in extents:
                        if native_phase(ext,layout.bounds)<=phase:
                            sl=_local_slices(ext,layout.padded_bounds(6))
                            assert torch.equal(candidate.out[sl],expected[sl])
                candidate.out.fill_(-317)
                actual=candidate(q,stage_ready=verify)
                assert seen==[1,2] and torch.equal(actual,expected)
    finally:
        dist.destroy_process_group()


def test_native_stage_events_publish_received_edges(tmp_path):
    import torch.multiprocessing as mp
    mp.start_processes(_inspect_delivered_faces,args=("file://"+str(tmp_path/"faces"),),
                       nprocs=4,join=True,start_method="fork")
