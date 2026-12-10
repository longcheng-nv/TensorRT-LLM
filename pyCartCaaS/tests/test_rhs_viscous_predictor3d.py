"""Shared face geometry and SSPRK history roles of the lossless predictor."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")

from pycartcaas.core3d.brick_halo import BrickLayout


@pytest.mark.parametrize("periodic", [(), ("x","y","z")])
def test_opposed_owners_construct_identical_shared_stencil(periodic):
    from pycartcaas.core3d.halo_viscous_predictor import face_indices
    shape=(43,53,57);grid=(4,3,2);order=tuple(np.random.default_rng(42).permutation(24).tolist())
    for owner in range(24):
        layout=BrickLayout(shape,grid,owner,periodic,(2,1,1),brick_rank_map=order)
        for axis in range(3):
            for side in (-1,1):
                peer=layout.peer(axis,side)
                if peer is None:continue
                other=replace(layout,rank=peer)
                assert other.peer(axis,-side)==owner
                ix=face_indices(layout,axis,side);back=face_indices(other,axis,-side)
                assert all(np.array_equal(x,y) for x,y in zip(ix,back))
                assert np.all(np.diff(ix[axis])%shape[axis]==1)
                lo,hi=layout.bounds[axis]
                source=ix[axis][:6] if side==1 else ix[axis][6:]
                np.testing.assert_array_equal(source,np.arange(hi-6,hi) if side==1 else np.arange(lo,lo+6))


def test_viscous_predictor_rolls_back_to_the_same_working_bank_before_retry():
    from pycartcaas.core3d.halo_viscous_predictor import ViscousExactFace
    c=object.__new__(ViscousExactFace)
    c.predictor=SimpleNamespace()
    c.tx_banks=[object() for _ in range(3)];c.rx_banks=[object() for _ in range(3)]
    c.previous=2;c.base=0;c.last_stage=1;c.accepted=8
    c.begin(2,.001)
    assert c.context==(2,.001,2,0,1,True)
    assert c.predictor.tx_history is c.tx_banks[1] and c.target is c.rx_banks[1]
    c.begin(2,.0008)
    assert c.context==(2,.0008,2,0,1,True)
    c.begin(0,.0008)
    assert c.context==(0,.0008,2,0,1,False)
    c.begin(None,None)
    assert c.context==(None,None,2,0,1,False)
    with pytest.raises(ValueError):c.begin(3,.001)


def test_stage_ahead_reuses_only_the_expected_committed_epoch(monkeypatch):
    from pycartcaas.core3d.halo_viscous_ahead import StageAheadViscousFace
    import torch

    waited=[]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _:SimpleNamespace(wait_event=waited.append))
    c=object.__new__(StageAheadViscousFace)
    c.predictor=SimpleNamespace()
    c.device=object();c._ahead_ready=object()
    c.tx_banks=[object() for _ in range(3)];c.rx_banks=[object() for _ in range(3)]
    c.previous=2;c.base=0;c.last_stage=1;c.accepted=8
    c.ahead_used=c.ahead_discarded=0
    c._pending=(2,2,0,1,8)
    c.begin(2,.002)
    assert c._reuse and c.ahead_used==1 and c._pending is None
    c._pending=(2,2,0,1,8)
    c.begin(None,None)
    assert not c._reuse and c.ahead_discarded==1 and c._pending is None
    c._pending=(2,2,0,1,7)
    c.begin(2,.001)
    assert not c._reuse and c.ahead_discarded==2
    assert waited==[c._ahead_ready]*3


def test_phase_frame_seeds_only_from_committed_local_stage():
    from pycartcaas.core3d.halo_viscous_frame import PhasePrefixViscousFace
    c=object.__new__(PhasePrefixViscousFace)
    c.cadence = None
    c._phase_history={}
    c.previous_tx=c.previous_rx=None
    for stage,expected,new in ((None,(None,None),(-512,64)),(0,(-512,64),(48,16)),
                               (1,(48,16),(80,0)),(2,(80,0),(160,144)),(1,(80,0),(72,3))):
        c._frame_stage=stage
        assert c._capacity_seeds()==expected
        c._next_capacity_history=(12,134)
        assert c._capacity_seeds()==expected
        c._publish_sizes(*new)
        assert c._capacity_seeds()==new
    c._frame_stage=None
    assert c._capacity_seeds()==(-512,64)


def test_direct_chronological_commit_keeps_old_base_until_verdict():
    from pycartcaas.core3d.halo_viscous_predictor import ViscousExactFace
    c=object.__new__(ViscousExactFace)
    c.predictor=SimpleNamespace();c.public=object();c.direct_commit=True
    c.tx_banks=[object() for _ in range(3)];c.rx_banks=[object() for _ in range(3)]
    c.previous=2;c.base=0;c.last_stage=1;c.accepted=8
    c.begin(0,.001)
    assert (c.previous,c.base)==(2,0)
    assert c.context==(0,.001,2,0,2,False)
    assert c.target is c.public and c.predictor.rx_history is c.rx_banks[2]
    assert not c.target_ready
    c.begin(2,.001)
    assert c.context==(2,.001,2,0,1,True) and c.target is c.public
    assert c.predictor.tx_history is c.tx_banks[1] and c.predictor.rx_history is c.rx_banks[1]
