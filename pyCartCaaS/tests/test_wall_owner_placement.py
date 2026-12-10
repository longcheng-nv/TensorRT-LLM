"""Physical blade owners and optional wall phase accounting."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

from pycartcaas.core3d.brick_wall import (
    RotorWallOwners,
    _validate_blade_owners,
    _WallPhaseTimer,
)


def _placement_rank(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:

        def validate(owners):
            return _validate_blade_owners(owners, 3, 2, None, torch.device("cpu"))

        assert validate(None) is None
        placement = validate(np.array([1, 0, 1]))
        assert placement == (1, 0, 1)
        with pytest.raises(ValueError,match="MIGRATE_GUESS"):
            _validate_blade_owners(placement,3,2,None,"cpu",migrate_guess=bool(rank))
        for invalid, error in (
            ([0, 1, 1], "differs"),
            (None, "differs"),
            ([0, 1], "rank 1: expected 3"),
            ([0, 2, 1], "rank 1: invalid physical group rank"),
            ([False, 0, 1], "rank 1: invalid physical group rank"),
            ([1.0, 0, 1], "rank 1: invalid physical group rank"),
        ):
            with pytest.raises(ValueError, match=error):
                validate(invalid if rank == 1 else placement)

        # Noncontiguous markers and two components sharing one GPU. Enabling
        # the older local-owner heuristic must never replace the supplied map.
        owner = object.__new__(RotorWallOwners)
        owner.rank, owner.world, owner.device, owner.group = rank, 2, "cpu", None
        owner.blade_owner_ranks = placement
        owner.local_owners = True
        owner.assignments = None
        owner.layout = SimpleNamespace(ranks_per_node_xyz=(2, 1, 1))
        owner.reuse_travel = owner.repartitions = 0
        owner.labels = np.array([2, 0, 1, 2, 1, 0])
        owner.mesh = SimpleNamespace(
            wall_points=np.zeros((6, 3)),
            wall_normals=np.ones((6, 3)),
            wall_areas=np.ones(6),
            wall_marker_ids=np.zeros(6, dtype=int),
        )
        owner.motion = [(np.zeros(3), np.zeros(3), np.zeros(3))]
        owner._poses = {}
        owner._assign(0.0)
        np.testing.assert_array_equal(
            owner.marker_indices, [2, 4] if rank == 0 else [0, 1, 3, 5]
        )
        assert owner.surface_owner_count == 2
        owner._poses[0.0] = object()
        owner._assign(1.0)
        assert owner.repartitions == 0 and 0.0 in owner._poses
        from pycartcaas.core3d.ib_guess_history import NormalGuessHistory
        history=NormalGuessHistory("stage")
        owner.normal_guess_history=history
        previous=owner.marker_indices.copy()
        history.begin(0.)
        for stage in range(3):
            history.append(previous+stage+1.,{},1.)
        history.commit(1.)
        owner.blade_owner_ranks=(0,0,1)
        owner._assign(1.)
        history.begin(1.)
        expected=np.where(np.isin(owner.marker_indices,previous),owner.marker_indices+1.,0.)
        np.testing.assert_array_equal(history.candidate(2.),expected)
        assert history.material_remaps==1 and owner.repartitions==1
        from pycartcaas.core3d.wall_guess_migration import exchange_history
        # Restore known per-marker impulses on the current map. Move every
        # blade to a single rank, then redistribute them to an empty receiver.
        history=NormalGuessHistory("stage-linear")
        oldmap=np.array([0,0,1])
        for step in (0,1):
            history.begin(float(step))
            for k in range(3):
                history.append(owner.marker_indices+10.*step+k,{},step+k+.5)
            history.commit(float(step+1))
        for newmap in (np.zeros(3,int),np.array(placement)):
            assert exchange_history(history,owner.labels,oldmap,newmap,rank,None,"cpu")
            local=np.flatnonzero(newmap[owner.labels]==rank)
            if len(local):
                for k in range(3):
                    np.testing.assert_array_equal(history.accepted[k],local+10.+k)
                    np.testing.assert_array_equal(history.older[k],local+k)
            else:
                assert history.accepted==history.older==()
            oldmap=newmap
    finally:
        dist.destroy_process_group()


def test_explicit_blade_owners_are_collectively_checked_and_stable(tmp_path):
    torch.multiprocessing.start_processes(
        _placement_rank,
        args=((tmp_path / "gloo").as_uri(),),
        nprocs=2,
        start_method="spawn",
    )


def test_phase_timer_accumulates_intervals_and_resets():
    class Event:
        def __init__(self, t):
            self.t = t

        def query(self):
            return True

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return end.t - self.t

    timer = _WallPhaseTimer()
    for _ in range(65):
        timer.finish([Event(i) for i in range(8)])
    assert timer.summary() == dict(
        stages=65,
        clock="cuda_events_current_stream",
        total_ms=dict.fromkeys(timer.names, 65.0),
    )
    assert timer.summary()["stages"] == 65
    timer.reset()
    assert timer.summary()["total_ms"] == dict.fromkeys(timer.names, 0.0)
