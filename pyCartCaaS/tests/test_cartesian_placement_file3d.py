import json
from pathlib import Path

import pytest

from pycartcaas.core3d.placement import CartesianPlacement
from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.section_timing import RHSOverlapTimer


def load_file(tmp_path, **options):
    data = dict(
        schema_version=1,
        process_grid_xyz=[2, 2, 1],
        ranks_per_node_xyz=[2, 1, 1],
        rank_to_node=[1, 0, 1, 0],
    )
    data.update(options)
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(data))
    return CartesianPlacement.load(path)


def test_noncontiguous_nodes_and_explicit_local_slots(tmp_path):
    plan = load_file(tmp_path, blade_to_node=[1, 0, 1, 1])
    assert plan.brick_rank_map == (2, 0, 3, 1)
    assert plan.blade_owner_ranks == (2, 0, 3, 2)
    assert load_file(tmp_path).blade_owner_ranks is None
    plan = load_file(tmp_path, brick_rank_map=[3, 1, 2, 0], blade_to_rank=[3, 2])
    assert plan.brick_rank_map == (3, 1, 2, 0)
    assert plan.blade_owner_ranks == (3, 2)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"schema_version": True}, "schema_version"),
        ({"process_grid_xyz": [3, 2, 1]}, "divide"),
        ({"rank_to_node": [0, 0, 0, 1]}, "more than"),
        ({"rank_to_node": [False, 1, 0, 1]}, "integers"),
        ({"brick_rank_map": [2, 0, 2, 1]}, "permutation"),
        ({"brick_rank_map": [0, 1, 2, 3]}, "disagrees"),
        ({"blade_to_node": [0], "blade_to_rank": [3]}, "disagrees"),
    ],
)
def test_invalid_placement_fails_at_load(tmp_path, options, error):
    with pytest.raises(ValueError, match=error):
        load_file(tmp_path, **options)


def test_shipped_h200_placement_preserves_twenty_independent_blade_solves():
    path = Path(__file__).resolve().parents[1] / (
        "examples/three_dimensional/configs/cror_11x9/h200_144_placement.json"
    )
    plan = CartesianPlacement.load(path)
    assert plan.process_grid_xyz == (6, 6, 4)
    assert plan.ranks_per_node_xyz == (2, 2, 2)
    assert sorted(plan.brick_rank_map) == list(range(144))
    assert len(set(plan.blade_owner_ranks)) == len(plan.blade_owner_ranks) == 20
    shape = (1128, 1128, 1013)
    edges = 0
    for geom, phys in enumerate(plan.brick_rank_map):
        reference = BrickLayout(
            shape, plan.process_grid_xyz, geom, (), plan.ranks_per_node_xyz
        )
        mapped = BrickLayout(
            shape,
            plan.process_grid_xyz,
            phys,
            (),
            plan.ranks_per_node_xyz,
            brick_rank_map=plan.brick_rank_map,
        )
        assert mapped.bounds == reference.bounds
        for axis in range(3):
            for side in (-1, 1):
                neighbor = reference.peer(axis, side)
                expected = None if neighbor is None else plan.brick_rank_map[neighbor]
                assert mapped.peer(axis, side) == expected
                edges += neighbor is not None
    assert edges == 696


def test_rhs_interval_intersections_and_exposed_tail():
    class Event:
        def __init__(self, t):
            self.t = t

        def query(self):
            return True

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.t - self.t

        def record(self, stream):
            assert stream is main_stream

    timer = RHSOverlapTimer("cpu")
    main_stream = object()
    for has_interior, times in [
        (True, (0, 2, 8, 1, 6, 9)),  # four ms of intersection
        (True, (0, 1, 4, 5, 9, 10)),  # disjoint
        (False, (0, 1, 4, 2, 3, 5)),
    ]:
        timer.finish(timer._Events(*map(Event, times)), main_stream, has_interior)
    stats = timer.summary()
    assert stats["exchanges"] == 3
    assert stats["total_ms"] == dict(
        halo_stream_ms=12, interior_stream_ms=9, overlap_span_ms=4, exposed_join_ms=6
    )
    assert timer.summary() == stats
    # The local shell runs from t=7 through t=12. Its five milliseconds
    # precede the final join and must not be charged to exposed waiting.
    timer.finish(timer._Events(*map(Event, (0, 2, 13, 1, 5, 14))),
                 main_stream, True, early_marks=(Event(7),Event(12)))
    totals = timer.summary()["total_ms"]
    assert totals["interior_stream_ms"] == 13
    assert totals["exposed_join_ms"] == 10
    assert totals["local_ready_wait_ms"] == 2
    assert totals["early_boundary_ms"] == 5


def test_file_preserves_nonuniform_cut_indices(tmp_path):
    cuts = [[0, 7, 21], [0, 14, 23], [0, 17]]
    assert load_file(tmp_path, process_cuts_xyz=cuts).process_cuts_xyz == tuple(map(tuple, cuts))
    with pytest.raises(ValueError, match="six cells"):
        load_file(tmp_path, process_cuts_xyz=[[0, 3, 21], *cuts[1:]])
