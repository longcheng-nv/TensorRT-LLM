from types import SimpleNamespace

import pytest

from pycartcaas.core3d import ib_wall_stencils
from pycartcaas.core3d.wall_model import EquilibriumWallModel, geometry_prefetch_is_pure
from pycartcaas.core3d.wall_stencil_pair import WallStencilPair


def wall_with_targets(calls):
    def targets(time):
        calls.append(time)
        return (time,)

    return SimpleNamespace(_material_targets=targets, cp=None, axes=None, spacing=None,
                           paired_stencil_builds=0)


def test_pair_builds_each_geometry_once_and_keeps_pose_order(monkeypatch):
    pair = WallStencilPair((3., 2.))
    calls = []
    wall = wall_with_targets(calls)

    def build(cp, inputs, axes, spacing, *, with_coordinates):
        assert inputs == (3., 2.) and with_coordinates
        return ("end", "middle")

    monkeypatch.setattr(ib_wall_stencils, "paired_wall_roles", build)
    assert pair.material(wall, 1., "coordinates") == ((1.,), None)
    assert pair.material(wall, 3., "coordinates") == ((3.,), "end")
    assert pair.material(wall, 2., "coordinates") == ((2.,), "middle")
    assert pair.material(wall, 2., "coordinates") == ((2.,), None)
    assert calls == [1., 3., 2., 2.] and wall.paired_stencil_builds == 1


@pytest.mark.parametrize("result", [ValueError("future support"), MemoryError(), None])
def test_retry_discards_old_geometry_and_preserves_stage_validation(monkeypatch, result):
    calls = []
    wall = wall_with_targets(calls)
    pair = WallStencilPair((5., 4.))
    monkeypatch.setattr(ib_wall_stencils, "paired_wall_roles", lambda *args, **kw: (10, 20))
    assert pair.material(wall, 5., "1")[1] == 10

    def fail(*args, **kwargs):
        if isinstance(result, Exception):
            raise result
        return None

    monkeypatch.setattr(ib_wall_stencils, "paired_wall_roles", fail)
    assert pair.material(wall, 5., "1") == ((5.,), None)
    assert pair.material(wall, 4., "1") == ((4.,), None)
    assert calls == [5., 4., 5., 4., 4.]
    assert wall.paired_stencil_builds == 1


def test_custom_wall_and_mutating_observer_use_native_path():
    model = object.__new__(EquilibriumWallModel)
    wall = SimpleNamespace(wall_model=model)
    assert geometry_prefetch_is_pure(wall)
    wall.stage_scalar_observer = lambda *args: None
    assert not geometry_prefetch_is_pure(wall)
    wall.stage_scalar_observer.reads_only_stage_scalars = True
    assert geometry_prefetch_is_pure(wall)
    model.probe_points = lambda *args: None
    assert not geometry_prefetch_is_pure(wall)
