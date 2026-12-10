"""All-angle support proof and collective fallback for moving-wall routes."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from pycartcaas.core3d.brick_wall import _disjoint_support, RotorWallOwners
from pycartcaas.core3d.wall_model import EquilibriumWallModel


def test_all_three_supports_and_independent_rotation():
    h = np.array([0.04, 0.03, 0.02])
    axes = tuple(np.arange(-100, 101) * v for v in h)
    model = EquilibriumWallModel(None, 0.07)
    points = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.7]])
    ids = np.array([0, 0, 1])
    labels = np.arange(3)
    mesh = SimpleNamespace(
        wall_points=points,
        wall_normals=np.tile([1.0, 0.0, 0.0], (3, 1)),
        wall_marker_ids=ids,
    )
    z = np.zeros(3)
    motions = [(np.array([0.0, 0.0, 1.0]), z, z), (np.array([0.0, 0.0, -2.0]), z, z)]

    def cert():
        return _disjoint_support(mesh, axes, h, labels, motions, model)

    assert cert()
    # Enumerate actual active cell centres for all three targets at sampled
    # phases, including anisotropic spacing and off-axis probe/stress shifts.
    import itertools
    from pycartcaas.core3d.ib import rigid_motion

    for time in np.linspace(0.0, 2 * np.pi, 33):
        occupied = set()
        for point, normal, row in zip(points, mesh.wall_normals, ids):
            pts, normals, _ = rigid_motion(
                point[None], normal[None], *motions[row], time
            )
            width = (1.5 * (abs(normals) @ h))[:, None]
            cells = set()
            for xyz in (
                pts,
                model.probe_points(pts, normals),
                model.stress_points(pts, normals, width),
            ):
                indices = [
                    np.flatnonzero(abs(axis - xyz[0, d]) < 1.5 * h[d])
                    for d, axis in enumerate(axes)
                ]
                cells.update(itertools.product(*indices))
            assert not cells & occupied
            occupied.update(cells)
    # Same row: a rigid material separation that the normal radius alone
    # would allow is too close once both offsets have been included.
    points[1] = [1.25, 0.0, 0.0]
    assert not cert()
    points[1] = [-1.0, 0.0, 0.0]
    model.stress_offset = 0.36
    assert not cert()
    model.stress_offset = 0.02
    model.height = 0.36
    assert not cert()
    model.height = 0.07
    # Initially far away but counter-rotation can bring the rows together.
    points[2] = [0.0, 1.0, 0.0]
    assert not cert()
    points[2] = [1.0, 0.0, 0.7]
    motions[1] = (motions[1][0], z, np.array([0.0, 0.0, -1.0]))
    assert not cert()
    motions[1] = (motions[1][0], z, z)

    class ShiftedProbe(EquilibriumWallModel):
        pass

    model = ShiftedProbe(None, 0.07)
    assert not cert()


def _fallback_rank(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        owner = object.__new__(RotorWallOwners)
        owner.rank, owner.world, owner.group, owner.device = (
            rank,
            2,
            None,
            torch.device("cpu"),
        )
        owner.support_checks_skipped = 0
        owner.sparse_exchange = False
        owner.layout = SimpleNamespace(
            ranks_per_node_xyz=(2, 1, 1),
            owners=lambda ids: ids % 2,
            local_indices=lambda ids: (ids // 2,),
        )
        owner.route_support_certified = False
        ids = torch.tensor([0, 1, 3] if rank == 0 else [2, 4, 5])
        checked = owner._route(ids, None)
        owner.route_support_certified = True
        certified = owner._route(ids, None)
        assert owner.support_checks_skipped == 1
        assert torch.equal(checked.order, certified.order)
        assert torch.equal(checked.indices[0], certified.indices[0])
        assert (
            owner._checked(lambda: rank, "wall pose", invalidate_certificate=rank == 1)
            == rank
        )
        assert not owner.route_support_certified
        ids = torch.tensor([0, 1, 3] if rank == 0 else [0, 4, 5])
        try:
            owner._route(ids, None)
        except RuntimeError as exc:
            assert "rank 0: ValueError: Two surface owners share" in str(exc)
        else:
            raise AssertionError("overlap on a different rank must be reported")
    finally:
        dist.destroy_process_group()


def test_certificate_collectively_invalidates_if_one_owner_changes_offsets(tmp_path):
    torch.multiprocessing.start_processes(
        _fallback_rank,
        args=((tmp_path / "gloo").as_uri(),),
        nprocs=2,
        start_method="spawn",
    )
