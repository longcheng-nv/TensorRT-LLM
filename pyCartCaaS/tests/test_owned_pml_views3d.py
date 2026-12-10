"""Rank PML indices remain correct through two boxes, pitched fields and off-grid cuts."""
from types import SimpleNamespace
import pytest
import torch

from pycartcaas.core3d.cartesian import _aux_views, _compact
from pycartcaas.core3d.pml_owned_views import OwnedPMLPlan, checked_boxes


@pytest.mark.parametrize('periods', ('','x','xy','xyz'))
@pytest.mark.parametrize('aux_dtype', (torch.float64,torch.float32))
def test_owned_box_spans_exactly_match_dense_rank_views(periods,aux_dtype):
    config = SimpleNamespace(nx=25,ny=23,nz=19,periodic_axes=periods,absorbing_cells=4,
                             pml_sigma_max=2.,boundary_condition='nonlinear_pml')
    whole = ((0,25),(0,23),(0,19))
    padded = ((1,24),(1,22),(2,18))
    region = ((2,23),(3,21),(2,18))
    xy = (1,22,2,20)
    like = torch.empty((),dtype=torch.float64)
    rank = _compact(config,whole,like,storage_dtype=aux_dtype)
    tile = _compact(config,padded,like)
    rank.data.copy_(torch.arange(rank.data.numel(),dtype=like.dtype))
    pairs = _aux_views(rank,tile,whole,padded,region)
    plan = OwnedPMLPlan.build(rank,tile,pairs,xy)
    assert plan is not None
    target = rank.empty_like()
    output = torch.empty(rank.owned_shape,dtype=like.dtype)
    bound = plan.bind(rank,rank,target,1,like,output)
    assert bound is not None
    if aux_dtype==torch.float32:
        assert plan.bind(rank,rank,_compact(config,whole,like),1,like,output) is None
    words = 0
    for d,(row,other,pitches) in enumerate(bound):
        assert len(row) == (0 if 'xyz'[d] in periods else 2)
        if row:
            checked_boxes(row,pitches,d,xy,16,21,23,like)
            checked_boxes(other,pitches,d,xy,16,21,23,like)
        for desc,(lo,hi,v) in zip(plan.rows[d],row):
            box,source,pbox,local = next(e for e in pairs if e[0].direction == d
                                        and e[2].lo + e[3][3-d].start == lo)
            actual = rank.view(box)[source]
            assert torch.equal(actual,v.as_strided(actual.shape,(*desc.pitches,1)))
            words += actual.numel()
    assert plan.owned_words == words
    if words:
        assert plan.bind(rank,rank,rank,1,like,output) is None
        assert plan.bind(rank,rank,target,2,like,output) is None
        assert plan.bind(target,rank,target,3,like,target.data) is None
        assert OwnedPMLPlan.build(rank,tile,pairs[:-1],xy) is None


def test_strided_direction_rejects_overlap_and_inadequate_span():
    q=torch.empty((),dtype=torch.float64)
    with pytest.raises(ValueError):
        checked_boxes([(0,2,q.new_empty(8))],((2,1,1),),0,(0,3,0,3),3,3,3,q)


def test_oblique_and_incident_pml_remain_on_registered_side_operator(monkeypatch):
    from pycartcaas.core3d import pml, pml_side

    def base(*args, **kwargs):
        return "native"

    base.supports_conservative_rk = True
    monkeypatch.setattr(pml, "_compiled_base_rhs", lambda *args, **kwargs: base)
    monkeypatch.setattr(pml_side, "side_rhs", lambda *args: "side")
    for velocity, axial in (((.2, .0, .0), True), ((.2, .05, .0), False)):
        cfg = SimpleNamespace(periodic_axes="yz", velocity=velocity)
        coeff = SimpleNamespace(global_config=cfg, incident=None)
        evaluate = pml.make_compiled_pml_rhs(cfg, coeff, owned_xy=(1, 3, 2, 5))
        assert evaluate.owned_pml_available() is axial
        assert evaluate(None, None) == "side"
        if axial:
            assert evaluate(None, None, owned_aux=()) == "native"
        else:
            with pytest.raises(ValueError, match="without incident forcing"):
                evaluate(None, None, owned_aux=())
        coeff.incident = object()
        assert not evaluate.owned_pml_available()
        assert evaluate(None, None) == "side"
        with pytest.raises(ValueError, match="without incident forcing"):
            evaluate(None, None, owned_aux=())


def test_rank_storage_offset_and_protected_registers():
    cfg = SimpleNamespace(nx=13, ny=15, nz=17, periodic_axes="xy", absorbing_cells=4,
                          pml_sigma_max=2., boundary_condition="nonlinear_pml")
    whole = ((0, 13), (0, 15), (0, 17))
    roi = ((2, 12), (3, 14), (0, 17))
    q = torch.empty((), dtype=torch.float64)
    rank = _compact(cfg, whole, q)
    target = rank.empty_like()
    rank.data = torch.arange(rank.data.numel() + 13, dtype=q.dtype)[13:]
    pairs = _aux_views(rank, target, whole, whole, roi)
    plan = OwnedPMLPlan.build(rank, target, pairs, (2, 12, 3, 14))
    rows = plan.bind(rank, rank, target, 1, q, q)
    for (box, source, _, _), (_, _, buf), spec in zip(pairs, rows[2][0], plan.rows[2]):
        expected = rank.view(box)[source]
        assert torch.equal(buf.as_strided(expected.shape, (*spec.pitches, 1)), expected)
    assert plan.bind(rank, rank, target, 1, q, q, target.data[-1:]) is None
    assert plan.bind(target, rank, target, 2, q, q, rank.data[:1]) is None


def _mixed_restart_worker(rank, directory):
    from datetime import timedelta
    from pathlib import Path
    import os
    import torch.distributed as dist
    from pycartcaas.core3d.cartesian import _box_extent
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_io import load_checkpoint, save_checkpoint

    root = Path(directory)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + str(root / "group"),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        cfg = CaseConfig3D(nx=36, ny=33, nz=37, device="cpu", backend="torch", ns_flag=1,
                           viscous_scheme="energy_stable", reynolds=10000, reference_velocity=.2,
                           streamed_energy_rhs=True, low_memory_rk=True, persistent_rk_buffers=True,
                           compact_pml_aux=True, pml_cells=5)

        def expected(extent, axis):
            x, y, z = [torch.arange(lo, hi, dtype=torch.float64) for lo, hi in extent]
            cell = ((z[:, None, None] * cfg.ny + y[:, None]) * cfg.nx + x)
            interior = ((x >= 3) & (x < cfg.nx-3) & (y[:, None] >= 3) & (y[:, None] < cfg.ny-3)
                        & (z[:, None, None] >= 3) & (z[:, None, None] < cfg.nz-3))
            values = (cell[None] + 1 + torch.arange(5)[:, None, None, None] + axis * .9123) * 1.37e-8
            return torch.where(interior, values, 0.)

        for name, source_type, target, target_type in (
                ("fp32", torch.float32, "fp64", torch.float64),
                ("fp64", torch.float64, "fp32", torch.float32)):
            os.environ["PCC_CARTESIAN_PML_AUX_PRECISION"] = name
            source = DistributedSolver3D.initialize(cfg, process_grid=(2, 1, 1))
            source.state.q[0].add_(expected(source.layout.bounds, 0)[0])
            aux = source.state.pml_aux
            assert aux.data.dtype == source_type
            for j, boxes in enumerate(aux.boxes):
                for box in boxes:
                    aux.view(box).copy_(expected(_box_extent(box, source.layout.bounds), j))
            source.state.time, source.state.iteration = .375, 13
            save_checkpoint(source, root / name, maximum_chunk_bytes=120000)
            os.environ["PCC_CARTESIAN_PML_AUX_PRECISION"] = target
            dest = DistributedSolver3D.initialize(cfg, process_grid=(1, 2, 1))
            ref_q = dest.state.q.clone()
            ref_q[0].add_(expected(dest.layout.bounds, 0)[0])
            load_checkpoint(dest, root / name)
            assert dest.state.time == .375 and dest.state.iteration == 13
            assert torch.equal(dest.state.q, ref_q)
            result = dest.state.pml_aux
            assert result.data.dtype == target_type
            for j, boxes in enumerate(result.boxes):
                for box in boxes:
                    ref = expected(_box_extent(box, dest.layout.bounds), j).to(source_type).to(target_type)
                    assert torch.equal(result.view(box), ref)
    finally:
        dist.destroy_process_group()


def test_mixed_pml_portable_restart_in_both_directions(tmp_path):
    import torch.multiprocessing as mp
    mp.start_processes(_mixed_restart_worker, args=(str(tmp_path),), nprocs=2,
                       join=True, start_method="fork")
