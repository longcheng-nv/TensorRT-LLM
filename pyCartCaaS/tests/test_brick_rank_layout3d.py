"""Physical rank placement for Cartesian flow, communication and portable restart."""

from dataclasses import replace
from datetime import timedelta
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_cuts import ExplicitBrickLayout
from pycartcaas.core3d.brick_halo import BrickExchange, BrickLayout


SHAPE = (30, 31, 27)
GRID = (2, 2, 1)
BLOCK = (1, 2, 1)
CUTS = ((0, 17, 30), (0, 14, 31), (0, 27))
# Non-self-inverse. Logical node 0's two bricks span physical nodes 1 and 0.
PERM = (2, 0, 3, 1)


@pytest.mark.parametrize("use_cuts", [False, True])
def test_explicit_rank_map_is_bijective_for_coords_peers_and_vector_owners(use_cuts):
    args = (SHAPE, GRID, 0, ("x", "y"), BLOCK)
    base = ExplicitBrickLayout(*args, cuts_xyz=CUTS) if use_cuts else BrickLayout(*args)
    source_map = list(PERM)
    mapped = replace(base, brick_rank_map=source_map)
    source_map[:] = list(range(4))
    cells = np.arange(np.prod(SHAPE), dtype=np.int64).reshape(*reversed(SHAPE))
    expected = np.asarray(PERM)[base.owners(torch.from_numpy(cells)).numpy()]
    np.testing.assert_array_equal(mapped.owners(cells), expected)
    torch.testing.assert_close(
        mapped.owners(torch.from_numpy(cells)), torch.from_numpy(expected)
    )
    coords = np.transpose([replace(base, rank=i).coords for i in range(4)])
    np.testing.assert_array_equal(mapped.rank_at(coords), PERM)
    torch.testing.assert_close(
        mapped.rank_at(torch.from_numpy(coords)), torch.tensor(PERM)
    )

    for geometric, physical in enumerate(PERM):
        regular = replace(base, rank=geometric)
        own = replace(mapped, rank=physical)
        assert own.coords == regular.coords
        assert own.bounds == regular.bounds
        assert own.rank_at(own.coords) == physical
        for axis in range(3):
            for side in (-1, 1):
                peer = regular.peer(axis, side)
                assert own.peer(axis, side) == (None if peer is None else PERM[peer])


@pytest.mark.parametrize(
    "mapping",
    [
        (0, 1),
        (0, 1, 2, 2),
        (0, 1, 2, 4),
        (False, 1, 2, 3),
        (0.0, 1, 2, 3),
        {0, 1, 2, 3},
        {i: 3 - i for i in range(4)},
    ],
)
def test_invalid_rank_maps_fail(mapping):
    with pytest.raises(ValueError, match="integer permutation"):
        BrickLayout(SHAPE, GRID, 0, brick_rank_map=mapping)


def _distributed_check(rank, path):
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_io import load_checkpoint, save_checkpoint
    from pycartcaas.core3d.solver import Solver3D

    torch.set_num_threads(1)
    os.environ["PCC_ALLOCATED_HOST"] = f"test-host-{rank // 2}"
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=75),
    )
    try:
        layout = ExplicitBrickLayout(
            SHAPE, GRID, rank, ("x", "y"), BLOCK, cuts_xyz=CUTS, brick_rank_map=PERM
        )
        cells = torch.arange(np.prod(SHAPE)).reshape(*reversed(SHAPE))
        owned = tuple(slice(a, b) for a, b in reversed(layout.bounds))
        q = cells[owned].double().expand(5, -1, -1, -1).contiguous()
        padded = BrickExchange(layout, q, 6)(q)
        coords = [
            torch.arange(a, b) % n for (a, b), n in zip(layout.padded_bounds(6), SHAPE)
        ]
        expect = cells[torch.meshgrid(*reversed(coords), indexing="ij")]
        assert torch.equal(padded, expect.expand_as(padded))

        cfg = CaseConfig3D(
            nx=SHAPE[0],
            ny=SHAPE[1],
            nz=SHAPE[2],
            backend="torch",
            device="cpu",
            ns_flag=1,
            viscous_scheme="energy_stable",
            les_model="wale",
            reynolds=10000,
            reference_velocity=0.2,
            pml_cells=6,
            persistent_rk_buffers=True,
            streamed_energy_rhs=True,
            low_memory_rk=True,
            compact_pml_aux=True,
            dc_filter_enabled=True,
        )
        args = dict(process_grid=GRID, ranks_per_node_xyz=BLOCK, process_cuts_xyz=CUTS)
        # Differing valid permutations, or omitting one rank's map, must fail collectively.
        for mismatch in (None, tuple(range(4)), (1, 1, 2, 3)):
            with pytest.raises(ValueError):
                DistributedSolver3D.initialize(
                    cfg, **args, brick_rank_map=PERM if rank != 3 else mismatch
                )
        with pytest.raises(ValueError, match="contiguous physical ranks"):
            DistributedSolver3D.initialize(
                cfg, process_grid=GRID, ranks_per_node_xyz=GRID, brick_rank_map=PERM
            )

        ref = Solver3D.initialize(cfg)
        mapped = DistributedSolver3D.initialize(
            cfg,
            **args,
            brick_rank_map=PERM,
            reuse_cfl_halo=True,
            operator_rhs_halo=True,
        )
        assert mapped.layout.bounds == layout.bounds
        z, y, x = torch.meshgrid(
            *(torch.arange(n, dtype=torch.float64) for n in reversed(SHAPE)),
            indexing="ij",
        )
        wave = 0.005 * torch.sin(0.23 * x - 0.43 * y + 0.35 * z)
        for field, scale in ((0, 1.0), (1, 0.3), (4, 0.6)):
            ref.state.q[field] += scale * wave
        ref._farfield(ref.state.q)
        selection = (slice(None), *owned)
        mapped.state.q.copy_(ref.state.q[selection])
        for _ in range(2):
            ref.step(diagnostics=False)
            mapped.step(diagnostics=False)
            assert abs(ref.last_dt - mapped.last_dt) < 1.0e-14
            torch.testing.assert_close(
                mapped.state.q, ref.state.q[selection], atol=2.0e-13, rtol=0
            )
        points = np.array([[0.02, -0.12, 0.07], [-0.12, 0.09, -0.02]])
        np.testing.assert_allclose(
            mapped.sample_pressure(points),
            ref.sample_pressure(points),
            rtol=0,
            atol=1.0e-14,
        )
        folder = Path(path).parent / "checkpoint"
        save_checkpoint(mapped, folder)
        restarted = DistributedSolver3D.initialize(
            cfg, process_grid=GRID, ranks_per_node_xyz=BLOCK
        )
        load_checkpoint(restarted, folder)
        selection = (
            slice(None),
            *(slice(a, b) for a, b in reversed(restarted.layout.bounds)),
        )
        torch.testing.assert_close(
            restarted.state.q, ref.state.q[selection], atol=2.0e-13, rtol=0
        )
        assert restarted.state.time == mapped.state.time
        assert restarted.state.iteration == 2
        for axis in range(3):
            torch.testing.assert_close(
                restarted.state.pml_aux.dense_direction(axis),
                ref.state.pml_aux.dense_direction(axis)[selection],
                atol=2.0e-13,
                rtol=0,
            )
    finally:
        dist.destroy_process_group()


def test_four_rank_mapped_halo_flow_probe_and_restart(tmp_path):
    mp.start_processes(
        _distributed_check,
        args=(str(tmp_path / "group"),),
        nprocs=4,
        start_method="fork",
    )


def _subgroup_check(rank, path, backend):
    from pycartcaas.core3d.rhs_halo import RhsHaloExchange
    from pycartcaas.core3d.brick_wall import _PeerExchange

    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(
        backend,
        init_method="file://" + path,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=75),
    )
    try:
        # Neither subgroup's rank 1 is global rank 1. The odd group also has a
        # nonzero root. Each group's data includes its own offset to catch leaks.
        groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        group = groups[rank % 2]
        physical = dist.get_rank(group)
        layout = BrickLayout(SHAPE, (2, 1, 1), physical, ("x",), brick_rank_map=(1, 0))
        shape = tuple(reversed(SHAPE))
        ids = (
            torch.arange(np.prod(SHAPE), dtype=torch.float64, device=device).reshape(
                shape
            )
            + (rank % 2) * 100000
        )
        owned = tuple(slice(a, b) for a, b in reversed(layout.bounds))
        field = ids[owned].expand(5, -1, -1, -1).contiguous()
        coords = [
            torch.arange(a, b, device=device) % n
            for (a, b), n in zip(layout.padded_bounds(6), SHAPE)
        ]
        expected = ids[torch.meshgrid(*reversed(coords), indexing="ij")].expand(
            5, -1, -1, -1
        )
        for exchange in (
            BrickExchange(layout, field, group=group),
            RhsHaloExchange(layout, field, group),
        ):
            out = exchange(field)
            assert torch.equal(out, expected)
            assert exchange.wire_bytes == 2 * 5 * 6 * SHAPE[1] * SHAPE[2] * 8
        # Exercise the cached lookup table on the same device as the volume.
        cell_ids = torch.arange(np.prod(SHAPE), device=device).reshape(shape)[owned]
        assert bool((layout.owners(cell_ids) == physical).all())
        route = _PeerExchange([1, 1], [1, 1], physical, group)
        pair_ranks = torch.tensor([rank % 2, rank % 2 + 2], device=device)
        sent = torch.tensor([rank * 10, rank * 10 + 1], device=device)
        assert torch.equal(route(sent), pair_ranks * 10 + physical)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", "nccl"])
def test_mapped_peers_in_two_noncontiguous_subgroups(tmp_path, backend):
    if backend == "nccl" and (
        torch.cuda.device_count() < 4
        or not dist.is_nccl_available()
        or not all(torch.cuda.get_device_capability(i)[0] == 9 for i in range(4))
    ):
        pytest.skip("requires four Hopper GPUs for the NCCL subgroup test")
    mp.start_processes(
        _subgroup_check,
        args=(str(tmp_path / backend), backend),
        nprocs=4,
        start_method="spawn" if backend == "nccl" else "fork",
    )


def test_geometry_cache_is_scoped_to_immutable_native_bricks(monkeypatch):
    monkeypatch.setenv("PCC_BRICK_GEOMETRY_CACHE", "1")
    args = (SHAPE, GRID, 0, (), BLOCK)
    regular = BrickLayout(*args)
    variable = ExplicitBrickLayout(*args, cuts_xyz=CUTS)
    assert regular._geometry is not None and variable._geometry is not None
    for layout in (regular, variable):
        capacity = layout.bounds
        moved = replace(layout, rank=1)
        assert moved.bounds != capacity
        monkeypatch.setenv("PCC_BRICK_GEOMETRY_CACHE", "0")
        expected = replace(layout, rank=1)
        assert expected._geometry is None
        assert expected.bounds == moved.bounds
        assert expected.padded_bounds(6) == moved.padded_bounds(6)
        monkeypatch.setenv("PCC_BRICK_GEOMETRY_CACHE", "1")

    shape = list(SHAPE)
    mutable = BrickLayout(shape, GRID, 0, (), BLOCK)
    assert mutable._geometry is None
    shape[0] += GRID[0]
    assert mutable.bounds[0] == (0, SHAPE[0] // GRID[0] + 1)

    class InstrumentedLayout(BrickLayout):
        pass

    assert InstrumentedLayout(*args)._geometry is None
