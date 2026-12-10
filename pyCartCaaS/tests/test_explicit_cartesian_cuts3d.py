"""Uneven brick ownership, stage interfaces and portable checkpoint repartitioning."""

from dataclasses import replace
from datetime import timedelta
from math import prod

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_cuts import ExplicitBrickLayout
from pycartcaas.core3d.brick_halo import BrickExchange

SHAPE = (43, 35, 37)
CUTS = ((0, 15, 43), (0, 22, 35), (0, 37))
GRID = (2, 2, 1)
BLOCK = (1, 2, 1)


def test_explicit_cuts_cover_each_cell_and_remain_immutable():
    mutable = [list(a) for a in CUTS]
    layout = ExplicitBrickLayout(SHAPE, GRID, 0, (), BLOCK, cuts_xyz=mutable)
    mutable[0][1] = 20
    assert layout.cuts(0) == CUTS[0]
    assert replace(layout, rank=3).cuts(1) == CUTS[1]
    cells = torch.arange(prod(SHAPE)).reshape(*reversed(SHAPE))
    assign = layout.owners(cells)
    for rank in range(4):
        other = replace(layout, rank=rank)
        bounds = tuple(slice(lo, hi) for lo, hi in reversed(other.bounds))
        assert torch.all(assign[bounds] == rank)
        ids = cells[bounds]
        zz, yy, xx = other.local_indices(ids)
        assert torch.equal(ids[zz, yy, xx], ids)


@pytest.mark.parametrize(
    "xs",
    [(1, 15, 43), (0, 15, 44), (0, 39, 43), (0, 3, 43), (0, 15.0, 43), (0, 20, 19, 43)],
)
def test_invalid_cuts_fail_before_communication(xs):
    with pytest.raises(ValueError):
        ExplicitBrickLayout(SHAPE, GRID, 0, (), BLOCK, cuts_xyz=(xs, *CUTS[1:]))


def test_unsigned_decreasing_cuts_are_rejected():
    with pytest.raises(ValueError, match="at least six"):
        ExplicitBrickLayout(
            (64, 16, 16),
            (4, 1, 1),
            0,
            cuts_xyz=(np.array([0, 24, 18, 50, 64], dtype=np.uint64), (0, 16), (0, 16)),
        )


def test_host_block_choice_uses_actual_uneven_face_sizes():
    from functools import partial
    from pycartcaas.core3d.brick_halo import node_block_from_hosts

    shape, grid = (96, 96, 48), (4, 4, 2)
    hosts = [str(i // 4) for i in range(32)]
    make = partial(
        ExplicitBrickLayout,
        cuts_xyz=((0, 26, 62, 77, 96), (0, 54, 61, 69, 96), (0, 24, 48)),
    )
    assert node_block_from_hosts(shape, grid, (), hosts) == (1, 2, 2)
    assert node_block_from_hosts(shape, grid, (), hosts, layout_factory=make) == (
        2,
        1,
        2,
    )


def _distributed_check(rank, path):
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_io import save_checkpoint, load_checkpoint
    from pycartcaas.core3d.solver import Solver3D
    from pathlib import Path

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=80),
    )
    try:
        # Two repeated periodic neighbors, two dissimilar widths, and the xy edges.
        layout = ExplicitBrickLayout(
            SHAPE, GRID, rank, ("x", "y"), BLOCK, cuts_xyz=CUTS
        )
        cells = torch.arange(prod(SHAPE)).reshape(*reversed(SHAPE))
        for width in (3, 6):
            bounds = tuple(slice(a, b) for a, b in reversed(layout.bounds))
            q = cells[bounds].double().expand(5, -1, -1, -1).contiguous()
            padded = BrickExchange(layout, q, width)(q)
            idx = tuple(
                torch.arange(a, b) % n
                for (a, b), n in zip(layout.padded_bounds(width), SHAPE)
            )
            expect = cells[torch.meshgrid(*reversed(idx), indexing="ij")]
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
        ref = Solver3D.initialize(cfg)
        node = DistributedSolver3D.initialize(
            cfg,
            process_grid=GRID,
            ranks_per_node_xyz=BLOCK,
            process_cuts_xyz=CUTS,
            reuse_cfl_halo=True,
        )
        assert node.layout.bounds == layout.bounds
        z, y, x = torch.meshgrid(
            *(torch.arange(n, dtype=torch.float64) for n in reversed(SHAPE)),
            indexing="ij",
        )
        wave = 0.01 * torch.sin(0.03 * x + 0.42 * y - 0.31 * z)
        ref.state.q[0] += wave
        ref.state.q[1] += 0.3 * wave
        ref.state.q[4] += 0.75 * wave
        ref._farfield(ref.state.q)
        owned = (slice(None), *(slice(a, b) for a, b in reversed(node.layout.bounds)))
        node.state.q.copy_(ref.state.q[owned])
        for _ in range(2):
            ref.step(diagnostics=False)
            node.step(diagnostics=False)
            assert abs(node.last_dt - ref.last_dt) < 1e-14
            torch.testing.assert_close(
                node.state.q, ref.state.q[owned], rtol=0, atol=2e-13
            )
            for j in range(3):
                torch.testing.assert_close(
                    node.state.pml_aux.dense_direction(j),
                    ref.state.pml_aux.dense_direction(j)[owned],
                    rtol=0,
                    atol=2e-13,
                )
        points = np.array([[0.002, 0.13, -0.014], [-0.1, -0.16, 0.07]])
        np.testing.assert_allclose(
            node.sample_pressure(points),
            ref.sample_pressure(points),
            rtol=0,
            atol=1e-14,
        )
        folder = Path(path).parent / "portable"
        save_checkpoint(node, folder)
        restarted = DistributedSolver3D.initialize(
            cfg,
            process_grid=(1, 2, 2),
            process_cuts_xyz=((0, 43), (0, 17, 35), (0, 14, 37)),
        )
        load_checkpoint(restarted, folder)
        sl = (slice(None), *(slice(a, b) for a, b in reversed(restarted.layout.bounds)))
        assert (
            restarted.state.time == node.state.time and restarted.state.iteration == 2
        )
        torch.testing.assert_close(
            restarted.state.q, ref.state.q[sl], rtol=0, atol=2e-13
        )
        for j in range(3):
            torch.testing.assert_close(
                restarted.state.pml_aux.dense_direction(j),
                ref.state.pml_aux.dense_direction(j)[sl],
                rtol=0,
                atol=2e-13,
            )
    finally:
        dist.destroy_process_group()


def test_physical_step_and_restart_with_different_cut_indices(tmp_path):
    mp.start_processes(
        _distributed_check,
        args=(str(tmp_path / "group"),),
        nprocs=4,
        start_method="fork",
    )
