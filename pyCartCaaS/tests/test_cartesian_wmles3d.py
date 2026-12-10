"""Compare block interfaces, compact PML and adaptive filters against a single physical domain."""

from dataclasses import replace
from math import prod

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import BrickLayout, BrickExchange
from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.mesh import wall_config
from pycartcaas.core3d.solver import Solver3D


def _compare(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=4
    )
    try:
        shape = (35, 37, 39)
        layout = BrickLayout(shape, (2, 2, 1), rank, ("x", "y"), (1, 2, 1))
        cells = torch.arange(prod(shape)).reshape(*reversed(shape))
        owned = (slice(None), *(slice(a, b) for a, b in reversed(layout.bounds)))
        q = cells[owned[1:]][None].repeat(5, 1, 1, 1).double()
        actual = BrickExchange(layout, q, 6)(q)
        ranges = [
            torch.arange(a, b) % n for (a, b), n in zip(layout.padded_bounds(6), shape)
        ]
        expected = cells[torch.meshgrid(*reversed(ranges), indexing="ij")]
        assert torch.equal(actual[0], expected)
        assert (layout.owners(q[0].long().reshape(-1)) == rank).all()

        c = CaseConfig3D.with_mesh(
            dict(
                kind="thesis_quartic",
                h=0.125,
                q0=1.04,
                **{a: dict(block=[-0.75, 0.75], physical=[-1.4, 1.4]) for a in "xyz"},
            ),
            6,
            backend="torch",
            device="cpu",
            ns_flag=1,
            viscous_scheme="energy_stable",
            les_model="wale",
            reynolds=10000,
            reference_velocity=0.2,
            dc_filter_enabled=True,
            dc_filter_threshold=1e-12,
            filter_sigma=0.05,
            persistent_rk_buffers=True,
            streamed_energy_rhs=True,
            low_memory_rk=True,
            compact_pml_aux=True,
        )
        c = wall_config(
            replace(
                c,
                wall_refinement=dict(
                    axes="xyz",
                    regions={a: [[0.0, 0.0]] for a in "xyz"},
                    padding=2,
                    transition=3,
                ),
            )
        )
        ref = Solver3D.initialize(c)
        block = DistributedSolver3D.initialize(
            c, process_grid=(2, 1, 2), ranks_per_node_xyz=(1, 1, 2), rhs_tile_depth=7
        )
        owned = (slice(None), *(slice(a, b) for a, b in reversed(block.layout.bounds)))
        z, y, x = torch.meshgrid(
            *(torch.arange(n, dtype=torch.float64) for n in (c.nz, c.ny, c.nx)),
            indexing="ij",
        )
        wave = 0.005 * (
            torch.sin(0.65 * x + 0.4 * y + 0.1 * z)
            + 0.6 * torch.cos(0.4 * x - 0.23 * y + 0.7 * z)
        )
        ref.state.q[0] += wave
        ref.state.q[1] += 2 * wave
        ref.state.q[4] += 0.3 * wave
        ref._farfield(ref.state.q)
        block.state.q.copy_(ref.state.q[owned])
        for _ in range(3):
            assert abs(ref.estimate_dt() - block.estimate_dt()) < 1e-13
            ref.step(diagnostics=False)
            block.step(diagnostics=False)
            torch.testing.assert_close(
                block.state.q, ref.state.q[owned], atol=2e-12, rtol=0.0
            )
            for j in range(3):
                torch.testing.assert_close(
                    block.state.pml_aux.dense_direction(j),
                    ref.state.pml_aux.dense_direction(j)[owned],
                    atol=2e-12,
                    rtol=0.0,
                )
        probes = np.array([[0.002, 0.13, -0.014], [0.23, -0.12, 0.07]])
        np.testing.assert_allclose(
            ref.sample_pressure(probes),
            block.sample_pressure(probes),
            atol=2e-14,
            rtol=0,
        )
        from pathlib import Path
        from pycartcaas.core3d.distributed_io import save_checkpoint, load_checkpoint

        folder = Path(path).parent / "checkpoint"
        save_checkpoint(block, folder, maximum_chunk_bytes=5 * c.nx * c.ny * 8 * 3)
        restart = DistributedSolver3D.initialize(c, process_grid=(1, 2, 2))
        load_checkpoint(restart, folder)
        sl = (slice(None), *(slice(a, b) for a, b in reversed(restart.layout.bounds)))
        torch.testing.assert_close(
            restart.state.q, ref.state.q[sl], atol=2e-12, rtol=0.0
        )
        for j in range(3):
            torch.testing.assert_close(
                restart.state.pml_aux.dense_direction(j),
                ref.state.pml_aux.dense_direction(j)[sl],
                atol=2e-12,
                rtol=0.0,
            )
        assert (
            restart.state.time == block.state.time
            and restart._les_dt_cache == block._les_dt_cache
        )
    finally:
        dist.destroy_process_group()


def test_four_rank_periodic_corners_and_stretched_wmles(tmp_path):
    mp.start_processes(
        _compare, args=(str(tmp_path / "group"),), nprocs=4, start_method="fork"
    )


def _check_gated_filter(rank, rendezvous):
    from datetime import timedelta
    from pycartcaas.core3d.adaptive_filter import adaptive_filter_axis
    from pycartcaas.core3d.brick_dc_exchange import PressureGatedDC
    from pycartcaas.core3d.brick_dc_owned import OwnedPressureDC

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=2,
        device_id=device,
        timeout=timedelta(seconds=40),
    )
    try:
        # Unequal blocks, repeated periodic peers and partial 64-column tiles.
        shape = (41, 37, 34)
        cfg = CaseConfig3D(
            nx=shape[0],
            ny=shape[1],
            nz=shape[2],
            backend="torch",
            device=str(device),
            periodic_axes=("x", "z"),
            dc_filter_enabled=True,
            dc_filter_threshold=1e-5,
        )
        gen = torch.Generator(device=device).manual_seed(191)
        full = (
            torch.randn(
                (5, *reversed(shape)), dtype=torch.float64, device=device, generator=gen
            )
            * 0.04
        )
        full[0] += 1
        full[4] += 2.5
        # Constant pressure and spatially varying momentum in the quiet region.
        momentum = full[1:4, :22]
        full[4, :22] = 2.5 + 0.5 * (momentum.square() / full[0, :22]).sum(0)
        expected = full.clone()
        for j in range(3):
            expected = adaptive_filter_axis(
                expected,
                cfg.gamma,
                -1 - j,
                "xyz"[j] in cfg.periodic_axes,
                cfg.dc_filter_threshold,
                cfg.dc_filter_scale,
            )
        for j in range(3):
            grid = tuple(2 if j == k else 1 for k in range(3))
            layout = BrickLayout(shape, grid, rank, cfg.periodic_axes)
            sl = (slice(None), *(slice(a, b) for a, b in reversed(layout.bounds)))
            owned = full[sl].contiguous()
            op = PressureGatedDC(cfg, layout, owned)
            result = op(owned)
            op_owned = OwnedPressureDC(cfg, layout, owned)
            local = op_owned(owned)
            assert torch.equal(result.view(torch.int64), local.view(torch.int64))
            saved = owned.clone()
            scratch = owned.clone()
            inplace = op_owned.apply_owned_register(scratch)
            assert inplace is scratch and op_owned.rk_inplace_calls == 1
            assert local.data_ptr() != owned.data_ptr()
            assert torch.equal(saved.view(torch.int64), owned.view(torch.int64))
            assert torch.equal(local.view(torch.int64), inplace.view(torch.int64))
            difference = float((result - expected[sl]).abs().max())
            records = [None] * 2
            dist.all_gather_object(
                records,
                (rank, j, difference, op.active_network_tiles, op.network_tiles),
            )
            assert max(entry[2] for entry in records) < 4e-14, records
            if j != 2:
                assert all(0 < entry[3] < entry[4] for entry in records), records
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("schedule,face_pressure,payload", [("0","off","off"),("direction-queue","off","off"),
    ("received-queue","pair","off"),("queue","pack-pair","fused")])
def test_pressure_gated_filter_active_and_quiet_interfaces(tmp_path,monkeypatch,schedule,face_pressure,payload):
    pytest.importorskip("cupy")
    monkeypatch.setenv("PCC_DC_TILE_SCHEDULE",schedule)
    monkeypatch.setenv("PCC_DC_FACE_PRESSURE",face_pressure)
    monkeypatch.setenv("PCC_DC_FACE_PAYLOAD",payload)
    monkeypatch.setenv("PCC_DC_FACE_SELECTION","warp" if payload=="fused" else "original")
    mp.spawn(_check_gated_filter, args=(str(tmp_path / "gated-group"),), nprocs=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA halo packet")
def test_lossless_halo_fp64_bits():
    pytest.importorskip("cupy")
    from pycartcaas.core3d.halo_codec import LosslessFace

    g = torch.Generator(device="cuda").manual_seed(719)
    for n in (49, 128, 129, 123457):
        for mode in ("raw", "zeros", "near_constant", "special"):
            a = torch.randn(n, device="cuda", dtype=torch.float64, generator=g)
            if mode == "zeros":
                a.zero_()
                a[0] = -0.0
            if mode == "near_constant":
                a = a * 1e-13 + 0.75
            if mode == "special":
                a[::4] = float("nan")
                a[1::4] = float("inf")
                a[3::4] = -0.0
            b = torch.empty_like(a)
            codec = LosslessFace(a, b)
            codec.measure()
            size = codec.count.item()
            codec.receive(size).copy_(codec.pack(size))
            codec.unpack(size)
            assert torch.equal(a.view(torch.int64), b.view(torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA sparse DC")
def test_sparse_brick_filter_matches_dense_active_metric_fluxes():
    pytest.importorskip("cupy")
    from pycartcaas.core3d.adaptive_filter import adaptive_filter_axis
    from pycartcaas.core3d.brick_dc import SparseBrickDC
    from pycartcaas.core3d.mesh import physical_axes, wall_filter_pass

    c = CaseConfig3D.with_mesh(
        dict(
            kind="thesis_quartic",
            h=0.125,
            q0=1.04,
            **{a: dict(block=[-0.75, 0.75], physical=[-1.4, 1.4]) for a in "xyz"},
        ),
        6,
        backend="torch",
        device="cuda:0",
        dc_filter_enabled=True,
        dc_filter_threshold=1e-8,
    )
    c = wall_config(
        replace(
            c,
            wall_refinement=dict(
                axes="xyz",
                regions={a: [[0.0, 0.0]] for a in "xyz"},
                padding=2,
                transition=3,
            ),
        )
    )
    from pycartcaas.core3d.cartesian import _PatchConfig
    from dataclasses import asdict

    axes = physical_axes(c)
    gen = torch.Generator(device="cuda").manual_seed(37)
    for ext in (tuple((0, len(a)) for a in axes), ((8, 28), (0, 27), (12, c.nz))):
        dims = tuple(b - a for a, b in ext)
        args = asdict(c)
        args.update(
            nx=dims[0],
            ny=dims[1],
            nz=dims[2],
            mesh_start=tuple(a for a, b in ext),
            parent_spacing=c.spacing,
        )
        patch = _PatchConfig(**args)
        q = (
            torch.randn(
                (5, *reversed(dims)), device="cuda", dtype=torch.float64, generator=gen
            )
            * 0.05
        )
        q[0] += 1.0
        q[4] += 2.5
        expected = q.clone()
        for j in range(3):
            op = lambda v: adaptive_filter_axis(
                v,
                c.gamma,
                -1 - j,
                False,
                c.dc_filter_threshold,
                c.dc_filter_scale,
                index_offset=ext[j][0],
                global_length=(c.nx, c.ny, c.nz)[j],
            )
            expected = wall_filter_pass(patch, j, op, q)(expected)
        actual = SparseBrickDC(c, ext, q.shape, q.device)(q)
        torch.testing.assert_close(actual, expected, atol=4e-14, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pressure summaries")
def test_certified_dc_partial_pencils_and_degenerate_sensors():
    pytest.importorskip("cupy")
    from pycartcaas.core3d.brick_dc_owned import active_columns, column_summary

    gamma = 1.4
    width = 13
    constant = torch.zeros(5, 6, width, dtype=torch.float64, device="cuda")
    constant[0] = 1
    constant[4] = (1 / gamma) / (gamma - 1)
    varied = constant.clone()
    varied[4, 2, [1, 4, 10]] *= 1.5
    varied[4, 1, 12] = float("nan")
    offsets = torch.arange(8, device="cuda")

    def active(left, right, ratio):
        a, b = (column_summary(q, gamma, ratio) for q in (left, right))
        return active_columns(a, b, width, ratio, offsets).flatten()[:width]

    expected = torch.zeros(width, dtype=torch.bool, device="cuda")
    expected[[1, 4, 10, 12]] = True
    assert torch.equal(active(constant, varied, 0.01), expected)
    assert active(constant, constant, 0.0).all()
    assert active(constant, constant, 1.0e-17).all()
    for amplitude in (1.0e-200, 1.0e200):
        extreme = constant.clone()
        extreme[4] *= amplitude
        assert active(extreme, extreme, 0.01).all()
