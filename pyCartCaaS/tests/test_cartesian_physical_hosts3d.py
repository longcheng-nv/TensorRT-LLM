from dataclasses import replace
from datetime import timedelta
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import (
    BrickExchange,
    BrickLayout,
    node_block_from_hosts,
)
from pycartcaas.core3d.cartesian_hosts import crosses_host
from pycartcaas.core3d.distributed import _cartesian_layout
from pycartcaas.core3d.rhs_halo import RhsHaloExchange, _same_node_diagonal


def test_unequal_node_auto_block_and_nonrectangular_diagonal():
    layout = BrickLayout((31, 33, 27), (2, 2, 1), 0, physical_host_ids=(0, 0, 0, 1))
    assert not crosses_host(layout, layout.peer(0, 1)) and not crosses_host(
        layout, layout.peer(1, 1)
    )
    assert not _same_node_diagonal(layout, 1, 1, 0, 1)
    hosts = ["a"] * 8 + ["b"] * 2 + ["c"] * 2
    block = node_block_from_hosts(
        (63, 52, 49), (3, 2, 2), (), hosts, allow_unequal=True
    )
    assert block in ((1, 2, 1), (1, 1, 2))
    with pytest.raises(ValueError, match="equal, contiguous"):
        node_block_from_hosts((63, 52, 49), (3, 2, 2), (), hosts)


def _exercise(rank, uri):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=uri, rank=rank, world_size=4, timeout=timedelta(seconds=50)
    )
    try:
        # Interleaved and unequal host populations, unrelated to x-fast order.
        host = ("a", "b", "a", "a")[rank]
        os.environ["PCC_ALLOCATED_HOST"] = host
        cfg = SimpleNamespace(nx=31, ny=33, nz=27, periodic_axes=())
        for order in (None, (2, 0, 3, 1)):
            os.environ["PCC_CARTESIAN_PHYSICAL_HOSTS"] = "1"
            phy = _cartesian_layout(cfg, (2, 2, 1), rank, 4, "auto", None, order, None)
            logical = replace(phy, physical_host_ids=None)
            assert phy.physical_host_ids == (0, 1, 0, 0)
            (x, xx), (y, yy), (z, zz) = phy.bounds
            whole = torch.arange(5 * 31 * 33 * 27, dtype=torch.float64).reshape(
                5, 27, 33, 31
            )
            q = whole[:, z:zz, y:yy, x:xx].contiguous()
            dense = BrickExchange(phy, q, 3)
            old = BrickExchange(logical, q, 3)
            assert torch.equal(dense(q), old(q))
            expected = sum(
                row[4].numel() * q.element_size()
                for faces in dense.sweeps
                for row in faces
                if crosses_host(phy, row[1])
            )
            assert dense.plain_network_bytes_per_call == expected
            rhs = RhsHaloExchange(phy, q)
            reference = RhsHaloExchange(logical, q)
            for j, (faces, _, _) in enumerate(rhs.sweeps):
                for side, face in faces.items():
                    peer = phy.peer(j, side)
                    assert face.remote == (
                        phy.physical_host_ids[rank] != phy.physical_host_ids[peer]
                    )
            assert torch.equal(rhs(q), reference(q))
            expected_field = reference(q).clone()
            for mode in ("1", "staged-tiles"):
                os.environ["PCC_RHS_PIPELINE_FACES"] = mode
                try:
                    staged = RhsHaloExchange(phy, q)
                    assert staged._face_pipeline is not None
                    assert torch.equal(staged(q), expected_field)
                    assert staged._face_pipeline.calls == 1
                finally:
                    os.environ.pop("PCC_RHS_PIPELINE_FACES")
        os.environ["PCC_CARTESIAN_PHYSICAL_HOSTS"] = "1" if rank else "0"
        with pytest.raises(ValueError, match="All Cartesian ranks"):
            _cartesian_layout(cfg, (2, 2, 1), rank, 4, (1, 1, 1), None, None, None)
    finally:
        dist.destroy_process_group()


def test_host_aware_rank_permutation_delivers_identical_staged_words(tmp_path):
    mp.start_processes(
        _exercise,
        args=((tmp_path / "irregular").as_uri(),),
        nprocs=4,
        join=True,
        start_method="fork",
    )


def test_whole_brick_selection_uses_physical_peers_or_an_explicit_rank_set():
    from pycartcaas.core3d.rhs_rank_policy import wants_whole

    layout = BrickLayout((31, 33, 27), (2, 2, 1), 0, physical_host_ids=(0, 0, 0, 1))
    assert wants_whole(layout, "local") and not wants_whole(
        replace(layout, rank=1), "local"
    )
    assert [wants_whole(replace(layout, rank=r), "1-2, 0") for r in range(4)] == [
        True,
        True,
        True,
        False,
    ]
    for bad in ("3-2", "1-4", "1--2", "all,1", "0,"):
        with pytest.raises(ValueError):
            wants_whole(layout, bad)
