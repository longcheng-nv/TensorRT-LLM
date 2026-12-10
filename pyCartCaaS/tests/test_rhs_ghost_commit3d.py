import pytest
import torch

from pycartcaas.core3d.halo_ghost_commit import ghost_commit_rows


def test_cartesian_ghost_descriptors_preserve_partial_records_and_padding():
    out = torch.empty(5, 10, 13, 21, dtype=torch.float64)
    a, b = out[:, :3, 2:9, 4:10], out[:, 4:, :3, 9:15]
    n = a.numel() + b.numel()
    base = torch.empty(n + 36, dtype=out.dtype)
    rx = base[13:13+n+7]
    parts = [(a, rx[:a.numel()].view_as(a)), (b, rx[a.numel():n].view_as(b))]
    rows = ghost_commit_rows(rx, parts)
    assert [r[4] for r in rows] == [0, a.numel(), n]
    assert [r[0] for r in rows] == [1, 2, 3]
    assert rows[-1][1:6] == (7, 1, 1, n, 0)
    for (view, _), row in zip(parts, rows):
        assert row[5:] == (view.data_ptr(), *view.stride())
    with pytest.raises(ValueError):
        ghost_commit_rows(rx, parts[::-1])
    with pytest.raises(ValueError):
        ghost_commit_rows(rx, [(rx[:a.numel()].view_as(a), parts[0][1])])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("group", [False, True])
def test_cartesian_ghost_commit_rewrites_dirty_targets_and_rejects_corrupt_data(group):
    _check_cartesian_ghost_commit(group, private_receive=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("group", [False, True])
def test_private_receive_history_and_dirty_ghosts(group):
    _check_cartesian_ghost_commit(group, private_receive=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("private_receive", [False, True])
def test_validated_direct_cartesian_restore(group,private_receive):
    _check_cartesian_ghost_commit(group,private_receive,validated=True)


def _check_cartesian_ghost_commit(group, private_receive, validated=False):
    import numpy as np
    from pycartcaas.core3d.halo_ghost_commit import GhostCommit
    from pycartcaas.core3d.halo_identical import IdenticalAdaptiveFace
    from pycartcaas.core3d.halo_sparse_groups import GroupSparseFace
    out = torch.full((5, 25, 50, 83), 77., device="cuda", dtype=torch.float64)
    views = (out[:, 2:5, 3:48, 6:72], out[:, 8:11, 5:42, 2:5])
    true_words = sum(v.numel() for v in views)
    n = true_words + 119
    send = torch.zeros(n, device=out.device, dtype=out.dtype)
    receive = torch.full_like(send, 99)
    pos = 0
    parts = []
    for view in views:
        end = pos + view.numel()
        parts.append((view, receive[pos:end].view_as(view)))
        pos = end
    make = GroupSparseFace if group else IdenticalAdaptiveFace
    c = make(send, receive, private_receive=True) if private_receive else make(send, receive)
    assert (c.predictor.rx_history.data.ptr == receive.data_ptr()) == private_receive
    c.ghost_commit = GhostCommit(c, receive, parts)
    if validated:
        from pycartcaas.core3d.halo_validated_restore import DirectGhostRestore
        c.direct_ghost_restore = DirectGhostRestore(c,receive,parts)
    rng = np.random.default_rng(1208036)
    def exchange(expected, *, check_corrupt=False):
        out.fill_(77)
        truth = out.clone()
        for (view, packed) in parts:
            torch.as_strided(truth, view.shape, view.stride(), view.storage_offset()).copy_(
                send.narrow(0, packed.storage_offset(), packed.numel()).view_as(view))
        c.measure()
        size = int(c.count.item())
        assert ((size > 0) - (size < 0)) == expected
        frame = c.pack(size).clone()
        if size:
            c.receive(size).copy_(frame)
        if check_corrupt:
            before = receive.clone()
            history = torch.from_dlpack(c.predictor.rx_history).clone()
            broken = frame.clone()
            broken[:4].fill_(255)
            c.receive(size).copy_(broken)
            with pytest.raises(ValueError):
                c.unpack(size)
            assert torch.equal(torch.from_dlpack(c.predictor.rx_history).view(torch.int64), history.view(torch.int64))
            assert torch.equal(receive.view(torch.int64), before.view(torch.int64)) and bool((out == 77).all())
            c.receive(size).copy_(frame)
        if validated and size>0:
            c.blocks.residual.fill(np.uint64(0xA715DEADBEEF0173))
            c.prepare_unpack(size)
            assert c.valid.item()
            assert bool((c.blocks.residual==np.uint64(0xA715DEADBEEF0173)).all().item())
            c.commit_unpack(size)
        else:
            c.unpack(size)
        for a in (receive, torch.from_dlpack(c.predictor.rx_history)):
            assert torch.equal(a.view(torch.int64), send.view(torch.int64))
        assert torch.equal(out.view(torch.int64), truth.view(torch.int64))
    exchange(0)
    send[8192+128:8192+165] = 1.
    exchange(1, check_corrupt=True)
    exchange(0)
    send.view(torch.int64).copy_(torch.from_numpy(rng.bit_generator.random_raw(n).view(np.int64)))
    exchange(-1)
    exchange(0)
