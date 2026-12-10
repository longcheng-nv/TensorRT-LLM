"""Transactional use of the native X send preparation across stage validation."""
from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d.rhs_halo import _Face
from pycartcaas.core3d.validated_x_pack import ValidationXPack

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA streams")


def test_validation_pack_matches_owned_planes_and_does_not_publish_rejected_history():
    device = torch.device("cuda", torch.cuda.current_device())
    q = torch.arange(5*9*11*17,device=device,dtype=torch.float64).reshape(5,9,11,17)
    stream = torch.cuda.Stream(device=device)
    faces = {}
    for side in (-1, 1):
        send = torch.empty_like(q[..., :6], memory_format=torch.contiguous_format)
        face = _Face.__new__(_Face)
        face.send = send.reshape(-1)
        measured = torch.empty_like(send)
        face.codec = SimpleNamespace(measure=lambda a=send,b=measured: b.copy_(a), scratch=measured)
        faces[side] = face
    lease = ValidationXPack(stream, faces)
    lease.begin(q)
    assert lease.take(q) and not lease.take(q)
    for side,face in faces.items():
        expected = q[..., :6] if side<0 else q[..., -6:]
        assert torch.equal(face.codec.scratch.view(torch.int64),expected.view(torch.int64))
    # A replacement register and a modified register must both repack through
    # the caller's ordinary path. Order the deliberately written test data
    # after the previous read so the test itself has no CUDA data race.
    lease.begin(q)
    assert not lease.take(q.clone())
    lease.begin(q)
    torch.cuda.current_stream(device).wait_stream(stream)
    q.add_(1)
    assert not lease.take(q)
    lease.begin(q)
    lease.discard()
    assert not lease.take(q)
    assert lease.statistics == dict(calls=4,hits=1,drops=3,measured=8)


def test_validation_pack_does_not_read_unversioned_inference_registers():
    device = torch.device("cuda", torch.cuda.current_device())
    lease = ValidationXPack(torch.cuda.Stream(device=device), {})
    with torch.inference_mode():
        q = torch.empty((5,9,11,17), device=device, dtype=torch.float64)
    lease.begin(q)
    assert not lease.take(q) and lease.calls==0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ordered_primary_chunks_include_current_forwarded_ghosts(monkeypatch):
    pytest.importorskip("cupy")
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.rhs_halo import RhsHaloExchange
    from pycartcaas.core3d.validated_primary import PrimaryLease

    monkeypatch.setenv("PCC_RHS_TRANSPORT", "exact-prefix")
    monkeypatch.delenv("PCC_RHS_PIPELINE_FACES", raising=False)
    monkeypatch.delenv("PCC_RHS_PREFIX_PACK", raising=False)
    layout = BrickLayout((129, 111, 99), (3, 3, 3), 13)
    q = torch.randn(layout.owned_shape, dtype=torch.float64, device="cuda")
    native, candidate = [RhsHaloExchange(layout, q, compress_inter_node="predictive-bitcomp")
                         for _ in range(2)]
    lease = PrimaryLease(candidate)
    assert set(lease.parts) == {0, 1, 2}
    lease.begin(q)
    q[0, 0, 0, 0].neg_()
    assert not lease.take(q)
    native.out.fill_(1.)
    candidate.out.fill_(1.)
    for halo in (native, candidate):
        halo.out[(slice(None), *halo.owned)].copy_(q)
    lease.begin(q)
    assert lease.take(q)
    for axis in range(3):
        sides = lease.finish_axis(axis)
        assert set(sides) == {-1, 1}
        for side in sides:
            a, b = [h.sweeps[axis][0][side] for h in (native, candidate)]
            a.pack()
            a.codec.measure()
            assert torch.equal(a.send.view(torch.int64), b.send.view(torch.int64))
            assert int(a.codec.count) == int(b.codec.count)
            tx, _ = a.codec.prefix()
            forwarded, _ = b.codec.prefix()
            assert torch.equal(tx, forwarded)
            count = abs(int(a.codec.count))
            assert torch.equal(a.codec.tx[:count], b.codec.tx[:count])
            # Mimic the publication of one incoming face before its successor
            # reads that face's strips. All staged primaries already exist.
            for face in (a, b):
                face.recv.fill_(axis + side + 5.)
                face.unpack()
    lease.discard()
    assert lease.statistics["forwarded_chunks"] > 0
    assert lease.statistics["drops"] == 1
