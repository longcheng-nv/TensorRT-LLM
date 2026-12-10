from types import SimpleNamespace
import pytest
import torch
from pycartcaas.core3d.rhs_packet_verdict import validate_routed_frames


def test_literal_only_resets_verdict_without_wait_and_mixed_validates_every_peer():
    health = torch.zeros(3, dtype=torch.int64)
    calls = []
    class DeviceOnly:
        def fill_(self, val):
            return health.fill_(val)
        def tolist(self):
            raise AssertionError("unneeded host synchronization")
    assert validate_routed_frames([], [-64, 0, -128], DeviceOnly(), allow_literals=True)
    assert health.tolist() == [1,1,1]
    def codec(index, accepted):
        def prepare(size):
            calls.append((index, size))
            health[index] = accepted
        return SimpleNamespace(codec=SimpleNamespace(prepare_unpack=prepare))
    peers = [codec(0,True), codec(1,False), codec(2,True)]
    with pytest.raises(ValueError):
        validate_routed_frames(peers, [0,48,-128], health, allow_literals=True)
    assert calls == [(0,0),(1,48),(2,-128)] and health.tolist()==[1,0,1]
    assert validate_routed_frames(peers, [0,0,0], DeviceOnly(), allow_literals=True)
    assert health.tolist()==[1,1,1]
