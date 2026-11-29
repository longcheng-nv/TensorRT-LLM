"""CPU init sentinels verify the timeout passed to NCCL, without any GPU."""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from pycartcaas.core3d import distributed_harness


class InitializationReached(RuntimeError):
    pass


@pytest.fixture
def fake_cuda_and_group(monkeypatch):
    calls = []
    selected_devices = []
    for name in ('RANK', 'LOCAL_RANK'):
        monkeypatch.setenv(name, '0')
    monkeypatch.setenv('WORLD_SIZE', '1')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'set_device', selected_devices.append)
    monkeypatch.setattr(torch, 'set_num_threads', lambda count: None)
    def initialization(*args, **kwargs):
        calls.append((args, kwargs))
        raise InitializationReached('CPU sentinel: never creates a process group')
    monkeypatch.setattr(dist, 'init_process_group', initialization)
    return calls, selected_devices


@pytest.mark.parametrize('explicit,expected', [(False, 240.), (True, 1800.)])
def test_default_and_explicit_timeout_reach_group_initialization(fake_cuda_and_group, explicit, expected):
    calls, selected = fake_cuda_and_group
    args = SimpleNamespace(**({'collective_timeout_seconds': 1800.} if explicit else {}))
    with pytest.raises(InitializationReached):
        distributed_harness.execute(args)
    assert selected == [0] and len(calls) == 1
    positional, keyword = calls[0]
    assert positional == ('nccl',)
    assert keyword['timeout'].total_seconds() == expected
    assert keyword['device_id'] == torch.device('cuda', 0)


@pytest.mark.parametrize('value', [0., -1., float('nan'), float('inf'), -float('inf')])
def test_invalid_timeout_fails_before_process_group_or_output_io(fake_cuda_and_group, value):
    calls, _ = fake_cuda_and_group
    # Missing output/config deliberately proves rejection precedes any I/O.
    with pytest.raises(ValueError, match='finite and positive'):
        distributed_harness.execute(SimpleNamespace(collective_timeout_seconds=value))
    assert calls == []
