"""CPU-only tests for allocator-cache trimming around collective output."""
from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d.distributed_harness import _bounded_output_call


def fake_torch(events):
    return SimpleNamespace(cuda=SimpleNamespace(
        synchronize=lambda: events.append('synchronize'),
        empty_cache=lambda: events.append('empty_cache')))


def test_disabled_wrapper_never_accesses_CUDA_and_preserves_return():
    value = object()
    assert _bounded_output_call(object(), False, lambda: value) is value


def test_enabled_before_after_order_arguments_and_exact_return_identity():
    events, positional, keyword, returned = [], object(), object(), object()
    def callback(arg, *, option):
        assert arg is positional and option is keyword
        events.append('callback')
        return returned
    assert _bounded_output_call(fake_torch(events), True, callback, positional, option=keyword) is returned
    assert events == ['synchronize', 'empty_cache', 'callback', 'synchronize', 'empty_cache']


def test_callback_failure_still_trims_afterward_and_rethrows_same_exception():
    events = []
    error = OSError('manufactured collective-output failure')
    def callback():
        events.append('callback')
        raise error
    with pytest.raises(OSError) as captured:
        _bounded_output_call(fake_torch(events), True, callback)
    assert captured.value is error
    assert events == ['synchronize', 'empty_cache', 'callback', 'synchronize', 'empty_cache']


def test_live_CPU_tensor_values_storage_and_returned_alias_remain_unchanged():
    q = torch.arange(120, dtype=torch.float64).reshape(5, 2, 3, 4)
    auxiliary = torch.arange(360, dtype=torch.float64).reshape(3, 5, 2, 3, 4)
    before_q, before_aux = q.clone(), auxiliary.clone()
    pointer_q, pointer_aux = q.data_ptr(), auxiliary.data_ptr()
    events = []
    def callback(flow, *, pml):
        assert flow is q and pml is auxiliary
        return flow[1:4]
    result = _bounded_output_call(fake_torch(events), True, callback, q, pml=auxiliary)
    assert torch.equal(q, before_q) and torch.equal(auxiliary, before_aux)
    assert q.data_ptr() == pointer_q and auxiliary.data_ptr() == pointer_aux
    assert result.data_ptr() == q[1:4].data_ptr()
    assert events == ['synchronize', 'empty_cache', 'synchronize', 'empty_cache']


def test_disabled_failure_does_not_touch_CUDA_in_finally():
    error = RuntimeError('manufactured disabled-output failure')
    def callback(): raise error
    with pytest.raises(RuntimeError) as captured:
        _bounded_output_call(object(), False, callback)
    assert captured.value is error
