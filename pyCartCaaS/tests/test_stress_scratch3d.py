"""A live directional call owns the six cached stress planes and their initialized block tags."""
from concurrent.futures import ThreadPoolExecutor
from threading import get_ident
import pytest
import torch
from pycartcaas.core3d.stress_scratch import StressScratch


def test_private_same_stream_storage_and_invalidation():
    q=torch.empty(5,11,19,33,dtype=torch.float64)
    cache=StressScratch()
    owner=(get_ident(),'device',17)
    with cache.on_stream(owner) as lease:
        first=lease.reserve(q,(32,4,8),q.dtype,False)
        buf=first._pcc_stress_storage
        assert first.shape==(6,11,19,33) and first.data_ptr()==buf.data_ptr()
        assert torch.count_nonzero(buf[first.numel():])==0
        assert buf.numel()-first.numel()==2*5*2+1
        buf[-2:]=1
        with cache.on_stream(owner) as nested:assert nested is None
        def other():
            with cache.on_stream((get_ident(),'device',17)) as borrowed:return borrowed
        with ThreadPoolExecutor(max_workers=1) as pool:assert pool.submit(other).result() is None
    with cache.on_stream((owner[0],'device',29)) as other:assert other is None
    with cache.on_stream(owner) as lease:
        second=lease.reserve(q,(32,4,8),q.dtype,True)
        assert second is not first and second.data_ptr()==first.data_ptr()
        assert buf[-2:].tolist()==[1,0]
        third=lease.reserve(q,(16,4,8),torch.float32,False)
        assert third.data_ptr()!=first.data_ptr() and third.dtype==torch.float32
        assert torch.count_nonzero(third._pcc_stress_storage[third.numel():])==0
    with pytest.raises(RuntimeError):
        with cache.on_stream(owner):raise RuntimeError('interrupted before the new values were ready')
    assert cache.storage is None and cache.key is None


def test_primitive_history_uses_material_signature_and_drops_failed_writes():
    q=torch.empty((5,9,13,31),dtype=torch.float64)
    cache=StressScratch()
    owner=(get_ident(),'device',7)
    with cache.on_stream(owner) as lease:
        f=lease.reserve_fields(q,(b'positive-zero','signature-a'),True)
        buf=f._pcc_primitive_storage
        assert f.shape==q.shape and buf.numel()-q.numel()==(q[0].numel()+31)//32+1
        assert torch.isnan(buf[q.numel():-1]).all() and buf[-1]==0
        buf[q.numel()]=.125
    with cache.on_stream(owner) as lease:
        assert lease.reserve_fields(q,(b'positive-zero','signature-a'),False).data_ptr()==buf.data_ptr()
        g=lease.reserve_fields(q,(b'negative-zero','signature-b'),False)
        assert torch.isnan(g._pcc_primitive_storage[q.numel():]).all() and f.data_ptr()!=g.data_ptr()
        assert cache.storage is None
    with pytest.raises(ValueError):
        with cache.on_stream(owner):
            raise ValueError('aborted stage')
    assert cache.fields_key is None and cache.fields_storage is None
