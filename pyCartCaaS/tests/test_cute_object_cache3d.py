"""Check the opt-in native cache filesystem contract without requiring a GPU."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pycartcaas.core3d import cute_object_cache as cache


class Object:
    def dump_to_object(self, symbol):
        return b'\x7fELF' + symbol.encode()


def use(path, build):
    return cache.get_or_compile(str(path), (), (), (), (), 2, build)


@pytest.fixture
def loader(monkeypatch):
    runtime = pytest.importorskip('cutlass.cute.runtime')
    monkeypatch.setattr(cache, 'identity', lambda *args: 'c' * 64)
    entry = object()
    def load(name):
        assert Path(name).read_bytes() == Object().dump_to_object('pcc_direction')
        return SimpleNamespace(pcc_direction=entry)
    monkeypatch.setattr(runtime, 'load_module', load)
    return entry


def test_concurrent_first_use_and_corruption_recovery(tmp_path, loader):
    built = []
    def build():
        built.append(1)
        return Object()
    with ThreadPoolExecutor(max_workers=6) as workers:
        results = list(workers.map(lambda _: use(tmp_path, build), range(12)))
    assert len(built) == 1
    assert sum(value is loader for value in results) == 11
    path, = tmp_path.rglob('direction.o')
    path.write_bytes(b'interrupted transfer')
    assert isinstance(use(tmp_path, build), Object)
    assert len(built) == 2
    assert use(tmp_path, build) is loader
    meta = json.loads(path.with_name('manifest.json').read_text())
    assert meta['sha256'] == sha256(path.read_bytes()).hexdigest()


def test_unwritable_and_compiler_error(tmp_path, loader):
    unavailable = tmp_path / 'ordinary-file'
    unavailable.write_text('cache fallback')
    assert isinstance(use(unavailable, Object), Object)
    def fail():
        raise ValueError('native compiler rejected the source')
    with pytest.raises(ValueError, match='native compiler rejected'):
        use(tmp_path, fail)
    assert isinstance(use(tmp_path, Object), Object)


def test_identity_includes_exact_words():
    assert cache._encode(+0.0) != cache._encode(-0.0)
    assert cache._encode((1, 2)) != cache._encode([1, 2])
    assert cache._encode(b'1') != cache._encode('1')
    with pytest.raises(TypeError):
        cache._encode(object())


def test_rejects_different_launch_or_compiler_contract(monkeypatch):
    import torch
    monkeypatch.setattr(cache, '_toolchain', lambda: {'driver': 'example'})
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda device: SimpleNamespace(name='H200', major=9, minor=0))
    tensor = torch.zeros(8, dtype=torch.float64)
    def key(args=(tensor,), flags=(True,), scalars=(1,), alignment=(16,), direct=2):
        return cache.identity(flags, args, alignment, scalars, direct)
    original = key()
    assert original != key(args=(tensor.reshape(2, 4),))
    assert original != key(args=(tensor.float(),))
    assert original != key(flags=(False,))
    assert original != key(scalars=(2,))
    assert original != key(alignment=(8,))
    assert original != key(direct=3)
    monkeypatch.setenv('PCC_CUTE_OBJECT_CACHE', '/example')
    assert original == key()
    monkeypatch.setenv('PCC_CUTE_ENERGY_TILE', 'test-schedule')
    assert original != key()


def test_cpu_codegen_target_separates_incompatible_x86_wrappers():
    def info(cpu, flags, model='1'):
        return f'processor: {cpu}\nvendor_id: AuthenticAMD\ncpu family: 25\nmodel: {model}\nstepping: 1\nflags: {flags}'
    zen3 = info(0, 'sse2 avx avx2')
    zen4 = info(1, 'avx2 avx sse2 avx512f', model='17')
    cpus = zen3 + '\n\n' + zen4
    assert cache._host_target('x86_64', cpus, {0}) != cache._host_target('x86_64', cpus, {1})
    equal_cpu = info(3, 'avx2 sse2 avx')
    assert cache._host_target('x86_64', zen3, {0}) == cache._host_target('x86_64', equal_cpu, {3})
    with pytest.raises(ValueError, match='Heterogeneous'):
        cache._host_target('x86_64', cpus, {0, 1})
    with pytest.raises(ValueError, match='Missing'):
        cache._host_target('x86_64', cpus, {0, 2})


def test_cpu_codegen_target_requires_arm_features_and_core_id():
    arm = ('processor: 0\nFeatures: fp asimd sve\nCPU implementer: 0x41\nCPU architecture: 8\n'
           'CPU variant: 0x0\nCPU part: 0xd4f\nCPU revision: 1')
    assert 'sve' in cache._host_target('aarch64', arm, {0})['features']
    with pytest.raises(ValueError, match='Incomplete'):
        cache._host_target('aarch64', arm.replace('CPU part:', 'missing:'), {0})
