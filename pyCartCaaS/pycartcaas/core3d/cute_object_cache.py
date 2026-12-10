"""Optional on-disk reuse of CuTe's exported, version-checked directional RHS executables."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import struct
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter


_counts = Counter()
_lock = Lock()
_symbol = 'pcc_direction'


def statistics():
    with _lock:
        return dict(_counts)


def _add(key, value=1):
    with _lock:
        _counts[key] += value


def _encode(x):
    if x is None or type(x) in (bool, str, int):
        return x
    if type(x) is float:
        return ['double', struct.pack('!d', x).hex()]
    if type(x) is bytes:
        return ['bytes', x.hex()]
    if type(x) in (tuple, list):
        return [type(x).__name__, [_encode(i) for i in x]]
    import torch
    if isinstance(x,torch.dtype):
        return ['torch.dtype',str(x)]
    raise TypeError(f'Unrecognized CuTe specialization value {type(x).__name__}')


def _json(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':')).encode()


def _host_target(machine, cpuinfo, affinity):
    """Identify the native LLVM host used by CuTe's executable CUDA launch wrapper."""
    if machine in ('x86_64', 'amd64'):
        identity_fields = ('vendor_id', 'cpu family', 'model', 'stepping')
        feature_key = 'flags'
    elif machine in ('aarch64', 'arm64'):
        identity_fields = ('CPU implementer', 'CPU architecture', 'CPU variant', 'CPU part', 'CPU revision')
        feature_key = 'Features'
    else:
        raise ValueError('Unknown CPU target for native CuTe object reuse')
    target = None
    covered = set()
    for block in cpuinfo.split('\n\n'):
        info = {name.strip(): value.strip() for line in block.splitlines() if ':' in line
                for name, value in [line.split(':', 1)]}
        processor = info.get('processor', '')
        if not processor.isdigit() or int(processor) not in affinity:
            continue
        if not info.get(feature_key) or any(not info.get(key) for key in identity_fields):
            raise ValueError('Incomplete native CPU target information')
        current = {key: info[key] for key in identity_fields}
        current['features'] = sorted(set(info[feature_key].split()))
        if target is not None and target != current:
            raise ValueError('Heterogeneous native CPU targets within process affinity')
        target = current
        covered.add(int(processor))
    if not covered or covered != set(affinity):
        raise ValueError('Missing native CPU target for this process')
    return target


@lru_cache(maxsize=1)
def _toolchain():
    import cutlass
    import torch
    from cuda.bindings import driver
    tree = sha256()
    roots = (Path(__file__).parent, Path(__file__).parent.parent / 'core2d', Path(cutlass.__file__).parent)
    for index, root in enumerate(roots):
        for file in sorted(root.rglob('*.py')):
            tree.update(_json([index, str(file.relative_to(root)), sha256(file.read_bytes()).hexdigest()]))
    from cutlass.runtime import find_runtime_libraries
    libraries={}
    for raw in find_runtime_libraries(enable_tvm_ffi=False):
        path=Path(raw)
        libraries[path.name]=sha256(path.read_bytes()).hexdigest()
    packages = {}
    for name in ('nvidia-cutlass-dsl', 'nvidia-cutlass-dsl-libs-base', 'nvidia-cutlass-dsl-libs-cu12',
                 'nvidia-cutlass-dsl-libs-cu13', 'cuda-bindings', 'cuda-python', 'torch'):
        try:
            package = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        record = package.read_text('RECORD') or ''
        packages[name] = [package.version, sha256(record.encode()).hexdigest()]
    status, version = driver.cuDriverGetVersion()
    if int(status):
        raise RuntimeError(f'cuDriverGetVersion returned {status}')
    driver_file = Path('/proc/driver/nvidia/version')
    machine = platform.machine().lower()
    target = _host_target(machine, Path('/proc/cpuinfo').read_text(), os.sched_getaffinity(0))
    return dict(schema=2, source=tree.hexdigest(), packages=packages, runtime_libraries=libraries, cuda_runtime=torch.version.cuda,
                cuda_driver=version, kernel_driver=driver_file.read_text() if driver_file.is_file() else '',
                python=sys.implementation.cache_tag, os=platform.system(), machine=machine, host_target=target,
                pointer_bytes=struct.calcsize('P'), byteorder=sys.byteorder)


def identity(flags, tensors, aligns, scalars, direct, abi=None):
    import torch
    gpu = torch.cuda.get_device_properties(tensors[0].device)
    # Preserve every static tensor extent, scalar word, compiler setting and native argument position.
    environment = {k: v for k, v in os.environ.items() if
                   k.startswith(('PCC_CUTE_', 'PCC_PREPARE_', 'CUTE_DSL_')) and
                   k not in ('PCC_CUTE_OBJECT_CACHE', 'PCC_CUTE_OBJECT_CACHE_SCOPE', 'CUTE_DSL_CACHE_DIR')}
    parts = dict(toolchain=_toolchain(), gpu=[gpu.name, gpu.major, gpu.minor],
                 specialization=_encode(flags), input=[(str(t.dtype), list(t.shape), list(t.stride()), a)
                                                       for t, a in zip(tensors, aligns)],
                 scalars=_encode(tuple(scalars)), direct=direct, environment=environment)
    if abi is not None:
        parts['input']=abi
        parts['scalars']='canonical-exemplars'
    return sha256(_json(parts)).hexdigest()


def _load(directory, key):
    from cutlass.cute.runtime import load_module
    meta = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'direction.o'
    if meta.get('identity') != key or sha256(path.read_bytes()).hexdigest() != meta.get('sha256'):
        raise ValueError('CuTe object digest mismatch')
    # The CuTe runtime additionally decodes the native ABI and checks its binary-format version.
    return getattr(load_module(str(path)), _symbol)


def _try_load(directory, key):
    if not directory.is_dir():
        return None
    started = perf_counter()
    try:
        compiled = _load(directory, key)
    except Exception:
        _add('load_rejections')
        return None
    _add('hits')
    _add('load_seconds', perf_counter()-started)
    return compiled


def _publish(directory, key, compiled):
    binary = compiled.dump_to_object(_symbol)
    if not binary.startswith(b'\x7fELF'):
        raise ValueError('Unexpected CuTe native object format')
    manifest = _json(dict(identity=key, sha256=sha256(binary).hexdigest(), bytes=len(binary)))
    with TemporaryDirectory(prefix='.pcc-build-', dir=directory.parent) as temporary:
        tmp = Path(temporary)
        (tmp / 'direction.o').write_bytes(binary)
        (tmp / 'manifest.json').write_bytes(manifest)
        directory.mkdir(exist_ok=True)
        # Publish metadata last. Concurrent readers validate both the identity and actual bytes.
        os.replace(tmp / 'direction.o', directory / 'direction.o')
        os.replace(tmp / 'manifest.json', directory / 'manifest.json')
    _add('objects_written')
    _add('bytes_written', len(binary))


def get_or_compile(path, flags, tensors, aligns, scalars, direct, build, abi=None):
    import fcntl
    try:
        key = identity(flags, tensors, aligns, scalars, direct, abi=abi) if abi is not None else identity(flags, tensors, aligns, scalars, direct)
        shard = Path(path) / key[:2]
        directory = shard / key
        cached = _try_load(directory, key)
        if cached is not None:
            return cached
        shard.mkdir(parents=True, exist_ok=True)
        guard = (shard / (key + '.lock')).open('a+b')
        try:
            fcntl.flock(guard, fcntl.LOCK_EX)
        except BaseException:
            guard.close()
            raise
    except Exception:
        _add('unavailable')
        return build()
    with guard:
        cached = _try_load(directory, key)
        if cached is not None:
            return cached
        _add('misses')
        started = perf_counter()
        compiled = build()
        _add('compile_seconds', perf_counter()-started)
        started = perf_counter()
        try:
            _publish(directory, key, compiled)
        except Exception:
            _add('export_rejections')
        _add('export_seconds', perf_counter()-started)
        return compiled
