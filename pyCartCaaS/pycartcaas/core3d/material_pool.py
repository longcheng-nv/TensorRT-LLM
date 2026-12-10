"""Opt-in Hopper driver compression for local, private fluid material buffers."""
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import ctypes
import os
import threading

import torch


_POOLS = {}
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _library():
    name = os.environ.get('PCC_CUDA_MATERIAL_ALLOCATOR')
    if not name:
        from hashlib import sha256
        import fcntl
        import subprocess
        import tempfile
        source = Path(__file__).with_name('native') / 'material_vmm.cpp'
        toolkit = Path(os.getenv('CUDA_HOME', '/usr/local/cuda'))
        headers = toolkit / 'include'
        digest = sha256(source.read_bytes() + (headers/'cuda.h').read_bytes()).hexdigest()[:20]
        cache = Path(tempfile.gettempdir()) / f'pycart-material-{os.getuid()}'
        cache.mkdir(mode=0o700, exist_ok=True)
        name = cache / (digest+'.so')
        with (cache / (digest+'.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not name.exists():
                with tempfile.TemporaryDirectory(dir=cache) as temp:
                    built = Path(temp) / 'material.so'
                    subprocess.run(['c++', '-O2', '-std=c++17', '-fPIC', '-shared', f'-I{headers}',
                                    str(source), f'-L{toolkit}/lib64/stubs', '-lcuda', '-o', str(built)],
                                   check=True, capture_output=True)
                    built.replace(name)
    lib = ctypes.CDLL(str(Path(name).resolve()))
    lib.pcc_material_kind.argtypes = [ctypes.c_void_p]
    lib.pcc_material_kind.restype = ctypes.c_int
    lib.pcc_material_supported.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.pcc_material_supported.restype = ctypes.c_int
    lib.pcc_material_stat.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.pcc_material_stat.restype = ctypes.c_uint64
    return lib


def material_pool(tensor, mode):
    """On each device, cache each allocator and pool for as long as its tensors can live."""
    if mode not in ('plain', 'compressed') or not tensor.is_cuda or torch.cuda.is_current_stream_capturing():
        return nullcontext()
    device = tensor.device.index
    key = device, mode
    with _LOCK:
        if key not in _POOLS:
            lib = _library()
            pool = None
            if lib and lib.pcc_material_supported(device, int(mode == 'compressed')):
                allocator = torch.cuda.CUDAPluggableAllocator(lib._name, 'pcc_material_'+mode, 'pcc_material_free')
                pool = torch.cuda.MemPool(allocator.allocator())
            _POOLS[key] = pool
        pool = _POOLS[key]
    return torch.cuda.use_mem_pool(pool, device=device) if pool is not None else nullcontext()


def statistics():
    lib = _library()
    names = ('segments', 'reserved_bytes', 'driver_compressible_bytes', 'cuda_fallback_bytes')
    return {mode: dict(zip(names, (int(lib.pcc_material_stat(i, j)) for j in range(4))))
            for i, mode in enumerate(('plain', 'compressed'))} if lib else {}


def allocation_type(tensor):
    kinds = {-1: 'original', 0: 'cuda_fallback', 1: 'plain_vmm', 2: 'driver_compressible'}
    return kinds[_library().pcc_material_kind(tensor.data_ptr())]
