"""Precompile selected FP64 divide-mode twins using an observed native direction ABI."""
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

_pending = {}
_events = []


def _freeze(value):
    return tuple(map(_freeze, value)) if isinstance(value, list) else value


@lru_cache(maxsize=8)
def _targets(path):
    try:
        data = json.loads(Path(path).read_text())
        if data.get("schema") == "pycartcaas-direction-divide-twins-v1":
            return frozenset(_freeze(s) for s in data["targets"])
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        pass
    return frozenset()


def _abi(args, scalars):
    tensors = getattr(args, "tensors", None)
    if tensors is None or not all(t.is_contiguous() for t in tensors):
        return None
    return tuple(t.dtype for t in tensors), tuple(type(v) for v in scalars)


def take(key, args, scalars, kernel_cache):
    prepared = _pending.pop(key, None)
    if prepared is not None:
        entry, abi, source_key, original = prepared
        if kernel_cache.get(source_key) is not original:
            _events.append(("native_cache_reset", repr(key), 0.0))
            return None
        if abi == _abi(args, scalars):
            _events.append(("used", repr(key), 0.0))
            return entry
        _events.append(("actual_abi_mismatch", repr(key), 0.0))
    return None


def prepare(path, key, args, scalars, stream, kernel_cache, make_launcher):
    """All static operands except divide selection must match the real, already checked ABI."""
    from . import cute_launch
    # Shared-stage and alternate ABIs can add fields to the ordinary key.
    # Their own explicit admission check continues to govern those calls.
    if len(key) != 4:
        return
    dev, flags, aligns, direct = key
    if key not in kernel_cache or direct not in (2,3) or len(flags)<40 or flags[34] or (flags[33],flags[35]) not in ((False,1),(True,4)):
        return
    fast = not flags[33]
    twin_flags = (*flags[:33], fast, False, 4 if fast else 1, *flags[36:])
    signature = (twin_flags, aligns, direct)
    twin = (dev,*signature)
    if twin in kernel_cache or twin in _pending or signature not in _targets(path):
        return
    abi = _abi(args, scalars)
    if abi is None:
        return
    started = perf_counter_ns()
    try:
        # The direction kernel accepts 19 flat pointers and runtime int geometry. Compile does
        # not launch a kernel, modify state, change fast-division policy, or inspect input values.
        entry = cute_launch.compile_launcher(make_launcher(twin_flags),args,aligns,scalars,stream,direct)
    except Exception as exc:
        _events.append(("compile_fallback", repr(twin), (perf_counter_ns()-started)*1e-6,str(exc)))
        return
    if type(entry) is cute_launch._FlatLaunch and entry.frame is not None:
        _pending[twin] = entry, abi, key, kernel_cache[key]
        _events.append(("prepared", repr(twin), (perf_counter_ns()-started)*1e-6))
    else:
        _events.append(("unverified_abi", repr(twin), (perf_counter_ns()-started)*1e-6))


def statistics():
    return list(_events)
