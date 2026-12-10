"""Validate Cartesian WMLES axes and retain their read-only device copies per worker."""
from threading import local

import numpy as np


def axis_metadata(axes, spacing):
    regular = 0
    for dim, (axis, h) in enumerate(zip(axes, spacing)):
        if np.ndim(axis) != 1 or not 6 <= len(axis) <= np.iinfo(np.int32).max:
            raise ValueError("Wall interpolation requires one-dimensional axes with at least six cells")
        steps = np.diff(axis)
        if not np.all(np.isfinite(steps) & (steps > 0)) or not np.isfinite(h) or h <= 0:
            raise ValueError("Wall interpolation requires increasing finite axes and positive spacing")
        if np.allclose(steps, steps[0], rtol=1e-10, atol=1e-13) and np.isclose(
            h, steps[0], rtol=1e-10, atol=1e-13
        ):
            regular |= 1 << dim
    return tuple(len(axis) for axis in axes), regular


_worker = local()


def device_axes(cp, axes, spacing):
    """Reuse coordinates only when all input axis bytes and spacings still agree."""
    host = tuple(np.ascontiguousarray(a) for a in axes)
    widths = tuple(spacing)
    device = cp.cuda.Device().id
    record = getattr(_worker, "record", None)
    if record is not None:
        previous_device, previous_widths, originals, result, ready = record
        if (
            device == previous_device and widths == previous_widths
            and len(host) == len(originals)
            and all(a.shape == b.shape and a.dtype == b.dtype and not a.dtype.hasobject
                    and np.array_equal(a.view(np.uint8), b.view(np.uint8)) for a, b in zip(host, originals))
        ):
            cp.cuda.get_current_stream().wait_event(ready)
            return result

    shape, regular = axis_metadata(axes, spacing)
    originals = tuple(np.array(a, copy=True, order="C") for a in host)
    uploaded = tuple(cp.asarray(a, dtype=cp.float64, order="C") for a in originals)
    ready = cp.cuda.Event(disable_timing=True)
    ready.record()
    result = shape, regular, uploaded
    _worker.record = device, widths, originals, result, ready
    return result
