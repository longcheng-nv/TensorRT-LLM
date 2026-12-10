from types import SimpleNamespace

import numpy as np
import pytest

from pycartcaas.core3d import wall_axis_geometry as geo


def test_axes_cache_respects_mutation_device_and_stream(monkeypatch):
    markers = []
    stream = SimpleNamespace(wait_event=lambda e: markers.append(("wait", e)))
    class Event:
        def __init__(self, **kw):
            pass

        def record(self):
            markers.append(("upload", self))

    device = SimpleNamespace(id=0)
    cp = SimpleNamespace(float64=np.float64, asarray=np.asarray,
                         cuda=SimpleNamespace(Device=lambda: device, Event=Event, get_current_stream=lambda: stream))
    monkeypatch.delattr(geo._worker, "record", raising=False)
    axes = [np.arange(8, dtype=np.float64) for _ in range(3)]
    h = (1., 1., 1.)
    initial = geo.device_axes(cp, axes, h)
    assert initial[:2] == ((8, 8, 8), 7)
    assert geo.device_axes(cp, axes, h) is initial
    assert markers[0][0] == "upload" and markers[1] == ("wait", markers[0][1])
    axes[0][0] = -0.
    signed = geo.device_axes(cp, axes, h)
    assert signed is not initial and np.signbit(signed[2][0][0]) and not np.signbit(initial[2][0][0])
    axes[2][-1] += .25
    changed = geo.device_axes(cp, axes, h)
    assert changed[1] == 3 and changed[2][2][-1] == 7.25 and signed[2][2][-1] == 7.
    assert geo.device_axes(cp, axes, (.5, 1., 1.))[1] == 2
    device.id = 1
    assert geo.device_axes(cp, axes, h) is not changed
    axes[1][3] = axes[1][2]
    with pytest.raises(ValueError):
        geo.device_axes(cp, axes, h)
