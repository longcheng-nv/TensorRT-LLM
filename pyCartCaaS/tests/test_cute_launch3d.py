"""A direct CuTe launch uses fresh typed parameters and accepts only the verified flat ABI."""
import ctypes
import torch
from pycartcaas.core3d.cute_launch import _FlatLaunch


class _StaticArgument:
    dynamic_shapes_mask = (0,)
    dynamic_strides_mask = (0,)


class _CapturingEntry:
    types = (ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_void_p)

    def __init__(self, tensor):
        self.tensor = tensor
        self.observed = []

    def generate_execution_args(self, wrapped, count, scale, stream):
        values = [t(v) for t, v in zip(self.types, (self.tensor.data_ptr(), count, scale, stream))]
        return [ctypes.addressof(v) for v in values], values

    def run_compiled_program(self, addresses):
        self.observed.append(tuple(t.from_address(a).value for t,a in zip(self.types, addresses)))


def test_flat_launch_refreshes_tensor_scalar_and_stream_arguments():
    a, b = torch.empty(3), torch.empty(8)
    entry = _CapturingEntry(a)
    runner = _FlatLaunch(entry, [_StaticArgument()], (a,), (-11, -2.5), 15)
    assert runner.frame is not None
    runner.invoke((a,), (-21, 1.25), 27)
    runner.invoke((b,), (33, 0.25), 0)
    assert entry.observed == [(a.data_ptr(), -21, 1.25, 27), (b.data_ptr(), 33, .25, None)]


def test_dynamic_or_changed_abi_cannot_use_packed_launch():
    t = torch.empty(5)
    entry = _CapturingEntry(torch.empty(9))
    assert _FlatLaunch(entry, [_StaticArgument()], (t,), (1, 2.), 0).frame is None
    dynamic = _StaticArgument()
    dynamic.dynamic_shapes_mask = (1,)
    assert _FlatLaunch(_CapturingEntry(t), [dynamic], (t,), (1, 2.), 0).frame is None


def test_persistent_frames_are_thread_local_and_refresh_all_arguments(monkeypatch):
    import concurrent.futures
    import threading
    from pycartcaas.core3d import cute_launch
    a,b = torch.empty(4),torch.empty(3)
    entry = _CapturingEntry(a)
    runner = _FlatLaunch(entry,[_StaticArgument()],(a,),(-11,-2.5),15,persistent=True)
    barrier = threading.Barrier(2)

    def artificial_executor(_entry,frame_type,offsets,tensor):
        frame = frame_type()
        class CapturingExecutor:
            def run_compiled_program(self, _):
                barrier.wait(timeout=5)
                addresses = [ctypes.addressof(frame)+offset for offset in offsets]
                return _entry.run_compiled_program(addresses)
        return cute_launch._PersistentFrame(CapturingExecutor(),frame)
    monkeypatch.setattr(cute_launch._PersistentFrame,"create",staticmethod(artificial_executor))
    monkeypatch.setattr(torch.cuda,"is_current_stream_capturing",lambda:False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        calls = (pool.submit(runner.invoke,(a,),(-21,1.25),27),
                 pool.submit(runner.invoke,(b,),(33,.25),0))
        for call in calls:
            call.result(timeout=10)
    assert set(entry.observed) == {(a.data_ptr(),-21,1.25,27),(b.data_ptr(),33,.25,None)}
