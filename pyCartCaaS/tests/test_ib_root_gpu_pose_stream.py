"""CPU fake-CuPy lifecycle checks; never import CuPy or initialize CUDA."""
import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace


def module():
    path = Path(__file__).parents[1] / 'pycartcaas/core3d/ib_root_gpu_graph.py'
    spec = importlib.util.spec_from_file_location('_fake_cupy_pose_stream', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class FakeCuPy:
    def __init__(self):
        self.created = []
        self.entered_devices = []
        self.local = threading.local()
        self.lock = threading.Lock()
        self.cuda = SimpleNamespace(Device=self.device, Stream=self.stream)

    def device(self, index):
        owner = self
        class Device:
            def __enter__(self):
                self.previous = getattr(owner.local, 'device', None)
                owner.local.device = index
                with owner.lock:
                    owner.entered_devices.append((threading.get_ident(), index))
            def __exit__(self, *exc):
                owner.local.device = self.previous
        return Device()

    def stream(self, *, non_blocking):
        assert non_blocking is True
        value = SimpleNamespace(device=self.local.device, thread=threading.get_ident(), non_blocking=non_blocking)
        with self.lock:
            self.created.append(value)
        return value


def test_eighty_poses_same_thread_device_make_one_nonblocking_stream():
    helper, cp = module(), FakeCuPy()
    streams = [helper._pose_stream(cp, 3) for _ in range(80)]
    assert all(value is streams[0] for value in streams)
    assert len(cp.created) == 1 and len(cp.entered_devices) == 1
    assert streams[0].device == 3 and streams[0].non_blocking


def test_different_devices_and_cupy_modules_cannot_share_streams():
    helper, first, second = module(), FakeCuPy(), FakeCuPy()
    a = helper._pose_stream(first, 0)
    b = helper._pose_stream(first, 1)
    c = helper._pose_stream(second, 0)
    assert a is not b and a is not c and b is not c
    assert helper._pose_stream(first, '0') is a  # device index normalization
    assert len(first.created) == 2 and len(second.created) == 1


def test_real_threads_isolate_cache_but_each_reuses_its_own_device_stream():
    helper, cp = module(), FakeCuPy()
    barrier = threading.Barrier(3)
    results, failures = {}, []
    def worker(number):
        try:
            stream = helper._pose_stream(cp, 2)
            barrier.wait(timeout=10)
            assert all(helper._pose_stream(cp, 2) is stream for _ in range(80))
            results[number] = stream
        except BaseException as error:
            failures.append(error)
    threads = [threading.Thread(target=worker, args=(number,)) for number in range(2)]
    for thread in threads: thread.start()
    main_stream = helper._pose_stream(cp, 2)
    barrier.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert not failures and set(results) == {0, 1}
    assert results[0] is not results[1] and main_stream is not results[0] and main_stream is not results[1]
    assert len(cp.created) == 3 and len({value.thread for value in cp.created}) == 3


def test_creation_restores_callers_device_and_cache_hits_do_not_enter_device():
    helper, cp = module(), FakeCuPy()
    cp.local.device = 7
    value = helper._pose_stream(cp, 4)
    assert cp.local.device == 7 and value.device == 4
    cp.local.device = 5
    assert helper._pose_stream(cp, 4) is value
    assert cp.local.device == 5 and len(cp.entered_devices) == 1


class PriorityFakeCuPy(FakeCuPy):
    def stream(self, *, non_blocking, priority=None):
        value = super().stream(non_blocking=non_blocking)
        value.priority = priority
        return value


def test_prio_option_creates_the_ib_streams_at_the_highest_priority(monkeypatch):
    helper = module()
    monkeypatch.setenv('PCC_IB_ROOT_FAST', 'iters=1,prio')
    cp = PriorityFakeCuPy()
    stream = helper._prio_pose_stream(cp, 0)
    assert stream.priority == -1024 and stream.non_blocking      # clamped by CUDA to the greatest priority
    assert helper._prio_pose_stream(cp, 0) is stream and helper._pose_stream(cp, 0) is not stream
    assert helper._pose_stream(cp, 0).priority is None           # the unchanged default stream
    assert helper.ib_side_stream(cp).priority == -1024


def test_default_ib_streams_keep_the_plain_constructor(monkeypatch):
    helper = module()
    monkeypatch.setenv('PCC_IB_ROOT_FAST', 'iters=1,predict')
    cp = PriorityFakeCuPy()
    assert helper._pose_stream(cp, 0).priority is None and helper.ib_side_stream(cp).priority is None
