"""Frozen-oracle CPU parity and bounded pure-CPU execution contracts."""
from __future__ import annotations
import gc
import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
import weakref

import numpy as np
import pytest
from scipy import sparse

from pycartcaas.core3d.ib import DeltaOperators3D, build_delta_operators
from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
from pycartcaas.core3d.ib_geometry_prefetch import GeometryPrefetch, PoseInputs, prepare_pose


def canonical(matrix):
    value = matrix.tocsr(copy=True); value.sum_duplicates(); value.sort_indices()
    return value


def same_sparse(actual, expected):
    actual, expected = canonical(actual), canonical(expected)
    assert actual.shape == expected.shape
    for name in ('data', 'indices', 'indptr'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def axes():
    return tuple((np.arange(n) - (n-1)/2) * h for n, h in [(18, .1), (20, .1), (22, .1)])


def mesh():
    xx, yy = np.meshgrid(np.linspace(-.28, .28, 3), np.linspace(-.27, .27, 3))
    points = np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.size)]
    normals = np.tile([.1, -.2, 1.], (len(points), 1))
    return SimpleNamespace(vertex_quadrature=lambda: (points, normals, np.full(len(points), .07)), metadata={})


def state():
    xx, yy, zz = np.meshgrid(*axes(), indexing='ij')
    rho = (1 + .08*np.sin(xx+zz)).transpose(2, 1, 0)
    velocity = np.stack([(.12+.01*np.cos(yy)).transpose(2,1,0), (.03+.01*np.sin(zz)).transpose(2,1,0), (.08+.02*np.sin(xx)).transpose(2,1,0)])
    q = np.empty((5, *rho.shape)); q[0] = rho; q[1:4] = rho*velocity
    q[4] = 2 + .5*rho*np.sum(velocity**2, axis=0)
    return q


def test_transpose_cache_refuses_unsealed_or_replaced_source_and_mutable_manual_ops_stay_live():
    ops = build_delta_operators(mesh().vertex_quadrature()[0], axes(), np.full(9, .07))
    transpose = ops.interpolation_transpose
    with pytest.raises(ValueError): transpose.data[0] = 0
    transpose.data.flags.writeable = True
    with pytest.raises(RuntimeError, match='transpose.*unsealed'): _ = ops.interpolation_transpose
    transpose.data.flags.writeable = False
    with pytest.raises(ValueError): ops.interpolation.data[0] = 0
    ops.interpolation.data.flags.writeable = True
    with pytest.raises(RuntimeError, match='unsealed'): _ = ops.interpolation_transpose
    ops.interpolation.data.flags.writeable = False
    ops.interpolation = ops.interpolation.copy()
    with pytest.raises(RuntimeError, match='replaced'): _ = ops.interpolation_transpose
    mutable = DeltaOperators3D(sparse.eye(2, format='csr'), sparse.eye(2, format='csr'), np.arange(2), np.zeros((2,3)), 1., np.ones(2), (1,1,2))
    mutable.interpolation.data *= 2
    np.testing.assert_array_equal(mutable.interpolation_transpose.toarray(), np.eye(2)*2)
    mutable.interpolation.data *= 3
    np.testing.assert_array_equal(mutable.interpolation_transpose.toarray(), np.eye(2)*6)


def test_eight_slab_binary_search_positions_match_original_full_scans():
    points, normals, areas = mesh().vertex_quadrature(); normals = normals/np.linalg.norm(normals,axis=1)[:,None]
    limits = np.linspace(0,22,9,dtype=int); ranges = tuple(zip(limits[:-1],limits[1:]))
    for rank,(start,stop) in enumerate(ranges):
        inputs = PoseInputs(points,normals,areas,axes(),np.zeros(3),np.array([.1,.2,.3]),np.zeros(3),3,(),ranges,rank,int(start),(int(stop-start),20,18))
        pose = prepare_pose(inputs,.03); operators = pose['operators']; plane = 20*18
        for actual,(a,b) in zip(pose['_rank_positions'],ranges):
            expected = np.flatnonzero((operators.active_indices>=a*plane)&(operators.active_indices<b*plane))
            np.testing.assert_array_equal(actual,expected)
        same_sparse(pose['local_interpolation'],operators.interpolation[:,pose['_rank_positions'][rank]])


def test_prefetch_worker_is_CPU_only_commit_counts_main_thread_and_failure_stays_collective(monkeypatch):
    import torch
    actual = DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22, geometry_prefetch=True)
    actual.moving = True
    for name in ('empty', 'tensor', 'as_tensor'):
        original = getattr(torch, name)
        def guard(*args, _original=original, **kwargs):
            assert not threading.current_thread().name.startswith('ib-geometry')
            return _original(*args, **kwargs)
        monkeypatch.setattr(torch, name, guard)
    def bad(inputs, time):
        assert threading.current_thread().name.startswith('ib-geometry')
        raise ValueError('injected pure CPU geometry failure')
    actual._geometry_prefetch.builder = bad
    actual.prepare_step(0., .04)
    assert actual.operator_builds == 1
    q = state(); before = q.copy()
    with pytest.raises(RuntimeError, match='geometry update.*injected pure CPU geometry failure'): actual.apply(q, .04, .04)
    np.testing.assert_array_equal(q, before)
    assert actual.operator_builds == 1 and actual._operator_time == 0.
    actual.close(); actual.close()
    assert actual.prefetch_stats['closed']
    with pytest.raises(RuntimeError, match='closed'): actual.prepare_step(0., .04)
    with pytest.raises(RuntimeError, match='closed'): actual.apply(q, .04, 0.)


def test_normal_prefetch_does_not_construct_Gram_or_call_Torch_from_worker(monkeypatch):
    import torch
    original_gram = DeltaOperators3D.gram.fget
    def gram(ops):
        assert threading.current_thread() is threading.main_thread()
        return original_gram(ops)
    monkeypatch.setattr(DeltaOperators3D, 'gram', property(gram))
    for name in ('empty', 'tensor', 'as_tensor'):
        original = getattr(torch, name)
        def guard(*args, _original=original, **kwargs):
            assert not threading.current_thread().name.startswith('ib-geometry')
            return _original(*args, **kwargs)
        monkeypatch.setattr(torch, name, guard)
    actual = DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22, geometry_prefetch=True, omega=(0.,0.,.2))
    try:
        actual.prepare_step(0., .04)
        for future in list(actual._geometry_prefetch._futures.values()): future.result(timeout=10)
        assert actual.operator_builds == 1
        actual.apply(state(), .04, .04)
        assert actual.operator_builds == 2
    finally: actual.close()


def test_replaced_prefetch_input_is_rejected_at_original_apply_geometry_phase():
    actual = DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22, geometry_prefetch=True, omega=(0.,0.,.2))
    actual.omega = np.array([0.,0.,.3])
    actual.prepare_step(0., .04)  # No rank-local early exception before the fluid RHS.
    q = state(); before = q.copy()
    with pytest.raises(RuntimeError, match='geometry update.*replaced or unsealed'): actual.apply(q, .04, 0.)
    np.testing.assert_array_equal(q, before)
    assert actual.operator_builds == 1
    actual.close()


def test_two_pending_bound_repeated_prepare_rollback_and_weakref_lifecycle():
    release, started = threading.Event(), threading.Event()
    def build(inputs, time):
        if time == 1.:
            started.set(); assert release.wait(5)
            raise ValueError('obsolete cancelled step pose')
        return time
    queue = GeometryPrefetch(None, build)
    queue.prepare((1., .5)); assert started.wait(5)
    for time in range(2, 12):
        queue.prepare((float(time), time-.5)); assert len(queue.pending_times) <= 2
    release.set()
    assert queue.take(11.) == 11. and queue.take(10.5) == 10.5
    queue.close(); queue.close(); assert queue.closed
    actual = DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22, geometry_prefetch=True, omega=(0.,0.,.2))
    manager = actual._geometry_prefetch; weak = weakref.ref(actual)
    actual.prepare_step(0., .02); del actual; gc.collect()
    assert weak() is None and manager.closed


def test_prefetch_copies_and_seals_inputs_and_lazy_default_has_no_worker():
    xyz = axes(); original = xyz[0].copy()
    actual = DistributedImmersedBoundary3D(mesh(), xyz, owned_z_start=0, owned_z_stop=22, geometry_prefetch=True)
    xyz[0][:] += 10
    np.testing.assert_array_equal(actual.axes[0], original)
    assert not actual.prefetch_stats['worker_started']
    with pytest.raises(ValueError): actual.reference_points[0] = 0
    actual.prepare_step(0., .01)  # Static body requires no worker.
    assert not actual.prefetch_stats['worker_started']
    actual.close()
    disabled = DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22)
    disabled.prepare_step(0., .01); assert disabled._geometry_prefetch is None
    disabled.close()


class FakeDist:
    ReduceOp = SimpleNamespace(MIN='min')
    def __init__(self, torch, remote_error=None): self.torch, self.remote_error, self.calls = torch, remote_error, []
    def all_reduce(self, tensor, op, group):
        self.calls.append(('reduce', tensor.data_ptr(), int(tensor.item())))
        if self.remote_error is not None: tensor.fill_(1)
    def broadcast(self, tensor, src, group):
        self.calls.append(('broadcast', tensor.data_ptr(), tensor.dtype, src))
        if src == 1 and self.remote_error is not None:
            payload = self.remote_error.encode()
            if tensor.dtype == self.torch.int64: tensor.fill_(len(payload))
            else: tensor.numpy()[:] = np.frombuffer(payload, dtype=np.uint8)
    def all_gather(self, outputs, stage, group):
        self.calls.append(('all_gather', stage.data_ptr()))
        for output in outputs: output.copy_(stage)
        if getattr(self, 'mismatch', False): outputs[-1][1] += .001


def control_object(remote_error=None):
    import torch
    value = DistributedImmersedBoundary3D.__new__(DistributedImmersedBoundary3D)
    value._torch = torch; value._dist = FakeDist(torch, remote_error)
    value.rank, value.root, value.world_size, value._distributed, value.process_group = 0, 0, 2, True, None
    value._comm_device = torch.device('cpu')
    value._error_control = torch.empty(1, dtype=torch.int64); value._text_length = torch.empty(1, dtype=torch.int64)
    value._text_bytes = torch.empty(0, dtype=torch.uint8); value._text_host = None
    return value


def test_control_success_reuses_buffers_and_nonroot_UTF8_error_keeps_collective_order(monkeypatch):
    import torch
    value = control_object()
    def forbidden(*args, **kwargs): raise AssertionError('Control path must not build a temporary host tensor')
    monkeypatch.setattr(torch, 'tensor', forbidden)
    for _ in range(4): value._sync_error('', 'success'); assert value._broadcast_text('', 0) == ''
    reduction_ptrs = {r[1] for r in value._dist.calls if r[0]=='reduce'}
    length_ptrs = {r[1] for r in value._dist.calls if r[0]=='broadcast'}
    assert len(reduction_ptrs) == len(length_ptrs) == 1
    text = 'root diagnostic café 和错误'
    assert value._broadcast_text(text, 0) == text
    data_pointer = value._text_bytes.data_ptr()
    assert value._broadcast_text('short', 0) == 'short' and value._text_bytes.data_ptr() == data_pointer
    remote = control_object('nonroot Ω 几何 failure')
    with pytest.raises(RuntimeError, match='rank 1: nonroot Ω 几何 failure'): remote._sync_error('', 'predictor validation')
    assert [r[0] for r in remote._dist.calls] == ['reduce','broadcast','broadcast']
    assert remote._dist.calls[-1][-1] == 1


def test_stage_control_scratch_reused_and_mismatch_rejected_before_state_update(monkeypatch):
    import torch
    actual = DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22)
    actual._dist = FakeDist(torch); actual._distributed = True; actual.world_size = 2
    actual._stage_receives = [torch.empty_like(actual._stage_control) for _ in range(2)]
    pointers = [actual._stage_control.data_ptr(), *(x.data_ptr() for x in actual._stage_receives)]
    def forbidden(*args, **kwargs): raise AssertionError('Control path must not build a temporary host tensor')
    monkeypatch.setattr(torch, 'tensor', forbidden)
    for _ in range(3): actual.apply(state(), .01, 0.)
    assert pointers == [actual._stage_control.data_ptr(), *(x.data_ptr() for x in actual._stage_receives)]
    actual._dist.mismatch = True
    q = state(); before = q.copy()
    with pytest.raises(RuntimeError, match='dt/time'): actual.apply(q, .01, 0.)
    np.testing.assert_array_equal(q, before)
    actual.close()


@pytest.mark.parametrize('value', [1, None, 'true'])
def test_opt_in_coalesced_blocks_rejects_non_bool_or_unsupported_execution(value):
    with pytest.raises(RuntimeError, match='root_gpu_coalesced_blocks'):
        DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22, root_gpu_coalesced_blocks=value)
    with pytest.raises(RuntimeError, match='root_gpu_coalesced_blocks'):
        DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22, root_gpu_coalesced_blocks=True)


@pytest.mark.parametrize('ns_flag', [0, 1])
def test_root_helper_receives_shared_NS_matrix_and_only_explicit_execution_flags(monkeypatch, ns_flag):
    from pycartcaas.core3d import ib_root_gpu
    calls = []
    class Helper:
        preconditioner_setups = 1
        factorizations = 0
        def __init__(self, *args, **kwargs): calls.append(kwargs)
        def solve(self, rhs, rho): return np.zeros_like(rhs), 0., 0
    monkeypatch.setattr(ib_root_gpu, 'RootGPUInfluenceSolve', Helper)
    actual = DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22,
        ns_flag=ns_flag, linear_solver='root_gpu', solve_device='cuda:0', root_gpu_dense_limit=0,
        root_gpu_graph_batch_size=8 if ns_flag else 0, root_gpu_coalesced_blocks=bool(ns_flag))
    try:
        rhs = np.zeros((9, 3)) if ns_flag else np.zeros(9)
        actual._solve_exact(rhs, np.ones(len(actual.operators.active_indices)))
        actual._solve_exact(rhs, np.ones(len(actual.operators.active_indices)))
        assert len(calls) == 1
        assert calls[0]['coalesced_blocks'] is bool(ns_flag)
        assert calls[0]['geometry_matrix'] is (actual.matrix if ns_flag else None)
        assert calls[0]['graph_batch_size'] == (8 if ns_flag else 0)
    finally: actual.close()


def test_large_root_budget_rejected_before_host_Gram_or_device_helper(monkeypatch):
    def forbidden(ops): raise AssertionError('An impossible block budget must precede host Gram construction')
    monkeypatch.setattr(DeltaOperators3D, 'gram', property(forbidden))
    with pytest.raises(RuntimeError, match='block factors|block.*bytes'):
        DistributedImmersedBoundary3D(mesh(), axes(), owned_z_start=0, owned_z_stop=22,
            linear_solver='root_gpu', solve_device='cuda:0', root_gpu_dense_limit=0,
            root_gpu_max_block_bytes=1, root_gpu_graph_batch_size=8, root_gpu_coalesced_blocks=True)
