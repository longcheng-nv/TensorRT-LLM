"""DeviceCSR row products equal SciPy CSR products bit for bit (CUDA + CuPy required)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('CUDA device required', allow_module_level=True)
except Exception:
    pytest.skip('CUDA device required', allow_module_level=True)

from pycartcaas.core3d.ib import build_delta_operators  # noqa: E402
from pycartcaas.core3d.ib_gpu_kernels import DeviceCSR  # noqa: E402


def test_device_wall_weights_keep_support_across_slab_seam():
    from pycartcaas.core3d.ib_axis_device import wall_axis_part
    from pycartcaas.core3d.ib_pose_gpu import axis_part
    from pycartcaas.core3d.ib_stencil_gpu import compact_stencil

    uniform = np.arange(-10, 11, dtype=float)/8
    stretched = np.r_[-2., uniform, 2.]
    axes, spacing = (uniform, stretched, stretched), (1/8,)*3
    points = np.random.default_rng(88).uniform(-.4, .4, (142, 3))
    points[:3] = [[0., 0., 0.], [.0625, .0625, .0625], [-.125, -.125, -.125]]
    ref = axis_part(points, axes, np.ones(len(points)), 3, local_spacing=spacing)
    actual = wall_axis_part(cp, points, axes, spacing)
    assert actual['bounds'] == ref['bounds']
    for slab in (None, (0, 11), (11, 23), (0, 2)):
        expected, expected_ids = compact_stencil(cp, ref, slab)
        matrix, ids = compact_stencil(cp, actual, slab)
        for before, after in ((expected_ids, ids), (expected.indptr, matrix.indptr), (expected.indices, matrix.indices)):
            np.testing.assert_array_equal(before.get(), after.get())
        np.testing.assert_allclose(matrix.data.get(), expected.data.get(), atol=3e-16, rtol=2e-15)
    for invalid in ([0., 1.21, 0.], [0., np.nan, 0.], [9., 0., 0.]):
        with pytest.raises(ValueError, match='uniform plateau'):
            wall_axis_part(cp, [invalid], axes, spacing)


def _delta_operators(seed=0, markers=700):
    rng = np.random.default_rng(seed)
    axes = tuple(np.linspace(-1, 1, 41) for _ in range(3))
    points = rng.uniform(-.6, .6, size=(markers, 3))
    return build_delta_operators(points, axes, np.full(markers, 1e-3), distribution_flag=3)


@pytest.mark.parametrize('columns', [1, 3, 4])
def test_interpolation_and_transpose_products_are_bitwise_scipy(columns):
    ops = _delta_operators()
    rng = np.random.default_rng(1)
    for matrix in (ops.interpolation, ops.interpolation_transpose):
        shape = (matrix.shape[1],) if columns == 1 else (matrix.shape[1], columns)
        x = rng.standard_normal(shape) * np.exp(rng.uniform(-30, 30, shape))
        expected = matrix @ x
        device = DeviceCSR.from_scipy(cp, matrix)
        got = cp.asnumpy(device.apply(cp.asarray(x)))
        assert got.shape == expected.shape
        assert np.array_equal(got, expected), float(np.max(np.abs(got - expected)))


def test_borrowed_cupy_csr_and_transpose_keep_entry_order():
    import cupyx.scipy.sparse as cs
    ops = _delta_operators(seed=2, markers=900)
    I = cs.csr_matrix(ops.interpolation)
    IT = I.T.tocsr()
    x = np.random.default_rng(3).standard_normal((ops.interpolation.shape[0], 3))
    expected = ops.interpolation_transpose @ x
    got = cp.asnumpy(DeviceCSR.from_cupy(cp, IT).apply(cp.asarray(x)))
    assert np.array_equal(got, expected)
    # local transpose of a contiguous column range = the same rows of the full transpose
    first, last = 100, ops.interpolation.shape[1] - 50
    local = ops.interpolation[:, np.arange(first, last)].tocsr().T.tocsr()
    got_local = cp.asnumpy(DeviceCSR.from_scipy(cp, local).apply(cp.asarray(x)))
    assert np.array_equal(got_local, expected[first:last])


def test_empty_rows_and_shape_validation():
    matrix = sparse.csr_matrix((np.array([2.]), np.array([1], dtype=np.int32), np.array([0, 0, 1, 1], dtype=np.int32)),
                               shape=(3, 2))
    device = DeviceCSR.from_scipy(cp, matrix)
    out = cp.asnumpy(device.apply(cp.asarray(np.array([[1., 2.], [3., 4.]]))))
    assert np.array_equal(out, np.array([[0., 0.], [6., 8.], [0., 0.]]))
    with pytest.raises(ValueError):
        device.apply(cp.zeros((3, 2)))
    with pytest.raises(ValueError):
        device.apply(cp.zeros((2, 5)))


@pytest.mark.parametrize('block_size,markers', [(64, 900), (256, 1500), (37, 500)])
@pytest.mark.parametrize('normal_projection', [False, True])
def test_device_root_preparation_bitwise(block_size, markers, normal_projection, monkeypatch):
    """IB-9: device Gram blocks, Morton order and nnz equal the host _root_preparation."""
    from pycartcaas.core3d.ib_geometry_prefetch import _root_preparation
    from pycartcaas.core3d.ib_gpu_kernels import device_root_preparation
    if block_size == 37:
        monkeypatch.setattr('pycartcaas.core3d.ib_gpu_kernels.GRAM_WORKSPACE_BYTES', 128 * 1024)
    ops = _delta_operators(seed=block_size, markers=markers)
    normals = np.random.default_rng(4).standard_normal((markers, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals[:2] = [[1., 0., 0.], [0., 1., 0.]]
    host = _root_preparation(ops, normals, int(not normal_projection), 0, block_size, 512 * 1024**2, False)
    I, prepared, nnz = device_root_preparation(cp, ops.interpolation, ops.active_coordinates,
                                               block_size=block_size, max_block_bytes=512 * 1024**2,
                                               normals=normals if normal_projection else None)
    reference = host['blocks'][1]
    assert prepared is not None
    assert nnz == host['matrix'].nnz
    for name in ('blocks', 'order', 'index', 'valid', 'inverse_order'):
        got, expected = cp.asnumpy(getattr(prepared, name)), getattr(reference, name)
        assert got.shape == expected.shape and np.array_equal(got, expected), name
    assert (prepared.block_size, prepared.block_count, prepared.storage_bytes) == \
        (reference.block_size, reference.block_count, reference.storage_bytes)
    assert np.array_equal(cp.asnumpy(I.data), ops.interpolation.data)


@pytest.mark.parametrize('normal_projection', [False, True])
def test_device_root_preparation_overflow_reports_none(normal_projection):
    from pycartcaas.core3d.ib_gpu_kernels import device_root_preparation
    ops = _delta_operators(seed=5, markers=400)
    normals = np.tile([0., 0., 1.], (400, 1)) if normal_projection else None
    _, prepared, nnz = device_root_preparation(cp, ops.interpolation, ops.active_coordinates,
                                               block_size=64, max_block_bytes=512 * 1024**2, maxk=2, normals=normals)
    assert prepared is None and nnz is None


def test_stage_normal_matrix_updates_density_and_matches_original_operator():
    from pycartcaas.core3d.ib_gpu_kernels import device_root_preparation
    from pycartcaas.core3d.ib_normal_gpu import build_pattern, stage_matrix
    ops = _delta_operators(seed=7, markers=280)
    rng = np.random.default_rng(93)
    normals = rng.normal(size=(280, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    I, blocks, _ = device_root_preparation(cp, ops.interpolation, ops.active_coordinates,
                                          block_size=16, max_block_bytes=8<<20, normals=normals)
    ptr, cols = blocks.normal_pattern
    assert len(cols) > len(normals)
    test_counts = cp.r_[cp.int32(0), cp.diff(ptr)]
    assert build_pattern(cp, I, I.T.tocsr(), test_counts, budget=1) is None
    x = rng.normal(size=(280, 1))
    for rho in (np.ones(I.shape[1]), np.exp(rng.uniform(-3, 3, I.shape[1]))):
        matrix = stage_matrix(cp, I, (ptr, cols), cp.asarray(normals), cp.asarray(1/rho))
        spread = ops.interpolation.T @ (normals*x)
        expected = (normals*(ops.interpolation @ (spread / rho[:, None]))).sum(axis=1)
        np.testing.assert_allclose(cp.asnumpy(matrix @ cp.asarray(x[:, 0])), expected, rtol=4e-14, atol=2e-14)


def test_graph32_padded_permutation_freezes_and_preserves_failure_checks():
    import cupyx.scipy.sparse as cs
    from pycartcaas.core3d.ib_normal_pcg import solve32
    rng = np.random.default_rng(428)
    n = 133
    blocks = (n+31)//32
    order = cp.asarray(np.pad(rng.permutation(n), (0, 32*blocks-n))).reshape(blocks, 32)
    lower = cp.broadcast_to(cp.eye(32), (blocks, 32, 32)).copy()
    diagonal = np.linspace(1., 1.8, n)
    matrix = cs.diags(cp.asarray(diagonal), format='csr')
    b = cp.asarray(rng.normal(size=(n, 1)))
    with cp.cuda.Stream(non_blocking=True) as stream:
        # Inputs were initialized on the caller's original stream.
        stream.wait_event(cp.cuda.Stream.null.record())
        norm = cp.linalg.norm(b)
        x, iterations = solve32(cp, matrix, lower, order, b, norm, 1e-12, 29)
        assert 1 < int(iterations.item()) < 29
        np.testing.assert_allclose(x.get().ravel(), b.get().ravel()/diagonal, rtol=1e-10, atol=2e-12)
        with pytest.raises(RuntimeError, match='exceeded'):
            solve32(cp, matrix, lower, order, b, norm, 1e-14, 1)
        with pytest.raises(RuntimeError, match='curvature'):
            solve32(cp, -matrix, lower, order, b, norm, 1e-12, 9)
        x, it = solve32(cp, matrix, lower, order, cp.zeros_like(b), cp.zeros(()), 1e-12, 9)
        assert not x.any() and it.item() == 0


def test_device_pose_can_use_host_blocks_after_gram_capacity_overflow(monkeypatch):
    from types import SimpleNamespace
    import cupyx.scipy.sparse as cs
    from pycartcaas.core3d import ib_gpu_kernels
    from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
    from pycartcaas.core3d.ib_geometry_prefetch import _root_preparation
    from pycartcaas.core3d.ib_pose_gpu import DeviceDeltaOperators
    ops = _delta_operators(markers=71)
    matrix = cs.csr_matrix(ops.interpolation)
    on_gpu = DeviceDeltaOperators(matrix, matrix.T.tocsr(), ops.active_indices, cp.asarray(ops.active_indices),
                                  cp.asarray(ops.active_coordinates), ops.cell_volume, ops.surface_volumes,
                                  ops.shape, ops.partition_error)
    normals = np.tile([0., 0., 1.], (71, 1))
    helper = SimpleNamespace(operators=on_gpu, normals=normals, ns_flag=0, root_gpu_dense_limit=0,
                             root_gpu_block_size=16, root_gpu_max_block_bytes=8<<20,
                             root_gpu_coalesced_blocks=False, _operator_cache={}, _operator_time=0.)
    monkeypatch.setattr(ib_gpu_kernels, 'device_root_preparation', lambda *a, **kw: (matrix, None, None))
    _, blocks = DistributedImmersedBoundary3D._device_prepare(helper, 'cuda:0')
    reference = _root_preparation(ops, normals, 0, 0, 16, 8<<20, False)
    assert (reference['matrix'] != helper.matrix).nnz == 0
    np.testing.assert_array_equal(blocks.blocks, reference['blocks'][1].blocks)
