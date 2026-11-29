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
def test_device_root_preparation_bitwise(block_size, markers):
    """Device root preparation: Gram blocks, Morton order and nnz equal the host _root_preparation."""
    from pycartcaas.core3d.ib_geometry_prefetch import _root_preparation
    from pycartcaas.core3d.ib_gpu_kernels import device_root_preparation
    ops = _delta_operators(seed=block_size, markers=markers)
    normals = np.random.default_rng(4).standard_normal((markers, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    host = _root_preparation(ops, normals, 1, 0, block_size, 512 * 1024**2, False)
    I, prepared, nnz = device_root_preparation(cp, ops.interpolation, ops.active_coordinates,
                                               block_size=block_size, max_block_bytes=512 * 1024**2)
    reference = host['blocks'][1]
    assert prepared is not None
    assert nnz == host['matrix'].nnz
    for name in ('blocks', 'order', 'index', 'valid', 'inverse_order'):
        got, expected = cp.asnumpy(getattr(prepared, name)), getattr(reference, name)
        assert got.shape == expected.shape and np.array_equal(got, expected), name
    assert (prepared.block_size, prepared.block_count, prepared.storage_bytes) == \
        (reference.block_size, reference.block_count, reference.storage_bytes)
    assert np.array_equal(cp.asnumpy(I.data), ops.interpolation.data)


def test_device_root_preparation_overflow_reports_none():
    from pycartcaas.core3d.ib_gpu_kernels import device_root_preparation
    ops = _delta_operators(seed=5, markers=400)
    _, prepared, nnz = device_root_preparation(cp, ops.interpolation, ops.active_coordinates,
                                               block_size=64, max_block_bytes=512 * 1024**2, maxk=2)
    assert prepared is None and nnz is None
