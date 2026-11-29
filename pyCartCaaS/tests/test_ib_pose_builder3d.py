"""Vectorised pose-builder helpers: every array equals the reference construction bit for bit (CPU only)."""
import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

HERE = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pycartcaas.core3d import ib as IB  # noqa: E402
from pycartcaas.core3d import ib_root_gpu_blocks as B  # noqa: E402
from pycartcaas.core3d.ib_geometry_prefetch import PoseInputs, prepare_pose  # noqa: E402


def _same_csr(a, b):
    return (a.shape == b.shape and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
            and np.array_equal(a.data, b.data) and a.indices.dtype == b.indices.dtype and a.data.dtype == b.data.dtype)


def _points(seed, count, spread=.55, center=(0., 0., 0.)):
    rng = np.random.default_rng(seed)
    return np.asarray(center) + rng.uniform(-spread, spread, size=(count, 3))


def test_support_columns_matches_unique_including_fallback():
    rng = np.random.default_rng(7)
    shape = (40, 50, 60)
    for count in (1, 17, 3000):
        indices = [rng.integers(0, n, size=(count, 4)) for n in (shape[2], shape[1], shape[0])]
        weights = [rng.uniform(0, 1, size=(count, 4)) * (rng.uniform(size=(count, 4)) > .2) for _ in range(3)]
        iz, iy, ix = indices[2][:, :, None, None], indices[1][:, None, :, None], indices[0][:, None, None, :]
        w = weights[2][:, :, None, None] * weights[1][:, None, :, None] * weights[0][:, None, None, :]
        nonzero = w > 0
        column = (iz * shape[1] + iy) * shape[2] + ix
        expected = np.unique(column[nonzero], return_inverse=True)
        got = IB._support_columns(indices, weights, nonzero, shape)
        assert np.array_equal(got[0], expected[0]) and np.array_equal(got[1], expected[1])


@pytest.mark.parametrize('block_size', [7, 64, 256])
def test_principal_blocks_vectorized_bitwise(block_size):
    ops = IB.build_delta_operators(_points(1, 900), tuple(np.linspace(-1, 1, 45) for _ in range(3)),
                                   np.full(900, 1e-3), distribution_flag=3)
    gram = ops.gram
    gram.eliminate_zeros()
    order = np.random.default_rng(2).permutation(gram.shape[0])
    got = B.principal_blocks_from_matrix(gram, order, block_size=block_size)
    expected = B._principal_blocks_from_matrix_loop(gram, order, block_size=block_size)
    for name in ('blocks', 'order', 'index', 'valid', 'inverse_order'):
        a, b = getattr(got, name), getattr(expected, name)
        assert a.dtype == b.dtype and np.array_equal(a, b), name
    assert (got.block_size, got.block_count, got.storage_bytes) == (expected.block_size, expected.block_count, expected.storage_bytes)


def test_principal_blocks_sum_duplicates_like_toarray():
    # a hand-made CSR with a duplicate entry: toarray adds them, so must the vectorized path
    data = np.array([1., 2., 3., .5, 4.]); indices = np.array([0, 1, 1, 1, 2], dtype=np.int32)
    indptr = np.array([0, 1, 4, 5], dtype=np.int32)
    matrix = sparse.csr_matrix((data, indices, indptr), shape=(3, 3))
    order = np.array([2, 0, 1])
    got = B.principal_blocks_from_matrix(matrix, order, block_size=2)
    expected = B._principal_blocks_from_matrix_loop(matrix, order, block_size=2)
    assert np.array_equal(got.blocks, expected.blocks)


@pytest.mark.parametrize('flag', [3, 5, 105])
def test_lite_pose_for_support_free_rank(flag):
    """Support-free nonroot ranks: z bounds contain every active cell; lite constants equal the full operators'."""
    from pycartcaas.core3d.ib_geometry_prefetch import _support_z_bounds
    axes = tuple(np.linspace(-1, 1, 49) for _ in range(3))
    points = _points(11, 500, spread=.3)
    normals = np.random.default_rng(12).standard_normal((500, 3)); normals /= np.linalg.norm(normals, axis=1)[:, None]
    areas = np.full(500, 1e-3)
    full = IB.build_delta_operators(points, axes, areas, distribution_flag=flag)
    z = full.active_indices // (49 * 49)
    low, high = _support_z_bounds(points, axes[2], flag)
    assert low <= z.min() and high >= z.max()
    ranges = ((0, 6), (6, 43), (43, 49))
    for rank, (start, stop) in enumerate(ranges):
        inputs = PoseInputs(points, normals, areas, axes, np.zeros(3), np.array([0., 0., .2]), np.zeros(3), flag, (),
                            ranges, rank, start, (stop - start, 49, 49), None, lite_without_support=True)
        pose = prepare_pose(inputs, .3)
        owns = bool(np.any((z >= start) & (z < stop)))
        lite = type(pose['operators']).__name__ == 'LiteOperators'
        assert lite == (high < start or low >= stop)
        assert not (lite and owns)
        assert pose['operators'].cell_volume == full.cell_volume
        assert np.array_equal(pose['operators'].surface_volumes, full.surface_volumes)
        if lite:
            assert len(pose['_local_positions']) == 0 and pose['_local_transpose'].shape == (0, 500)
            assert all(len(axis) == 0 for axis in pose['_local_zyx'])
