"""IB-6 fast pose builder: every array equals the original construction bit for bit (CPU only)."""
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


def _original_build_module():
    """The pre-IB-6 ib.py (the IB module of the recorded rotor12 production run, kept as a test fixture),
    loaded under a private name (same package for relative imports)."""
    loader = importlib.machinery.SourceFileLoader('pycartcaas.core3d._ib_original',
                                                  str(HERE / 'tests' / 'fixtures' / 'core3d_ib_production_reference.py'))
    spec = importlib.util.spec_from_loader('pycartcaas.core3d._ib_original', loader)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = 'pycartcaas.core3d'
    sys.modules[spec.name] = module
    loader.exec_module(module)
    return module


def _same_csr(a, b):
    return (a.shape == b.shape and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
            and np.array_equal(a.data, b.data) and a.indices.dtype == b.indices.dtype and a.data.dtype == b.data.dtype)


def _points(seed, count, spread=.55, center=(0., 0., 0.)):
    rng = np.random.default_rng(seed)
    return np.asarray(center) + rng.uniform(-spread, spread, size=(count, 3))


@pytest.mark.parametrize('flag', [3, 5, 105])
@pytest.mark.parametrize('periodic', [(), ('x',), ('x', 'y', 'z')])
def test_delta_operators_bitwise(flag, periodic):
    original = _original_build_module()
    axes = (np.linspace(-1, 1, 37), np.linspace(-1.2, 1.2, 41), np.linspace(-.9, .9, 31))
    # near the seam for periodic axes (wrapped supports), interior otherwise
    points = _points(4, 500, spread=.6)
    for axis, name in enumerate('xyz'):
        if name in periodic:   # spread to the seam along periodic axes only (wrapped supports)
            points[:, axis] = np.random.default_rng(9 + axis).uniform(-.99, .99, len(points)) * (axes[axis][-1])
    areas = np.full(len(points), 2e-3)
    try:
        expected = original.build_delta_operators(points, axes, areas, distribution_flag=flag, periodic_axes=periodic)
    except ValueError:
        pytest.skip('support crosses a nonperiodic edge for this draw')
    got = IB.build_delta_operators(points, axes, areas, distribution_flag=flag, periodic_axes=periodic)
    assert np.array_equal(got.active_indices, expected.active_indices)
    assert got.active_indices.dtype == expected.active_indices.dtype
    assert _same_csr(got.interpolation, expected.interpolation)
    assert _same_csr(got.spreading, expected.spreading)
    assert _same_csr(got.interpolation_transpose, expected.interpolation_transpose)
    assert np.array_equal(got.active_coordinates, expected.active_coordinates)
    assert np.array_equal(got.surface_volumes, expected.surface_volumes)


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


@pytest.mark.parametrize('ranges_kind', ['owner_all', 'split', 'empty'])
def test_prepare_pose_bitwise(ranges_kind):
    original = _original_build_module()
    axes = tuple(np.linspace(-1, 1, 33) for _ in range(3))
    points = _points(3, 600, spread=.5)
    normals = np.random.default_rng(5).standard_normal((600, 3)); normals /= np.linalg.norm(normals, axis=1)[:, None]
    areas = np.full(600, 1e-3)
    nz = len(axes[2])
    owned = {'owner_all': [(0, nz)], 'split': [(0, 15), (15, nz)], 'empty': [(0, 2), (2, nz)]}[ranges_kind]
    rank = 0
    shape = (owned[rank][1] - owned[rank][0], len(axes[1]), len(axes[0]))
    inputs = PoseInputs(points, normals, areas, axes, np.zeros(3), np.array([0., 0., .3]), np.zeros(3), 3, (),
                        tuple(owned), rank, owned[rank][0], shape, (1, 0, 64, 512 * 1024**2, False))
    got = prepare_pose(inputs, .7)
    # reference: the original builder module's operators through the original slicing
    import pycartcaas.core3d.ib_geometry_prefetch as P
    saved = P.build_delta_operators
    try:
        P.build_delta_operators = original.build_delta_operators
        reference_ops = prepare_pose(inputs, .7)['operators']
    finally:
        P.build_delta_operators = saved
    assert np.array_equal(got['operators'].active_indices, reference_ops.active_indices)
    assert _same_csr(got['interpolation'], reference_ops.interpolation)
    positions = got['_local_positions']
    local = reference_ops.interpolation[:, positions].tocsr()
    assert _same_csr(got['local_interpolation'], local)
    assert _same_csr(got['_local_transpose'], local.T.tocsr())
    root = got['_root_prepared']
    ref_blocks = B._principal_blocks_from_matrix_loop(root['matrix'], root['blocks'][1].order, block_size=64)
    assert np.array_equal(root['blocks'][1].blocks, ref_blocks.blocks)


@pytest.mark.parametrize('flag', [3, 5, 105])
def test_lite_pose_for_support_free_rank(flag):
    """IB-8: z bounds contain every active cell; lite constants equal the full operators'."""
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


@pytest.mark.parametrize('flag', [3, 105])
def test_owned_normal_stencils_match_global_columns_across_slab_faces(flag):
    from dataclasses import replace
    axes = tuple(np.linspace(-1., 1., 49) for _ in range(3))
    points = _points(11, 500, spread=.3)
    points[:20, 0] = -.99
    normals = np.tile([0., 0., 1.], (len(points), 1))
    ranges = ((0, 6), (6, 23), (23, 30), (30, 49))
    for rank, (start, stop) in enumerate(ranges):
        inputs = PoseInputs(points, normals, np.ones(len(points)), axes, np.zeros(3), np.zeros(3),
                            np.zeros(3), flag, ('x',), ranges, rank, start, (stop-start, 49, 49),
                            local_spacing=(1/24,)*3)
        full = prepare_pose(inputs, .2)
        owned = prepare_pose(replace(inputs, local_normal_slab=True), .2)
        np.testing.assert_array_equal(owned['local_active_indices'], full['local_active_indices'])
        np.testing.assert_array_equal(owned['operators'].surface_volumes, full['operators'].surface_volumes)
        assert _same_csr(owned['local_interpolation'], full['local_interpolation'])
        assert _same_csr(owned['_local_transpose'], full['_local_transpose'])


@pytest.mark.parametrize('flag', [2, 3, 4, 5, 105])
def test_packed_device_stencil_matches_owned_cpu_csr(flag):
    cp = pytest.importorskip('cupy')
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from pycartcaas.core3d.ib_pose_gpu import axis_part
    from pycartcaas.core3d.ib_stencil_gpu import compact_stencil, coordinates
    # Refined central plateau, with exact cell centres as well as off-grid samples.
    axis = np.r_[-1.2, -1., np.arange(-29, 30)*.03, 1., 1.2]
    axes = (axis, axis, axis)
    points = _points(53, 137, spread=.48)
    points[:3] = [[0., 0., 0.], [.03, .06, -.03], [.015, .105, .045]]
    areas = np.ones(len(points))
    spacing = (.03,)*3
    part = axis_part(points, axes, areas, flag, local_spacing=spacing)
    ops = IB.build_delta_operators(points, axes, areas, distribution_flag=flag, local_spacing=spacing)
    assert compact_stencil(cp, part, max_box_bytes=0) is None
    for lo, hi in ((0, len(axis)), (24, 35), (30, 31), (0, 2)):
        matrix, ids = compact_stencil(cp, part, (lo, hi))
        first, last = np.searchsorted(ops.active_indices, np.array([lo, hi])*len(axis)**2)
        np.testing.assert_array_equal(ids.get(), ops.active_indices[first:last])
        assert _same_csr(matrix.get(), ops.interpolation[:, first:last])
        np.testing.assert_array_equal(coordinates(cp, ids, part).get(), ops.active_coordinates[first:last])


def test_native_three_point_axes_match_reference_and_keep_edge_diagnostics(monkeypatch, tmp_path):
    import shutil
    import subprocess
    from pycartcaas.core2d import ib as libm
    cc = shutil.which('cc')
    if not cc:
        pytest.skip('C compiler required for the optional native helper')
    library = tmp_path / 'libpcc_libm.so'
    subprocess.run([cc, '-O2', '-fPIC', '-shared', '-fno-builtin', '-fno-fast-math', '-ffp-contract=off',
                    str(REPO/'native/pcc_libm/pcc_libm.c'), '-lm', '-o', str(library)], check=True)
    monkeypatch.setenv('PCC_LIBM_HELPER', str(library))
    monkeypatch.setattr(libm, '_LIBM_HELPER', [])
    h = .03125
    for axis, spacing in ((np.arange(-34, 35)*h, None),
                          (np.r_[-1.3, -1.08, np.arange(-31, 32)*h, 1.08, 1.3], (h,)*3)):
        axes = (axis,)*3
        points = _points(415, 4097, spread=.76)
        points[:4] = [[0., h/2, h], [h, 2*h, -h], [h/2, h/2, h/2], [-h, 0., 0.]]
        areas = np.ones(len(points))
        fast = IB.delta_axis_weights(points, axes, areas, 3, (), spacing)
        with monkeypatch.context() as disabled:
            disabled.setattr(libm, '_LIBM_HELPER', [None])
            ref = IB.delta_axis_weights(points, axes, areas, 3, (), spacing)
        for candidate, expected in zip(fast[2] + fast[3], ref[2] + ref[3]):
            np.testing.assert_array_equal(candidate, expected)
        points[0, 0] = axis[0]
        with pytest.raises(ValueError, match='fine plateau|grid edge'):
            IB.delta_axis_weights(points, axes, areas, 3, (), spacing)
