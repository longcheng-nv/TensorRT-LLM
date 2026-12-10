"""Regression coverage for the opt-in conservative wall projection kernels."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA wall projection")
@pytest.mark.parametrize("column_major", [False, True])
def test_shear_spread_supports_both_native_marker_layouts(column_major):
    cp = pytest.importorskip("cupy")
    from cupyx.scipy.sparse import eye
    from pycartcaas.core3d.wall_point_kernels import shear_energy
    from pycartcaas.core3d.wall_shear_spread import spread

    rows = 51
    matrix = eye(rows, format="csr", dtype=cp.float64)
    cells = cp.arange(rows, dtype=cp.int64)
    state = cp.tile(cp.array([1.0, 0.25, -0.5, 0.0, 2.5]), (rows, 1))
    forces = cp.arange(3 * rows, dtype=cp.float64).reshape(rows, 3) / 32768
    if column_major:
        forces = cp.asfortranarray(forces)
    expected = state.copy()
    grid = matrix @ forces
    energy = shear_energy(cp, expected, cells, grid, 0.125)
    pose = SimpleNamespace(stress_IT=matrix, stress=cells)
    actual_grid, actual_energy = spread(cp, state, pose, forces, 0.125)
    for actual, reference in ((state, expected), (actual_grid, grid), (actual_energy, energy)):
        assert cp.array_equal(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA wall slip")
def test_wall_slip_declines_marginal_and_nonfinite_state():
    cp = pytest.importorskip("cupy")
    from pycartcaas.core3d.ib_gpu_kernels import DeviceCSR
    from pycartcaas.core3d.wall_slip_check import check

    rows = 129
    tolerance = 1.e-9
    starts = cp.arange(rows + 1, dtype=cp.int32)
    columns = cp.arange(rows, dtype=cp.int32)
    matrix = DeviceCSR(cp, starts, columns, cp.ones(rows), (rows, rows))
    pose = SimpleNamespace(I=matrix, velocity=cp.zeros((rows, 3)),
                           helper=SimpleNamespace(gpu_normals=cp.ones((rows, 3))))
    wall = SimpleNamespace(cp=cp)
    corrected = cp.zeros((rows, 3))
    state = cp.ones((8193, 5))
    corrected[-1, 0] = tolerance / 4
    assert check(wall, pose, state, corrected, tolerance) == (tolerance / 4, True)
    corrected[-1, 0] = tolerance
    assert check(wall, pose, state, corrected, tolerance) is None
    corrected[-1, 0] = 0
    state[-1, -1] = cp.nan
    assert check(wall, pose, state, corrected, tolerance) is None
    assert wall._wall_slip_fused_attempts == 3
    assert wall._wall_slip_full_checks == 2
