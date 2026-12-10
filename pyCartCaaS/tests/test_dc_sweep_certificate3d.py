import numpy as np
import pytest

from pycartcaas.core3d.adaptive_filter import adaptive_filter_axis
from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.dc_certificate import SweepDependencies, reference_pressure_band


@pytest.mark.parametrize("periodic", [(), tuple("xyz")])
@pytest.mark.parametrize("perturbed", [False, True])
def test_omitted_faces_and_sweeps_have_zero_flux(periodic, perturbed):
    shape, grid = (40, 35, 27), (3, 3, 2)
    rng = np.random.default_rng(9345)
    mapping = tuple(map(int, rng.permutation(np.prod(grid))))
    layouts = [BrickLayout(shape, grid, i, periodic, brick_rank_map=mapping) for i in range(len(mapping))]
    q = rng.uniform(-0.2, 0.2, (5, *shape[::-1]))
    q[0] += 1
    pressure = rng.uniform(1 - 1.e-5, 1 + 1.e-5, shape[::-1]) / 1.4
    if perturbed:
        # Near a process corner. X can create new pressure for Y, and Y for Z.
        pressure[12:16, 11:14, 11:16] += rng.uniform(-0.1, 0.13, (4, 3, 5))
        pressure[0, 0, -1] += .21
    kinetic = .5 * ((q[1] * (q[1] / q[0]) + q[2] * (q[2] / q[0])) + q[3] * (q[3] / q[0]))
    q[4] = pressure / (1.4 - 1) + kinetic
    pressure = (1.4 - 1) * (q[4] - kinetic)
    low, high = reference_pressure_band(1.4, .5 * np.sqrt(1.e-5 - 1.e-16))
    invalid = (pressure < low) | (pressure > high)
    flags, regions = [], []
    for layout in layouts:
        region = tuple(slice(lo, hi) for lo, hi in layout.bounds[::-1])
        cells = invalid[region]
        word = int(cells.any())
        for axis in range(3):
            view = np.moveaxis(cells, 2-axis, 0)
            word |= int(view[:6].any()) << (1+2*axis)
            word |= int(view[-6:].any()) << (2+2*axis)
        flags.append(word)
        regions.append((slice(None), *region))
    plans = [SweepDependencies(layout).decide(flags) for layout in layouts]
    skipped = 0
    for axis in range(3):
        next_q = adaptive_filter_axis(q, 1.4, -1-axis, "xyz"[axis] in periodic)
        for rank, layout in enumerate(layouts):
            full, faces = plans[rank][axis]
            old, new = q[regions[rank]], next_q[regions[rank]]
            if full:
                np.testing.assert_array_equal(old.view(np.int64), new.view(np.int64))
                skipped += 1
            for side in (-1, 1):
                peer = layout.peer(axis, side)
                if peer is not None:
                    assert (side in faces) == (-side in plans[peer][axis][1])
                if side in faces:
                    strip = slice(0, 3) if side == -1 else slice(-3, None)
                    np.testing.assert_array_equal(np.moveaxis(old, 3-axis, 0)[strip].view(np.int64),
                                                  np.moveaxis(new, 3-axis, 0)[strip].view(np.int64))
        q = next_q
    assert skipped > 0
    if perturbed:
        assert skipped < len(layouts)*3


def test_disabled_band_and_nonfinite_pressures():
    assert reference_pressure_band(1.4, 0) == (1., 0.)
    low, high = reference_pressure_band(1.4, .001)
    for value in (np.nan, np.inf, -np.inf):
        assert not low <= value <= high
