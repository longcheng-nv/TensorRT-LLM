"""In-place sensor-gated CuTe DC filter passes vs adaptive_filter.adaptive_filter_axis."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
torch = pytest.importorskip('torch')
pytest.importorskip('cutlass')
if not torch.cuda.is_available():
    pytest.skip('CUDA device required', allow_module_level=True)

from pycartcaas.backend import get_backend  # noqa: E402
from pycartcaas.core3d import conservative  # noqa: E402
from pycartcaas.core3d.adaptive_filter import adaptive_filter_axis  # noqa: E402
from pycartcaas.core3d.dc_filter_cute import adaptive_filter_axis_inplace  # noqa: E402

GAMMA = 1.4


def shocky_state(shape, seed=1, jumps=True):
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    rho = 1 + .01 * np.sin(.3 * x + .2 * y + .25 * z)
    velocity = np.stack([.02 * np.cos(.2 * x - .3 * z), .015 * np.sin(.25 * y + .1 * x), .04 + 0 * x])
    pressure = 1 / GAMMA + .003 * np.cos(.25 * x + .25 * y - .2 * z)
    if jumps:
        # localized grid-scale oscillations and a pressure jump: activate the sensor in places
        pressure = pressure + .02 * (x > nx // 2) + .01 * ((x + y + z) % 2) * (np.abs(z - nz // 2) < 3)
        pressure = pressure + 1e-3 * rng.normal(size=x.shape) * (y < 6)
    q = conservative(torch.tensor(rho), torch.tensor(velocity), torch.tensor(pressure), GAMMA, get_backend('torch', 'cpu'))
    return q.cuda().contiguous()


def compare(tag, ref, out, margin=0):
    """margin: z planes excluded at both ends (z lines: the halo planes of a halo-6 slab are scratch)."""
    if margin:
        ref, out = ref[:, margin:-margin], out[:, margin:-margin]
    diff = (ref - out).abs()
    changed = int((ref != out).any(dim=0).sum())
    scale = float(ref.abs().max())
    print(f'CMP {tag}: max_abs={float(diff.max()):.3e} rel={float(diff.max())/scale:.3e} cells_differing={changed}')
    assert float(diff.max()) <= 1e-13 * scale, tag


@pytest.mark.parametrize('axis', (-1, -2, -3))
@pytest.mark.parametrize('jumps', (True, False))
def test_single_pass(axis, jumps):
    q = shocky_state((40, 36, 48), jumps=jumps)
    ref = adaptive_filter_axis(q, GAMMA, axis, False, 1e-5, 1.0)
    out = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, 1.0)
    active = int((ref != q).any(dim=0).sum())
    print(f'axis {axis} jumps {jumps}: reference changed {active} cells')
    compare(f'pass{axis}-jumps{jumps}', ref, out, margin=6 if axis == -3 else 0)


def test_periodic_x_and_scale():
    q = shocky_state((20, 18, 40))
    ref = adaptive_filter_axis(q, GAMMA, -1, True, 1e-5, .37)
    out = adaptive_filter_axis_inplace(q.clone(), GAMMA, -1, True, 1e-5, .37)
    compare('periodic-x-scale', ref, out)


@pytest.mark.parametrize('offset', (0, 6, -6))
def test_slab_z_global_masks(offset):
    q = shocky_state((30, 20, 24), seed=4)
    ref = adaptive_filter_axis(q, GAMMA, -3, False, 1e-5, 1.0, index_offset=offset, global_length=40)
    out = adaptive_filter_axis_inplace(q.clone(), GAMMA, -3, False, 1e-5, 1.0, index_offset=offset, global_length=40)
    compare(f'slab-z-offset{offset}', ref, out, margin=6)



@pytest.mark.parametrize('axis', (-2, -3))
@pytest.mark.parametrize('jumps', (True, False))
def test_prefetched_line_march_is_bitwise_the_plain_march(axis, jumps):
    """PCC_DC_PREFETCH: loads two steps ahead, same values and stores -> bitwise identical."""
    q = shocky_state((40, 36, 48), seed=7, jumps=jumps)
    plain = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, 1.0, prefetch=False)
    fetched = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, 1.0, prefetch=True)
    assert int((plain != q).any(dim=0).sum()) > 0 or not jumps
    assert torch.equal(plain, fetched)
    for offset in (0, 6, -6):
        a = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, .6, index_offset=offset,
                                         global_length=60, prefetch=False)
        b = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, .6, index_offset=offset,
                                         global_length=60, prefetch=True)
        assert torch.equal(a, b), offset


@pytest.mark.parametrize('owned', (6, 30))
def test_prefetched_z_halo_march_is_bitwise_the_plain_march(owned):
    """z pass over [lower | q | upper] (production slab and the 6-plane face bands)."""
    from pycartcaas.core3d.dc_filter_cute import adaptive_filter_z_halo_inplace
    full = shocky_state((owned + 6, 20, 40), seed=9)
    lower, q, upper = full[:, :3].contiguous(), full[:, 3:-3].contiguous(), full[:, -3:].contiguous()
    for offset, length in ((0, None), (7, 80)):
        a = adaptive_filter_z_halo_inplace(q.clone(), lower, upper, GAMMA, 1e-5, 1.0, index_offset=offset,
                                           global_length=length, prefetch=False)
        b = adaptive_filter_z_halo_inplace(q.clone(), lower, upper, GAMMA, 1e-5, 1.0, index_offset=offset,
                                           global_length=length, prefetch=True)
        assert torch.equal(a, b), (owned, offset)
    assert int((a != q).any(dim=0).sum()) > 0



@pytest.mark.parametrize('axis', (-2, -3))
def test_precheck_march_is_bitwise_the_plain_march(axis):
    """PCC_DC_PRECHECK: division-free gate for coefficients that clamp to +0; bitwise the plain pass."""
    q = shocky_state((40, 36, 48), seed=11)
    plain = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, 1.0, prefetch=False)
    gated = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, 1.0, prefetch=True, precheck=True)
    assert int((plain != q).any(dim=0).sum()) > 0
    assert torch.equal(plain, gated)
    # a threshold below epsilon: the gate never fires, the full expression decides everywhere
    a = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-17, .8, prefetch=False)
    b = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-17, .8, prefetch=True, precheck=True)
    assert torch.equal(a, b)


def test_precheck_z_halo_is_bitwise_the_plain_march():
    from pycartcaas.core3d.dc_filter_cute import adaptive_filter_z_halo_inplace
    full = shocky_state((36, 20, 40), seed=12)
    lower, q, upper = full[:, :3].contiguous(), full[:, 3:-3].contiguous(), full[:, -3:].contiguous()
    a = adaptive_filter_z_halo_inplace(q.clone(), lower, upper, GAMMA, 1e-5, 1.0, index_offset=7, global_length=80,
                                       prefetch=False)
    b = adaptive_filter_z_halo_inplace(q.clone(), lower, upper, GAMMA, 1e-5, 1.0, index_offset=7, global_length=80,
                                       prefetch=True, precheck=True)
    assert torch.equal(a, b) and int((a != q).any(dim=0).sum()) > 0


def _sparse_state(shape, seed, kind):
    """kind: 'jumps' (localized activity), 'smooth' (none), 'noisy' (activity almost everywhere), 'nan'."""
    if kind == 'smooth':
        return shocky_state(shape, seed=seed, jumps=False)
    q = shocky_state(shape, seed=seed, jumps=True)
    if kind == 'noisy':
        g = torch.Generator(device='cuda').manual_seed(seed)
        q[4] += 2e-3 * torch.rand(q[4].shape, generator=g, device='cuda', dtype=torch.float64)
    if kind == 'nan':
        q[0, q.shape[1] // 3, q.shape[2] // 2, q.shape[3] // 4] = float('nan')
        q[0, 1, 2, 3] = 0.
    return q


def _bits(t):
    return t.contiguous().view(torch.int64)


@pytest.mark.parametrize('kind', ('jumps', 'smooth', 'noisy', 'nan'))
@pytest.mark.parametrize('axis', (-1, -2, -3))
def test_sparse_pass_is_bitwise_the_full_pass(axis, kind):
    """PCC_DC_SPARSE: detection + march on flagged lines / rows only == the full pass, bit for bit."""
    q = _sparse_state((34, 30, 44), 21, kind)
    cases = [dict(), dict(threshold=1e-17, scale=.7)]
    if axis == -1:
        cases.append(dict(periodic=True))
    results = []
    for case in cases:
        periodic = case.pop('periodic', False)
        threshold = case.pop('threshold', 1e-5)
        scale = case.pop('scale', 1.)
        full = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, periodic, threshold, scale, prefetch=False,
                                            sparse=False)
        sparse = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, periodic, threshold, scale, sparse=True)
        assert torch.equal(_bits(full), _bits(sparse)), (axis, kind, periodic, threshold)
        results.append(full)
    if kind == 'jumps':
        assert int((results[0] != q).any(dim=0).sum()) > 0
    if kind == 'smooth':
        assert torch.equal(_bits(results[0]), _bits(q))            # default threshold: nothing to filter
    assert int((results[1] != q).any(dim=0).sum()) > 0             # threshold below epsilon: every line active
    if axis != -1:
        # slab masks: sparse where the face range stays clear of the last three positions, else the full march
        for offset, length in ((0, 60), (6, 60), (-6, 60), (3, 37), (5, 33), (0, None)):
            a = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, .6, index_offset=offset,
                                             global_length=length, prefetch=False, sparse=False)
            b = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, .6, index_offset=offset,
                                             global_length=length, sparse=True)
            assert torch.equal(_bits(a), _bits(b)), (axis, kind, offset, length)


@pytest.mark.parametrize('kind', ('jumps', 'smooth', 'noisy', 'nan'))
@pytest.mark.parametrize('owned', (6, 30))
def test_sparse_z_halo_is_bitwise_the_full_pass(owned, kind):
    from pycartcaas.core3d.dc_filter_cute import adaptive_filter_z_halo_inplace
    full_state = _sparse_state((owned + 6, 22, 40), 23, kind)
    lower, q, upper = (full_state[:, :3].contiguous(), full_state[:, 3:-3].contiguous(),
                       full_state[:, -3:].contiguous())
    stand = full_state[:, :3].clone()
    stand[:] = full_state[:, 3:4].mean()                     # stand-in faces (the overlap path's reference planes)
    for lo, hi in ((lower, upper), (stand, upper), (lower, stand)):
        for offset, length in ((0, None), (7, 80), (-1, owned + 5)):
            a = adaptive_filter_z_halo_inplace(q.clone(), lo, hi, GAMMA, 1e-5, 1.0, index_offset=offset,
                                               global_length=length, prefetch=False, sparse=False)
            b = adaptive_filter_z_halo_inplace(q.clone(), lo, hi, GAMMA, 1e-5, 1.0, index_offset=offset,
                                               global_length=length, sparse=True)
            assert torch.equal(_bits(a), _bits(b)), (owned, kind, offset, length)


def test_sparse_flags_follow_the_activity():
    """The detection flags exactly the lines a sparse march must visit: none on a smooth state, few on a
    localized jump, and the stores of the march land only on flagged lines."""
    from pycartcaas.core3d import dc_filter_cute as M
    q = shocky_state((30, 28, 40), seed=5, jumps=False)
    q[4, 10:13, 12, 20] += .05                               # one localized pressure bump
    for axis, dim in ((-2, 1), (-3, 0)):
        before = q.clone()
        out = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, 1.0, sparse=True)
        nx = q.shape[3]
        planes = q.shape[1] if axis == -2 else q.shape[2]
        flags = M._FLAGS[(str(q.device), torch.cuda.current_stream(q.device).cuda_stream, planes * nx)]
        flagged = flags.view(planes, nx).bool()
        changed = (out != before).any(dim=0).any(dim=dim)       # (planes, x) lines with a stored cell
        assert bool(changed.any()) and bool(flagged.any())
        assert not bool((changed & ~flagged).any())             # every changed line was flagged
        assert int(flagged.sum()) < flagged.numel() // 4         # and the flags stay local


@pytest.mark.parametrize('kind', ('jumps', 'noisy', 'nan', 'smooth'))
def test_sparse_pressure_scratch_sequence_is_bitwise(kind):
    """PCC_DC_SPARSE=2: x -> y -> z-halo sharing a pressure scratch == the full passes, bit for bit; after the
    x and y passes the scratch holds the pressure of the current state."""
    from pycartcaas.core3d.dc_filter_cute import adaptive_filter_z_halo_inplace
    full_state = _sparse_state((36, 30, 44), 29, kind)
    lower, q, upper = (full_state[:, :3].contiguous(), full_state[:, 3:-3].contiguous(),
                       full_state[:, -3:].contiguous())
    for offset, length in ((7, 80), (0, None)):
        a = q.clone()
        adaptive_filter_axis_inplace(a, GAMMA, -1, False, 1e-5, 1., prefetch=False, sparse=False)
        adaptive_filter_axis_inplace(a, GAMMA, -2, False, 1e-5, 1., prefetch=False, sparse=False)
        adaptive_filter_z_halo_inplace(a, lower, upper, GAMMA, 1e-5, 1., index_offset=offset, global_length=length,
                                       prefetch=False, sparse=False)
        b = q.clone()
        scratch = torch.full(q.shape[1:], float('nan'), dtype=torch.float64, device='cuda')
        adaptive_filter_axis_inplace(b, GAMMA, -1, False, 1e-5, 1., sparse=True, pressure=scratch)
        adaptive_filter_axis_inplace(b, GAMMA, -2, False, 1e-5, 1., sparse=True, pressure=scratch)
        r = 1. / b[0]
        expected = (GAMMA - 1.) * (b[4] - .5 * ((b[1] * (b[1] * r) + b[2] * (b[2] * r)) + b[3] * (b[3] * r)))
        torch.testing.assert_close(scratch, expected, rtol=1e-13, atol=1e-15, equal_nan=True)
        adaptive_filter_z_halo_inplace(b, lower, upper, GAMMA, 1e-5, 1., index_offset=offset, global_length=length,
                                       sparse=True, pressure=scratch)
        assert torch.equal(_bits(a), _bits(b)), (kind, offset)


def test_sparse_pressure_scratch_is_refreshed_on_a_fallback_pass():
    """A y pass whose face range reaches the line end runs the full march and re-forms the scratch."""
    q = _sparse_state((30, 28, 40), 33, 'jumps')
    scratch = torch.empty(q.shape[1:], dtype=torch.float64, device='cuda')
    a, b = q.clone(), q.clone()
    adaptive_filter_axis_inplace(a, GAMMA, -2, False, 1e-5, 1., index_offset=6, global_length=60, prefetch=False,
                                 sparse=False)
    adaptive_filter_axis_inplace(b, GAMMA, -2, False, 1e-5, 1., index_offset=6, global_length=60, sparse=True,
                                 pressure=scratch)
    assert torch.equal(_bits(a), _bits(b))
    r = 1. / b[0]
    expected = (GAMMA - 1.) * (b[4] - .5 * ((b[1] * (b[1] * r) + b[2] * (b[2] * r)) + b[3] * (b[3] * r)))
    torch.testing.assert_close(scratch, expected, rtol=1e-13, atol=1e-15)
    with pytest.raises(ValueError, match='pressure'):
        adaptive_filter_axis_inplace(b, GAMMA, -1, False, 1e-5, 1., sparse=True, pressure=scratch[:-1])


@pytest.mark.parametrize('batch', ('1', '3', '16', '128'))
@pytest.mark.parametrize('kind', ('jumps', 'noisy', 'nan'))
def test_sparse_x_row_batches_are_bitwise_the_full_pass(kind, batch, monkeypatch):
    """PCC_DC_ROW_BATCH: the sparse x march walks `batch` rows per CTA; any batch == the full pass, with and
    without the pressure scratch (whose updated cells must still hold p of the new state)."""
    monkeypatch.setenv('PCC_DC_ROW_BATCH', batch)
    q = _sparse_state((34, 29, 44), 37, kind)          # 34 * 29 = 986 rows: not a multiple of any batch
    for periodic in (False, True):
        full = adaptive_filter_axis_inplace(q.clone(), GAMMA, -1, periodic, 1e-5, 1., sparse=False)
        sparse = adaptive_filter_axis_inplace(q.clone(), GAMMA, -1, periodic, 1e-5, 1., sparse=True)
        assert torch.equal(_bits(full), _bits(sparse)), (kind, batch, periodic)
        scratch = torch.empty(q.shape[1:], dtype=torch.float64, device='cuda')
        withp = adaptive_filter_axis_inplace(q.clone(), GAMMA, -1, periodic, 1e-5, 1., sparse=True, pressure=scratch)
        assert torch.equal(_bits(full), _bits(withp)), (kind, batch, periodic, 'scratch')
        r = 1. / withp[0]
        expected = (GAMMA - 1.) * (withp[4] - .5 * ((withp[1] * (withp[1] * r) + withp[2] * (withp[2] * r))
                                                     + withp[3] * (withp[3] * r)))
        torch.testing.assert_close(scratch, expected, rtol=1e-13, atol=1e-15, equal_nan=True)
    if kind == 'jumps':
        assert int((full != q).any(dim=0).sum()) > 0
