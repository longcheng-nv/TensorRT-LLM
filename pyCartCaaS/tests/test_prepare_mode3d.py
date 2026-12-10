"""core3d/prepare_cute.py: PCC_CUTE_PREPARE=split (pointwise kernel A + gradient kernel B) must give
BIT-identical outputs to the fused kernel (int64 views: signed zeros and NaN payloads included) for
periodic / non-periodic axes, both viscosity laws, with / without viscous mask, tile tails, slabs
thinner than the z stencil, the stretched-mesh slabs, exact-zero features and a NaN cell, and for
the kernel B tile / prefetch settings; the env switch itself is validated.
CUDA + nvidia-cutlass-dsl."""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tests'))
torch = pytest.importorskip('torch')
pytest.importorskip('cutlass')
if not torch.cuda.is_available():
    pytest.skip('CUDA required', allow_module_level=True)

import test_fused_energy_triton3d as T  # noqa: E402
import test_stretched_mesh3d as S  # noqa: E402
from pycartcaas.core3d import prepare_cute as P  # noqa: E402
from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields  # noqa: E402

NAMES = ('fields', 'pressure', 'mu', 'gradient', 'divergence', 'kappa')
SETTINGS = [dict(), dict(SPLIT_PIPE=True), dict(SPLIT_TY=4), dict(SPLIT_TY=4, SPLIT_PIPE=True),
            dict(SPLIT_ZC=32, SPLIT_PIPE=True)]


def run(mode, q, c, mask, **settings):
    saved_env = os.environ.get('PCC_CUTE_PREPARE')
    saved = {k: getattr(P, k) for k in settings}
    os.environ['PCC_CUTE_PREPARE'] = mode
    for k, v in settings.items():
        setattr(P, k, v)
    try:
        return P.prepare_streamed_energy_fields_cute(q, c, mask)
    finally:
        for k, v in saved.items():
            setattr(P, k, v)
        if saved_env is None:
            os.environ.pop('PCC_CUTE_PREPARE', None)
        else:
            os.environ['PCC_CUTE_PREPARE'] = saved_env


def assert_bitwise(tag, reference, candidate):
    for name, a, b in zip(NAMES, reference, candidate):
        assert tuple(a.shape) == tuple(b.shape), (tag, name)
        d = a.view(torch.int64) != b.view(torch.int64)
        assert not bool(d.any()), f'{tag}-{name}: {int(d.sum())} words differ, first {d.nonzero()[:3].tolist()}'


def zeros_state(c, seed, shape=None):
    q = T.state(c, shape=shape, seed=seed)
    nz, ny, nx = q.shape[1:]
    q[:, : max(1, nz // 3), : ny // 2, : nx // 2] = q[:, :1, :1, :1].clone()
    q[1, :, :, nx // 3] = 0.0
    q[2, nz // 2] = -0.0
    q[3, :, ny // 4, :] = 0.0
    return q.contiguous()


@pytest.mark.parametrize('settings', SETTINGS, ids=lambda s: ','.join(f'{k}={v}' for k, v in s.items()) or 'default')
@pytest.mark.parametrize('periodic,law', [((), 'sutherland'), (('x', 'y', 'z'), 'constant'), (('y',), 'sutherland')])
def test_split_matches_fused_bitwise(settings, periodic, law):
    c = T.config(nx=40, ny=36, nz=33, law=law, periodic=periodic)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    for seed, q in ((5, T.state(c, seed=5)), (6, zeros_state(c, 6))):
        for m in (mask, None):
            assert_bitwise(f'{periodic}-{law}-{seed}-{m is None}', run('fused', q, c, m),
                           run('split', q, c, m, **settings))


@pytest.mark.parametrize('settings', SETTINGS, ids=lambda s: ','.join(f'{k}={v}' for k, v in s.items()) or 'default')
@pytest.mark.parametrize('shape', [(37, 29, 19), (70, 17, 5), (9, 12, 2), (33, 8, 7)])
def test_tile_tails_and_thin_slabs(settings, shape):
    nx, ny, nz = shape
    for periodic in ((), ('x', 'y', 'z')):
        # CaseConfig3D needs >= 8 cells per axis; the kernels only see q's shape, so a thinner slab
        # runs on a config of >= 9 cells with a synthetic viscous mask.
        c = T.config(nx=max(nx, 9), ny=max(ny, 9), nz=max(nz, 9), periodic=periodic)
        if (nx, ny, nz) == (c.nx, c.ny, c.nz):
            mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
        else:
            g = torch.Generator(device='cuda').manual_seed(nx + ny + nz)
            mask = torch.rand((nz, ny, nx), device='cuda', generator=g) < .6
        q = zeros_state(c, 11, shape=(nz, ny, nx))
        assert_bitwise(f'{shape}-{periodic}', run('fused', q, c, mask), run('split', q, c, mask, **settings))


@pytest.mark.parametrize('rank', (0, 1))
def test_stretched_slabs(rank):
    c = S.stretched(backend='torch', device='cuda')
    local_config, coefficients, owned_slice = T.slab(c, rank)
    mask = coefficients.viscosity_mask
    for q in (T.state(local_config, seed=13 + rank), zeros_state(local_config, 17 + rank)):
        split = run('split', q, local_config, mask)
        assert_bitwise(f'stretched-r{rank}', run('fused', q, local_config, mask), split)
        reference = prepare_streamed_energy_fields(q, local_config, mask)
        for name, a, b in zip(NAMES, reference, split):
            scale = float(a.abs().max())
            diff = float((a - b).abs().max())
            assert diff == 0.0 or diff <= 1e-12 * scale, (name, diff, scale)


def test_nan_and_inf_cells():
    c = T.config(nx=40, ny=36, nz=33)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    q = zeros_state(c, 21)
    q[:, 16, 18, 20] = float('nan')
    q[1, 10, 10, 10] = float('inf')
    for settings in SETTINGS:
        assert_bitwise(f'nan-{settings}', run('fused', q, c, mask), run('split', q, c, mask, **settings))


def test_mode_switch():
    saved = os.environ.get('PCC_CUTE_PREPARE')
    try:
        os.environ.pop('PCC_CUTE_PREPARE', None)
        assert P.prepare_mode() == 'fused'
        os.environ['PCC_CUTE_PREPARE'] = ' Split '
        assert P.prepare_mode() == 'split'
        os.environ['PCC_CUTE_PREPARE'] = 'bogus'
        with pytest.raises(ValueError):
            P.prepare_mode()
    finally:
        if saved is None:
            os.environ.pop('PCC_CUTE_PREPARE', None)
        else:
            os.environ['PCC_CUTE_PREPARE'] = saved


@pytest.mark.parametrize('mode', ('split', 'fused'))
@pytest.mark.parametrize('periodic,law', [((), 'sutherland'), (('x', 'y', 'z'), 'constant')])
def test_strain_layout_is_the_gradient_sums(mode, periodic, law):
    """strain=True: S_k = G_ij + G_ji (STRAIN_PAIRS order) bit for bit, other outputs unchanged."""
    c = T.config(nx=40, ny=36, nz=33, law=law, periodic=periodic)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    q = zeros_state(c, 31)
    ref = run(mode, q, c, mask)
    saved = os.environ.get('PCC_CUTE_PREPARE')
    os.environ['PCC_CUTE_PREPARE'] = mode
    try:
        out = P.prepare_streamed_energy_fields_cute(q, c, mask, strain=True)
    finally:
        if saved is None:
            os.environ.pop('PCC_CUTE_PREPARE', None)
        else:
            os.environ['PCC_CUTE_PREPARE'] = saved
    g = ref[3]
    s_ref = torch.stack([g[i, j] + g[j, i] for i, j in P.STRAIN_PAIRS])
    assert tuple(out[3].shape) == (6,) + tuple(g.shape[2:])
    assert_bitwise(f'strain-{mode}', ref[:3] + (s_ref,) + ref[4:], out)


@pytest.mark.parametrize('rank', (0, 1))
def test_strain_layout_on_stretched_slabs(rank):
    c = S.stretched(backend='torch', device='cuda')
    local_config, coefficients, owned_slice = T.slab(c, rank)
    mask = coefficients.viscosity_mask
    q = zeros_state(local_config, 41 + rank)
    ref = run('split', q, local_config, mask)
    os.environ['PCC_CUTE_PREPARE'] = 'split'
    try:
        out = P.prepare_streamed_energy_fields_cute(q, local_config, mask, strain=True)
    finally:
        os.environ.pop('PCC_CUTE_PREPARE', None)
    g = ref[3]
    s_ref = torch.stack([g[i, j] + g[j, i] for i, j in P.STRAIN_PAIRS])
    assert_bitwise(f'strain-stretched-r{rank}', ref[:3] + (s_ref,) + ref[4:], out)


@pytest.mark.parametrize('lean', (False, True))
def test_division_guard_is_bitwise_on_valid_states(lean, monkeypatch):
    """PCC_PREPARE_DIV_GUARD=1: u, v, w of kernel A without the slow path for +-0 momentum, same bits."""
    c = T.config(nx=40, ny=36, nz=33)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    q = zeros_state(c, 31)
    q[1:4, 5:9] = 0.0                                  # planes of an axial-free-stream-like state
    q[2, 12] = -0.0
    q[3, :, 3] = -0.0
    monkeypatch.setenv('PCC_CUTE_PREPARE', 'split')
    monkeypatch.delenv('PCC_PREPARE_DIV_GUARD', raising=False)
    plain = P.prepare_streamed_energy_fields_cute(q, c, mask, strain=True, lean=lean)
    monkeypatch.setenv('PCC_PREPARE_DIV_GUARD', '1')
    guarded = P.prepare_streamed_energy_fields_cute(q, c, mask, strain=True, lean=lean)
    for name, a, b in zip(NAMES, plain, guarded):
        if a is None or b is None:
            assert a is None and b is None, name
            continue
        assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)), name
