"""core3d/prepare_cute.py, 2026-11-06 additions to the split prepare: lean=True (kernel A skips the K and kappa
planes) and the kernel B settings (cp.async staging SPLIT_ASYNC, the 48-plane column, the shared z ring SPLIT_ZQ,
incremental strain stores SPLIT_INC, other tiles) must reproduce the previous split prepare (register prefetch,
16-plane columns) BIT for bit (int64 views, signed zeros and NaN payloads included; K / kappa excluded under lean)
for periodic / non-periodic axes, both viscosity laws, with / without viscous mask, tile tails, slabs thinner than the
z stencil and the column depth, exact zeros, NaN / Inf cells and the stretched PML slabs. lean refuses the fused mode
and the gradient layout. End to end: make_compiled_streamed_energy_rhs (CuTe path, split prepare) with the default
energy schedule (letters U / A -> lean prepare) equals the same evaluate with U / A removed from the schedule (full
prepare, K / kappa read) bit for bit, memory and SSPRK stages 1-3, slabs 0 / 1.
CUDA + nvidia-cutlass-dsl."""
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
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
from pycartcaas.core3d import energy_cute as E  # noqa: E402
from pycartcaas.core3d import prepare_cute as P  # noqa: E402

NAMES = ('fields', 'pressure', 'mu', 'strain', 'divergence', 'kappa')
OLD = dict(SPLIT_ASYNC=False, SPLIT_PIPE=True, SPLIT_ZC=16, SPLIT_TY=4, SPLIT_INC=False, SPLIT_ZQ=False)
SETTINGS = [dict(), dict(SPLIT_ZQ=True), dict(SPLIT_INC=True), dict(SPLIT_TY=8, SPLIT_ZC=32),
            dict(SPLIT_ZC=5), dict(SPLIT_ASYNC=False, SPLIT_PIPE=False), dict(SPLIT_ZQ=True, SPLIT_ZC=7)]


def run(q, c, mask, lean=False, **settings):
    saved_env = os.environ.get('PCC_CUTE_PREPARE')
    saved = {k: getattr(P, k) for k in settings}
    os.environ['PCC_CUTE_PREPARE'] = 'split'
    for k, v in settings.items():
        setattr(P, k, v)
    try:
        return P.prepare_streamed_energy_fields_cute(q, c, mask, strain=True, lean=lean)
    finally:
        for k, v in saved.items():
            setattr(P, k, v)
        if saved_env is None:
            os.environ.pop('PCC_CUTE_PREPARE', None)
        else:
            os.environ['PCC_CUTE_PREPARE'] = saved_env


def assert_bitwise(tag, reference, candidate, lean):
    for name, a, b in zip(NAMES, reference, candidate):
        assert tuple(a.shape) == tuple(b.shape), (tag, name)
        if lean and name == 'kappa':
            continue
        if lean and name == 'fields':
            a, b = a[[0, 1, 2, 4]], b[[0, 1, 2, 4]]
        d = a.contiguous().view(torch.int64) != b.contiguous().view(torch.int64)
        assert not bool(d.any()), f'{tag}-{name}: {int(d.sum())} words differ, first {d.nonzero()[:3].tolist()}'


def zeros_state(c, seed, shape=None):
    q = T.state(c, shape=shape, seed=seed)
    nz, ny, nx = q.shape[1:]
    q[:, : max(1, nz // 3), : ny // 2, : nx // 2] = q[:, :1, :1, :1].clone()
    q[1, :, :, nx // 3] = 0.0
    q[2, nz // 2] = -0.0
    q[3, :, ny // 4, :] = 0.0
    return q.contiguous()


def check(tag, q, c, mask):
    ref = run(q, c, mask, **OLD)
    for settings in SETTINGS:
        for lean in (False, True):
            assert_bitwise(f'{tag}-{settings}-lean{lean}', ref, run(q, c, mask, lean=lean, **settings), lean)


@pytest.mark.parametrize('periodic,law', [((), 'sutherland'), (('x', 'y', 'z'), 'constant'), (('y',), 'sutherland')])
def test_lean_and_kernel_b_settings_bitwise(periodic, law):
    c = T.config(nx=40, ny=36, nz=57, law=law, periodic=periodic)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    for seed, q in ((5, T.state(c, seed=5)), (6, zeros_state(c, 6))):
        for m in (mask, None):
            check(f'{periodic}-{law}-{seed}-{m is None}', q, c, m)


@pytest.mark.parametrize('shape', [(37, 29, 19), (70, 17, 5), (9, 12, 2), (33, 8, 50), (12, 9, 97)])
def test_tile_tails_and_thin_slabs(shape):
    nx, ny, nz = shape
    for periodic in ((), ('x', 'y', 'z')):
        c = T.config(nx=max(nx, 9), ny=max(ny, 9), nz=max(nz, 9), periodic=periodic)
        if (nx, ny, nz) == (c.nx, c.ny, c.nz):
            mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
        else:
            g = torch.Generator(device='cuda').manual_seed(nx + ny + nz)
            mask = torch.rand((nz, ny, nx), device='cuda', generator=g) < .6
        check(f'{shape}-{periodic}', zeros_state(c, 11, shape=(nz, ny, nx)), c, mask)


@pytest.mark.parametrize('rank', (0, 1))
def test_stretched_slabs(rank):
    c = S.stretched(backend='torch', device='cuda')
    local_config, coefficients, owned_slice = T.slab(c, rank)
    mask = coefficients.viscosity_mask
    for q in (T.state(local_config, seed=13 + rank), zeros_state(local_config, 17 + rank)):
        check(f'stretched-r{rank}', q, local_config, mask)


def test_nan_and_inf_cells():
    c = T.config(nx=40, ny=36, nz=57)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    q = zeros_state(c, 21)
    q[:, 16, 18, 20] = float('nan')
    q[1, 40, 10, 10] = float('inf')
    check('nan-inf', q, c, mask)


def test_lean_is_validated():
    c = T.config(nx=12, ny=11, nz=10)
    q = T.state(c, seed=3)
    saved = os.environ.get('PCC_CUTE_PREPARE')
    try:
        os.environ['PCC_CUTE_PREPARE'] = 'fused'
        with pytest.raises(ValueError):
            P.prepare_streamed_energy_fields_cute(q, c, None, strain=True, lean=True)
        os.environ['PCC_CUTE_PREPARE'] = 'split'
        with pytest.raises(ValueError):
            P.prepare_streamed_energy_fields_cute(q, c, None, strain=False, lean=True)
    finally:
        if saved is None:
            os.environ.pop('PCC_CUTE_PREPARE', None)
        else:
            os.environ['PCC_CUTE_PREPARE'] = saved


def _strip(letters):
    return letters.replace('U', '').replace('A', '')


@pytest.mark.parametrize('k', (None, 1, 2, 3))
@pytest.mark.parametrize('rank', (0, 1))
def test_production_evaluate_lean_matches_full_prepare(rank, k, monkeypatch):
    from pycartcaas.core3d.energy_streaming import make_compiled_streamed_energy_rhs
    monkeypatch.setenv('PCC_CUTE_PREPARE', 'split')
    base = S.stretched(backend='torch', device='cuda', streamed_energy_rhs=True, compile_rhs=True,
                       fused_energy_kernels=True, energy_kernel_backend='cute_dsl')
    config, coefficients, owned_slice = T.slab(base, rank)
    q = T.state(config, seed=21 + rank)
    q[1, 2:5] = -q[1, 2:5]
    shape = tuple(T.owned(q, owned_slice).shape)
    rng = np.random.default_rng(7 + rank)
    support = [coefficients.sigma[j] > 0 for j in range(3)]
    support[2] = support[2][owned_slice]
    aux = torch.stack([torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support[j]
                       for j in range(3)]).contiguous()
    aux0 = torch.stack([torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support[j]
                        for j in range(3)]).contiguous()
    dt = torch.tensor(9.1e-4, dtype=torch.float64, device='cuda')
    table = E._schedule_table()
    full = ';'.join(f"{name}={','.join(_strip(e) for e in entries)}" for name, entries in table.items())
    results = {}
    for label, sched, register_pressure in (
            ('lean', None, False), ('full', full, False), ('register_pressure', None, True), ('stress', None, True)):
        monkeypatch.setenv('PCC_CUTE_PRESSURE_RECOMPUTE', '1' if register_pressure else '0')
        monkeypatch.setenv('PCC_CUTE_STORED_STRESS', '1' if label == 'stress' else '0')
        if sched is None:
            monkeypatch.delenv(E.SCHEDULE_ENV, raising=False)
        else:
            monkeypatch.setenv(E.SCHEDULE_ENV, sched)
        evaluate = make_compiled_streamed_energy_rhs(config, coefficients=coefficients, owned_slice=owned_slice)
        out = torch.full(shape, float('nan'), dtype=torch.float64, device='cuda')
        current = aux.clone()
        if k is None:
            result, memory = evaluate(q, current, out=out)
            results[label] = (result.clone(), memory.clone())
        elif k == 1:
            target = torch.full_like(aux, float('nan'))
            evaluate(q, current, out=out, stage=(1, None, target, dt))
            results[label] = (out.clone(), target.clone())
        else:
            evaluate(q, current, out=out, stage=(k, aux0, current, dt))
            results[label] = (out.clone(), current.clone())
    for label in ('lean', 'register_pressure', 'stress'):
        for a, b in zip(results[label], results['full']):
            assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)), (label, rank, k)


@pytest.mark.parametrize('k', (1, 2, 3))
def test_cartesian_owned_xy_preserves_unwritten_and_pitched_storage(k):
    from pycartcaas.core3d.pml import make_compiled_pml_rhs
    base = S.stretched(backend='torch', device='cuda', streamed_energy_rhs=True, compile_rhs=True,
                       fused_energy_kernels=True, energy_kernel_backend='cute_dsl')
    cfg, coefficients, zslice = T.slab(base, 0)
    q = zeros_state(cfg, 31)
    shape = tuple(T.owned(q, zslice).shape)
    _, nz, ny, nx = shape
    window = (1, nx-3, 3, ny-2)
    inside = torch.zeros(shape, dtype=torch.bool, device=q.device)
    inside[:,:,window[2]:window[3],window[0]:window[1]] = True
    generator = torch.Generator(device=q.device).manual_seed(7343)
    current = torch.randn((3,*shape), generator=generator, dtype=q.dtype, device=q.device)
    rollback = torch.randn((3,*shape), generator=generator, dtype=q.dtype, device=q.device)
    dt = q.new_tensor(1e-4)
    results = []
    for bounds in (None, window):
        run = make_compiled_pml_rhs(cfg, coefficients, owned_slice=zslice, owned_xy=bounds)
        pitch = q.new_full((5,nz+2,ny,nx), -2.25)
        out = pitch[:,:nz]
        aux = current.clone()
        target = q.new_full(current.shape, -3.75) if k == 1 else aux
        before = target.clone()
        run(q, aux, out=out, stage=(k, None if k == 1 else rollback, target, dt))
        assert bool((pitch[:,nz:] == -2.25).all())
        if bounds:
            assert bool((out[~inside] == -2.25).all())
            assert torch.equal(target[:,~inside].view(torch.int64), before[:,~inside].view(torch.int64))
        results.append((out[inside].view(torch.int64), target[:,inside].view(torch.int64)))
    for full, windowed in zip(*results):
        assert torch.equal(full, windowed)


def test_cached_width_factors_follow_metric_version_and_stream():
    hs = [torch.linspace(.003, .028, 73, device='cuda', dtype=torch.float64) for _ in range(3)]
    first = P._mesh_width_factors(hs)
    other = torch.cuda.Stream()
    with torch.cuda.stream(other):
        second = P._mesh_width_factors(hs)
        for h, a, b in zip(hs, first, second):
            assert a is b and torch.equal(b.view(torch.int64), h.pow(2/3).view(torch.int64))
    other.synchronize()
    hs[0].mul_(1.25)
    third = P._mesh_width_factors(hs)
    assert third[0] is not first[0] and third[1] is first[1]
    assert torch.equal(third[0].view(torch.int64), hs[0].pow(2/3).view(torch.int64))
