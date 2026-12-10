"""CuTe fused background filter (core3d/filter_cute.py) against the compiled-Torch padded passes.

filter_owned_cute(q, lower, upper) must equal Fz(Fy(Fx(.))) of numerics_gpu.filter_axis on the slab
padded with the three raw halo planes per side, up to FMA contraction (relative 1e-14), for
periodic and non-periodic x/y, tile tails in every axis, and through the distributed solver's
_filter_owned (single rank: reference planes at both physical z faces).
Needs a CUDA device and nvidia-cutlass-dsl.
"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
torch = pytest.importorskip('torch')
pytest.importorskip('cutlass')
if not torch.cuda.is_available():
    pytest.skip('CUDA required', allow_module_level=True)

from pycartcaas.core3d.filter_cute import filter_owned_cute  # noqa: E402
from pycartcaas.core3d.numerics_gpu import filter_axis  # noqa: E402

TOL = 1e-14


def _reference(q, lower, upper, sigma, px, py):
    padded = torch.cat((lower, q, upper), dim=1)
    padded = filter_axis(padded, sigma, -1, px)
    padded = filter_axis(padded, sigma, -2, py)
    padded = filter_axis(padded, sigma, -3, True)
    return padded[:, 3:-3]


@pytest.mark.parametrize('shape', [(37, 29, 41), (70, 17, 66), (5, 12, 9)])
@pytest.mark.parametrize('px,py', [(False, False), (True, False), (False, True), (True, True)])
def test_matches_padded_torch_passes(shape, px, py):
    zo, ny, nx = shape
    g = torch.Generator(device='cuda').manual_seed(zo + 3 * ny + 7 * nx)
    rnd = lambda *s: torch.randn(s, dtype=torch.float64, device='cuda', generator=g)  # noqa: E731
    q = 1 + .1 * rnd(5, zo, ny, nx)
    lower = 1 + .1 * rnd(5, 3, ny, nx)
    upper = 1 + .1 * rnd(5, 3, ny, nx)
    sigma = .0173
    ref = _reference(q, lower, upper, sigma, px, py)
    out = filter_owned_cute(q, lower, upper, sigma, periodic_x=px, periodic_y=py)
    diff = float((out - ref).abs().max())
    assert diff <= TOL * float(ref.abs().max()), (shape, px, py, diff)
    # Rim cells of a non-periodic axis are untouched by that axis' pass.
    if not px and not py:
        q2 = q.clone()
        out2 = filter_owned_cute(q2, lower, upper, 0.0, periodic_x=px, periodic_y=py)
        assert torch.equal(out2, q2)


def test_rejects_bad_buffers():
    q = torch.ones((5, 8, 10, 12), dtype=torch.float64, device='cuda')
    face = torch.ones((5, 3, 10, 12), dtype=torch.float64, device='cuda')
    with pytest.raises(ValueError):
        filter_owned_cute(q, face[:, :2].contiguous(), face, .01, periodic_x=False, periodic_y=False)
    with pytest.raises(ValueError):
        filter_owned_cute(q, face, face, .01, periodic_x=False, periodic_y=False, out=q)


@pytest.mark.parametrize('periodic', [(), ('x',), ('x', 'y', 'z')])
def test_distributed_single_rank_path_matches_torch_backend(periodic):
    from pycartcaas.core3d import CaseConfig3D, halo
    from pycartcaas.core3d.distributed import DistributedSolver3D
    nz = 20
    cfg = dict(nx=26, ny=21, nz=nz, backend='torch', device='cuda', ns_flag=0, boundary_condition='farfield',
               periodic_axes=periodic, filter_sigma=.021)
    reference = torch.tensor([1.123, .173, .093, -.231, 1.7865142857142862], dtype=torch.float64,
                             device='cuda').reshape(5, 1, 1, 1)
    q = 1 + .1 * torch.randn((5, nz, 21, 26), dtype=torch.float64, device='cuda',
                             generator=torch.Generator(device='cuda').manual_seed(9))
    results = {}
    for backend in ('torch', 'cute_dsl'):
        config = CaseConfig3D(**cfg, filter_backend=backend)
        solver = DistributedSolver3D.initialize(config)
        layout = halo.SlabLayout(nz, 21, 26, 0, 1, 6, 'cuda')
        solver.layout = layout; solver.rank = 0; solver.world_size = 1; solver.reference = reference
        solver.process_group = None
        solver.padded_q = q.new_empty(layout.padded_shape)
        solver._halo_workspace = halo.HaloWorkspace(q, layout, out=solver.padded_q)
        solver._overlap_filter_regions = None
        results[backend] = solver._filter_owned(q.clone()).clone()
    a, b = results['torch'], results['cute_dsl']
    assert float((a - b).abs().max()) <= TOL * float(a.abs().max()), periodic


@pytest.mark.parametrize('mode', ['1', 'async', 'async2', 'async3', 'async6'])
@pytest.mark.parametrize('shape', [(37, 29, 41), (70, 17, 66), (5, 12, 9), (33, 9, 40), (1, 8, 8)])
@pytest.mark.parametrize('px,py', [(False, False), (True, True)])
def test_pipelined_staging_is_bitwise(mode, shape, px, py, monkeypatch):
    """PCC_CUTE_FILTER_PIPE=1 (plane p + 1 staged in registers during the passes of plane p) and =asyncN (ring
    of N cp.async plane buffers) give the same bits as the plain staging."""
    zo, ny, nx = shape
    g = torch.Generator(device='cuda').manual_seed(11 + zo + ny + nx)
    rnd = lambda *s: torch.randn(s, dtype=torch.float64, device='cuda', generator=g)  # noqa: E731
    q = 1 + .1 * rnd(5, zo, ny, nx)
    lower = 1 + .1 * rnd(5, 3, ny, nx)
    upper = 1 + .1 * rnd(5, 3, ny, nx)
    monkeypatch.setenv('PCC_CUTE_FILTER_PIPE', '0')
    plain = filter_owned_cute(q, lower, upper, .0173, periodic_x=px, periodic_y=py)
    monkeypatch.setenv('PCC_CUTE_FILTER_PIPE', mode)
    piped = filter_owned_cute(q, lower, upper, .0173, periodic_x=px, periodic_y=py)
    assert torch.equal(plain.view(torch.int64), piped.view(torch.int64)), (mode, shape, px, py)


def test_pipe_mode_is_validated(monkeypatch):
    from pycartcaas.core3d import filter_cute
    for value, expected in (('0', (False, 0)), ('1', (True, 0)), ('async', (False, 4)), ('ASYNC3', (False, 3))):
        monkeypatch.setenv('PCC_CUTE_FILTER_PIPE', value)
        assert filter_cute._pipe_mode() == expected
    for value in ('2', 'async1', 'async9', 'fast'):
        monkeypatch.setenv('PCC_CUTE_FILTER_PIPE', value)
        with pytest.raises(ValueError):
            filter_cute._pipe_mode()
