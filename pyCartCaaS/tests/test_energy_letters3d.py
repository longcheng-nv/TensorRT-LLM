"""CuTe energy kernel schedule letters L (batched staging loads), M (in-place hyper face-viscosity cache),
P (paired cells) and U / A (K and kappa formed in-kernel) and the fused out initialisation (init=True:
out = owned(q)*0 + contribution) are bitwise-identical to the plain schedule, alone and combined with S / B / K / H.

Every letter combination of energy_cute.SCHEDULE must give the same bits (signed zeros included) as
the plain schedule on the thesis stretched mesh with nonlinear-PML boxes, for every SSPRK3 stage and
direction, on edge slabs (whose absorbing planes have mu == 0, so CTAs really take the skip) and on
the unmasked operator.  Needs a CUDA device and nvidia-cutlass-dsl.
"""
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
from pycartcaas.core3d import energy_cute  # noqa: E402
from pycartcaas.core3d.prepare_cute import prepare_streamed_energy_fields_cute  # noqa: E402

SCHEDULES = ('', 'L', 'M', 'P', 'U', 'A', 'LMP', 'UA', 'BSHLMUA', 'BSKHMUA', 'BSMUA', 'BSHMPUA', 'BSKHLMPUA', 'HM')
INIT = ('BSHLMUA', 'BSKHMUA', 'BSHMPUA', 'BSMUA', '')     # schedules also run with init=True


def _bits(t):
    return t.contiguous().view(torch.int64)


def _with(monkeypatch, letters):
    monkeypatch.setenv(energy_cute.SCHEDULE_ENV, f'edge={letters},{letters},{letters};'
                                                 f'interior={letters},{letters},{letters}')


@pytest.mark.parametrize('rank', (0, 1))
@pytest.mark.parametrize('k', (None, 1, 2, 3))
@pytest.mark.parametrize('j', (0, 1, 2))
def test_schedules_are_bitwise_identical_on_stretched_pml_slabs(j, k, rank, monkeypatch):
    c = S.stretched(backend='torch', device='cuda')
    local_config, coefficients, owned_slice = T.slab(c, rank)
    q = T.state(local_config, seed=53 + rank)
    q[1, 2:5] = -q[1, 2:5]          # negative momenta: out starts at -0 there
    # The CuTe prepare (used by the CuTe energy path): U forms K with its expression, so only its K is
    # reproduced bit for bit.
    common = prepare_streamed_energy_fields_cute(q, local_config, coefficients.viscosity_mask)
    assert bool((common[2] == 0).any()), 'the slab must contain mu == 0 (absorbing) cells'
    shape = T.owned(q, owned_slice).shape
    support = coefficients.sigma[j] > 0
    support = T.owned(support, owned_slice) if j == 2 else support
    rng = np.random.default_rng(11 + j)
    current = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    rollback = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    layer = T.boxes_from_sigma(coefficients.sigma[j], j, owned_slice)
    dt = torch.tensor(7.1e-4, dtype=torch.float64, device='cuda')
    start = torch.mul(T.owned(q, owned_slice), 0).contiguous()   # out initialisation of the streamed RHS

    def run(init=False):
        cur = [(lo, hi, T.along(current, j, lo, hi).contiguous()) for lo, hi in layer]
        old = [(lo, hi, T.along(rollback, j, lo, hi).contiguous()) for lo, hi in layer]
        out = torch.full_like(start, float('nan')) if init else start.clone()
        kw = {'init': True} if init else {}
        pml = dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j], reference=coefficients.reference)
        if not layer:
            pml['aux'] = []
            if k is None:
                pml['memory'] = []
            else:
                pml['stage'] = (k, None if k == 1 else [], [] if k == 1 else None, dt)
            energy_cute.fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out, pml=pml,
                                               **kw)
            return out, []
        pml['aux'] = cur
        if k is None:
            written = [(lo, hi, torch.full_like(box, float('nan'))) for lo, hi, box in cur]
            pml['memory'] = written
        elif k == 1:
            written = [(lo, hi, torch.full_like(box, float('nan'))) for lo, hi, box in cur]
            pml['stage'] = (1, None, written, dt)
        else:
            written = cur
            pml['stage'] = (k, old, None, dt)
        energy_cute.fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out, pml=pml,
                                           **kw)
        return out, [box for _, _, box in written]

    results = {}
    for letters in SCHEDULES:
        _with(monkeypatch, letters)
        results[letters] = run()
    for letters in INIT:
        _with(monkeypatch, letters)
        results['init:' + letters] = run(init=True)
    # Symmetric-strain layout (prepare strain=True): S_k = G_ij + G_ji replaces the gradient.
    g = common[3]
    strained = (common[0], common[1], common[2],
                torch.stack([g[a, b] + g[b, a] for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]).contiguous(),
                common[4], common[5])
    plain = common
    common = strained
    for letters in ('', 'BSHLMUA', 'BSKHMUA', 'BSMUA', 'BSHMPUA'):
        _with(monkeypatch, letters)
        results['strain:' + letters] = run()
    _with(monkeypatch, 'BSHLMUA')
    results['strain-init:BSHLMUA'] = run(init=True)
    common = plain
    out0, boxes0 = results['']
    for letters, (out, boxes) in results.items():
        assert torch.equal(_bits(out), _bits(out0)), (letters, j, k, rank)
        for a, b in zip(boxes, boxes0):
            assert torch.equal(_bits(a), _bits(b)), (letters, j, k, rank, 'aux')


@pytest.mark.parametrize('j', (0, 1, 2))
def test_schedules_are_bitwise_identical_without_mask(j, monkeypatch):
    """Unmasked viscosity: the skip vote never fires; the code paths must still agree bit for bit."""
    c = S.stretched(backend='torch', device='cuda')
    q = T.state(c, seed=61)
    common = prepare_streamed_energy_fields_cute(q, c, None)
    start = torch.randn((5,) + c.shape, dtype=torch.float64, device='cuda') * 1e-3
    results = {}
    for letters in SCHEDULES:
        _with(monkeypatch, letters)
        out = start.clone()
        energy_cute.fused_energy_direction(q, common, c, j, out=out)
        results[letters] = out
    for letters, out in results.items():
        assert torch.equal(_bits(out), _bits(results[''])), (letters, j)
    # init: out = q * 0 + contribution, with the plain schedule as reference
    _with(monkeypatch, '')
    ref = torch.mul(q, 0).contiguous()
    energy_cute.fused_energy_direction(q, common, c, j, out=ref)
    for letters in INIT:
        _with(monkeypatch, letters)
        out = torch.full_like(ref, float('nan'))
        energy_cute.fused_energy_direction(q, common, c, j, out=out, init=True)
        assert torch.equal(_bits(out), _bits(ref)), ('init', letters, j)
