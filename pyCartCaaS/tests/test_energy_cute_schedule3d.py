"""CuTe energy kernel schedules (S viscous skip, B batched epilogue, K register cap, H division guard,
X reciprocal division) are bitwise-identical.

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
from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields  # noqa: E402

SCHEDULES = ('', 'S', 'B', 'BS', 'K', 'BSK', 'H', 'BSH', 'BSKH', 'V', 'BSHV', 'X', 'BSHX')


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
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    assert bool((common[2] == 0).any()), 'the slab must contain mu == 0 (absorbing) cells'
    shape = T.owned(q, owned_slice).shape
    support = coefficients.sigma[j] > 0
    support = T.owned(support, owned_slice) if j == 2 else support
    rng = np.random.default_rng(11 + j)
    current = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    rollback = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    layer = T.boxes_from_sigma(coefficients.sigma[j], j, owned_slice)
    dt = torch.tensor(7.1e-4, dtype=torch.float64, device='cuda')
    start = torch.mul(T.owned(q, owned_slice), 0).contiguous()   # production out initialisation

    def run():
        cur = [(lo, hi, T.along(current, j, lo, hi).contiguous()) for lo, hi in layer]
        old = [(lo, hi, T.along(rollback, j, lo, hi).contiguous()) for lo, hi in layer]
        out = start.clone()
        pml = dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j], reference=coefficients.reference)
        if not layer:
            pml['aux'] = []
            if k is None:
                pml['memory'] = []
            else:
                pml['stage'] = (k, None if k == 1 else [], [] if k == 1 else None, dt)
            energy_cute.fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out, pml=pml)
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
        energy_cute.fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out, pml=pml)
        return out, [box for _, _, box in written]

    results = {}
    for letters in SCHEDULES:
        _with(monkeypatch, letters)
        results[letters] = run()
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
    common = prepare_streamed_energy_fields(q, c, None)
    start = torch.randn((5,) + c.shape, dtype=torch.float64, device='cuda') * 1e-3
    results = {}
    for letters in SCHEDULES:
        _with(monkeypatch, letters)
        out = start.clone()
        energy_cute.fused_energy_direction(q, common, c, j, out=out)
        results[letters] = out
    for letters, out in results.items():
        assert torch.equal(_bits(out), _bits(results[''])), (letters, j)


def test_edge_classification_follows_the_z_layers():
    c = S.stretched(backend='torch', device='cuda')
    width = c.absorbing_cells
    local_config, _, owned_slice = T.slab(c, 0)
    z_off, zo = owned_slice.start, owned_slice.stop - owned_slice.start
    assert energy_cute._meets_z_layer(local_config, z_off, zo)
    # One-plane windows of the same slab config: the first plane past the bottom layer is interior,
    # the last plane of the layer is not.
    first = int(local_config.global_z_first)
    assert c.nz - width > width + 1
    assert not energy_cute._meets_z_layer(local_config, width - first, 1)
    assert energy_cute._meets_z_layer(local_config, width - 1 - first, 1)


def test_schedule_env_is_validated(monkeypatch):
    monkeypatch.setenv(energy_cute.SCHEDULE_ENV, 'edge=BS,BS')
    with pytest.raises(ValueError):
        energy_cute._schedule_table()
    monkeypatch.setenv(energy_cute.SCHEDULE_ENV, 'edge=BS,BS,Z')   # (Q is a letter since the e5 round)
    with pytest.raises(ValueError):
        energy_cute._schedule_table()
    monkeypatch.setenv(energy_cute.SCHEDULE_ENV, 'interior=S,,B')
    assert energy_cute._schedule_table()['interior'] == ('S', '', 'B')
