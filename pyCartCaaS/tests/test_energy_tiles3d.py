"""PCC_CUTE_ENERGY_TILES: any tile (L x B) of a CuTe energy direction kernel gives the bits of the default tile.

Production letters (the architecture's default schedule table) on the stretched thesis mesh with nonlinear-PML
boxes, every SSPRK stage, edge and interior slabs, the 3 x 3 gradient and the symmetric strain input, init on
and off.  Needs a CUDA device and nvidia-cutlass-dsl.
"""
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

TILES = {0: ('x=256x1', 'x=64x4'), 1: ('y=64x8', 'y=16x32'), 2: ('z=64x8', 'z=16x32')}


def _bits(t):
    return t.contiguous().view(torch.int64)


@pytest.mark.parametrize('rank', (0, 1))
@pytest.mark.parametrize('k', (None, 1, 3))
@pytest.mark.parametrize('j', (0, 1, 2))
def test_tiles_are_bitwise_the_default_tile(j, k, rank, monkeypatch):
    monkeypatch.delenv(energy_cute.SCHEDULE_ENV, raising=False)
    c = S.stretched(backend='torch', device='cuda')
    local_config, coefficients, owned_slice = T.slab(c, rank)
    q = T.state(local_config, seed=71 + rank)
    q[1, 2:5] = -q[1, 2:5]
    plain = prepare_streamed_energy_fields_cute(q, local_config, coefficients.viscosity_mask)
    strain = prepare_streamed_energy_fields_cute(q, local_config, coefficients.viscosity_mask, strain=True)
    shape = T.owned(q, owned_slice).shape
    support = coefficients.sigma[j] > 0
    support = T.owned(support, owned_slice) if j == 2 else support
    rng = np.random.default_rng(17 + j)
    current = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    rollback = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    layer = T.boxes_from_sigma(coefficients.sigma[j], j, owned_slice)
    dt = torch.tensor(7.1e-4, dtype=torch.float64, device='cuda')
    start = torch.mul(T.owned(q, owned_slice), 0).contiguous()

    def run(common, init):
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

    for common in (plain, strain):
        for init in ((False, True) if j == 0 else (False,)):
            monkeypatch.delenv(energy_cute.TILES_ENV, raising=False)
            out0, boxes0 = run(common, init)
            for tile in TILES[j]:
                monkeypatch.setenv(energy_cute.TILES_ENV, tile)
                out, boxes = run(common, init)
                assert torch.equal(_bits(out), _bits(out0)), (tile, j, k, rank, init)
                for a, b in zip(boxes, boxes0):
                    assert torch.equal(_bits(a), _bits(b)), (tile, j, k, rank, init, 'aux')


def test_tile_env_is_validated(monkeypatch):
    monkeypatch.setenv(energy_cute.TILES_ENV, 'y=64x8,z=32x16')
    assert energy_cute._tile(1) == (64, 8) and energy_cute._tile(2) == (32, 16) and energy_cute._tile(0) == (128, 2)
    for bad in ('y=63x8', 'y=64x5', 'w=64x8', 'y=64', 'y=7x7'):
        monkeypatch.setenv(energy_cute.TILES_ENV, bad)
        with pytest.raises(ValueError):
            energy_cute._tile(1)
