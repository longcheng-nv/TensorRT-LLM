"""CuTe DSL fused energy kernel: the Triton kernel's reference test-suite plus direct
Triton-vs-CuTe comparisons on the thesis stretched mesh with PML boxes and SSPRK3 stages.

Needs a CUDA device and nvidia-cutlass-dsl.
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
    pytest.skip('CUDA device required', allow_module_level=True)

import test_fused_energy_triton3d as T  # noqa: E402
import test_stretched_mesh3d as S  # noqa: E402
from pycartcaas.core3d import energy_cute, energy_triton  # noqa: E402
from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields  # noqa: E402

# Every reference test of the Triton kernel now exercises the CuTe kernel.
T.fused_energy_direction = energy_cute.fused_energy_direction
for _name in dir(T):
    if _name.startswith('test_'):
        globals()[_name] = getattr(T, _name)

TOL = 1e-12


def _compare(name, a, b):
    scale = float(a.abs().max())
    diff = float((a - b).abs().max())
    rel = diff / scale if scale else 0.0
    print(f'CMP {name}: max_abs={diff:.3e} rel={rel:.3e} scale={scale:.3e} bitwise={bool(torch.equal(a, b))}')
    assert rel <= TOL or diff == 0.0, (name, diff, rel)


@pytest.mark.parametrize('rank', (0, 1))
@pytest.mark.parametrize('k', (None, 1, 2, 3))
@pytest.mark.parametrize('j', (0, 1, 2))
def test_stretched_slab_cute_matches_triton(j, k, rank):
    c = S.stretched(backend='torch', device='cuda')
    local_config, coefficients, owned_slice = T.slab(c, rank)
    q = T.state(local_config, seed=31 + rank)
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    shape = T.owned(q, owned_slice).shape
    support = coefficients.sigma[j] > 0
    support = T.owned(support, owned_slice) if j == 2 else support
    rng = np.random.default_rng(7 + j)
    current = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    rollback = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
    layer = T.boxes_from_sigma(coefficients.sigma[j], j, owned_slice)
    dt = torch.tensor(7.1e-4, dtype=torch.float64, device='cuda')
    start = torch.randn(shape, dtype=torch.float64, device='cuda') * 1e-3

    def run(kernel):
        cur = [(lo, hi, T.along(current, j, lo, hi).contiguous()) for lo, hi in layer]
        old = [(lo, hi, T.along(rollback, j, lo, hi).contiguous()) for lo, hi in layer]
        out = start.clone()
        if not layer:
            pml = dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j], reference=coefficients.reference, aux=[])
            if k is None:
                pml['memory'] = []
            else:
                pml['stage'] = (k, None if k == 1 else [], [] if k == 1 else None, dt)
            kernel(q, common, local_config, j, owned_slice=owned_slice, out=out, pml=pml)
            return out, []
        pml = dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j], reference=coefficients.reference, aux=cur)
        if k is None:
            written = [(lo, hi, torch.full_like(box, float('nan'))) for lo, hi, box in cur]
            pml['memory'] = written
        elif k == 1:
            written = [(lo, hi, torch.full_like(box, float('nan'))) for lo, hi, box in cur]
            pml['stage'] = (1, None, written, dt)
        else:
            written = cur
            pml['stage'] = (k, old, None, dt)
        kernel(q, common, local_config, j, owned_slice=owned_slice, out=out, pml=pml)
        return out, [box for _, _, box in written]

    out_t, boxes_t = run(energy_triton.fused_energy_direction)
    out_c, boxes_c = run(energy_cute.fused_energy_direction)
    tag = f'stretched-r{rank}-j{j}-k{k}'
    _compare(tag + '-out', out_t, out_c)
    for n, (a, b) in enumerate(zip(boxes_t, boxes_c)):
        _compare(f'{tag}-box{n}', a, b)


@pytest.mark.parametrize('j', (0, 1, 2))
def test_stretched_plain_cute_matches_triton(j):
    c = S.stretched(backend='torch', device='cuda')
    q = T.state(c, seed=41)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    common = prepare_streamed_energy_fields(q, c, mask)
    start = torch.randn((5,) + c.shape, dtype=torch.float64, device='cuda') * 1e-3
    out_t, out_c = start.clone(), start.clone()
    energy_triton.fused_energy_direction(q, common, c, j, out=out_t)
    energy_cute.fused_energy_direction(q, common, c, j, out=out_c)
    _compare(f'stretched-plain-j{j}', out_t, out_c)
