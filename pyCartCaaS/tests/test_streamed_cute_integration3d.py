"""make_compiled_streamed_energy_rhs with energy_kernel_backend='cute_dsl' vs 'triton' (fused path):
CuTe prepare + CuTe direction kernels against Triton direction kernels + compiled prepare, on the
thesis stretched mesh with nonlinear-PML auxiliary state, memory (k=None) and SSPRK3 stages 1/2/3,
for z slabs (rank 0 and 1 of 2) and the global grid."""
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
    pytest.skip('CUDA device required', allow_module_level=True)

import test_fused_energy_triton3d as T  # noqa: E402
import test_stretched_mesh3d as S  # noqa: E402
from pycartcaas.core3d.energy_streaming import make_compiled_streamed_energy_rhs  # noqa: E402


def close(tag, a, b, tol=1e-12):
    scale = float(a.abs().max())
    diff = float((a - b).abs().max())
    rel = diff / scale if scale else 0.0
    print(f'CMP {tag}: max_abs={diff:.3e} rel={rel:.3e} scale={scale:.3e}')
    assert rel <= tol or diff == 0.0, (tag, diff, rel)


def variant(c, backend):
    return dataclasses.replace(c, energy_kernel_backend=backend)


@pytest.mark.parametrize('k', (None, 1, 2, 3))
@pytest.mark.parametrize('rank', (0, 1, None))
def test_cute_backend_matches_triton(rank, k):
    base = S.stretched(backend='torch', device='cuda', streamed_energy_rhs=True, compile_rhs=True,
                       fused_energy_kernels=True)
    if rank is None:
        config, coefficients, owned_slice = base, T.PMLCoefficients.build(base, T.BACKEND), None
    else:
        config, coefficients, owned_slice = T.slab(base, rank)
    q = T.state(config, seed=21)
    shape = tuple(T.owned(q, owned_slice).shape)
    rng = np.random.default_rng(3)
    support = [coefficients.sigma[j] > 0 for j in range(3)]
    if owned_slice is not None:
        support[2] = support[2][owned_slice]
    aux = torch.stack([torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support[j]
                       for j in range(3)]).contiguous()
    aux0 = torch.stack([torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support[j]
                        for j in range(3)]).contiguous()
    dt = torch.tensor(9.1e-4, dtype=torch.float64, device='cuda')
    results = {}
    for backend in ('triton', 'cute_dsl'):
        c = variant(config, backend)
        evaluate = make_compiled_streamed_energy_rhs(c, coefficients=coefficients, owned_slice=owned_slice)
        out = torch.empty(shape, dtype=torch.float64, device='cuda')
        current = aux.clone()
        if k is None:
            result, memory = evaluate(q, current, out=out)
            results[backend] = (result.clone(), memory.clone())
        elif k == 1:
            target = torch.full_like(aux, float('nan'))
            evaluate(q, current, out=out, stage=(1, None, target, dt))
            results[backend] = (out.clone(), target.clone())
        else:
            evaluate(q, current, out=out, stage=(k, aux0, current, dt))
            results[backend] = (out.clone(), current.clone())
    (ra, aa), (rb, ab) = results['triton'], results['cute_dsl']
    tag = f'rank{rank}-k{k}'
    close(tag + '-rhs', ra, rb)
    close(tag + '-aux', aa, ab)
