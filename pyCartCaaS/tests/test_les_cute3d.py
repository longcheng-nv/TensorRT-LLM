"""Explicit LES in the CuTe path (prepare_cute kernel B) against the Torch reference (core3d/sgs.py).

* prepare_streamed_energy_fields_cute with les_model = smagorinsky / wale / vreman: mu (= mu + rho nu_t, zero in the
  absorbing layers) and kappa (= mu_eff / den) match the Torch prepare within FMA round-off on the stretched-mesh
  PML slabs and on a periodic uniform box, for the strain and gradient layouts and lean / full kappa; every other
  output is bit-identical to the same prepare without LES.
* make_compiled_streamed_energy_rhs: CuTe (CuTe prepare + kernels) against Triton (compiled Torch prepare + kernels)
  with LES on, memory and SSPRK stages, slabs and the global grid.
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
    pytest.skip('CUDA device required', allow_module_level=True)

import test_fused_energy_triton3d as T  # noqa: E402
import test_stretched_mesh3d as S  # noqa: E402
from pycartcaas.core3d import prepare_cute as P  # noqa: E402
from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402
from pycartcaas.core3d.energy_streaming import make_compiled_streamed_energy_rhs, prepare_streamed_energy_fields  # noqa: E402

MODELS = ('smagorinsky', 'wale', 'vreman')


def close(tag, a, b, tol=1e-12):
    scale = float(a.abs().max())
    diff = float((a - b).abs().max())
    rel = diff / scale if scale else 0.0
    assert rel <= tol or diff == 0.0, (tag, diff, rel)


def bits(t):
    return t.contiguous().view(torch.int64)


def split_prepare(q, c, mask, strain, lean, monkeypatch):
    monkeypatch.setenv('PCC_CUTE_PREPARE', 'split')
    return P.prepare_streamed_energy_fields_cute(q, c, mask, strain=strain, lean=lean)


def cases():
    stretched = S.stretched(backend='torch', device='cuda')
    for rank in (0, 1, None):
        if rank is None:
            yield 'stretched-global', stretched, T.PMLCoefficients.build(stretched, T.BACKEND).viscosity_mask
        else:
            cfg, coefficients, _ = T.slab(stretched, rank)
            yield f'stretched-slab{rank}', cfg, coefficients.viscosity_mask
    box = CaseConfig3D(nx=24, ny=20, nz=18, length_x=2., length_y=5 / 3, length_z=1.5, ns_flag=1,
                       viscous_scheme='energy_stable', periodic_axes=('x', 'y', 'z'), backend='torch', device='cuda',
                       freestream_velocity=(0., 0., .1))
    yield 'periodic-box', box, None


@pytest.mark.parametrize('model', MODELS)
def test_cute_prepare_matches_torch_reference(model, monkeypatch):
    for tag, cfg, mask in cases():
        q = T.state(cfg, seed=17)
        les = dataclasses.replace(cfg, les_model=model)
        ref = prepare_streamed_energy_fields(q, les, mask)
        plain_ref = prepare_streamed_energy_fields(q, cfg, mask)
        assert float((ref[2] - plain_ref[2]).max()) > 0, (tag, 'the eddy viscosity must be active')
        for strain in (True, False):
            for lean in ((False, True) if strain else (False,)):
                out = split_prepare(q, les, mask, strain, lean, monkeypatch)
                plain = split_prepare(q, cfg, mask, strain, lean, monkeypatch)
                close(f'{tag}-{model}-mu-s{strain}-l{lean}', ref[2], out[2])
                if not lean:
                    close(f'{tag}-{model}-kappa-s{strain}', ref[5], out[5])
                    # (tensor / tensor: a CUDA tensor / Python-scalar division multiplies by the reciprocal)
                    den = torch.full_like(out[2], (cfg.gamma - 1) * cfg.prandtl)
                    assert torch.equal(bits(out[5]), bits(out[2] / den)), (tag, model, 'kappa = mu_eff / den')
                if mask is not None:
                    m = mask.expand_as(out[2])
                    assert bool((out[2][~m] == 0).all()), (tag, model, 'masked eddy viscosity')
                fields = out[0][[0, 1, 2, 4]] if lean else out[0]
                fields_plain = plain[0][[0, 1, 2, 4]] if lean else plain[0]
                assert torch.equal(bits(fields), bits(fields_plain)), (tag, model, 'fields')
                for k in (1, 3, 4):
                    assert torch.equal(bits(out[k]), bits(plain[k])), (tag, model, k)


@pytest.mark.parametrize('k', (None, 2))
@pytest.mark.parametrize('rank', (0, None))
@pytest.mark.parametrize('model', MODELS)
def test_cute_rhs_matches_triton_with_les(model, rank, k):
    base = S.stretched(backend='torch', device='cuda', streamed_energy_rhs=True, compile_rhs=True,
                       fused_energy_kernels=True, les_model=model)
    if rank is None:
        config, coefficients, owned_slice = base, T.PMLCoefficients.build(base, T.BACKEND), None
    else:
        config, coefficients, owned_slice = T.slab(base, rank)
    q = T.state(config, seed=23)
    shape = tuple(T.owned(q, owned_slice).shape)
    rng = np.random.default_rng(5)
    support = [coefficients.sigma[j] > 0 for j in range(3)]
    if owned_slice is not None:
        support[2] = support[2][owned_slice]
    aux = torch.stack([torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support[j]
                       for j in range(3)]).contiguous()
    aux0 = aux.clone() * (1 - 1e-3)
    dt = torch.tensor(9.1e-4, dtype=torch.float64, device='cuda')
    results = {}
    for backend in ('triton', 'cute_dsl'):
        c = dataclasses.replace(config, energy_kernel_backend=backend)
        evaluate = make_compiled_streamed_energy_rhs(c, coefficients=coefficients, owned_slice=owned_slice)
        out = torch.empty(shape, dtype=torch.float64, device='cuda')
        current = aux.clone()
        if k is None:
            result, memory = evaluate(q, current, out=out)
            results[backend] = (result.clone(), memory.clone())
        else:
            evaluate(q, current, out=out, stage=(k, aux0.clone(), current, dt))
            results[backend] = (out.clone(), current.clone())
    (ra, aa), (rb, ab) = results['triton'], results['cute_dsl']
    close(f'{model}-rank{rank}-k{k}-rhs', ra, rb, tol=1e-11)
    close(f'{model}-rank{rank}-k{k}-aux', aa, ab, tol=1e-11)
