"""CuTe DSL fused preparation vs energy_streaming.prepare_streamed_energy_fields (Torch reference)."""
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
    pytest.skip('CUDA device required', allow_module_level=True)

import test_fused_energy_triton3d as T  # noqa: E402
import test_stretched_mesh3d as S  # noqa: E402
from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields  # noqa: E402
from pycartcaas.core3d.prepare_cute import prepare_streamed_energy_fields_cute  # noqa: E402

NAMES = ('fields', 'pressure', 'mu', 'gradient', 'divergence', 'kappa')


def compare(tag, reference, candidate, tol=1e-12):
    for name, a, b in zip(NAMES, reference, candidate):
        assert tuple(a.shape) == tuple(b.shape), (tag, name, a.shape, b.shape)
        scale = float(a.abs().max())
        diff = float((a - b).abs().max())
        rel = diff / scale if scale else 0.0
        print(f'CMP {tag}-{name}: max_abs={diff:.3e} rel={rel:.3e} scale={scale:.3e} bitwise={bool(torch.equal(a, b))}')
        assert rel <= tol or diff == 0.0, (tag, name, diff, rel)


@pytest.mark.parametrize('periodic,law', [((), 'sutherland'), (('x', 'y', 'z'), 'constant'), (('y',), 'sutherland')])
def test_plain_config(periodic, law):
    c = T.config(nx=40, ny=36, nz=33, law=law, periodic=periodic)
    q = T.state(c, seed=5)
    mask = T.PMLCoefficients.build(c, T.BACKEND).viscosity_mask
    compare(f'plain-{"".join(periodic) or "none"}-{law}', prepare_streamed_energy_fields(q, c, mask),
            prepare_streamed_energy_fields_cute(q, c, mask))
    compare(f'plain-nomask-{law}', prepare_streamed_energy_fields(q, c, None),
            prepare_streamed_energy_fields_cute(q, c, None))


@pytest.mark.parametrize('rank', (0, 1))
def test_stretched_slab(rank):
    c = S.stretched(backend='torch', device='cuda')
    local_config, coefficients, owned_slice = T.slab(c, rank)
    q = T.state(local_config, seed=13 + rank)
    mask = coefficients.viscosity_mask
    compare(f'stretched-slab-r{rank}', prepare_streamed_energy_fields(q, local_config, mask),
            prepare_streamed_energy_fields_cute(q, local_config, mask))


def test_reference_flags_require_all_conserved_words_and_actual_prepared_stresses(monkeypatch):
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.pml import reference_vector

    monkeypatch.setenv('PCC_CUTE_PREPARE', 'split')
    cfg = CaseConfig3D(nx=23, ny=19, nz=17, ns_flag=True, viscous_scheme='energy_stable',
                       les_model='wale', periodic_axes='xyz')
    ref = torch.as_tensor(reference_vector(cfg), device='cuda').view(5, 1, 1, 1)
    q = ref.expand(5, 17, 19, 23).contiguous()
    q[2, 6, 8, 9] += .03125
    if float(ref[1, 0, 0, 0]) == 0.:
        q[1, 4, 3, 5] = -0.
    args = dict(strain=True, lean=True, omit_pressure=True, stress=True)
    ordinary = prepare_streamed_energy_fields_cute(q, cfg, **args)
    proof = prepare_streamed_energy_fields_cute(q, cfg, **args, reference_proof=True)
    same = (q.view(torch.int64) == ref.view(torch.int64)).all(dim=0)
    mu = ordinary[2]
    expected = same & (ordinary[3] == 0).all(dim=0) & ((mu == 0) | ((mu > 2.**-250) & (mu < 2.**100)))
    assert torch.equal(expected, proof[0][3] == 1.)
    for component in (0, 1, 2, 4):
        assert torch.equal(ordinary[0][component].view(torch.int64), proof[0][component].view(torch.int64))
    for component in (2, 3):
        assert torch.equal(ordinary[component].view(torch.int64), proof[component].view(torch.int64))
