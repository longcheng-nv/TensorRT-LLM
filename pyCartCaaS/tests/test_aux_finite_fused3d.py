"""aux_isfinite_all with a fused predicate gives the eager answer for compact and dense auxiliaries,
including NaN / +inf / -inf in any direction box, and the distributed validation uses it."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pycartcaas.core3d import CaseConfig3D  # noqa: E402
from pycartcaas.core3d.pml_compact import CompactPMLAux, aux_isfinite_all  # noqa: E402

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def _config():
    return CaseConfig3D(nx=14, ny=12, nz=16, backend='torch', device='cpu', ns_flag=0,
                        boundary_condition='nonlinear_pml', pml_cells=4, pml_sigma_max=2.0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('compiled', (False, True))
def test_fused_predicate_matches_eager(device, compiled):
    c = _config()
    like = torch.zeros(1, dtype=torch.float64, device=device)
    aux = CompactPMLAux.zeros(c, (5, c.nz, c.ny, c.nx), like=like)
    aux.data.copy_(torch.randn(aux.data.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(5)))
    finite = (lambda d: d.isfinite().all())
    if compiled and device == 'cuda':
        finite = torch.compile(finite, fullgraph=True)
    dense = aux.to_dense()
    assert bool(aux_isfinite_all(aux, finite)) == bool(aux_isfinite_all(aux)) is True
    assert bool(aux_isfinite_all(dense, finite)) == bool(aux_isfinite_all(dense)) is True
    for direction in range(3):
        for box in aux.boxes[direction]:
            for poison in (float('nan'), float('inf'), float('-inf')):
                bad = aux.clone()
                bad.view(box).view(-1)[box.numel // 2] = poison
                assert bool(aux_isfinite_all(bad, finite)) is False
                assert bool(aux_isfinite_all(bad)) is False
                assert bool(aux_isfinite_all(bad.to_dense(), finite)) is False


def test_empty_storage_falls_back_to_eager():
    c = CaseConfig3D(nx=8, ny=8, nz=8, backend='torch', device='cpu', ns_flag=0, boundary_condition='farfield')
    like = torch.zeros(1, dtype=torch.float64)
    aux = CompactPMLAux.zeros(c, (5, 8, 8, 8), like=like)   # PML disabled: no boxes, empty storage
    assert aux.data.numel() == 0
    called = []
    assert bool(aux_isfinite_all(aux, lambda d: called.append(1) or d.isfinite().all())) is True
    assert not called
