"""Taylor-Green vortex driver (examples/three_dimensional/run_taylor_green.py) on CPU with the reference operators:
initial kinetic energy V0^2 / 8, monotone decay, positive enstrophy dissipation, and LES eddy-viscosity statistics."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
pytest.importorskip('torch')


def driver():
    spec = importlib.util.spec_from_file_location('run_taylor_green', REPO / 'examples/three_dimensional/run_taylor_green.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('model', ('none', 'wale'))
def test_tgv_driver_runs_on_cpu(model, tmp_path):
    summary = driver().main(['--n', '16', '--model', model, '--plain', '--device', 'cpu', '--max-steps', '6',
                             '--sample', '2', '--t-end', '20', '--out', str(tmp_path)])
    samples = summary['samples']
    assert samples[0]['Ek'] == pytest.approx(0.125, rel=2e-3)
    ek = [r['Ek'] for r in samples]
    assert all(b < a for a, b in zip(ek, ek[1:]))
    assert all(r['eps_w'] > 0 for r in samples)
    if model != 'none':
        assert all(r['eps_t'] > 0 and r['mut_over_mu_max'] > 0 for r in samples)
    assert (tmp_path / 'tgv.json').exists()
