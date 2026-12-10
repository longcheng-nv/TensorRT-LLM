"""Channel WMLES driver (examples/three_dimensional/run_channel_wmles.py) on CPU with the reference operators: a few
steps with the wall model and with the no-slip IB on a small grid (walls, body force, statistics plumbing)."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
pytest.importorskip('torch')


def driver():
    spec = importlib.util.spec_from_file_location('run_channel_wmles', REPO / 'examples/three_dimensional/run_channel_wmles.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('wall,solver', (('model', 'direct'), ('noslip', 'direct'), ('model', 'torch_resident')))
def test_channel_driver_runs_on_cpu(wall, solver, tmp_path):
    summary = driver().main(['--wall', wall, '--plain', '--device', 'cpu', '--cells', '16', '--outside', '6',
                             '--nx', '16', '--nz', '12', '--max-steps', '6', '--sample', '2',
                             '--average-fraction', '1.0', '--ib-solver', solver, '--out', str(tmp_path)])
    assert summary['samples_averaged'] >= 2
    assert summary['U_b'] > 0
    hist = summary['history']
    assert all(row['force_x'] > 0 for row in hist)            # the flow drags the walls downstream
    if wall == 'model':
        assert all(row['u_tau_model'] > 0 for row in hist)
    assert (tmp_path / 'channel.json').exists()
