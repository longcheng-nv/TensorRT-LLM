"""In-place sensor-gated CuTe DC filter passes vs adaptive_filter.adaptive_filter_axis."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
torch = pytest.importorskip('torch')
pytest.importorskip('cutlass')
if not torch.cuda.is_available():
    pytest.skip('CUDA device required', allow_module_level=True)

from pycartcaas.backend import get_backend  # noqa: E402
from pycartcaas.core3d import conservative  # noqa: E402
from pycartcaas.core3d.adaptive_filter import adaptive_filter_axis  # noqa: E402
from pycartcaas.core3d.dc_filter_cute import adaptive_filter_axis_inplace  # noqa: E402

GAMMA = 1.4


def shocky_state(shape, seed=1, jumps=True):
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    rho = 1 + .01 * np.sin(.3 * x + .2 * y + .25 * z)
    velocity = np.stack([.02 * np.cos(.2 * x - .3 * z), .015 * np.sin(.25 * y + .1 * x), .04 + 0 * x])
    pressure = 1 / GAMMA + .003 * np.cos(.25 * x + .25 * y - .2 * z)
    if jumps:
        # localized grid-scale oscillations and a pressure jump: activate the sensor in places
        pressure = pressure + .02 * (x > nx // 2) + .01 * ((x + y + z) % 2) * (np.abs(z - nz // 2) < 3)
        pressure = pressure + 1e-3 * rng.normal(size=x.shape) * (y < 6)
    q = conservative(torch.tensor(rho), torch.tensor(velocity), torch.tensor(pressure), GAMMA, get_backend('torch', 'cpu'))
    return q.cuda().contiguous()


def compare(tag, ref, out, margin=0):
    """margin: z planes excluded at both ends (z lines: the halo planes of a halo-6 slab are scratch)."""
    if margin:
        ref, out = ref[:, margin:-margin], out[:, margin:-margin]
    diff = (ref - out).abs()
    changed = int((ref != out).any(dim=0).sum())
    scale = float(ref.abs().max())
    print(f'CMP {tag}: max_abs={float(diff.max()):.3e} rel={float(diff.max())/scale:.3e} cells_differing={changed}')
    assert float(diff.max()) <= 1e-13 * scale, tag


@pytest.mark.parametrize('axis', (-1, -2, -3))
@pytest.mark.parametrize('jumps', (True, False))
def test_single_pass(axis, jumps):
    q = shocky_state((40, 36, 48), jumps=jumps)
    ref = adaptive_filter_axis(q, GAMMA, axis, False, 1e-5, 1.0)
    out = adaptive_filter_axis_inplace(q.clone(), GAMMA, axis, False, 1e-5, 1.0)
    active = int((ref != q).any(dim=0).sum())
    print(f'axis {axis} jumps {jumps}: reference changed {active} cells')
    compare(f'pass{axis}-jumps{jumps}', ref, out, margin=6 if axis == -3 else 0)


def test_periodic_x_and_scale():
    q = shocky_state((20, 18, 40))
    ref = adaptive_filter_axis(q, GAMMA, -1, True, 1e-5, .37)
    out = adaptive_filter_axis_inplace(q.clone(), GAMMA, -1, True, 1e-5, .37)
    compare('periodic-x-scale', ref, out)


@pytest.mark.parametrize('offset', (0, 6, -6))
def test_slab_z_global_masks(offset):
    q = shocky_state((30, 20, 24), seed=4)
    ref = adaptive_filter_axis(q, GAMMA, -3, False, 1e-5, 1.0, index_offset=offset, global_length=40)
    out = adaptive_filter_axis_inplace(q.clone(), GAMMA, -3, False, 1e-5, 1.0, index_offset=offset, global_length=40)
    compare(f'slab-z-offset{offset}', ref, out, margin=6)

