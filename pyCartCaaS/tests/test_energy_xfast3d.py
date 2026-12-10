"""X fast mode (energy_cute.enable_fast_division) with the Solver3D redo protocol is bit-identical to the base kernels.

The fast mode keeps only X's range test: a rare numerator (subnormal / huge / non-finite) raises a device flag and
takes x * r; Solver3D.step reads the flag once per step and redoes a raised step from its unchanged rollback
registers with exact divisions (X suspended for FAST_SUSPEND_STEPS steps). On the production path (persistent
low-memory SSPRK3, streamed fused CuTe energy kernels, compact nonlinear-PML auxiliaries, stretched mesh with a
power-of-two uniform block) the states after every step must equal, bit for bit:
  base   the default schedule without X,
  fast   X in every schedule entry, fast mode (default PCC_CUTE_ENERGY_XFAST),
  exact  X with PCC_CUTE_ENERGY_XFAST=0 (the exact in-kernel rare path),
on a free stream with exact zeros and a disturbance decaying to subnormal values (the fast run must redo at least
one step) and on a smooth state (no redo). CUDA + nvidia-cutlass-dsl."""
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

from pycartcaas.core3d import energy_cute  # noqa: E402

SPEC = {"kind": "thesis_quartic", "h": 0.0625, "q0": 1.08,
        "x": {"block": [-1.75, 1.75], "physical": [-2.2, 2.2]},
        "y": {"block": [-1.75, 1.75], "physical": [-2.2, 2.2]},
        "z": {"block": [-1.75, 1.75], "physical": [-2.2, 2.2]}}
STEPS = 6


@pytest.fixture(autouse=True)
def _reset_fast_mode():
    yield
    energy_cute.enable_fast_division(False)


def _config():
    from pycartcaas.core3d.config import CaseConfig3D
    return CaseConfig3D.with_mesh(SPEC, 5, ns_flag=1, viscous_scheme='energy_stable', reynolds=500., mach=0.,
                                  freestream_velocity=(0., 0., .04), reference_velocity=.24, reference_length=.45,
                                  cfl=.5, filter_sigma=.01, backend='torch', device='cuda', compile_rhs=True,
                                  low_memory_rk=True, streamed_energy_rhs=True, persistent_rk_buffers=True,
                                  compact_pml_aux=True, fused_energy_kernels=True, energy_kernel_backend='cute_dsl')


def _state(c, subnormal):
    from pycartcaas.backend import get_backend
    from pycartcaas.core3d.state import conservative
    nz, ny, nx = c.shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    r2 = (x - nx / 2) ** 2 + (y - ny / 2) ** 2 + (z - nz / 2) ** 2
    if subnormal:
        bump = np.where(r2 < 18 ** 2, np.exp(-3.0 * r2), 0.0)      # reaches subnormal values, exact zeros beyond
        assert np.any((bump > 0) & (bump < 2.2250738585072014e-308))
    else:
        bump = np.exp(-r2 / 40.0)
    rho = 1 + 1e-3 * bump
    velocity = np.stack([2e-3 * bump, -1.5e-3 * bump, .04 + 1e-3 * bump])
    pressure = 1 / c.gamma + 2e-3 * bump
    q = conservative(torch.tensor(rho), torch.tensor(velocity), torch.tensor(pressure), c.gamma,
                     get_backend('torch', 'cpu'))
    return q.to('cuda').contiguous()


def _schedule(with_x):
    table = energy_cute._base_schedule()
    return ';'.join(f'{k}={",".join(e.replace("X", "") + ("X" if with_x else "") for e in v)}'
                    for k, v in table.items())


def _schedule_with_x():
    return _schedule(True)


def _run(c, q0, schedule, xfast, monkeypatch):
    from pycartcaas.core3d.solver import Solver3D
    if schedule is None:
        monkeypatch.delenv(energy_cute.SCHEDULE_ENV, raising=False)
    else:
        monkeypatch.setenv(energy_cute.SCHEDULE_ENV, schedule)
    monkeypatch.setenv('PCC_CUTE_ENERGY_XFAST', '1' if xfast else '0')
    solver = Solver3D.initialize(c)
    solver.state.q.copy_(q0)
    states = []
    for _ in range(STEPS):
        solver.step(dt=2e-3, diagnostics=False)
        states.append(solver.state.q.clone())
    return states, getattr(solver, 'fast_division_redos', 0)


def _bits(t):
    return t.contiguous().view(torch.int64)


@pytest.mark.parametrize('subnormal', (True, False))
def test_fast_mode_with_redo_is_bitwise_the_base_kernels(subnormal, monkeypatch):
    c = _config()
    q0 = _state(c, subnormal)
    base, _ = _run(c, q0, _schedule(False), True, monkeypatch)
    fast, redos = _run(c, q0, _schedule_with_x(), True, monkeypatch)
    exact, _ = _run(c, q0, _schedule_with_x(), False, monkeypatch)
    for step, (a, b, e) in enumerate(zip(base, fast, exact)):
        assert torch.equal(_bits(a), _bits(b)), ('fast', step, subnormal)
        assert torch.equal(_bits(a), _bits(e)), ('exact', step, subnormal)
    if subnormal:
        assert redos >= 1, 'the subnormal disturbance front must raise the rare-numerator flag'
    else:
        assert redos == 0
