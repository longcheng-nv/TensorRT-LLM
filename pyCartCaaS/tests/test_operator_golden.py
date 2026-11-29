"""Operator-level golden parity fixtures.

End-to-end fingerprints catch regressions but cannot tell *which* operator a
fused kernel broke. This module locks each hot-path operator in isolation
against golden arrays generated from the numpy reference:

- DRP7 stacked derivative (x and y axes)
- High-order conservative filter (all three stencil flags)
- PML source (S and SAu stacks, including the Hu/Li beta correction)
- Conservative/flux conversion (``update_conservative_variables``)
- Viscous stress/heat fluxes (ns_flag=1)

A replacement kernel (Triton / CuTe DSL / torch.compile) is validated by
running it through the same entry points: numpy must match the goldens
bit-exactly; any other backend must match at rtol=1e-12 / atol=1e-14.

Regenerate deliberately (never silently) after an intended numerical change:

    python tests/test_operator_golden.py --regen
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D
from pycartcaas.core2d.filter import basic_filter_axis_blocked
from pycartcaas.core2d.pml import absorbing_coefficients, pml_source
from pycartcaas.core2d.fluxes import update_conservative_variables
from pycartcaas.core2d.state import State2D
from pycartcaas.core2d.viscous import viscosity_stress_term
from pycartcaas.stencil import drp7

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_operators.npz"


def _make_config(backend: str = "numpy", device: str = "cpu") -> CaseConfig2D:
    return CaseConfig2D(
        nx=36, ny=32, npml=5, cylinder_points=12, mach=0.3,
        ns_flag=1, reynolds=150.0, backend=backend, device=device,
    )


def _make_state(backend: str = "numpy", device: str = "cpu") -> State2D:
    """Deterministic smooth primitives + PML auxiliaries (no RNG, no files)."""

    cfg = _make_config(backend, device)
    state = State2D.allocate(cfg)
    b = state.backend
    xx, yy = np.meshgrid(
        np.linspace(0.0, 1.0, cfg.nx), np.linspace(0.0, 1.0, cfg.ny), indexing="xy"
    )
    two_pi = 2.0 * np.pi
    state.u[:] = b.asarray(cfg.mach + 0.05 * np.sin(two_pi * xx) * np.cos(two_pi * yy))
    state.v[:] = b.asarray(0.04 * np.cos(two_pi * xx) * np.sin(2.0 * two_pi * yy))
    state.p[:] = b.asarray(cfg.p_inlet * (1.0 + 0.03 * np.cos(two_pi * (xx + yy))))
    state.rho[:] = b.asarray(cfg.rho_inlet * (1.0 + 0.02 * np.sin(two_pi * (xx - yy))))
    for i in range(10):
        state.au_stack[i] = b.asarray(
            0.01 * (i + 1) * np.sin(two_pi * (xx + 0.1 * i)) * np.cos(two_pi * (yy - 0.05 * i))
        )
    return state


def compute_operator_outputs(backend: str = "numpy", device: str = "cpu") -> dict[str, np.ndarray]:
    """Run each fixture case; returns host numpy arrays keyed by case name."""

    out: dict[str, np.ndarray] = {}

    # NOTE: numpy Backend.to_numpy returns a VIEW of the state array; every
    # recorded output is .copy()-ed so later in-place operator calls cannot
    # retroactively corrupt earlier fixture entries.
    # Conservative variables and fluxes from the primitives (fluxes_* keys).
    state = _make_state(backend, device)
    b = state.backend
    update_conservative_variables(state)
    out["fluxes_q"] = b.to_numpy(state.q_stack).copy()
    out["fluxes_f"] = b.to_numpy(state.f_stack).copy()
    out["fluxes_g"] = b.to_numpy(state.g_stack).copy()

    # Viscous: ns_flag=1 stress/heat flux increments on F/G.
    f_before = out["fluxes_f"].copy()
    g_before = out["fluxes_g"].copy()
    viscosity_stress_term(state)
    out["viscous_df"] = b.to_numpy(state.f_stack) - f_before
    out["viscous_dg"] = b.to_numpy(state.g_stack) - g_before

    # DRP7 stacked derivatives of the (viscous-corrected) flux stacks.
    cfg = state.config
    out["drp7_x"] = b.to_numpy(drp7(state.f_stack, cfg.delta, axis=-1))
    out["drp7_y"] = b.to_numpy(drp7(state.g_stack, cfg.delta, axis=-2))

    # PML source: S/SAu stacks from sigma fields + auxiliaries + fluxes.
    sigma_x, sigma_y = absorbing_coefficients(state)
    pml_source(state, sigma_x, sigma_y)
    out["pml_s"] = b.to_numpy(state.s_stack).copy()
    out["pml_sau"] = b.to_numpy(state.sau_stack).copy()
    out["pml_sigma_x"] = b.to_numpy(sigma_x).copy()
    out["pml_sigma_y"] = b.to_numpy(sigma_y).copy()

    # High-order filter, all stencil flags, both axes, on the Q stack.
    for flag in (1, 2, 3):
        out[f"filter_x_flag{flag}"] = b.to_numpy(
            basic_filter_axis_blocked(state.q_stack, flag, axis=-1, parts=1, na=cfg.na)
        )
        out[f"filter_y_flag{flag}"] = b.to_numpy(
            basic_filter_axis_blocked(state.q_stack, flag, axis=-2, parts=1, na=cfg.na)
        )
    return out


class OperatorGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not GOLDEN_PATH.exists():
            raise FileNotFoundError(
                f"{GOLDEN_PATH} missing - generate with: python {Path(__file__).name} --regen"
            )
        cls.golden = dict(np.load(GOLDEN_PATH))

    def test_numpy_matches_golden_bitwise(self):
        outputs = compute_operator_outputs("numpy")
        self.assertEqual(set(outputs), set(self.golden))
        for name, value in outputs.items():
            np.testing.assert_array_equal(
                value, self.golden[name], err_msg=f"numpy operator {name} drifted from golden"
            )

    def test_torch_cpu_matches_golden(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        outputs = compute_operator_outputs("torch", "cpu")
        for name, value in outputs.items():
            np.testing.assert_allclose(
                value, self.golden[name], rtol=1e-12, atol=1e-14,
                err_msg=f"torch-cpu operator {name} diverged from golden",
            )

    def test_torch_cuda_matches_golden(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA device not available")
        outputs = compute_operator_outputs("torch", "cuda")
        for name, value in outputs.items():
            np.testing.assert_allclose(
                value, self.golden[name], rtol=1e-12, atol=1e-14,
                err_msg=f"torch-cuda operator {name} diverged from golden",
            )


if __name__ == "__main__":
    if "--regen" in sys.argv:
        arrays = compute_operator_outputs("numpy")
        np.savez_compressed(GOLDEN_PATH, **arrays)
        total_kb = GOLDEN_PATH.stat().st_size / 1024
        print(f"wrote {len(arrays)} golden arrays to {GOLDEN_PATH} ({total_kb:.0f} KiB)")
    else:
        unittest.main()
