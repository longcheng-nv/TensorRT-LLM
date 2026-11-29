"""Fused stage-kernel parity tests.

Runs the strict solver with each generated stage-kernel implementation
(Triton, CuTe DSL) against the reference stacked-ops implementation on the
same CUDA device, and asserts pointwise agreement after several full steps
including the viscous branch. Generated kernels may differ from the reference
by FMA-contraction round-off only, so the gate is rtol=1e-12 / atol=1e-13.

Also locks the dispatch rules: numpy always resolves to "reference", CUDA
"auto" resolves to "triton" (the NVIDIA-first default), and requesting a
generated kernel off-CUDA raises.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D
from pycartcaas.core2d.solver import Solver2D
from pycartcaas.core2d.stage_kernels import _available, select_stage_kernel
from pycartcaas.core2d.state import State2D

BASE = dict(
    nx=64, ny=56, npml=8, cylinder_points=20, mach=0.3,
    ns_flag=1, reynolds=150.0, total_steps=6,
)


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _run(kernel: str) -> Solver2D:
    solver = Solver2D.initialize(
        CaseConfig2D(**BASE, backend="torch", device="cuda", stage_kernel=kernel)
    )
    for _ in range(6):
        solver.step()
    return solver


class StageKernelDispatchTests(unittest.TestCase):
    def test_numpy_auto_resolves_to_reference(self):
        state = State2D.allocate(CaseConfig2D(nx=36, ny=32, npml=5))
        self.assertEqual(select_stage_kernel(state), "reference")

    def test_generated_kernel_requires_cuda(self):
        state = State2D.allocate(
            CaseConfig2D(nx=36, ny=32, npml=5, stage_kernel="triton")
        )
        with self.assertRaises(ValueError):
            select_stage_kernel(state)

    def test_unknown_stage_kernel_rejected_by_config(self):
        with self.assertRaises(ValueError):
            CaseConfig2D(nx=36, ny=32, npml=5, stage_kernel="nonsense")

    def test_cuda_auto_prefers_triton(self):
        if not (_cuda_available() and _available("triton")):
            self.skipTest("CUDA + triton not available")
        state = State2D.allocate(
            CaseConfig2D(nx=36, ny=32, npml=5, backend="torch", device="cuda")
        )
        self.assertEqual(select_stage_kernel(state), "triton")


class StageKernelParityTests(unittest.TestCase):
    reference = None

    def _reference(self) -> Solver2D:
        if type(self).reference is None:
            type(self).reference = _run("reference")
        return type(self).reference

    def _assert_matches_reference(self, kernel: str):
        if not _cuda_available():
            self.skipTest("CUDA device not available")
        if not _available(kernel):
            self.skipTest(f"{kernel} not installed")
        ref = self._reference()
        alt = _run(kernel)
        b = alt.state.backend
        for name in ("u", "v", "p", "rho"):
            np.testing.assert_allclose(
                b.to_numpy(getattr(alt.state, name)),
                b.to_numpy(getattr(ref.state, name)),
                rtol=1e-12, atol=1e-13,
                err_msg=f"{kernel} stage kernel diverged from reference on {name}",
            )
        np.testing.assert_allclose(
            b.to_numpy(alt.state.au_stack), b.to_numpy(ref.state.au_stack),
            rtol=1e-12, atol=1e-13,
        )
        self.assertAlmostEqual(float(alt.cd), float(ref.cd), places=10)
        self.assertAlmostEqual(float(alt.cl), float(ref.cl), places=10)

    def test_triton_matches_reference(self):
        self._assert_matches_reference("triton")

    def test_cute_dsl_matches_reference(self):
        self._assert_matches_reference("cute_dsl")


class FusedViscousParityTests(unittest.TestCase):
    """Targeted parity for the fused viscous kernel.

    The full-solver parity tests above already cover the composite; this one
    localizes a viscous regression to the single entry point.
    """

    def _smooth_state(self, kernel: str):
        from pycartcaas.core2d.fluxes import update_conservative_variables

        cfg = CaseConfig2D(
            **BASE, backend="torch", device="cuda", stage_kernel=kernel
        )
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
        update_conservative_variables(state)
        return state

    def _assert_viscous_matches_reference(self, kernel: str):
        if not (_cuda_available() and _available(kernel)):
            self.skipTest(f"CUDA + {kernel} not available")
        from pycartcaas.core2d.viscous import viscosity_stress_term

        ref = self._smooth_state("reference")
        alt = self._smooth_state(kernel)
        viscosity_stress_term(ref)
        viscosity_stress_term(alt)
        b = alt.backend
        for name, stack_ref, stack_alt in (
            ("f_stack", ref.f_stack, alt.f_stack),
            ("g_stack", ref.g_stack, alt.g_stack),
        ):
            np.testing.assert_allclose(
                b.to_numpy(stack_alt), b.to_numpy(stack_ref),
                rtol=1e-12, atol=1e-14,
                err_msg=f"fused {kernel} viscous kernel diverged from reference on {name}",
            )

    def test_triton_viscous_matches_reference(self):
        self._assert_viscous_matches_reference("triton")

    def test_cute_dsl_viscous_matches_reference(self):
        self._assert_viscous_matches_reference("cute_dsl")


if __name__ == "__main__":
    unittest.main()
