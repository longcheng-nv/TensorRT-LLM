import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas import CartCaaSSolver, CaseConfig, GridConfig, RuntimeConfig
from pycartcaas.ibm import BodyForceHook, NoOpForcing
from pycartcaas.operators import KernelBackendUnavailable, make_operator_registry
from pycartcaas.state import FlowState, Q_NAMES


def _case(backend="numpy", device="cpu", kernel_backend=None, steps=2):
    return CaseConfig(
        grid=GridConfig(nx=48, ny=1, nz=1, periodic_axes=("x",)),
        runtime=RuntimeConfig(
            backend=backend,
            device=device,
            kernel_backend=kernel_backend or backend,
            steps=steps,
            cfl=0.05,
        ),
    )


class SolverMvpTests(unittest.TestCase):
    def test_numpy_solver_smoke(self):
        solver = CartCaaSSolver.initialize(_case("numpy", kernel_backend="numpy", steps=3))
        diagnostics = solver.run()

        self.assertEqual(diagnostics["iteration"], 3.0)
        self.assertEqual(diagnostics["has_nan"], 0.0)
        self.assertGreater(diagnostics["mass"], 0.0)
        self.assertGreater(diagnostics["energy"], 0.0)
        self.assertGreaterEqual(diagnostics["p_min"], 0.0)

    def test_torch_cpu_solver_smoke_when_available(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch is not installed")

        solver = CartCaaSSolver.initialize(_case("torch", device="cpu", kernel_backend="torch", steps=2))
        diagnostics = solver.run()

        self.assertEqual(diagnostics["iteration"], 2.0)
        self.assertEqual(diagnostics["has_nan"], 0.0)
        self.assertGreater(diagnostics["pressure_linf"], 0.0)

    def test_torch_cuda_solver_smoke_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        solver = CartCaaSSolver.initialize(_case("torch", device="cuda", kernel_backend="torch", steps=1))
        diagnostics = solver.run()

        self.assertEqual(diagnostics["iteration"], 1.0)
        self.assertEqual(diagnostics["has_nan"], 0.0)

    def test_generated_kernel_slots_are_explicit_placeholders(self):
        config = _case("numpy", kernel_backend="cute_dsl")
        registry = make_operator_registry(config)
        state = FlowState.uniform_with_pressure_pulse(config)

        self.assertIn("cute_dsl", registry.backend_slots)
        with self.assertRaises(KernelBackendUnavailable):
            registry.derivative(state.q["q1"], config.spatial_steps[0], axis=-1)


    def test_solver_rejects_unimplemented_linear_acoustic_mode(self):
        from pycartcaas.config import PhysicsConfig

        config = CaseConfig(
            grid=GridConfig(nx=16, ny=1, nz=1, periodic_axes=("x",)),
            physics=PhysicsConfig(equation="linear_acoustic"),
            runtime=RuntimeConfig(backend="numpy", kernel_backend="numpy", steps=1),
        )
        solver = CartCaaSSolver.initialize(config)

        with self.assertRaises(NotImplementedError):
            solver.step()

    def test_ib_noop_contract_preserves_rhs(self):
        config = _case("numpy", kernel_backend="numpy")
        state = FlowState.uniform_with_pressure_pulse(config)
        rhs = {name: np.ones(state.layout.shape) for name in Q_NAMES}

        actual = BodyForceHook(NoOpForcing()).apply(rhs, state, 0.0)

        self.assertEqual(set(actual), set(rhs))
        for name in Q_NAMES:
            self.assertTrue(np.array_equal(actual[name], rhs[name]))


if __name__ == "__main__":
    unittest.main()
