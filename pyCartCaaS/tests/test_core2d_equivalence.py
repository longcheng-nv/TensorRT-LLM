"""Numerical-equivalence regression locks for the strict Core2D path.

These golden values were captured from the reference implementation and must not
drift under GPU-oriented restructuring. Such changes (e.g. dense sigma-band float
masks instead of boolean-mask scatter) are bit-identical by construction, so these
tolerances are intentionally extremely tight.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d import CaseConfig2D, Solver2D
from pycartcaas.core2d.state import State2D


# Golden fingerprint: nx=40, ny=36, npml=6, 4 steps, source_flag=1, amp=1e-4.
# The fingerprint covers the u=Ma background-flow initialization, the LDDRK
# 6/5 stage alternation, sigma0=20 and the cl/cd output normalization. At
# mach=0.2 the uniform stream is a near-exact steady state: sumsq_au_all is
# at round-off (a rest-state start would fight the PML beta reference flux),
# and pressure_linf reflects the real stagnation field of the stream hitting
# the IB cylinder. This fixture has dx = 6/28 != dy = 4/24; the uniform mesh
# carries the metrics that make config.delta the computational spacing on
# both axes (J = x_xi*y_eta = 1.286 here).
GOLDEN = {
    0.0: {
        "p_min": 0.7142839845535744,
        "p_max": 0.7143563845511054,
        "pressure_linf": 7.067026539109289e-05,
        "mass": 672.0000000060154,
        "sumsq_p": 734.6942406484193,
        "sumsq_q5": 7590.591006700458,
    },
    0.2: {
        "p_min": 0.7055747378926931,
        "p_max": 0.7235200116493975,
        "pressure_linf": 0.009234297363683197,
        "mass": 672.0000000044746,
        "sumsq_p": 734.698241163764,
        "sumsq_q5": 7759.912638830519,
        "sumsq_au_all": 3.2579397462528665e-17,
    },
}


def _run_fingerprint(mach: float):
    cfg = CaseConfig2D(
        nx=40,
        ny=36,
        npml=6,
        total_steps=4,
        save_every=10,
        cylinder_points=16,
        source_flag=1,
        source_amplitude=1.0e-4,
        mach=mach,
    )
    solver = Solver2D.initialize(cfg)
    diagnostics = solver.run(steps=4)
    state = solver.state
    return diagnostics, state


class Core2DEquivalenceTests(unittest.TestCase):
    def _check(self, mach: float):
        diagnostics, state = _run_fingerprint(mach)
        gold = GOLDEN[mach]
        current = {
            "p_min": diagnostics["p_min"],
            "p_max": diagnostics["p_max"],
            "pressure_linf": diagnostics["pressure_linf"],
            "mass": diagnostics["mass"],
            "sumsq_p": float(np.sum(state.p**2)),
            "sumsq_q5": float(np.sum(state.q["q5"] ** 2)),
        }
        if "sumsq_au_all" in gold:
            current["sumsq_au_all"] = float(sum(float(np.sum(state.au[n] ** 2)) for n in state.au))
        for key, expected in gold.items():
            with self.subTest(mach=mach, quantity=key):
                np.testing.assert_allclose(current[key], expected, rtol=1.0e-12, atol=0.0)
        self.assertEqual(diagnostics["has_nan"], 0.0)

    def test_strict_fingerprint_mach_zero(self):
        self._check(0.0)

    def test_strict_fingerprint_mach_subsonic(self):
        self._check(0.2)

    def test_pml_auxiliary_is_round_off_zero_at_mach_zero(self):
        _diagnostics, state = _run_fingerprint(0.0)
        sumsq_au = float(sum(float(np.sum(state.au[n] ** 2)) for n in state.au))
        self.assertLess(sumsq_au, 1.0e-12)


class Core2DBackendSeamTests(unittest.TestCase):
    def test_state_carries_numpy_backend_by_default(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        state = State2D.allocate(config)

        self.assertEqual(state.backend.name, "numpy")
        self.assertIsInstance(state.q["q1"], np.ndarray)
        self.assertIsInstance(state.p, np.ndarray)
        self.assertTrue(np.allclose(state.p, config.p_inlet))

    def test_config_rejects_unknown_backend(self):
        with self.assertRaises(ValueError):
            CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12, backend="opencl")

    def test_solver_torch_cpu_matches_numpy_pointwise(self):
        # End-to-end backend parity: the same strict case stepped on the torch
        # CPU backend must match the NumPy path to float64 round-off.
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        base = dict(nx=32, ny=28, npml=4, cylinder_points=12, mach=0.2, total_steps=5)
        ref = Solver2D.initialize(CaseConfig2D(**base, backend="numpy"))
        alt = Solver2D.initialize(CaseConfig2D(**base, backend="torch", device="cpu"))
        for _ in range(5):
            ref.step()
            alt.step()
        for name, ref_field, alt_field in (
            ("u", ref.state.u, alt.state.u),
            ("v", ref.state.v, alt.state.v),
            ("p", ref.state.p, alt.state.p),
            ("rho", ref.state.rho, alt.state.rho),
        ):
            np.testing.assert_allclose(
                alt.state.backend.to_numpy(alt_field), ref_field, rtol=1e-12, atol=1e-14,
                err_msg=f"torch-cpu field {name} diverged from numpy",
            )
        # cl/cd are backend scalars after a step (deferred readback);
        # float() is the documented host materialization point.
        self.assertAlmostEqual(float(alt.cd), float(ref.cd), places=10)
        self.assertAlmostEqual(float(alt.cl), float(ref.cl), places=10)

    def test_cuda_graph_step_matches_eager(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA device not available")
        base = dict(nx=48, ny=40, npml=6, cylinder_points=16, mach=0.2, total_steps=12)
        eager = Solver2D.initialize(CaseConfig2D(**base, backend="torch", device="cuda"))
        graphed = Solver2D.initialize(
            CaseConfig2D(**base, backend="torch", device="cuda", use_cuda_graphs=True)
        )
        for _ in range(12):
            eager.step()
            graphed.step()
        # Both LDDRK variants (5- and 6-stage) must have been captured.
        self.assertEqual(len(graphed.graph_stepper.graphs), 2)
        for name in ("u", "v", "p", "rho"):
            np.testing.assert_allclose(
                graphed.state.backend.to_numpy(getattr(graphed.state, name)),
                eager.state.backend.to_numpy(getattr(eager.state, name)),
                rtol=1e-12, atol=1e-14,
                err_msg=f"cuda-graph field {name} diverged from eager torch",
            )
        np.testing.assert_allclose(
            graphed.state.backend.to_numpy(graphed.state.au_stack),
            eager.state.backend.to_numpy(eager.state.au_stack),
            rtol=1e-12, atol=1e-14,
        )
        self.assertAlmostEqual(float(graphed.cl), float(eager.cl), places=12)
        self.assertAlmostEqual(float(graphed.cd), float(eager.cd), places=12)


if __name__ == "__main__":
    unittest.main()
