"""Solver-owned checkpoint/restart + force history.

- ``save_state``/``load_state`` round-trip must continue bit-exactly on the
  numpy reference backend: a resumed run and an uninterrupted run produce
  identical fields, byte for byte.
- ``force_history`` must record one distinct entry per step (the CUDA-graph
  path binds cl/cd to persistent 0-d device buffers, so a lazily collected
  handle list silently degenerates to a constant history — this locks the
  solver-owned buffer against that trap; the graphed leg runs when CUDA is
  available).
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D
from pycartcaas.core2d.solver import Solver2D

BASE = dict(
    nx=64, ny=56, npml=8, cylinder_points=20, mach=0.3,
    ns_flag=1, reynolds=150.0, total_steps=10,
)


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


class RestartRoundTripTests(unittest.TestCase):
    def test_numpy_resume_is_bit_exact(self):
        continuous = Solver2D.initialize(CaseConfig2D(**BASE))
        for _ in range(4):
            continuous.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.npz"
            continuous.save_state(path, extra={"frame_index": 7})
            resumed = Solver2D.initialize(CaseConfig2D(**BASE))
            extras = resumed.load_state(path)
        self.assertEqual(int(extras["frame_index"]), 7)
        self.assertEqual(resumed.iteration, 4)
        self.assertEqual(resumed.time, continuous.time)
        for _ in range(6):
            continuous.step()
            resumed.step()
        for name in ("u", "v", "p", "rho"):
            np.testing.assert_array_equal(
                getattr(resumed.state, name), getattr(continuous.state, name),
                err_msg=f"resumed run diverged from continuous run on {name}",
            )
        np.testing.assert_array_equal(resumed.state.au_stack, continuous.state.au_stack)
        # History carries across the checkpoint: both see all 10 steps.
        hist_c = continuous.force_history()
        hist_r = resumed.force_history()
        np.testing.assert_array_equal(hist_r["cd"], hist_c["cd"])
        self.assertEqual(hist_r["cd"].size, 10)

    def test_extra_key_collision_rejected(self):
        solver = Solver2D.initialize(CaseConfig2D(**BASE))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                solver.save_state(Path(tmp) / "c.npz", extra={"au_stack": np.zeros(1)})

    def test_shape_mismatch_rejected(self):
        solver = Solver2D.initialize(CaseConfig2D(**BASE))
        other = Solver2D.initialize(
            CaseConfig2D(**{**BASE, "nx": 72})
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.npz"
            solver.save_state(path)
            with self.assertRaises(ValueError):
                other.load_state(path)


class ForceHistoryTests(unittest.TestCase):
    def _assert_history_varies(self, config: CaseConfig2D, steps: int = 8):
        solver = Solver2D.initialize(config)
        for _ in range(steps):
            solver.step()
        hist = solver.force_history()
        self.assertEqual(hist["cd"].size, steps)
        self.assertEqual(hist["cl"].size, steps)
        # A constant history means the recorder captured one buffer handle
        # N times instead of N values.
        self.assertGreater(np.unique(hist["cd"]).size, steps // 2)
        return solver, hist

    def test_numpy_history_records_per_step_values(self):
        self._assert_history_varies(CaseConfig2D(**BASE))

    def test_graphed_history_is_not_constant(self):
        if not _cuda_available():
            self.skipTest("CUDA device not available")
        solver, hist = self._assert_history_varies(
            CaseConfig2D(
                **BASE, backend="torch", device="cuda", use_cuda_graphs=True
            )
        )
        # The graphed path must actually be active for this lock to bite.
        self.assertTrue(bool(solver.graph_stepper))
        self.assertAlmostEqual(hist["cd"][-1], float(solver.cd), places=12)


if __name__ == "__main__":
    unittest.main()
