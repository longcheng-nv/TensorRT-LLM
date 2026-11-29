"""Resume helpers of the three N-S cylinder run scripts.

On ``--resume`` the scripts reload ``diagnostics.npy`` (dedup by iteration)
so that the pre-resume per-frame records are kept, rewrite it at every
checkpoint, and keep a ``frame_times.npz`` sidecar (frame_index, iteration,
time) that is append-safe across resumes (after a resume past an off-grid
``step == total_steps`` capture the frame index no longer equals
t/(save_every*dt)). The three scripts carry identical helpers; this locks
their contract without running a solver.
"""
from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCRIPTS = (
    "examples.run_ns_cylinder_re1000_ma03",
    "examples.run_ns_cylinder_re200_ma03",
    "examples.run_ns_cylinder_re150_ma03",
)


def _record(iteration: int, dt: float) -> dict:
    """A per-frame record with the Solver2D.diagnostics() key set (values arbitrary)."""

    return {"time": iteration * dt, "iteration": float(iteration), "p_min": 0.5, "p_max": 0.75,
            "pressure_linf": 0.1, "mass": 1.0, "cl": 0.0, "cd": 1.0, "cl_damp": 0.0,
            "cd_damp": 0.0, "has_nan": 0.0}


class ResumeHelperTests(unittest.TestCase):
    def setUp(self):
        self.modules = [importlib.import_module(name) for name in SCRIPTS]

    def test_diagnostics_reload_keeps_records_up_to_the_checkpoint(self):
        for mod in self.modules:
            with self.subTest(module=mod.__name__), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                records = [_record(it, 0.5) for it in (325, 650, 975, 1300)]
                mod.write_diagnostics(out, records)
                self.assertFalse((out / "diagnostics.tmp.npy").exists())
                loaded = np.load(out / "diagnostics.npy", allow_pickle=True)
                self.assertEqual(loaded.dtype, object)  # layout: object array of dicts
                self.assertEqual([r["iteration"] for r in loaded], [325.0, 650.0, 975.0, 1300.0])
                # resume from a checkpoint at step 1000: the 1300 record is re-run and dropped
                kept = mod.load_diagnostics(out, 1000)
                self.assertEqual([int(r["iteration"]) for r in kept], [325, 650, 975])
                self.assertEqual(kept[0], records[0])
                # a checkpoint exactly on a record keeps that record
                self.assertEqual(len(mod.load_diagnostics(out, 975)), 3)
                self.assertEqual(mod.load_diagnostics(out, 0), [])
                self.assertEqual(mod.load_diagnostics(out / "missing", 10), [])
                mod.write_diagnostics(out, [])
                self.assertEqual(mod.load_diagnostics(out, 10), [])

    def test_frame_times_sidecar_is_append_safe_across_resumes(self):
        for mod in self.modules:
            with self.subTest(module=mod.__name__), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                dt = 0.5 * 0.004 / 1.3
                rows = mod.load_frame_times(d, 0)
                self.assertEqual(rows, {"frame_index": [], "iteration": [], "time": []})
                for k, it in enumerate((0, 325, 650, 975, 1100)):  # 1100 = off-grid final capture
                    rows["frame_index"].append(k)
                    rows["iteration"].append(it)
                    rows["time"].append(it * dt)
                    mod.write_frame_times(d, rows, dt)
                with np.load(d / "frame_times.npz") as s:
                    self.assertEqual(sorted(s.files), ["dt", "frame_index", "iteration", "time"])
                    np.testing.assert_array_equal(s["frame_index"], np.arange(5))
                    np.testing.assert_array_equal(s["iteration"], [0, 325, 650, 975, 1100])
                    self.assertEqual(s["iteration"].dtype, np.int64)
                    np.testing.assert_allclose(s["time"], np.array([0, 325, 650, 975, 1100]) * dt,
                                               rtol=0, atol=1e-15)
                    self.assertEqual(float(s["dt"]), dt)
                # resume from the checkpoint at step 975 (frame_index 4): the off-grid row goes
                again = mod.load_frame_times(d, 4)
                self.assertEqual(again["frame_index"], [0, 1, 2, 3])
                self.assertEqual(again["iteration"], [0, 325, 650, 975])
                self.assertIsInstance(again["iteration"][0], int)
                again["frame_index"].append(4)
                again["iteration"].append(1300)
                again["time"].append(1300 * dt)
                mod.write_frame_times(d, again, dt)
                with np.load(d / "frame_times.npz") as s:
                    np.testing.assert_array_equal(s["iteration"], [0, 325, 650, 975, 1300])
                self.assertFalse((d / "frame_times.tmp.npz").exists())
                # resume from a launch without a sidecar: no file, rows start at the resume
                self.assertEqual(mod.load_frame_times(d / "missing", 7),
                                 {"frame_index": [], "iteration": [], "time": []})


if __name__ == "__main__":
    unittest.main()
