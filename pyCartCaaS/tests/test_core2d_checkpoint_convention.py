"""Checkpoint force-history conventions.

``Solver2D.load_state`` accepts a checkpoint with a 2-row ``force_hist``
(13 keys, IB-only cl/cd) and zero-pads the missing cl_damp/cd_damp rows, so a
solver with ``force_includes_damping=True`` appends IB+sink rows to an
IB-only prefix and ``force_history()['cd']`` (hence ``history.npz``) changes
convention at the resume point; a checkpoint whose stored
``force_includes_damping`` differs from the solver's mislabels the derived
cl_ib/cd_ib history columns. Both cases must warn and be recorded on the
solver (``loaded_legacy_force_history`` / ``loaded_force_includes_damping``);
the scalars and the flow stay exact, and the same-convention round trip -
including 4-row checkpoints without the flag key - stays silent and
bit-exact.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D  # noqa: E402
from pycartcaas.core2d.solver import Solver2D  # noqa: E402

# Key set of a checkpoint with a 2-row force history (no force parts, no
# flag keys) incl. one script extra (frame_index).
LEGACY_KEYS = ("checkpoint_version", "time", "iteration", "cl", "cd", "au_stack",
               "force_hist", "u", "v", "w", "p", "rho", "frame_index")


def _cfg(**overrides) -> CaseConfig2D:
    base = dict(nx=120, ny=100, npml=10, length_x=6.0, length_y=5.0, cylinder_radius=0.5,
                cylinder_points=60, mach=0.2, solid_damping_flag=1, total_steps=4,
                filter_start_time=1.0e9, source_flag=0)
    base.update(overrides)
    return CaseConfig2D(**base)


def _rewrite(src: Path, dst: Path, keep=None, drop=(), hist_rows=None) -> None:
    """Re-save a checkpoint with a reduced key set / truncated force_hist."""

    with np.load(src, allow_pickle=False) as d:
        payload = {k: d[k] for k in d.files if (keep is None or k in keep) and k not in drop}
        if hist_rows is not None:
            payload["force_hist"] = d["force_hist"][:hist_rows]
    np.savez(dst, **payload)


def _run(flag: bool, steps: int = 4) -> Solver2D:
    s = Solver2D.initialize(_cfg(force_includes_damping=flag))
    for _ in range(steps):
        s.step()
    return s


def _silent_load(solver: Solver2D, path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        extras = solver.load_state(path)
    return extras, [w for w in caught if "force_includes_damping" in str(w.message)]


class LegacyTwoRowCheckpointTests(unittest.TestCase):
    def _legacy_pair(self, tmp: Path) -> tuple[Solver2D, Path]:
        src = _run(flag=False)
        self.assertNotEqual(float(src.cd_damp), 0.0)  # the sink exists even with the flag off
        new, legacy = tmp / "new.npz", tmp / "legacy.npz"
        src.save_state(new, extra={"frame_index": 3})
        _rewrite(new, legacy, keep=LEGACY_KEYS, hist_rows=2)
        with np.load(legacy) as d:
            self.assertEqual(sorted(d.files), sorted(LEGACY_KEYS))
            self.assertEqual(d["force_hist"].shape, (2, 4))
        return src, legacy

    def test_legacy_history_loaded_with_sink_accounting_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, legacy = self._legacy_pair(Path(tmp))
            dst = Solver2D.initialize(_cfg(force_includes_damping=True))
            with self.assertWarns(UserWarning) as cm:
                extras = dst.load_state(legacy)
        self.assertIn("2-row", str(cm.warning))
        self.assertIn("iteration 4", str(cm.warning))
        self.assertTrue(dst.loaded_legacy_force_history)
        self.assertIsNone(dst.loaded_force_includes_damping)
        self.assertEqual(set(extras), {"frame_index"})
        self.assertEqual(dst.iteration, 4)
        # scalars: the legacy file holds the IB-only force; the sink is unknown (0)
        self.assertEqual(float(dst.cl), float(src.cl))
        self.assertEqual(float(dst.cd), float(src.cd))
        self.assertEqual(float(dst.cl_ib), float(src.cl_ib))
        self.assertEqual(float(dst.cd_ib), float(src.cd_ib))
        self.assertEqual(float(dst.cl_damp), 0.0)
        self.assertEqual(float(dst.cd_damp), 0.0)
        for name in ("u", "v", "p", "rho"):
            np.testing.assert_array_equal(getattr(dst.state, name), getattr(src.state, name))
        np.testing.assert_array_equal(dst.state.au_stack, src.state.au_stack)
        # history: the 2 rows are zero-padded; cl_ib/cd_ib stay consistent
        h_src, h = src.force_history(), dst.force_history()
        np.testing.assert_array_equal(h["cd"], h_src["cd"])
        np.testing.assert_array_equal(h["cl"], h_src["cl"])
        np.testing.assert_array_equal(h["cd_damp"], np.zeros(4))
        np.testing.assert_array_equal(h["cl_damp"], np.zeros(4))
        np.testing.assert_array_equal(h["cd_ib"], h_src["cd_ib"])
        # the documented mix: the next step appends IB + sink behind the IB-only prefix
        dst.step()
        src.step()
        np.testing.assert_array_equal(dst.state.u, src.state.u)
        h2 = dst.force_history()
        self.assertEqual(h2["cd"].size, 5)
        np.testing.assert_array_equal(h2["cd"][:4], h_src["cd"])
        self.assertAlmostEqual(h2["cd"][4], float(src.cd_ib) + float(src.cd_damp), delta=1e-12)
        self.assertNotEqual(h2["cd"][4], float(src.cd))  # src (flag off) reports the IB force
        self.assertAlmostEqual(h2["cd_ib"][4], float(src.cd_ib), delta=1e-13)
        self.assertAlmostEqual(h2["cd_damp"][4], float(src.cd_damp), delta=1e-13)

    def test_legacy_history_loaded_with_ib_only_accounting_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, legacy = self._legacy_pair(Path(tmp))
            dst = Solver2D.initialize(_cfg(force_includes_damping=False))
            extras, caught = _silent_load(dst, legacy)
        self.assertEqual(caught, [])
        self.assertEqual(set(extras), {"frame_index"})
        self.assertTrue(dst.loaded_legacy_force_history)
        self.assertIsNone(dst.loaded_force_includes_damping)
        self.assertEqual(float(dst.cd), float(src.cd))
        self.assertEqual(float(dst.cd_ib), float(src.cd))
        self.assertEqual(float(dst.cd_damp), 0.0)
        h = dst.force_history()
        np.testing.assert_array_equal(h["cd"], src.force_history()["cd"])
        np.testing.assert_array_equal(h["cd_ib"], h["cd"])
        np.testing.assert_array_equal(h["cd_damp"], np.zeros(4))


class FlagMismatchTests(unittest.TestCase):
    def _mismatch(self, written: bool, loaded: bool) -> tuple[Solver2D, Solver2D]:
        src = _run(flag=written)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ck.npz"
            src.save_state(path)
            with np.load(path) as d:
                self.assertEqual(bool(d["force_includes_damping"]), written)
                self.assertEqual(d["force_hist"].shape, (4, 4))
            dst = Solver2D.initialize(_cfg(force_includes_damping=loaded))
            with self.assertWarns(UserWarning) as cm:
                extras = dst.load_state(path)
        self.assertIn(f"force_includes_damping={written}", str(cm.warning))
        self.assertEqual(extras, {})  # the flag is a solver key, not an extra
        self.assertFalse(dst.loaded_legacy_force_history)
        self.assertEqual(dst.loaded_force_includes_damping, written)
        # scalars are exact whatever the flags
        for name in ("cl", "cd", "cl_ib", "cd_ib", "cl_damp", "cd_damp"):
            self.assertEqual(float(getattr(dst, name)), float(getattr(src, name)), name)
        np.testing.assert_array_equal(dst.state.p, src.state.p)
        return src, dst

    def test_sink_checkpoint_into_ib_only_solver_warns(self):
        src, dst = self._mismatch(written=True, loaded=False)
        # the restored rows keep the checkpoint's convention (totals) while the
        # IB-only solver labels them cl_ib/cd_ib: the documented mislabel
        h, h_src = dst.force_history(), src.force_history()
        np.testing.assert_array_equal(h["cd"], h_src["cd"])
        np.testing.assert_array_equal(h["cd_ib"], h["cd"])
        self.assertFalse(np.array_equal(h["cd_ib"], h_src["cd_ib"]))

    def test_ib_only_checkpoint_into_sink_solver_warns(self):
        src, dst = self._mismatch(written=False, loaded=True)
        h, h_src = dst.force_history(), src.force_history()
        np.testing.assert_array_equal(h["cd"], h_src["cd"])  # IB-only prefix
        # cd_ib is derived as cd - cd_damp from the recorded (non-zero) sink rows: mislabelled
        self.assertFalse(np.array_equal(h["cd_ib"], h_src["cd_ib"]))


class SameConventionRoundTripTests(unittest.TestCase):
    def _round_trip(self, flag: bool, drop=()) -> Solver2D:
        src = _run(flag=flag)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ck.npz"
            src.save_state(path, extra={"frame_index": 9})
            if drop:
                _rewrite(path, path, drop=drop)
            dst = Solver2D.initialize(_cfg(force_includes_damping=flag))
            extras, caught = _silent_load(dst, path)
        self.assertEqual(caught, [])
        self.assertEqual(set(extras), {"frame_index"})
        self.assertEqual(int(extras["frame_index"]), 9)
        self.assertFalse(dst.loaded_legacy_force_history)
        for name in ("cl", "cd", "cl_ib", "cd_ib", "cl_damp", "cd_damp"):
            self.assertEqual(float(getattr(dst, name)), float(getattr(src, name)), name)
        h_src, h_dst = src.force_history(), dst.force_history()
        for key in h_src:
            np.testing.assert_array_equal(h_dst[key], h_src[key], err_msg=key)
        for _ in range(3):
            src.step()
            dst.step()
        for name in ("u", "v", "p", "rho"):
            np.testing.assert_array_equal(getattr(dst.state, name), getattr(src.state, name))
        np.testing.assert_array_equal(dst.force_history()["cd"], src.force_history()["cd"])
        return dst

    def test_new_format_round_trip_is_silent_and_bit_exact(self):
        dst = self._round_trip(flag=True)
        self.assertIs(dst.loaded_force_includes_damping, True)
        dst = self._round_trip(flag=False)
        self.assertIs(dst.loaded_force_includes_damping, False)

    def test_four_row_checkpoint_without_the_flag_key_loads_silently(self):
        # 4-row layout with the force parts present but no flag key
        dst = self._round_trip(flag=True, drop=("force_includes_damping",))
        self.assertIsNone(dst.loaded_force_includes_damping)


if __name__ == "__main__":
    unittest.main()
