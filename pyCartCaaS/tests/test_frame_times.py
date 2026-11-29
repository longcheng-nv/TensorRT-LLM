"""Frame-time provenance of the cylinder postprocessors.

The run scripts capture a frame on ``step % save_every == 0 or step == total_steps``, so a
run whose ``total_steps`` is not a multiple of ``save_every`` ends with an OFF-GRID frame, and
a run resumed with a larger ``--total-time`` has every later frame at (k-1)*save_every*dt
(e.g. dt = 0.0015/1.3, save_every = 433: frame 841 = iteration 364000 = t 420.000).
``examples/frame_times.py`` stamps every frame from the run's own record (sidecar
``frame_times.npz``, reconstructed or complete per-frame diagnostics, a grid-anchored partial
tail) and only falls back to the nominal ``k*frame_dt`` with a warning. These tests build toy
run directories (dt = 0.1, save_every = 5, frame spacing 0.5) in temporary folders.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "examples"))

import frame_times as ft  # noqa: E402

DT = 0.1
SAVE_EVERY = 5
# a first segment of 10 frames on the grid (iterations 0..45), an off-grid end-of-segment frame
# (iteration 47, t 4.7, index 10) and a continuation at (k-1)*5 with an off-grid final frame (71)
RESUMED_ITERATIONS = [k * SAVE_EVERY for k in range(10)] + [47] + [k * SAVE_EVERY for k in range(10, 15)] + [71]


def make_run(d: Path, iterations: list[int], *, layout: str = "fields", first_index: int = 0,
             history: bool = True, sidecar_rows: list[int] | None = None, sidecar_time: str = "iteration*dt",
             diagnostics_rows: list[int] | None = None, reconstructed_rows: list[int] | None = None) -> None:
    """Frames ``first_index + i`` at ``iterations[i]``; the *_rows arguments list frame indices to record."""
    d.mkdir(parents=True, exist_ok=True)
    idx = [first_index + i for i in range(len(iterations))]
    if layout == "fields":
        (d / "fields").mkdir(exist_ok=True)
        for k in idx:
            for var in ("p", "u", "v"):
                np.save(d / "fields" / f"{var}_step_{k:05d}.npy", np.full((2, 2), 1.0 / 1.4, np.float32))
    else:
        (d / "pressure_fields").mkdir(exist_ok=True)
        for k in idx:
            np.save(d / "pressure_fields" / f"pressure_step_{k:05d}.npy", np.zeros((2, 2), np.float32))
    if history:
        n = max(iterations)
        t = np.arange(1, n + 1) * DT
        np.savez(d / "history.npz", t=t, cl=np.sin(t), cd=np.ones_like(t), dt=DT)
    by_index = dict(zip(idx, iterations))
    if sidecar_rows is not None:
        rows = sorted(sidecar_rows)
        its = np.array([by_index[k] for k in rows], dtype=np.int64)
        tm = its * DT if sidecar_time == "iteration*dt" else its * DT + 2e-9   # solver clock with round-off
        side = (d / "fields" / "frame_times.npz") if layout == "fields" else (d / "frame_times.npz")
        np.savez(side, frame_index=np.array(rows, dtype=np.int64), iteration=its, time=tm, dt=DT)
    for name, rows in (("diagnostics.npy", diagnostics_rows), ("diagnostics_reconstructed.npy", reconstructed_rows)):
        if rows is not None:
            recs = [{"time": by_index[k] * DT + 1e-9, "iteration": float(by_index[k]), "p_min": 0.5, "p_max": 0.75,
                     "cl": 0.0, "cd": 1.0, "has_nan": 0.0} for k in sorted(rows)]
            np.save(d / name, np.array(recs, dtype=object))


def exact_times(iterations: list[int]) -> np.ndarray:
    return np.array(iterations, dtype=float) * DT


class FrameTimesTests(unittest.TestCase):
    def assert_no_frame_time_warning(self, fn, *a, **kw):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = fn(*a, **kw)
        self.assertFalse([x for x in w if issubclass(x.category, ft.FrameTimeWarning)], [str(x.message) for x in w])
        return out

    def test_sidecar_in_fields_times_the_off_grid_and_resumed_frames_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, RESUMED_ITERATIONS, sidecar_rows=list(range(len(RESUMED_ITERATIONS))))
            t = self.assert_no_frame_time_warning(ft.frame_times, d)
            np.testing.assert_allclose(t, exact_times(RESUMED_ITERATIONS), rtol=0, atol=1e-12)
            self.assertEqual(ft.frame_time_source(d), "fields/frame_times.npz")
            self.assertAlmostEqual(ft.frame_spacing(d), SAVE_EVERY * DT, places=12)
            # the off-grid end-of-segment frame (index 10, t 4.7) is INSIDE [2.0, 4.7] (inclusive bound) ...
            ks, tk = ft.frames_in_window(d, 2.0, 4.7)
            self.assertEqual(ks, list(range(4, 11)))
            self.assertAlmostEqual(float(tk[-1]), 4.7, places=12)
            # ... and the continuation frames sit at (k-1)*0.5, not k*0.5
            ks, tk = ft.frames_in_window(d, 4.7, 7.1)
            self.assertEqual(ks, list(range(10, 17)))
            np.testing.assert_allclose(tk, [4.7, 5.0, 5.5, 6.0, 6.5, 7.0, 7.1], atol=1e-12)
            # the nominal grid k*0.5 would put frame 11 at 5.5 and frame 16 at 8.0
            self.assertEqual(ft.frames_in_window(d, 7.5, 8.5)[0], [])

    def test_sidecar_at_the_root_for_the_pressure_fields_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, RESUMED_ITERATIONS, layout="pressure_fields", sidecar_rows=list(range(len(RESUMED_ITERATIONS))))
            tab = ft.frame_table(d)
            self.assertTrue(tab.exact)
            self.assertEqual(tab.layout, "pressure_fields")
            self.assertEqual(tab.source, "frame_times.npz")
            np.testing.assert_allclose(tab.time, exact_times(RESUMED_ITERATIONS), atol=1e-12)

    def test_complete_diagnostics_without_sidecar_are_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            n = len(RESUMED_ITERATIONS)
            make_run(d, RESUMED_ITERATIONS, diagnostics_rows=list(range(1, n)))   # record i <-> frame i+1
            t = self.assert_no_frame_time_warning(ft.frame_times, d)
            np.testing.assert_allclose(t, exact_times(RESUMED_ITERATIONS), atol=1e-12)   # iteration*dt, not the noisy clock
            self.assertEqual(ft.frame_time_source(d), "diagnostics.npy (complete)")
            ks, _ = ft.frames_in_window(d, 2.0, 4.7)
            self.assertEqual(ks[-1], 10)

    def test_reconstructed_records_beat_a_partial_diagnostics_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            n = len(RESUMED_ITERATIONS)
            # a diagnostics.npy with the records of the last segment only, whose first
            # record (iteration 50, frame 11) is NOT at 11*5 -> an earlier off-grid capture exists
            make_run(d, RESUMED_ITERATIONS, diagnostics_rows=list(range(11, n)), reconstructed_rows=list(range(1, n)))
            t = self.assert_no_frame_time_warning(ft.frame_times, d)
            np.testing.assert_allclose(t, exact_times(RESUMED_ITERATIONS), atol=1e-12)
            self.assertTrue(ft.frame_time_source(d).startswith("diagnostics_reconstructed.npy"))
            (d / "diagnostics_reconstructed.npy").unlink()
            with self.assertWarns(ft.FrameTimeWarning):
                t = ft.frame_times(d)
            self.assertFalse(ft.frame_table(d).exact)
            self.assertIn("ASSUMED", ft.frame_time_source(d))
            np.testing.assert_allclose(t[11:], exact_times(RESUMED_ITERATIONS)[11:], atol=1e-12)   # tail exact
            np.testing.assert_allclose(t[:10], exact_times(RESUMED_ITERATIONS)[:10], atol=1e-12)   # grid head right
            self.assertAlmostEqual(float(t[10]), 5.0)                                               # the off-grid frame is the one mis-stamped

    def test_partial_tail_anchored_on_the_grid_is_exact(self):
        """A run resumed once, with no off-grid capture before the end: records for the last segment only."""
        iterations = [k * SAVE_EVERY for k in range(15)] + [73]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, iterations, diagnostics_rows=list(range(6, 16)))      # first record: frame 6 at iteration 30 = 6*5
            t = self.assert_no_frame_time_warning(ft.frame_times, d)
            np.testing.assert_allclose(t, exact_times(iterations), atol=1e-12)
            src = ft.frame_time_source(d)
            self.assertIn("tail of 10 records", src)
            self.assertIn("frames < 6 completed on the grid 5*dt", src)
            self.assertNotIn("ASSUMED", src)
            ks, tk = ft.frames_in_window(d, 7.0, 7.3)
            self.assertEqual(ks, [14, 15])
            np.testing.assert_allclose(tk, [7.0, 7.3], atol=1e-12)

    def test_fallback_warns_and_assumes_the_nominal_grid(self):
        iterations = [k * SAVE_EVERY for k in range(8)] + [38]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, iterations)                                            # history.npz only
            with self.assertWarns(ft.FrameTimeWarning):
                ks, tk = ft.frames_in_window(d, 0.0, 4.0)
            self.assertEqual(ks, list(range(9)))
            np.testing.assert_allclose(tk, np.arange(9) * 0.5, atol=1e-12)   # frame 8 wrongly at 4.0 (true 3.8)
            self.assertTrue(ft.frame_time_source(d).startswith("ASSUMED k*5*dt"))
            (d / "history.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                ft.frame_table(d)
            # a directory without frames is timed as empty, without an error
            self.assertEqual(ft.frame_times(Path(tmp) / "nothing").size, 0)

    def test_window_bounds_tolerate_the_solver_clock_round_off(self):
        iterations = [k * SAVE_EVERY for k in range(9)]                       # last frame at t = 4.0 exactly
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, iterations, sidecar_rows=list(range(9)), sidecar_time="solver-clock")   # 4.000000002
            ks, tk = ft.frames_in_window(d, 2.0, 4.0)
            self.assertEqual(ks, list(range(4, 9)))
            self.assertGreater(float(tk[-1]), 4.0)
            self.assertEqual(ft.frames_in_window(d, 2.0, 4.0, tol=0.0)[0], list(range(4, 8)))
            self.assertEqual(ft.frames_in_window(d, 2.0, 3.9)[0], list(range(4, 8)))   # a frame 0.1 past the bound stays out

    def test_bound_frame_is_always_included_unlike_the_old_round_off_selection(self):
        """Complete on-grid run: the frames exactly at t0 and t1 are in the window (k*frame_dt can drop one)."""
        iterations = [k * SAVE_EVERY for k in range(12)]                      # frame k at t = 0.5 k, no off-grid capture
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, iterations, sidecar_rows=list(range(12)))
            ks, tk = self.assert_no_frame_time_warning(ft.frames_in_window, d, 2.0, 4.0)
            self.assertEqual(ks, [4, 5, 6, 7, 8])                             # both bound frames selected
            np.testing.assert_allclose(tk, [2.0, 2.5, 3.0, 3.5, 4.0], atol=1e-12)
            # a selection t0 <= k*frame_dt <= t1 with frame_dt = times[1] - times[0] of the solver clock:
            # spacings of 0.4999999999999838 and 0.5000000000000092 (solver-clock round-off)
            # each drop a different bound frame, an exact 0.5 keeps both -> a round-off coin flip, not a rule
            old = lambda fd: [k for k in range(12) if 2.0 <= k * fd <= 4.0]
            self.assertEqual(old(0.4999999999999838), [5, 6, 7, 8])          # 4*fd = 1.9999999999999352 < 2.0
            self.assertEqual(old(0.5000000000000092), [4, 5, 6, 7])          # 8*fd = 4.0000000000000736 > 4.0
            self.assertEqual(old(0.5), ks)
            # excluding a bound frame is an explicit choice of the caller
            self.assertEqual(ft.frames_in_window(d, 2.0 + 1e-3, 4.0)[0], [5, 6, 7, 8])
            self.assertEqual(ft.frames_in_window(d, 2.0, 4.0 - 1e-3)[0], [4, 5, 6, 7])

    def test_continuation_directory_is_dense_by_frame_index(self):
        iterations = [k * SAVE_EVERY for k in range(10, 15)]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, iterations, first_index=10, diagnostics_rows=list(range(10, 15)))   # one record per frame
            t = ft.frame_times(d)
            self.assertEqual(t.size, 15)
            self.assertTrue(np.isnan(t[:10]).all())
            np.testing.assert_allclose(t[10:], exact_times(iterations), atol=1e-12)
            self.assertEqual(ft.frame_time_source(d), "diagnostics.npy (complete)")


    def test_acoustic_postprocessor_stamps_the_dft_with_exact_times(self):
        import postprocess_acoustic_sources_re1000 as ac
        f_st = 0.6
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, RESUMED_ITERATIONS, sidecar_rows=list(range(len(RESUMED_ITERATIONS))))
            t_exact = exact_times(RESUMED_ITERATIONS)
            for k, tk in enumerate(t_exact):               # p' = cos(2 pi f t): zero phase at the frame's TRUE time
                np.save(d / "fields" / f"p_step_{k:05d}.npy", np.full((2, 2), ac.P_INF + np.cos(2 * np.pi * f_st * tk), np.float32))
                np.save(d / "fields" / f"u_step_{k:05d}.npy", np.full((2, 2), ac.MA, np.float32))
            ks = ac.frames_in(d, 4.7, 7.1)
            self.assertEqual(ks, list(range(10, 17)))
            self.assertAlmostEqual(ac.derive_frame_dt(d), 0.5, places=12)
            P, U, V, P2, rms = ac.single_frequency_maps(d, ks, f_st)
            self.assertLess(abs(np.degrees(np.angle(P[0, 0]))), 5.0)       # exact stamps: phase ~ 0 (7-frame Hann leakage ~1 deg)
            P_old, *_ = ac.single_frequency_maps(d, ks, f_st, tk=np.array(ks) * 0.5)   # nominal k*frame_dt stamps
            self.assertGreater(abs(np.degrees(np.angle(P_old[0, 0]))), 60.0)          # ~360*f_St*0.5 = 108 deg bias


    def test_gif_frame_selection_uses_recorded_times(self):
        import postprocess_ns_cylinder_re1000 as pp
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, RESUMED_ITERATIONS, sidecar_rows=list(range(len(RESUMED_ITERATIONS))))
            indices, times, frame_dt = pp.select_frames(d, 4.7, 1)
            self.assertEqual(indices, list(range(10, 17)))
            np.testing.assert_allclose(times, [4.7, 5.0, 5.5, 6.0, 6.5, 7.0, 7.1], atol=1e-12)
            self.assertAlmostEqual(frame_dt, 0.5, places=12)
            indices, times, _ = pp.select_frames(d, 4.6, 2)                  # nearest frame to the requested start
            self.assertEqual(indices, [9, 11, 13, 15])


if __name__ == "__main__":
    unittest.main()
