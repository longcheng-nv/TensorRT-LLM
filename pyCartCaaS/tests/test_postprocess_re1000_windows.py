"""End-time window options of ``examples/postprocess_ns_cylinder_re1000.py``.

A run may continue past its analysis windows (e.g. to t=700 with the GIF window [375,420] and the
statistics window [180,420]); ``--gif-end-time`` (frame nearest to the bound, default: the last frame
on disk) and ``--st-end-time`` (inclusive, default: the end of the history) bound the postprocessor's
products. These tests exercise the selection
helpers ``frame_range`` / ``select_frames`` / ``stats_mask`` / ``compute_strouhal`` on toy run
directories (dt = 0.1, save_every = 5, frame spacing 0.5, same layout as ``tests/test_frame_times.py``)
and the argparse defaults; no GIF is rendered and nothing reads ``output/``.
"""
from __future__ import annotations

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "examples"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pycartcaas_mpl_tests"))

pp = importlib.import_module("postprocess_ns_cylinder_re1000")

DT = 0.1
SAVE_EVERY = 5
# 10 on-grid frames (t 0 .. 4.5), an off-grid end-of-segment frame (t 4.7, index 10), a continuation
# at (k-1)*0.5 (t 5.0 .. 7.0, indices 11..15) and an off-grid final frame (t 7.1, index 16)
RESUMED_ITERATIONS = [k * SAVE_EVERY for k in range(10)] + [47] + [k * SAVE_EVERY for k in range(10, 15)] + [71]
RESUMED_TIMES = np.array(RESUMED_ITERATIONS, dtype=float) * DT


def make_run(d: Path, iterations: list[int]) -> None:
    """p/u/v frames, the exact frame-time sidecar and a per-step history."""
    (d / "fields").mkdir(parents=True, exist_ok=True)
    for k in range(len(iterations)):
        for var in ("p", "u", "v"):
            np.save(d / "fields" / f"{var}_step_{k:05d}.npy", np.full((2, 2), 1.0 / 1.4, np.float32))
    its = np.array(iterations, dtype=np.int64)
    np.savez(d / "fields" / "frame_times.npz", frame_index=np.arange(len(iterations), dtype=np.int64),
             iteration=its, time=its * DT, dt=DT)
    n = max(iterations)
    t = np.arange(1, n + 1) * DT
    np.savez(d / "history.npz", t=t, cl=np.sin(t), cd=np.ones_like(t), dt=DT)


class FrameRangeTests(unittest.TestCase):
    def test_default_end_is_the_last_frame(self):
        first, last = pp.frame_range(RESUMED_TIMES, 4.7)
        self.assertEqual((first, last), (10, 16))
        self.assertEqual(pp.frame_range(RESUMED_TIMES, 4.7, None), (10, 16))

    def test_end_time_selects_the_nearest_frame_on_both_sides(self):
        self.assertEqual(pp.frame_range(RESUMED_TIMES, 4.7, 6.0), (10, 13))      # exact bound frames
        self.assertEqual(pp.frame_range(RESUMED_TIMES, 4.6, 6.2), (9, 13))       # 4.6 -> 4.5 (idx 9), 6.2 -> 6.0 (idx 13)
        self.assertEqual(pp.frame_range(RESUMED_TIMES, 4.6, 6.3), (9, 14))       # 6.3 -> 6.5 (idx 14)
        self.assertEqual(pp.frame_range(RESUMED_TIMES, 0.0, 100.0), (0, 16))     # beyond the last frame -> last
        self.assertEqual(pp.frame_range(RESUMED_TIMES, 5.0, 5.0), (11, 11))      # a single frame

    def test_production_like_grid_keeps_91_frames_for_the_report_window(self):
        # a Re=1000 run to t=700: dt = CFL dx / (1 + Ma) = 0.5 * 0.003 / 1.3, save_every = round(0.5 / dt) = 433,
        # frame_dt = 433 dt = 0.49962, and no capture AT t=420 (the run does not stop there)
        dt = 0.5 * 0.003 / 1.3
        times = np.arange(1403) * (433 * dt)
        first, last = pp.frame_range(times, 375.0, 420.0)
        self.assertEqual((first, last), (751, 841))
        self.assertEqual(last - first + 1, 91)                                   # as for a run ending at t=420
        self.assertAlmostEqual(times[first], 375.2, delta=0.05)
        self.assertAlmostEqual(times[last], 420.2, delta=0.05)

    def test_inverted_or_empty_window_is_an_error(self):
        with self.assertRaises(SystemExit):
            pp.frame_range(RESUMED_TIMES, 6.0, 4.7)
        with self.assertRaises(SystemExit):
            pp.frame_range(np.zeros(0), 1.0, 2.0)


class SelectFramesTests(unittest.TestCase):
    def test_default_call_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, RESUMED_ITERATIONS)
            indices, times, frame_dt = pp.select_frames(d, 4.7, 1)
            self.assertEqual(indices, list(range(10, 17)))
            np.testing.assert_allclose(times, [4.7, 5.0, 5.5, 6.0, 6.5, 7.0, 7.1], atol=1e-12)
            self.assertAlmostEqual(frame_dt, 0.5, places=12)
            self.assertEqual(pp.select_frames(d, 4.7, 1, None)[0], indices)

    def test_end_time_bounds_the_animation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            make_run(d, RESUMED_ITERATIONS)
            indices, times, _ = pp.select_frames(d, 4.7, 1, 6.0)
            self.assertEqual(indices, [10, 11, 12, 13])
            np.testing.assert_allclose(times, [4.7, 5.0, 5.5, 6.0], atol=1e-12)
            indices, times, _ = pp.select_frames(d, 4.7, 2, gif_end_time=6.0)      # stride starts at the first frame
            self.assertEqual(indices, [10, 12])
            np.testing.assert_allclose(times, [4.7, 5.5], atol=1e-12)
            indices, times, _ = pp.select_frames(d, 4.6, 1, 6.2)                   # nearest frames: 4.5 .. 6.0
            self.assertEqual(indices, [9, 10, 11, 12, 13])
            self.assertEqual(pp.select_frames(d, 4.7, 1, 1e9)[0], list(range(10, 17)))   # far end -> last frame
            with self.assertRaises(SystemExit):
                pp.select_frames(d, 6.0, 1, 4.7)


class StatisticsWindowTests(unittest.TestCase):
    def setUp(self):
        self.t = 0.01 * (1.0 + np.arange(60000))          # t in (0, 600]
        self.f = 0.3 * 0.23                                # St 0.23 at Ma 0.3
        self.cl = np.sin(2 * np.pi * self.f * self.t) + 0.002 * self.t   # a slow drift makes the window matter

    def test_stats_mask_bounds_are_inclusive(self):
        t = np.array([179.99, 180.0, 300.0, 420.0, 420.01])
        np.testing.assert_array_equal(pp.stats_mask(t, 180.0), [False, True, True, True, True])
        np.testing.assert_array_equal(pp.stats_mask(t, 180.0, 420.0), [False, True, True, True, False])
        np.testing.assert_array_equal(pp.stats_mask(t, 180.0, None), pp.stats_mask(t, 180.0))

    def test_compute_strouhal_default_is_unchanged_and_the_end_time_truncates(self):
        st_open, f_open, amp_open = pp.compute_strouhal(self.t, self.cl, 180.0)
        self.assertEqual(pp.compute_strouhal(self.t, self.cl, 180.0, None), (st_open, f_open, amp_open))
        self.assertAlmostEqual(st_open, 0.23, delta=0.002)
        st_w, f_w, amp_w = pp.compute_strouhal(self.t, self.cl, 180.0, 420.0)
        self.assertAlmostEqual(st_w, 0.23, delta=0.002)
        # identical to the open-ended call applied to the sliced history
        m = (self.t >= 180.0) & (self.t <= 420.0)
        st_s, f_s, amp_s = pp.compute_strouhal(self.t[m], self.cl[m], 180.0)
        self.assertEqual((st_w, f_w, amp_w), (st_s, f_s, amp_s))
        # the drift term makes the open-ended amplitude larger than the windowed one
        self.assertGreater(amp_open, amp_w)
        mean_open = float(self.cl[pp.stats_mask(self.t, 180.0)].mean())
        mean_w = float(self.cl[pp.stats_mask(self.t, 180.0, 420.0)].mean())
        self.assertGreater(mean_open, mean_w)

    def test_an_empty_statistics_window_is_an_error(self):
        with self.assertRaises(SystemExit):
            pp.compute_strouhal(self.t, self.cl, 700.0, 800.0)
        with self.assertRaises(SystemExit):
            pp.compute_strouhal(self.t, self.cl, 300.0, 300.0)


class ParserTests(unittest.TestCase):
    def test_end_time_options_default_to_the_old_behaviour(self):
        args = pp.build_parser().parse_args([])
        self.assertIsNone(args.gif_end_time)
        self.assertIsNone(args.st_end_time)
        self.assertEqual(args.gif_start_time, 100.0)
        self.assertEqual(args.st_start_time, 90.0)
        args = pp.build_parser().parse_args(["--st-start-time", "180", "--st-end-time", "420",
                                             "--gif-start-time", "375", "--gif-end-time", "420"])
        self.assertEqual((args.st_start_time, args.st_end_time, args.gif_start_time, args.gif_end_time), (180.0, 420.0, 375.0, 420.0))

    def test_inverted_windows_are_rejected_before_any_file_is_read(self):
        with self.assertRaises(SystemExit):
            pp.main(["--case-dir", "/nonexistent", "--gif-start-time", "375", "--gif-end-time", "300"])
        with self.assertRaises(SystemExit):
            pp.main(["--case-dir", "/nonexistent", "--st-start-time", "180", "--st-end-time", "180"])


if __name__ == "__main__":
    unittest.main()
