"""CPU smokes of the thesis chapter-3 benchmark drivers (examples/thesis_ch3).

Runs ``run_thesis_cylinder.py`` (stationary cylinder, oscillating cylinder, oscillating square: numpy
backend, dx 0.1, domain 4, 20 steps) and ``run_adcf_plate.py`` (10 steps, dx 0.05, domain 2) through
their ``main(argv)`` entry points into temporary directories, checks the documented output files, then
runs ``postprocess_thesis_cylinder.py`` on the outputs (stationary: ``shedding_started`` False, every
summary key present). Each driver call is a few seconds; the whole module stays well under the ~20 s
budget per case.

Also covered: the step-index statistics window (an on-grid ``--stats-start`` gives identical
accumulator / history windows and the Fig. 39 identity holds exactly), the Table 11 inertial-area
convention of the post-processor (``cl_rms_alt_inertia`` / ``alt_inertial_area``), the body-relative
interior Mach number, the refusal of a body-force model the core does not implement (predicate
monkeypatched), the restore of ``ib.DEFAULT_IB_OPERATOR``, the ``--dx 1/60`` fraction type, and the
ADCF driver's ``outcome`` / ``--filter-interval`` / labelled colour range.
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

cyl = importlib.import_module("examples.thesis_ch3.run_thesis_cylinder")
post = importlib.import_module("examples.thesis_ch3.postprocess_thesis_cylinder")
plate = importlib.import_module("examples.thesis_ch3.run_adcf_plate")


SUMMARY_KEYS = {
    "case", "case_dir", "params", "window", "n_samples", "window_complete", "f_st", "st_fft", "st_zero_crossing",
    "cd_mean", "cd_std", "cd_ib_mean", "cd_damp_mean", "cl_mean", "cl_rms", "cl_rms_about_zero", "cl_amp",
    "cl_amp_halfcycle_peak_mean", "cl_ib_rms", "cl_rms_alt_inertia", "alt_inertial_area", "p_rms_probe", "directivity",
    "directivity_all", "cp", "wall_error", "interior_mach_max", "interior_mach_mean", "interior_cells",
    "interior_mach_relative_max", "interior_mach_relative_mean", "interior_body_velocity_final", "interior_mach_note",
    "body_force", "n_cycles", "shedding_started", "figures",
}
BODY_FORCE_KEYS = {"theta_deg", "s", "fx", "fy", "sum_fx_ds", "sum_fy_ds", "window", "n_samples", "field_npz",
                   "lagrangian_force_defined", "cd_ib_mean_same_window", "cl_ib_mean_same_window", "identity_residual_x",
                   "identity_residual_y", "note"}
COMMON = ["--backend", "numpy", "--device", "cpu", "--dx", "0.1", "--domain", "4", "--steps", "20",
          "--probe-radius", "3", "--stats-start", "0", "--save-every", "0.3", "--checkpoint-every", "10"]


class ThesisCylinderDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.stat_dir = cls.root / "cyl_stat"
        cls.result = cyl.main(COMMON + ["--output", str(cls.stat_dir)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_stationary_outputs(self):
        r = self.result
        self.assertEqual(r["path"], "eager")  # numpy backend: no CUDA graphs
        self.assertFalse(r["stopped_on_nan"])
        self.assertEqual(r["n_ib_points"], 30)  # round(pi * 0.95 / 0.1)
        for name in ("history.npz", "probes.npz", "mean_fields.npz", "ib_force_mean.npz", "last_fields.npz",
                     "mesh_axes.npz", "ib_points.npz", "params.json", "diagnostics.npy", "checkpoint.npz",
                     "fields/frame_times.npz", "fields/p_step_00000.npy"):
            self.assertTrue((self.stat_dir / name).exists(), name)
        h = np.load(self.stat_dir / "history.npz")
        for key in ("t", "cl", "cd", "cl_ib", "cd_ib", "cl_damp", "cd_damp", "wall_l2", "wall_linf", "y_body", "v_body", "inertial_y"):
            self.assertEqual(h[key].shape, (20,), key)
        self.assertTrue(np.all(np.isfinite(h["wall_l2"])))
        self.assertTrue(np.all(h["wall_l2"] > 0.0))
        self.assertTrue(np.all(h["wall_linf"] >= h["wall_l2"]))
        self.assertTrue(np.all(h["y_body"] == 0.0))
        self.assertTrue(np.all(h["cl_damp"] == 0.0))  # thesis mode: no interior damping
        # the solver rows equal the IB force (damping off)
        self.assertTrue(np.array_equal(h["cl"], h["cl_ib"]))
        pr = np.load(self.stat_dir / "probes.npz")
        self.assertEqual(pr["p"].shape, (72, 20))
        self.assertIn(90.0, pr["theta_deg"].tolist())
        self.assertTrue(np.all(np.abs(pr["p"] - 1.0 / 1.4) < 1e-2))
        m = np.load(self.stat_dir / "mean_fields.npz")
        self.assertEqual(int(m["n_samples"]), 20)
        self.assertEqual(m["p_mean"].shape, (77, 77))
        f = np.load(self.stat_dir / "ib_force_mean.npz")
        self.assertEqual(int(f["n_samples"]), 20)
        self.assertEqual(int(f["first_step"]), 1)
        self.assertEqual(int(f["last_step"]), 20)
        self.assertTrue(bool(f["lagrangian_force_defined"]))
        self.assertEqual(int(h["stats_start_step"]), 0)
        # thesis Fig. 39 normalisation: -sum(F) * 2/Ma^2 equals the mean IB drag over the same samples
        cd_from_points = float(-np.sum(f["fx_step"]) * float(f["scale"]))
        self.assertAlmostEqual(cd_from_points, float(h["cd_ib"].mean()), places=9)
        last = np.load(self.stat_dir / "last_fields.npz")
        self.assertTrue(np.array_equal(last["body_velocity"], np.zeros(2)))  # stationary: U_w = 0
        # the module global is restored after the run (the driver asked for the sparse operators)
        self.assertEqual(cyl.ibmod.DEFAULT_IB_OPERATOR, "dense")
        params = json.loads((self.stat_dir / "params.json").read_text())
        self.assertEqual(params["ib_operator"], "sparse")
        self.assertEqual(params["config"]["distri_flag"], 5)
        self.assertEqual(params["config"]["solid_damping_flag"], 0)
        self.assertEqual(params["config"]["filter_interval"], 1)
        self.assertFalse(params["config"]["filter_metric_consistent"])
        self.assertEqual(params["config"]["coupled_flag"], 1)
        self.assertEqual(params["mesh"]["k2_mode"], "revised")
        self.assertGreaterEqual(params["mesh"]["metric_min"], 1.0 - 1e-12)

    def test_postprocess_stationary(self):
        s = post.main(["--case-dir", str(self.stat_dir), "--t0", "0", "--t1", "10", "--probe-r", "3"])
        self.assertEqual(set(s), SUMMARY_KEYS)
        self.assertFalse(s["shedding_started"])
        self.assertIsNone(s["st_fft"])
        self.assertEqual(s["n_samples"], 20)
        self.assertEqual(s["p_rms_probe"]["r"], 3.0)
        self.assertEqual(s["p_rms_probe"]["theta_deg"], 90.0)
        self.assertIsNotNone(s["p_rms_probe"]["value"])
        self.assertEqual(len(s["directivity"]["theta_deg"]), 72)
        self.assertEqual(len(s["cp"]["theta_deg"]), 360)
        self.assertIsNotNone(s["cp"]["cp_stagnation_r05_plus"])
        self.assertEqual(set(s["body_force"]), BODY_FORCE_KEYS)
        self.assertAlmostEqual(s["body_force"]["sum_fx_ds"], s["cd_ib_mean"], places=9)
        self.assertTrue(s["body_force"]["lagrangian_force_defined"])
        self.assertAlmostEqual(s["body_force"]["cd_ib_mean_same_window"], s["cd_ib_mean"], places=12)
        self.assertLess(abs(s["body_force"]["identity_residual_x"]), 1e-12)
        self.assertIsNotNone(s["body_force"]["field_npz"])  # stationary: spread-force field reconstructed
        self.assertIsNotNone(s["interior_mach_max"])
        self.assertGreater(s["interior_cells"], 0)
        # stationary body: the body-relative and the lab-frame interior Mach numbers coincide
        self.assertAlmostEqual(s["interior_mach_relative_max"], s["interior_mach_max"], places=14)
        self.assertEqual(s["interior_body_velocity_final"], [0.0, 0.0])
        for name in s["figures"].values():
            self.assertTrue(Path(name).exists(), name)
        self.assertTrue((self.stat_dir / "summary.json").exists())

    def test_oscillating_cylinder_and_square(self):
        osc = self.root / "cyl_osc"
        # --stats-start 0.2 = 3 dt exactly (dt = 0.8 * 0.1 / 1.2): an ON-GRID start, the case where
        # time-based sampling would differ from the history window by one sample
        r = cyl.main(COMMON + ["--motion-amplitude", "0.2", "--motion-frequency", "0.03", "--motion-start", "0.5",
                               "--stats-start", "0.2", "--output", str(osc)])
        self.assertEqual(r["path"], "eager")
        h = np.load(osc / "history.npz")
        t = h["t"]
        self.assertTrue(np.all(h["y_body"][t < 0.5] == 0.0))
        self.assertTrue(np.any(h["y_body"][t >= 0.5] != 0.0))
        moving = t >= 0.5
        expected = 0.2 * np.sin(2 * np.pi * 0.03 * (t[moving] - 0.5))
        self.assertTrue(np.allclose(h["y_body"][moving], expected))
        self.assertTrue(np.any(h["inertial_y"] != 0.0))
        self.assertAlmostEqual(float(h["inertial_area_used"]), np.pi / 4)
        # step-index window: steps 3..20 sampled by the accumulators AND selected by the post-processor
        self.assertEqual(int(h["stats_start_step"]), 3)
        f = np.load(osc / "ib_force_mean.npz")
        self.assertEqual(int(f["n_samples"]), 18)
        self.assertEqual((int(f["first_step"]), int(f["last_step"])), (3, 20))
        self.assertAlmostEqual(float(f["t_start"]), 3 * float(h["dt"]), places=15)
        s_osc = post.main(["--case-dir", str(osc), "--t0", "0.2", "--t1", "10", "--probe-r", "3", "--no-figures"])
        self.assertEqual(s_osc["n_samples"], 18)
        self.assertEqual(s_osc["body_force"]["n_samples"], 18)
        self.assertAlmostEqual(s_osc["body_force"]["sum_fx_ds"], s_osc["cd_ib_mean"], places=9)
        self.assertAlmostEqual(s_osc["body_force"]["cd_ib_mean_same_window"], s_osc["cd_ib_mean"], places=12)
        self.assertLess(abs(s_osc["body_force"]["identity_residual_x"]), 1e-12)
        # lift identity against C_L,IB minus the inertial term (per-step force summed over every forcing call)
        self.assertLess(abs(s_osc["body_force"]["identity_residual_y"]), 1e-12)
        # body-relative interior Mach number: U_w of the final step is the prescribed wall velocity
        last = np.load(osc / "last_fields.npz")
        t_end = float(last["time"])
        v_w = 0.2 * 2 * np.pi * 0.03 * np.cos(2 * np.pi * 0.03 * (t_end - 0.5))
        self.assertAlmostEqual(float(last["body_velocity"][1]), v_w, places=12)
        self.assertAlmostEqual(float(last["body_velocity"][0]), 0.0, places=15)
        self.assertAlmostEqual(s_osc["interior_body_velocity_final"][1], v_w, places=12)
        self.assertIsNotNone(s_osc["interior_mach_relative_max"])
        self.assertIn("MOVING body", s_osc["interior_mach_note"])
        # cylinder: both inertial conventions coincide (area pi/4) -> no alternative value
        self.assertIsNone(s_osc["cl_rms_alt_inertia"])
        sq = self.root / "sq_osc"
        r2 = cyl.main(COMMON + ["--shape", "square", "--re", "100", "--motion-amplitude", "0.2", "--motion-frequency", "0.028",
                                "--motion-start", "0.5", "--output", str(sq)])
        self.assertEqual(r2["n_ib_points"], 36)  # 4 * round(0.95 / 0.1)
        self.assertTrue((sq / "square_shape.dat").exists())
        h2 = np.load(sq / "history.npz")
        self.assertAlmostEqual(float(h2["body_area"]), 1.0, places=12)
        self.assertAlmostEqual(float(h2["inertial_area_used"]), 1.0, places=12)
        s = post.main(["--case-dir", str(sq), "--t0", "0.5", "--t1", "10", "--probe-r", "3", "--no-figures"])
        self.assertIsNotNone(s["cl_rms_alt_inertia"])
        self.assertAlmostEqual(s["alt_inertial_area"], np.pi / 4)
        self.assertIsNone(s["body_force"]["field_npz"])  # moving body: no spread-force field

    def test_fraction_dx_and_window_rule(self):
        self.assertAlmostEqual(cyl.fraction_float("1/60"), 1.0 / 60.0, places=17)
        self.assertEqual(cyl.fraction_float("0.017"), 0.017)
        with self.assertRaises(Exception):
            cyl.fraction_float("1/0")
        args = cyl.parse_args(["--dx", "1/60"])
        self.assertAlmostEqual(args.dx, 1.0 / 60.0, places=17)
        dt = 0.8 * 0.1 / 1.2
        # on-grid times map to their step on either side of the round-off
        self.assertEqual(cyl.step_index_at_or_after(3 * dt, dt), 3)
        self.assertEqual(cyl.step_index_at_or_after(0.2, dt), 3)
        self.assertEqual(cyl.step_index_at_or_after(0.0, dt), 0)
        self.assertEqual(cyl.step_index_at_or_before(20 * dt, dt), 20)
        mask = cyl.window_mask(20, dt, 0.2, 10.0)
        self.assertEqual(int(mask.sum()), 18)
        self.assertTrue(mask[2] and not mask[1])

    def test_unimplemented_body_force_model_is_refused(self):
        # the predicate is a capability check on the imported core; force the "not implemented" answer
        # so that the refusal branch is exercised whatever the core offers today
        self.assertTrue(cyl.body_force_model_implemented("imm"))
        with mock.patch.object(cyl, "body_force_model_implemented", return_value=False):
            with self.assertRaises(SystemExit):
                cyl.main(COMMON + ["--body-force-model", "feedback", "--output", str(self.root / "bf")])
        self.assertFalse((self.root / "bf" / "history.npz").exists())


class AdcfPlateDriverTests(unittest.TestCase):
    def test_plate_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plate_on"
            r = plate.main(["--backend", "numpy", "--device", "cpu", "--dx", "0.05", "--domain", "2", "--steps", "10",
                            "--nan-check-every", "5", "--snapshot-times", "0.1", "--output", str(out)])
            self.assertTrue(r["adcf"])
            self.assertEqual(r["steps"], 10)
            self.assertEqual(r["path"], "eager")
            self.assertEqual(r["n_plate_points"], 19)  # round(0.95 / 0.05)
            self.assertIsNone(r["blow_up_time"])  # the 10 steps stayed finite
            self.assertGreater(r["last_finite_time"], 0.0)
            self.assertFalse(r["completed"])  # --steps override: shorter than --total-time
            self.assertTrue(r["outcome"].startswith("inconclusive"))
            self.assertIn("thesis_unspecified", r)
            self.assertGreater(len(r["thesis_unspecified"]), 3)
            self.assertEqual(r["driver_choices"]["filter_interval"], 1)
            self.assertIn("is_thesis_colour_bar", r["u_range_used"])
            self.assertEqual(set(r["sigma_dc_localisation"]) >= {"cells", "fraction_within_0p1_of_le", "max_sigma"}, True)
            self.assertEqual(plate.ibmod.DEFAULT_IB_OPERATOR, "dense")  # module global restored
            self.assertTrue((out / "adcf_summary.json").exists())
            self.assertTrue((out / "snapshots" / "last_finite.npz").exists())
            self.assertTrue((out / "fig31_panel.png").exists())
            snap = np.load(out / "snapshots" / "last_finite.npz")
            self.assertEqual(snap["u"].shape, snap["sigma_dc_x"].shape)
            self.assertTrue(np.all(snap["sigma_dc_x"] >= 0.0))
            summ = json.loads((out / "adcf_summary.json").read_text())
            self.assertEqual(len(summ["series"]["t"]), len(summ["series"]["frac_sigma_x_pos"]))
            self.assertEqual(summ["config"]["dc_filter_flag"], 1)
            self.assertEqual(summ["config"]["ns_flag"], 0)
            self.assertFalse(summ["config"]["shape_closed"])
            self.assertEqual(summ["config"]["filter_sigma"], 1.0)
            off = Path(tmp) / "plate_off"
            r_off = plate.main(["--backend", "numpy", "--device", "cpu", "--dx", "0.05", "--domain", "2", "--steps", "6",
                                "--adcf", "off", "--nan-check-every", "3", "--snapshot-times", "--compare-dir", str(out),
                                "--filter-interval", "2", "--output", str(off)])
            self.assertFalse(r_off["adcf"])
            summ_off = json.loads((off / "adcf_summary.json").read_text())
            self.assertEqual(summ_off["config"]["dc_filter_flag"], 0)
            self.assertEqual(summ_off["config"]["filter_interval"], 2)
            self.assertEqual(summ_off["filter_interval"], 2)
            self.assertTrue(summ_off["outcome"].startswith("inconclusive"))
            self.assertEqual(summ_off["sigma_dc_localisation"]["cells"], 0)  # ADCF off: no sigma_DC anywhere
            self.assertTrue((off / "fig31_comparison.png").exists())
            # outcome classification covers every branch
            loc = {"cells": 20, "fraction_within_0p1_of_le": 1.0, "radius": 0.1}
            self.assertTrue(plate.classify_outcome(False, None, 20.0, 20.0, True, loc).startswith("NOT reproduced"))
            self.assertTrue(plate.classify_outcome(False, 3.2, 3.2, 20.0, False, loc).startswith("reproduced"))
            self.assertTrue(plate.classify_outcome(True, None, 20.0, 20.0, True, loc).startswith("reproduced"))
            self.assertTrue(plate.classify_outcome(True, 1.0, 1.0, 20.0, False, loc).startswith("NOT reproduced"))
            self.assertTrue(plate.classify_outcome(True, None, 1.0, 20.0, False, loc).startswith("inconclusive"))
            lo, hi, is_thesis = plate.choose_u_range(np.full((4, 4), 0.2))
            self.assertFalse(is_thesis)  # u_inf = 0.2 lies outside the thesis colour bar: data range, labelled
            self.assertTrue(plate.choose_u_range(np.full((4, 4), 0.3))[2])


if __name__ == "__main__":
    unittest.main()
