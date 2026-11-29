"""Common-time comparison, physical identity and unit handling contracts."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pycartcaas.core3d.comparison import compare_runs
from pycartcaas.core3d.config import CaseConfig3D


def _write_run(path, *, n=16, dt=.05, end=20., factor=1., reynolds=300.,
               radius=.1, pressure_scale=None, pressure_units=None, reorder=False,
               complete=True, adaptive_samples=False):
    path.mkdir(parents=True)
    cfg = CaseConfig3D(nx=n, ny=n, nz=n, length_x=2., length_y=2., length_z=2.,
                       ns_flag=1, mach=.2, reynolds=reynolds, reference_velocity=.2,
                       sponge_cells=3)
    spec = {"schema": "pycartcaas.core3d.case.v1", "case": "sphere_ns", "preset": "test",
            "config": asdict(cfg), "geometry": {"type": "sphere", "radius": radius},
            "surface_edge": 1.15 * 2 / n, "omega": [0., 0., 0.], "end_time": end}
    if pressure_scale is not None:
        spec["pressure_scale_pa"] = pressure_scale
    (path / "case.json").write_text(json.dumps(spec))
    report = {"status": "passed" if complete else "incomplete", "requested_end_reached": complete,
              "time": end, "schema": "pycartcaas.core3d.run.v1"}
    (path / "report.json").write_text(json.dumps(report))
    time = np.linspace(0, end, round(end / dt) + 1)
    if adaptive_samples:
        time = end * (time / end) ** 2
    sine = np.sin(np.pi * time)
    force = factor * np.column_stack((1. + .2 * sine, .1 * sine, np.zeros_like(sine)))
    dtime = np.r_[0., np.diff(time)]
    np.savetxt(path / "history.csv", np.column_stack((time, dtime, force)), delimiter=",", comments="",
               header="time,dt,fx_body,fy_body,fz_body")
    pressure = 1 / cfg.gamma + factor * np.column_stack((.01 * sine, .02 * np.cos(np.pi * time)))
    points = np.array([[.4, 0., 0.], [0., .4, 0.]])
    if reorder:
        pressure, points = pressure[:, ::-1], points[::-1]
    data = dict(time=time, pressure=pressure, points=points, pressure_inf=1/cfg.gamma)
    if pressure_units is not None:
        data["pressure_units"] = pressure_units
    np.savez_compressed(path / "probes.npz", **data)
    axis = -1 + (np.arange(n) + .5) * 2 / n
    np.savez_compressed(path / "flow.npz", x=axis, y=axis, z=axis, time=end)
    (path / "spectrum.json").write_text(json.dumps({"status": "computed", "window_start": 9.,
                                                    "window_end": end, "peak_frequency": [999., 999.]}))
    return path


class ComparisonTests(unittest.TestCase):
    def test_actual_spacing_metrics_common_spectrum_and_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = _write_run(root / "coarse", n=16, dt=.05)
            b = _write_run(root / "fine", n=20, dt=.04, factor=2.)
            result = compare_runs([a, b], root / "comparison")
            self.assertEqual(result["status"], "comparison_complete")
            self.assertTrue(result["comparable"])
            self.assertEqual(result["convergence"], "not_established")
            self.assertEqual(result["window"]["start"], 10.)
            self.assertEqual(result["window"]["end"], 20.)
            np.testing.assert_allclose(result["runs"][1]["numerics"]["actual_spacing_xyz"], [.1] * 3)
            changes = result["changes"][0]
            self.assertAlmostEqual(changes["mean_force_on_body"]["relative_change"][0], 1., places=10)
            self.assertAlmostEqual(changes["pressure_rms_about_mean"]["relative_change"][0], 1., delta=.005)
            self.assertIsNone(changes["mean_force_on_body"]["relative_change"][1])
            self.assertIsNone(changes["dominant_force_frequency"][2]["reference"])
            self.assertAlmostEqual(result["runs"][0]["pressure_spectrum"]["peak_frequency"][0], .5, delta=.01)
            self.assertFalse(result["runs"][0]["stored_spectrum"]["used_for_common_window_metrics"])
            self.assertTrue((root / "comparison/comparison.json").is_file())
            self.assertGreater((root / "comparison/comparison.png").stat().st_size, 1000)
            self.assertTrue(any(i["field"] == "numerics.actual_spacing_xyz" for i in result["issues"]))

    def test_adaptive_samples_use_physical_time_not_array_half(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = _write_run(root / "a", adaptive_samples=True, dt=.02)
            b = _write_run(root / "b", dt=.025)
            result = compare_runs([a, b], root / "out", make_plot=False)
            self.assertEqual(result["window"]["start"], 10.)
            self.assertAlmostEqual(result["runs"][0]["metrics"]["mean_force_on_body"][0], 1., delta=2e-5)
            self.assertAlmostEqual(result["runs"][0]["metrics"]["rms_force_about_mean"][0], .2/np.sqrt(2), delta=.001)

    def test_reordered_probes_are_matched_by_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = _write_run(root / "a")
            b = _write_run(root / "b", reorder=True)
            result = compare_runs([a, b], root / "out", make_plot=False)
            self.assertTrue(result["comparable"])
            np.testing.assert_allclose(result["changes"][0]["pressure_rms_about_mean"]["absolute_change"], 0, atol=1e-15)

    def test_physics_mismatch_and_probe_mismatch_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = _write_run(root / "a")
            b = _write_run(root / "b", reynolds=600., radius=.2)
            with np.load(b / "probes.npz") as f:
                data = {k: f[k] for k in f.files}
            data["points"] = data["points"] + .1
            np.savez_compressed(b / "probes.npz", **data)
            result = compare_runs([a, b], root / "out", make_plot=False)
            self.assertFalse(result["comparable"])
            fields = {issue["field"] for issue in result["issues"] if issue["severity"] == "error"}
            self.assertTrue({"physics.reynolds", "physics.geometry", "probe_points"} <= fields)
            self.assertEqual(result["changes"][0]["pressure_comparison"], "omitted: probes differ")

    def test_different_end_times_flagged_and_common_window_used(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = _write_run(root / "a", end=20.)
            b = _write_run(root / "b", end=18.)
            result = compare_runs([a, b], root / "out", make_plot=False)
            self.assertFalse(result["comparable"])
            self.assertEqual(result["window"]["start"], 10.)
            self.assertEqual(result["window"]["end"], 18.)
            self.assertTrue(any(i["field"] == "requested_end_time" for i in result["issues"]))

    def test_pressure_scale_explicit_and_unit_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = _write_run(root / "a", pressure_scale=1000.)
            b = _write_run(root / "b", pressure_scale=1000.)
            result = compare_runs([a, b], root / "out", make_plot=False)
            m = result["runs"][0]["metrics"]
            np.testing.assert_allclose(m["pressure_rms_pa"], np.asarray(m["pressure_rms_about_mean"]) * 1000)
            c = _write_run(root / "c", pressure_units="Pa")
            with self.assertRaisesRegex(ValueError, "pressure units"):
                compare_runs([a, c], root / "out", make_plot=False)

    def test_incomplete_and_invalid_windows_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = _write_run(root / "a")
            b = _write_run(root / "b", complete=False)
            with self.assertRaisesRegex(ValueError, "completed run"):
                compare_runs([a, b], root / "out", make_plot=False)
            c = _write_run(root / "c")
            with self.assertRaisesRegex(ValueError, "common late"):
                compare_runs([a, c], root / "out", window_start=21., make_plot=False)
            with self.assertRaisesRegex(ValueError, "at least two"):
                compare_runs([a], root / "out", make_plot=False)

    def test_geometry_aliases_and_explicit_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = _write_run(root / "a"), _write_run(root / "b")
            for path, geometry in [(a, {"type": "rotor", "B": 2, "tip_radius": 1., "axis": [0, 0, 2]}),
                                   (b, {"type": "rotor", "blades": 2, "radius": 1., "axis": [0, 0, 1]})]:
                spec = json.loads((path / "case.json").read_text())
                spec["geometry"] = geometry
                (path / "case.json").write_text(json.dumps(spec))
            result = compare_runs([a, b], root / "out", window_start=12., window_end=20., make_plot=False)
            self.assertTrue(result["comparable"])
            self.assertEqual(result["window"]["duration"], 8.)

    def test_terminal_artifact_exclusion_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = _write_run(root / "a"), _write_run(root / "b")
            data = np.genfromtxt(b / "history.csv", delimiter=",", names=True)
            rows = np.column_stack([data[key] for key in data.dtype.names])
            rows[-1, 2:] = 1000.
            np.savetxt(b / "history.csv", rows, delimiter=",", comments="", header=",".join(data.dtype.names))
            result = compare_runs([a, b], root / "out", window_start=10., window_end=19.,
                                  window_reason="Exclude known terminal-step force artifact", make_plot=False)
            self.assertEqual(result["window"]["selection"], "explicit")
            self.assertIn("terminal-step", result["window"]["selection_reason"])
            self.assertEqual(result["window"]["excluded_intervals"][1]["after"], [19., 20.])
            np.testing.assert_allclose(result["changes"][0]["mean_force_on_body"]["absolute_change"], 0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
