"""Guard the default: interior solid damping is OFF in every example.

The examples follow the thesis, which never damps the fictitious fluid inside
the body (the governing equations alone act there), and for the N-S cases
the interior velocity stays near zero, so ``solid_damping_flag`` is not
switched on by default anywhere. The flag stays available as an explicit
opt-in (``--damping`` / ``solid_damping=True``). The tests also cover the
command-line paths, the flag recorded in checkpoints and the resume guard of
the N-S scripts.
"""

from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contextlib
import io
import os
import subprocess
import tempfile
import warnings

import numpy as np

from pycartcaas.core2d.config import CaseConfig2D  # noqa: E402
from pycartcaas.core2d.solver import Solver2D  # noqa: E402

NS_SCRIPTS = (
    "examples.run_ns_cylinder_re1000_ma03",
    "examples.run_ns_cylinder_re150_ma03",
    "examples.run_ns_cylinder_re200_ma03",
)


class ExampleDampingDefaultTests(unittest.TestCase):
    def test_library_default_is_off(self):
        self.assertEqual(CaseConfig2D().solid_damping_flag, 0)

    def test_ns_production_scripts_default_off(self):
        for name in NS_SCRIPTS:
            mod = importlib.import_module(name)
            self.assertEqual(mod.SOLID_DAMPING_FLAG, 0, name)

    def test_ns_production_scripts_offer_damping_opt_in(self):
        for name in NS_SCRIPTS:
            src = (Path(__file__).resolve().parents[1] / (name.replace(".", "/") + ".py")).read_text()
            self.assertIn('"--damping"', src, name)
            self.assertIn("SOLID_DAMPING_FLAG = 1 if args.damping else 0", src, name)

    def test_scattering_benchmark_default_off_and_opt_in(self):
        scat = importlib.import_module("examples.run_core2d_strict_scattering")
        self.assertEqual(scat.paper_initial_pulse_config().solid_damping_flag, 0)
        self.assertEqual(scat.paper_initial_pulse_config(solid_damping=True).solid_damping_flag, 1)

    def test_euler_demo_default_off_and_opt_in(self):
        demo = importlib.import_module("examples.run_flow_over_cylinder_mach03")
        self.assertEqual(demo.flow_over_cylinder_config(0.3).solid_damping_flag, 0)
        self.assertEqual(demo.flow_over_cylinder_config(0.3, solid_damping=True).solid_damping_flag, 1)

    def test_re20_and_oscillating_scripts_default_off(self):
        root = Path(__file__).resolve().parents[1]
        re20 = (root / "examples" / "run_ns_cylinder_re20_ma03.py").read_text()
        self.assertIn("solid_damping_flag=1 if args.damping else 0", re20)
        osc = (root / "examples" / "run_oscillating_cylinder_ma0.py").read_text()
        self.assertIn("\n        solid_damping_flag=0,\n", osc)
        self.assertNotIn("\n        solid_damping_flag=1,\n", osc)  # the code line only; a comment may differ

    def test_thesis_drivers_default_off(self):
        cyl = importlib.import_module("examples.thesis_ch3.run_thesis_cylinder")
        parser = cyl.build_parser() if hasattr(cyl, "build_parser") else None
        if parser is None:
            self.skipTest("driver exposes no parser builder; covered by tests.test_thesis_drivers")
        args = parser.parse_args([])
        self.assertFalse(args.damping)


def _tiny(**overrides) -> CaseConfig2D:
    base = dict(nx=120, ny=100, npml=10, length_x=6.0, length_y=4.8, cylinder_radius=0.5,  # dx == dy == 0.06
                cylinder_points=60, mach=0.2, solid_damping_flag=1, total_steps=4,
                filter_start_time=1.0e9, source_flag=0)
    base.update(overrides)
    return CaseConfig2D(**base)


class ExampleDampingCliTests(unittest.TestCase):
    """Drive the real argparse paths (run() stubbed, nothing simulated)."""

    def _drive(self, mod, argv):
        saved_argv, saved_run = sys.argv, mod.run
        mod.run = lambda args: {}
        try:
            sys.argv = ["x", *argv]
            with contextlib.redirect_stdout(io.StringIO()):  # main() prints run()'s return value
                mod.main()
            return mod.SOLID_DAMPING_FLAG
        finally:
            sys.argv, mod.run = saved_argv, saved_run

    def test_ns_scripts_cli_paths(self):
        for name in NS_SCRIPTS:
            mod = importlib.import_module(name)
            try:
                self.assertEqual(self._drive(mod, []), 0, name)
                self.assertEqual(self._drive(mod, ["--no-damping"]), 0, name)
                self.assertEqual(self._drive(mod, ["--damping"]), 1, name)
                mod.SOLID_DAMPING_FLAG = 7  # sentinel: the SystemExit must precede the assignment
                with self.assertRaises(SystemExit):
                    self._drive(mod, ["--damping", "--no-damping"])
                self.assertEqual(mod.SOLID_DAMPING_FLAG, 7, name)
            finally:
                mod.SOLID_DAMPING_FLAG = 0

    def test_re20_cli_paths(self):
        mod = importlib.import_module("examples.run_ns_cylinder_re20_ma03")
        captured = []
        saved_argv, saved_run = sys.argv, mod.run
        mod.run = captured.append
        try:
            for argv, expected in (([], 0), (["--no-damping"], 0), (["--damping"], 1)):
                sys.argv = ["x", *argv]
                mod.main()
                self.assertEqual(mod.build_config(captured[-1]).solid_damping_flag, expected, argv)
            sys.argv = ["x", "--damping", "--no-damping"]
            with self.assertRaises(SystemExit):
                mod.main()
        finally:
            sys.argv, mod.run = saved_argv, saved_run

    def test_euler_and_scattering_reject_both_flags(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        with tempfile.TemporaryDirectory() as tmp:
            env["MPLCONFIGDIR"] = tmp
            for script in ("examples/run_flow_over_cylinder_mach03.py", "examples/run_core2d_strict_scattering.py"):
                proc = subprocess.run([sys.executable, str(root / script), "--damping", "--no-damping",
                                       "--output", str(Path(tmp) / "never_written")],
                                      cwd=str(root), env=env, capture_output=True, text=True, timeout=300)
                self.assertEqual(proc.returncode, 1, (script, proc.stdout[-300:], proc.stderr[-300:]))
                self.assertIn("mutually exclusive", proc.stderr, script)
                self.assertFalse((Path(tmp) / "never_written").exists(), script)


class CheckpointDampingFlagTests(unittest.TestCase):
    """Checkpoints record solid_damping_flag; a mismatched resume warns."""

    def test_checkpoint_records_flag_and_mismatch_warns(self):
        damped = Solver2D.initialize(_tiny(solid_damping_flag=1))
        damped.step(); damped.step()
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "ck.npz"
            damped.save_state(ck)
            with np.load(ck) as data:
                self.assertIn("solid_damping_flag", data.files)
                self.assertEqual(int(data["solid_damping_flag"]), 1)
            undamped = Solver2D.initialize(_tiny(solid_damping_flag=0))
            with self.assertWarnsRegex(UserWarning, "solid_damping_flag=1"):
                undamped.load_state(ck)
            self.assertEqual(undamped.loaded_solid_damping_flag, 1)
            # same setting: no damping warning
            same = Solver2D.initialize(_tiny(solid_damping_flag=1))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                same.load_state(ck)
            self.assertFalse([w for w in caught if "solid_damping_flag" in str(w.message)])
            self.assertEqual(same.loaded_solid_damping_flag, 1)

    def test_legacy_checkpoint_without_key_is_inferred_from_sink_rows(self):
        damped = Solver2D.initialize(_tiny(solid_damping_flag=1))
        damped.step(); damped.step()
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "ck.npz"
            damped.save_state(ck)
            with np.load(ck) as data:
                payload = {k: data[k] for k in data.files if k != "solid_damping_flag"}
            legacy = Path(tmp) / "legacy.npz"
            np.savez(legacy, **payload)
            undamped = Solver2D.initialize(_tiny(solid_damping_flag=0))
            with self.assertWarnsRegex(UserWarning, "solid_damping_flag=1"):
                undamped.load_state(legacy)
            self.assertEqual(undamped.loaded_solid_damping_flag, 1)
            # an undamped checkpoint without the key has all-zero sink rows: nothing inferred, no warning
            free = Solver2D.initialize(_tiny(solid_damping_flag=0))
            free.step(); free.step()
            ck0 = Path(tmp) / "ck0.npz"
            free.save_state(ck0)
            with np.load(ck0) as data:
                payload = {k: data[k] for k in data.files if k != "solid_damping_flag"}
            legacy0 = Path(tmp) / "legacy0.npz"
            np.savez(legacy0, **payload)
            other = Solver2D.initialize(_tiny(solid_damping_flag=0))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                other.load_state(legacy0)
            self.assertFalse([w for w in caught if "solid_damping_flag" in str(w.message)])
            self.assertEqual(other.loaded_solid_damping_flag, 0)  # exactly-zero sink rows: undamped
            self.assertTrue(other.loaded_solid_damping_verifiable)


class ResumeDampingGuardTests(unittest.TestCase):
    """The N-S scripts' check_resume_damping: match passes, mismatch refuses, unverifiable needs an explicit flag."""

    @staticmethod
    def _checkpoint(tmp: str, flag: int, *, legacy: bool = False) -> Path:
        s = Solver2D.initialize(_tiny(solid_damping_flag=flag))
        s.step(); s.step()
        path = Path(tmp) / f"ck_{flag}_{int(legacy)}.npz"
        s.save_state(path)
        if legacy:  # emulate an unverifiable checkpoint: no key, 2-row IB-only history
            with np.load(path) as data:
                payload = {k: data[k] for k in data.files if k != "solid_damping_flag"}
            payload["force_hist"] = payload["force_hist"][:2]
            np.savez(path, **payload)
        return path

    @staticmethod
    def _load(path: Path, flag: int):
        s = Solver2D.initialize(_tiny(solid_damping_flag=flag))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s.load_state(path)
        return s, [str(w.message) for w in caught]

    def test_guard_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            damped = self._checkpoint(tmp, 1)
            undamped = self._checkpoint(tmp, 0)
            legacy = self._checkpoint(tmp, 1, legacy=True)
            for name in NS_SCRIPTS:
                mod = importlib.import_module(name)
                s, _ = self._load(undamped, 0)                      # match: silent
                mod.check_resume_damping(s, undamped, 0, explicit=False)
                s, msgs = self._load(damped, 0)                     # mismatch: refused, names --damping
                self.assertTrue([m for m in msgs if "solid_damping_flag=1" in m], name)
                with self.assertRaises(SystemExit) as cm:
                    mod.check_resume_damping(s, damped, 0, explicit=True)
                self.assertIn("--damping", str(cm.exception), name)
                s, msgs = self._load(legacy, 0)                     # unverifiable: refused unless explicit
                self.assertTrue([m for m in msgs if "cannot be verified" in m], name)
                self.assertIsNone(s.loaded_solid_damping_flag)
                self.assertFalse(s.loaded_solid_damping_verifiable)
                with self.assertRaises(SystemExit):
                    mod.check_resume_damping(s, legacy, 0, explicit=False)
                mod.check_resume_damping(s, legacy, 0, explicit=True)


if __name__ == "__main__":
    unittest.main()
