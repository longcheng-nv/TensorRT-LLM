"""Force accounting with the interior solid damping.

The delta-function IB transmits part of the wall shear through its smeared
band into the interior fluid, where ``solid_damping`` removes it. That
momentum sink is exchanged with the body and belongs to the drag/lift:
``Solver2D.cl/cd`` = Lagrangian IB force (``cl_ib/cd_ib``) + sink
(``cl_damp/cd_damp``) when ``config.force_includes_damping`` (default).
The sink shrinks with the mesh spacing (about half when dx is halved); with
it the total drag is mesh-independent and equals that of a run without damping.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D  # noqa: E402
from pycartcaas.core2d.solid_damping import solid_damping_force, solid_sigma_field  # noqa: E402
from pycartcaas.core2d.solver import Solver2D  # noqa: E402


def _cfg(**overrides) -> CaseConfig2D:
    base = dict(nx=120, ny=100, npml=10, length_x=6.0, length_y=5.0, cylinder_radius=0.5,
                cylinder_points=60, mach=0.2, solid_damping_flag=1, total_steps=4,
                filter_start_time=1.0e9, source_flag=0)
    base.update(overrides)
    return CaseConfig2D(**base)


class DampingForceTests(unittest.TestCase):
    def test_sink_matches_numpy_quadrature(self):
        solver = Solver2D.initialize(_cfg())
        solver.step()  # builds the workspace and the damping fields
        st = solver.state
        x = np.asarray(st.mesh_x)
        y = np.asarray(st.mesh_y)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        st.u[...] = 0.01 * np.exp(-(xx ** 2 + yy ** 2) / 0.05)
        st.v[...] = -0.02 * np.exp(-(xx ** 2 + yy ** 2) / 0.05)
        fx, fy = solid_damping_force(st)
        sig = solid_sigma_field(st, solver.ib.points, solver.ib.points_per_body)
        dA = np.outer(np.asarray(st.mesh.delta_y), np.asarray(st.mesh.delta_x))
        self.assertAlmostEqual(float(fx), float((sig * st.rho * st.u * dA).sum()), delta=1e-15)
        self.assertAlmostEqual(float(fy), float((sig * st.rho * st.v * dA).sum()), delta=1e-15)
        self.assertGreater(float(fx), 0.0)
        self.assertLess(float(fy), 0.0)

    def test_cd_is_ib_plus_sink_and_the_flag_restores_the_ib_only_force(self):
        a = Solver2D.initialize(_cfg())
        b = Solver2D.initialize(_cfg(force_includes_damping=False))
        for _ in range(4):
            a.step()
            b.step()
        # the impulsive start leaves the interior moving: the sink is non-zero
        self.assertNotEqual(float(a.cd_damp), 0.0)
        self.assertAlmostEqual(float(a.cd), float(a.cd_ib) + float(a.cd_damp), delta=1e-12)
        self.assertAlmostEqual(float(a.cl), float(a.cl_ib) + float(a.cl_damp), delta=1e-12)
        self.assertEqual(float(b.cd), float(b.cd_ib))
        self.assertEqual(float(b.cl), float(b.cl_ib))
        # the flag only changes the bookkeeping, not the flow
        self.assertAlmostEqual(float(a.cd_ib), float(b.cd_ib), delta=1e-13)
        self.assertAlmostEqual(float(a.cd_damp), float(b.cd_damp), delta=1e-13)
        np.testing.assert_array_equal(a.state.u, b.state.u)
        hist = a.force_history()
        self.assertEqual(set(hist), {"cl", "cd", "cl_damp", "cd_damp", "cl_ib", "cd_ib"})
        self.assertEqual(hist["cd"].size, 4)
        np.testing.assert_allclose(hist["cd"], hist["cd_ib"] + hist["cd_damp"], rtol=0, atol=1e-12)
        d = a.diagnostics()
        self.assertIn("cd_damp", d)
        self.assertAlmostEqual(d["cd_damp"], float(a.cd_damp))

    def test_no_damping_and_no_body_report_zero_sink(self):
        s = Solver2D.initialize(_cfg(solid_damping_flag=0))
        s.run(3)
        self.assertEqual(float(s.cd_damp), 0.0)
        self.assertEqual(float(s.cd), float(s.cd_ib))
        n = Solver2D.initialize(CaseConfig2D(nx=56, ny=48, npml=8, mach=0.2, source_flag=0, total_steps=3,
                                             filter_start_time=1.0e9, ib_flag=0, solid_damping_flag=1))
        n.run(3)
        self.assertEqual(float(n.cd_damp), 0.0)
        self.assertEqual(float(n.cd), 0.0)

    def test_checkpoint_round_trip_keeps_the_parts(self):
        import tempfile
        a = Solver2D.initialize(_cfg())
        a.run(3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ck.npz"
            a.save_state(path)
            b = Solver2D.initialize(_cfg())
            b.load_state(path)
        self.assertEqual(float(b.cd_damp), float(a.cd_damp))
        self.assertEqual(float(b.cd_ib), float(a.cd_ib))
        hb = b.force_history()
        ha = a.force_history()
        np.testing.assert_array_equal(hb["cd_damp"], ha["cd_damp"])

    def test_graph_stepper_matches_eager(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        kw = dict(backend="torch", device="cuda", coupled_flag=1, total_steps=8)
        e = Solver2D.initialize(_cfg(use_cuda_graphs=False, **kw))
        g = Solver2D.initialize(_cfg(use_cuda_graphs=True, **kw))
        for _ in range(8):
            e.step()
            g.step()
        self.assertTrue(g.graph_stepper)
        self.assertAlmostEqual(float(g.cd_damp), float(e.cd_damp), delta=1e-10)
        self.assertAlmostEqual(float(g.cd), float(e.cd), delta=1e-10)
        self.assertAlmostEqual(float(g.cd_ib), float(e.cd_ib), delta=1e-10)
        he, hg = e.force_history(), g.force_history()
        np.testing.assert_allclose(hg["cd_damp"], he["cd_damp"], rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
