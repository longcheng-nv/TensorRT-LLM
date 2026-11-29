"""``CaseConfig2D(ib_flag=0)``: the strict Core2D path without any immersed body.

Body-free runs are the basis of the pure-numerics benchmarks (vortex
convection through the stretched mesh / outflow sponge / PML, pulse
propagation). They must reproduce a uniform stream to round-off, propagate a
pressure pulse without touching any IB code, report zero forces, and run
identically through the eager and the CUDA-graph steppers.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D  # noqa: E402
from pycartcaas.core2d.solver import Solver2D  # noqa: E402


def _small(**overrides) -> CaseConfig2D:
    base = dict(nx=56, ny=48, npml=8, mach=0.2, cfl=0.5, source_flag=0,
                total_steps=10, save_every=5, filter_start_time=1.0e9, ib_flag=0)
    base.update(overrides)
    return CaseConfig2D(**base)


class NoBodyConfigTests(unittest.TestCase):
    def test_ib_flag_validation(self):
        with self.assertRaises(ValueError):
            _small(ib_flag=2)
        # a body-free case may carry any cylinder_points value (it is unused)
        _small(cylinder_points=1)
        with self.assertRaises(ValueError):
            _small(cylinder_points=1, ib_flag=1)
        with self.assertRaises(ValueError):
            _small(body_moving_flag=1)

    def test_solver_has_no_ib_and_no_solid_damping(self):
        solver = Solver2D.initialize(_small(solid_damping_flag=1, coupled_flag=1))
        self.assertIsNone(solver.ib)
        self.assertIsNone(solver.body_motion)
        solver.step()
        ws = solver.state.workspace
        self.assertIsNotNone(ws)
        self.assertIsNone(ws.solid_sigma)


class NoBodyPhysicsTests(unittest.TestCase):
    def test_uniform_stream_is_preserved_to_round_off(self):
        config = _small(coupled_flag=1, ns_flag=1, reynolds=200.0)
        solver = Solver2D.initialize(config)
        solver.run(10)
        s = solver.state
        self.assertLess(float(np.max(np.abs(s.u - config.mach))), 1e-12)
        self.assertLess(float(np.max(np.abs(s.v))), 1e-12)
        self.assertLess(float(np.max(np.abs(s.p - config.p_inlet))), 1e-12)
        self.assertLess(float(np.max(np.abs(s.rho - 1.0))), 1e-12)
        self.assertEqual(float(solver.cl), 0.0)
        self.assertEqual(float(solver.cd), 0.0)
        hist = solver.force_history()
        self.assertEqual(hist["cl"].size, 10)
        self.assertTrue(np.all(hist["cl"] == 0.0))
        self.assertTrue(np.all(hist["cd"] == 0.0))

    def test_pressure_pulse_propagates_without_a_body(self):
        config = _small(source_flag=1, source_amplitude=1e-3)
        solver = Solver2D.initialize(config)
        p0 = np.array(solver.state.p, copy=True)
        solver.run(8)
        diag = solver.diagnostics()
        self.assertEqual(diag["has_nan"], 0.0)
        self.assertGreater(diag["pressure_linf"], 0.0)
        # the pulse has moved: the field differs from the initial one
        self.assertGreater(float(np.max(np.abs(solver.state.p - p0))), 1e-6)
        self.assertEqual(diag["cl"], 0.0)
        self.assertEqual(diag["cd"], 0.0)

    def test_body_free_pulse_matches_body_case_far_from_the_body(self):
        # A tiny cylinder far from the pulse must not change the early pulse
        # evolution near the source beyond the IB's own (tiny) footprint; the
        # body-free run is the reference for that comparison.
        free = Solver2D.initialize(_small(source_flag=1, source_amplitude=1e-3,
                                          source_x=1.5, source_y=1.0))
        free.run(4)
        body = Solver2D.initialize(_small(ib_flag=1, cylinder_points=12, cylinder_radius=0.1,
                                          source_flag=1, source_amplitude=1e-3,
                                          source_x=1.5, source_y=1.0))
        body.run(4)
        # near the source (far from the body) the two agree closely
        xx, yy = np.meshgrid(free.state.mesh_x, free.state.mesh_y, indexing="xy")
        near = (xx - 1.5) ** 2 + (yy - 1.0) ** 2 < 0.3 ** 2
        diff = np.abs(np.asarray(free.state.p) - np.asarray(body.state.p))[near].max()
        self.assertLess(diff, 1e-6)
        self.assertTrue(np.isfinite(diff))


@unittest.skipUnless(
    __import__("importlib").util.find_spec("torch") is not None
    and __import__("torch").cuda.is_available(),
    "CUDA torch not available",
)
class NoBodyCudaGraphParityTests(unittest.TestCase):
    def test_graph_and_eager_steppers_agree(self):
        import torch  # noqa: F401

        kw = dict(source_flag=1, source_amplitude=1e-3, backend="torch", device="cuda",
                  ns_flag=1, reynolds=200.0, coupled_flag=1, stage_kernel="reference")
        eager = Solver2D.initialize(_small(use_cuda_graphs=False, **kw))
        graph = Solver2D.initialize(_small(use_cuda_graphs=True, **kw))
        eager.run(6)
        graph.run(6)
        self.assertTrue(graph.graph_stepper)  # graphs were actually used
        pe = eager.state.backend.to_numpy(eager.state.p)
        pg = graph.state.backend.to_numpy(graph.state.p)
        self.assertLess(float(np.max(np.abs(pe - pg))), 1e-13)
        self.assertEqual(float(graph.cl), 0.0)
        self.assertEqual(float(graph.cd), 0.0)


if __name__ == "__main__":
    unittest.main()
