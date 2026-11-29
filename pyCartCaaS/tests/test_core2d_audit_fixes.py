"""Regression tests for stage ordering, filter forms and IB options of the strict path.

* coupled sub-stage IB forcing refreshes the primitives before forcing and
  keeps the stage update: with a zero force it reproduces the uncoupled run;
* the in-stage forcing-solver forces are accumulated into cl/cd together with
  the post-step call (5 in-stage + 1 post-step calls on a 6-stage step);
* the filter strength schedule ("ramp" and "step");
* the metric-consistent filter (Q/J) keeps a uniform stream exact on a kinked
  stretched mesh, whereas the J*Q form injects a spurious pressure;
* the N-S IB applies no heat source by default, ``ib_heat_flag=1`` changes the
  near-wall pressure, and the unimplemented Neumann wall raises;
* the interior solid-damping field, its suppression of the cavity ringing of a
  closed IB body, and numpy/torch-cpu parity with damping;
* the isentropic potential-flow start on numpy and torch-cpu;
* CUDA-graph versus eager (and numpy) parity with coupled forcing, the coupled
  filter, the filter ramp and damping (same in-stage filter time on both paths).
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d import CaseConfig2D, Solver2D
from pycartcaas.core2d.filter import filter_sigma_value
from pycartcaas.core2d.mesh import Mesh2D, transform_coordinate_2d
from pycartcaas.core2d.solid_damping import solid_sigma_field


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _kill_ib(solver: Solver2D) -> None:
    """Turn the IB into an exact no-op (zero spread operator, identity matrix)."""

    solver.ib.spread[:] = 0.0
    solver.ib.spread_t = solver.ib.spread.T
    solver.ib.matrix[:] = np.eye(solver.ib.matrix.shape[0])


BASE = dict(nx=60, ny=52, npml=10, length_x=4.0, length_y=3.0 * 32 / 40, mach=0.3, cfl=0.5,
            source_flag=1, source_amplitude=1e-3, source_x=0.8, source_y=0.0,
            cylinder_radius=0.3, cylinder_points=24, filter_enabled=False, total_steps=1)


class CoupledForcingTests(unittest.TestCase):
    def test_coupled_flag_with_zero_force_matches_uncoupled(self):
        a = Solver2D.initialize(CaseConfig2D(**BASE))
        b = Solver2D.initialize(CaseConfig2D(**BASE, coupled_flag=1))
        _kill_ib(a)
        _kill_ib(b)
        for _ in range(3):
            a.step()
            b.step()
        for name in ("u", "v", "p", "rho"):
            np.testing.assert_allclose(
                getattr(b.state, name), getattr(a.state, name), rtol=0.0, atol=1e-13,
                err_msg=f"coupled sub-stage forcing with zero force changed {name}",
            )

    def test_coupled_forces_accumulate_over_substages(self):
        from pycartcaas.core2d import ib as ibmod
        from pycartcaas.core2d import solver as solvermod

        calls = []
        orig = ibmod.forcing_solver

        def spy(ib, state):
            out = orig(ib, state)
            calls.append((float(out[0]), float(out[1])))
            return out

        # lddrk imports forcing_solver lazily from the module; solver.py bound
        # the name at import time, so patch both call sites.
        ibmod.forcing_solver = spy
        solvermod.forcing_solver = spy
        try:
            solver = Solver2D.initialize(CaseConfig2D(**BASE, coupled_flag=1))
            solver.step()  # first step -> 6 stages -> 5 in-stage + 1 post-step calls
        finally:
            ibmod.forcing_solver = orig
            solvermod.forcing_solver = orig
        self.assertEqual(len(calls), 6)
        scale = 2.0 / 0.3**2
        cl_sum = sum(c[0] for c in calls)
        cd_sum = sum(c[1] for c in calls)
        self.assertAlmostEqual(float(solver.cl), -cl_sum * scale, places=10)
        self.assertAlmostEqual(float(solver.cd), -cd_sum * scale, places=10)


class FilterScheduleTests(unittest.TestCase):
    def test_ramp_schedule_is_legacy(self):
        cfg = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12, filter_sigma=0.5, filter_start_time=2.0)
        self.assertEqual(filter_sigma_value(cfg, 1.0), 0.5)
        self.assertAlmostEqual(filter_sigma_value(cfg, 3.0), max(0.3, 0.5 * np.exp(-0.25)))
        self.assertEqual(filter_sigma_value(cfg, 100.0), 0.3)

    def test_step_schedule_uses_floor(self):
        cfg = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12, filter_sigma=1.0,
                           filter_start_time=20.0, filter_sigma_floor=0.2, filter_schedule="step")
        self.assertEqual(filter_sigma_value(cfg, 19.0), 1.0)
        self.assertEqual(filter_sigma_value(cfg, 20.5), 0.2)


def _abrupt_axis(x_lo, x_hi, u_lo, u_hi, dx, ratio, npml):
    core = np.arange(u_lo, u_hi + 0.5 * dx, dx)
    right = [core[-1]]
    d = dx
    while right[-1] < x_hi:
        d *= ratio
        right.append(right[-1] + d)
    left = [core[0]]
    d = dx
    while left[-1] > x_lo:
        d *= ratio
        left.append(left[-1] - d)
    x = np.concatenate([np.array(left[1:])[::-1], core, np.array(right[1:])])
    return np.concatenate([x[0] - (x[1] - x[0]) * np.arange(npml, 0, -1), x,
                           x[-1] + (x[-1] - x[-2]) * np.arange(1, npml + 1)])


class MetricConsistentFilterTests(unittest.TestCase):
    def _run(self, metric: bool, steps: int = 60):
        dx = 0.05
        npml = 12
        x = _abrupt_axis(-3.0, 3.0, -1.0, 1.0, dx, 1.03, npml)
        y = _abrupt_axis(-3.0, 3.0, -1.0, 1.0, dx, 1.03, npml)
        jac, xi_x, eta_y = transform_coordinate_2d(x, y, dx)
        mesh = Mesh2D.from_arrays(x=x, y=y, jacobian=jac, xi_x=xi_x, eta_y=eta_y)
        cfg = CaseConfig2D(nx=len(x), ny=len(y), npml=npml, length_x=6.0, length_y=6.0, delta_override=dx,
                           mach=0.3, cfl=0.5, source_flag=0, cylinder_radius=0.3, cylinder_points=24,
                           filter_sigma=0.3, filter_start_time=1e4, filter_metric_consistent=metric)
        solver = Solver2D.initialize(cfg, mesh=mesh)
        _kill_ib(solver)
        for _ in range(steps):
            solver.step()
        py, px = cfg.physical_slice
        return float(np.abs(solver.state.p[py, px] - cfg.p_inlet).max())

    def test_uniform_stream_is_preserved_on_kinked_mesh(self):
        self.assertLess(self._run(True), 1e-12)

    def test_jq_filter_form_injects_spurious_pressure(self):
        # The J*Q form (filter_metric_consistent=False) is not exact on the abrupt 1.03 stretch.
        self.assertGreater(self._run(False), 1e-5)


class NSHeatFlagTests(unittest.TestCase):
    def test_default_ns_has_no_heat_source(self):
        cfg = CaseConfig2D(nx=48, ny=40, npml=6, cylinder_points=16, mach=0.3, ns_flag=1, reynolds=150.0,
                           filter_enabled=False)
        self.assertEqual(cfg.ib_heat_flag, 0)
        solver = Solver2D.initialize(cfg)
        solver.step()
        self.assertEqual(solver.diagnostics()["has_nan"], 0.0)

    def test_heat_flag_changes_pressure_near_wall(self):
        base = dict(nx=48, ny=40, npml=6, cylinder_points=16, mach=0.3, ns_flag=1, reynolds=150.0, filter_enabled=False)
        a = Solver2D.initialize(CaseConfig2D(**base))
        b = Solver2D.initialize(CaseConfig2D(**base, ib_heat_flag=1))
        a.step()
        b.step()
        self.assertGreater(float(np.abs(a.state.p - b.state.p).max()), 1e-6)

    def test_neumann_wall_with_heat_raises(self):
        with self.assertRaises(NotImplementedError):
            CaseConfig2D(nx=48, ny=40, npml=6, cylinder_points=16, mach=0.3, ns_flag=1,
                         ib_heat_flag=1, wall_temp_bc_flag=1)


class SolidDampingTests(unittest.TestCase):
    def test_sigma_field_matches_analytic_cylinder_ramp_support(self):
        cfg = CaseConfig2D(nx=120, ny=100, npml=10, length_x=6.0, length_y=5.0, cylinder_radius=0.5,
                           cylinder_points=60, solid_damping_flag=1)
        solver = Solver2D.initialize(cfg)
        sig = solid_sigma_field(solver.state, solver.ib.points, solver.ib.points_per_body)
        x = np.asarray(solver.state.mesh_x)
        y = np.asarray(solver.state.mesh_y)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        rr = np.hypot(xx, yy)
        r_in = 0.5 - 3.0 * cfg.delta
        self.assertEqual(float(sig.max()), cfg.solid_damping_sigma)
        self.assertTrue(np.all(sig[rr > r_in + 1e-9] == 0.0))
        self.assertTrue(np.all(sig[rr < r_in - 1e-9] > 0.0))

    def test_damping_suppresses_interior_ringing(self):
        base = dict(nx=140, ny=110, npml=12, length_x=5.0, length_y=4.0 * 86 / 116, mach=0.3, cfl=0.5,
                    source_flag=0, cylinder_radius=0.5, cylinder_points=48, filter_sigma=0.3,
                    filter_start_time=1e4, total_steps=1)
        a = Solver2D.initialize(CaseConfig2D(**base))
        b = Solver2D.initialize(CaseConfig2D(**base, solid_damping_flag=1))
        x = np.asarray(a.state.mesh_x)
        y = np.asarray(a.state.mesh_y)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        # Deep interior (the damping ramp starts 3 cells inside the surface).
        interior = np.hypot(xx, yy) < 0.2
        for _ in range(240):
            a.step()
            b.step()
        speed_free = float(np.hypot(a.state.u, a.state.v)[interior].max())
        speed_damped = float(np.hypot(b.state.u, b.state.v)[interior].max())
        pstd_free = float(np.std(a.state.p[interior]))
        pstd_damped = float(np.std(b.state.p[interior]))
        # typical values, free vs damped: 0.22 vs 0.002 (speed), 6e-2 vs 4e-4 (pressure std)
        self.assertLess(speed_damped, 0.1 * speed_free)
        self.assertLess(pstd_damped, 0.1 * pstd_free)
        self.assertEqual(b.diagnostics()["has_nan"], 0.0)

    def test_damping_on_torch_cpu_matches_numpy(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        base = dict(nx=48, ny=40, npml=6, cylinder_points=16, mach=0.2, solid_damping_flag=1, total_steps=4)
        ref = Solver2D.initialize(CaseConfig2D(**base))
        alt = Solver2D.initialize(CaseConfig2D(**base, backend="torch", device="cpu"))
        for _ in range(4):
            ref.step()
            alt.step()
        np.testing.assert_allclose(alt.state.backend.to_numpy(alt.state.p), ref.state.p, rtol=1e-12, atol=1e-14)


class PotentialStartTests(unittest.TestCase):
    def test_isentropic_start_is_backend_safe_and_consistent(self):
        from pycartcaas.core2d.initial_fields import potential_flow_start

        cfg = CaseConfig2D(nx=64, ny=56, npml=8, cylinder_points=20, mach=0.3, cylinder_radius=0.5,
                           length_x=4.0, length_y=3.5)
        solver = Solver2D.initialize(cfg)
        potential_flow_start(solver)
        rho = np.asarray(solver.state.rho)
        p = np.asarray(solver.state.p)
        np.testing.assert_allclose(p, cfg.p_inlet * rho**cfg.gamma, rtol=1e-12)
        try:
            import torch  # noqa: F401
        except ImportError:
            return
        alt = Solver2D.initialize(replace(cfg, backend="torch", device="cpu"))
        potential_flow_start(alt)
        np.testing.assert_allclose(alt.state.backend.to_numpy(alt.state.u), solver.state.u, rtol=1e-12, atol=0)


@unittest.skipUnless(_cuda_available(), "CUDA device not available")
class CudaGraphCoupledFilterParityTests(unittest.TestCase):
    def test_graphed_matches_eager_with_coupled_filter_ramp_and_damping(self):
        import torch

        # IB spacing ds ~ dx keeps the effect matrix well conditioned, so the
        # backend comparison is not dominated by LU round-off amplification.
        base = dict(nx=64, ny=56, npml=8, length_x=4.0, length_y=3.5, cylinder_radius=0.5,
                    cylinder_points=38, mach=0.3, ns_flag=1, reynolds=150.0,
                    coupled_flag=1, coupled_filter_enabled=True, vsad_flag=1, solid_damping_flag=1,
                    filter_sigma=0.2, total_steps=14)
        dt = CaseConfig2D(**base).dt
        base["filter_start_time"] = 5.0 * dt
        # stage_kernel="reference": this test isolates the step logic (graph vs
        # eager vs numpy); generated-kernel parity is locked separately in
        # tests/test_stage_kernels.py and tests/test_gpu_parity_audit.py.
        eager = Solver2D.initialize(CaseConfig2D(**base, backend="torch", device="cuda", stage_kernel="reference"))
        graphed = Solver2D.initialize(CaseConfig2D(**base, backend="torch", device="cuda", stage_kernel="reference",
                                                   use_cuda_graphs=True))
        ref = Solver2D.initialize(CaseConfig2D(**base))
        for _ in range(14):
            eager.step()
            graphed.step()
            ref.step()
        torch.cuda.synchronize()
        for name in ("u", "v", "p", "rho"):
            g = graphed.state.backend.to_numpy(getattr(graphed.state, name))
            e = eager.state.backend.to_numpy(getattr(eager.state, name))
            np.testing.assert_allclose(g, e, rtol=1e-12, atol=1e-14, err_msg=f"graph vs eager {name}")
            np.testing.assert_allclose(e, getattr(ref.state, name), rtol=1e-9, atol=1e-11, err_msg=f"cuda vs numpy {name}")
        self.assertAlmostEqual(float(graphed.cd), float(eager.cd), places=10)
        self.assertAlmostEqual(float(eager.cd), float(ref.cd), places=6)


if __name__ == "__main__":
    unittest.main()
