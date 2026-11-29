"""Adaptive discontinuity-capturing filter (thesis 3.2.3, eqs (3.7)-(3.12)).

The filter is opt-in (``CaseConfig2D.dc_filter_flag=1``); with the flag off
the default path stays bit-identical, which the golden and fingerprint tests
of the suite check. These tests cover the coefficient tables (detector,
2-point and 4-point stencils), the configuration defaults and validation,
the strength field and the update (zero on uniform and smooth fields, ~1 at
a step, conservation, smearing, total-variation decrease, negative
pressure), numpy/torch parity, the two solver call paths (post-step and
coupled in-stage) and CUDA-graph capture.
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d import dc_filter  # noqa: E402
from pycartcaas.core2d.config import CaseConfig2D  # noqa: E402
from pycartcaas.core2d.dc_filter import (  # noqa: E402
    DC_DETECTOR,
    DC_STENCIL_OFFSETS,
    DC_STENCILS,
    apply_dc_filter_xy,
    dc_sigma,
    discontinuity_filter,
)
from pycartcaas.core2d.fluxes import update_conservative_variables  # noqa: E402
from pycartcaas.core2d.solver import Solver2D  # noqa: E402
from pycartcaas.core2d.state import State2D  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_CUDA = HAS_TORCH and __import__("torch").cuda.is_available()

# Reference tables: standard and optimised (thesis (3.9)) 4-point stencils, detector f11 (thesis (3.12))
EXPECTED_F12 = (-0.0625, 0.1875, -0.1875, 0.0625)
EXPECTED_F12_OPT = (-0.039617, 0.210383, -0.210383, 0.039617)
EXPECTED_F11 = (-0.25, 0.5, -0.25)


def _state(**overrides) -> tuple[CaseConfig2D, State2D]:
    """Body-free uniform-stream state (ib_flag=0) with Q rebuilt from the primitives."""

    base = dict(nx=64, ny=24, npml=6, mach=0.2, cfl=0.5, source_flag=0, ib_flag=0,
                filter_start_time=1.0e9, dc_filter_flag=1)
    base.update(overrides)
    cfg = CaseConfig2D(**base)
    state = State2D.allocate(cfg)
    update_conservative_variables(state)
    return cfg, state


def _set_primitives(state: State2D, p=None, u=None, v=None, rho=None) -> None:
    be = state.backend
    for target, value in ((state.p, p), (state.u, u), (state.v, v), (state.rho, rho)):
        if value is not None:
            target[:] = be.asarray(np.broadcast_to(value, state.shape).copy())
    update_conservative_variables(state)


def _total_variation(line: np.ndarray) -> float:
    return float(np.sum(np.abs(np.diff(line))))


def _step_profile(cfg: CaseConfig2D, x: np.ndarray, jump: float, osc_amp: float = 0.0) -> np.ndarray:
    """One-cell pressure step at the middle of the x axis, optionally with a
    grid-to-grid (Gibbs-like) oscillation of amplitude ``osc_amp*jump`` over
    +-4 cells around it."""

    i0 = cfg.nx // 2
    x0 = x[i0] + 0.5 * cfg.dx
    prof = np.where(x > x0, jump, 0.0)
    if osc_amp:
        idx = np.arange(cfg.nx)
        band = np.abs(idx - i0 - 0.5) <= 4.5
        prof = prof + osc_amp * jump * ((-1.0) ** idx) * band
    return cfg.p_inlet + prof


class StencilTableTests(unittest.TestCase):
    def test_detector_and_four_point_tables_equal_the_reference_values(self):
        self.assertEqual(DC_DETECTOR, EXPECTED_F11)
        self.assertEqual(DC_STENCILS[1], EXPECTED_F12)
        self.assertEqual(DC_STENCILS[2], EXPECTED_F12_OPT)
        # thesis (3.9): c_{-1} = -0.039617, c_0 = 0.210383, c_1 = -0.210383, c_2 = 0.039617
        self.assertEqual(DC_STENCIL_OFFSETS[2], (-1, 0, 1, 2))
        self.assertEqual(DC_STENCIL_OFFSETS[1], (-1, 0, 1, 2))
        self.assertEqual(DC_STENCIL_OFFSETS[0], (0, 1))
        self.assertEqual(dc_filter.DC_SHOCK_KEXI_DEFAULT, 1.0e-16)

    def test_two_point_table_is_the_sign_consistent_bogey_filter(self):
        # Bogey et al. 2009 (c_0 = 1/4, c_1 = -1/4), the sign convention of the 4-point tables.
        self.assertEqual(DC_STENCILS[0], (0.25, -0.25))

    def test_every_stencil_annihilates_constants_and_is_diffusive_on_a_step(self):
        for flag, coeffs in DC_STENCILS.items():
            offsets = DC_STENCIL_OFFSETS[flag]
            self.assertAlmostEqual(sum(coeffs), 0.0, places=15, msg=f"flag {flag}")
            # antisymmetry of D_{i+1/2} about the half point
            self.assertEqual(coeffs[: len(coeffs) // 2], tuple(-c for c in reversed(coeffs[len(coeffs) // 2 :])))
            # upward unit step U = H(i - 1/2): the update moves U_0 towards U_1
            step = lambda i: 1.0 if i >= 1 else 0.0  # noqa: E731
            d_plus = sum(c * step(0 + j) for c, j in zip(coeffs, offsets))
            d_minus = sum(c * step(0 + j - 1) for c, j in zip(coeffs, offsets))
            self.assertGreater(-(d_plus - d_minus), 0.0, msg=f"flag {flag} is anti-diffusive")


class ConfigTests(unittest.TestCase):
    def test_defaults_keep_the_filter_off_and_match_the_thesis_values(self):
        cfg = CaseConfig2D()
        self.assertEqual((cfg.dc_filter_flag, cfg.dc_sensor_flag, cfg.dc_stencil_flag), (0, 0, 2))
        self.assertEqual(cfg.dc_threshold, 1.0e-5)       # Bogey / thesis Fig. 31
        self.assertEqual(cfg.dc_epsilon, 1.0e-16)        # detector regularisation epsilon
        self.assertEqual(cfg.body_force_model, "imm")
        self.assertEqual((cfg.bf_alpha, cfg.bf_beta, cfg.bf_gamma, cfg.bf_mu), (-10.0, 0.0, 1.0, 0.005))  # (3.29)
        self.assertTrue(cfg.shape_closed)

    def test_validation(self):
        for bad in (dict(dc_filter_flag=2), dict(dc_sensor_flag=-1), dict(dc_stencil_flag=3),
                    dict(dc_threshold=0.0), dict(dc_epsilon=0.0), dict(body_force_model="goldstein"),
                    dict(bf_mu=0.0),
                    # the ADCF runs only inside background-filter applications:
                    # refuse an inert configuration
                    dict(dc_filter_flag=1, filter_enabled=False)):
            with self.assertRaises(ValueError, msg=str(bad)):
                CaseConfig2D(**bad)
        for model in ("imm", "feedback", "direct", "penalization"):
            CaseConfig2D(body_force_model=model)
        CaseConfig2D(shape_closed=False, dc_filter_flag=1, dc_sensor_flag=1, dc_stencil_flag=0)
        CaseConfig2D(dc_filter_flag=0, filter_enabled=False)  # the filter off needs no background filter


class FieldTests(unittest.TestCase):
    def test_uniform_state_is_unchanged(self):
        for sensor in (0, 1):
            cfg, state = _state(dc_sensor_flag=sensor)
            q0 = state.q_stack.copy()
            apply_dc_filter_xy(state)
            self.assertEqual(float(np.max(np.abs(state.q_stack - q0))), 0.0)
            ws = state.workspace
            self.assertEqual(float(np.max(ws.dc_sigma_x)), 0.0)
            self.assertEqual(float(np.max(ws.dc_sigma_y)), 0.0)
            self.assertEqual(ws.dc_sigma_x.shape, state.shape)

    def test_smooth_low_amplitude_wave_gives_zero_sigma_and_unchanged_q(self):
        cfg, state = _state()
        x, y = state.mesh.x, state.mesh.y
        wave = 1.0e-6 * (np.sin(2 * np.pi * x / 1.5)[None, :] + np.cos(2 * np.pi * y / 1.2)[:, None])
        _set_primitives(state, p=cfg.p_inlet + wave)
        q0 = state.q_stack.copy()
        sig_x = dc_sigma(state, 0)
        sig_y = dc_sigma(state, 1)
        self.assertEqual(float(np.max(sig_x)), 0.0)
        self.assertEqual(float(np.max(sig_y)), 0.0)
        apply_dc_filter_xy(state)
        self.assertEqual(float(np.max(np.abs(state.q_stack - q0))), 0.0)

    def test_pressure_step_sigma_profile_conservation_and_smearing(self):
        cfg, state = _state()
        x = state.mesh.x
        jump = 0.1 * cfg.p_inlet
        _set_primitives(state, p=_step_profile(cfg, x, jump)[None, :])
        q0 = state.q_stack.copy()
        i0 = cfg.nx // 2
        row = cfg.ny // 2
        sig = dc_sigma(state, 0)
        # sigma ~ 1 at the four points around the step, exactly 0 away from it
        self.assertTrue(np.all(sig[:, i0 - 1 : i0 + 3] > 0.9), sig[row, i0 - 3 : i0 + 5])
        self.assertEqual(float(np.max(sig[:, : i0 - 3])), 0.0)
        self.assertEqual(float(np.max(sig[:, i0 + 5 :])), 0.0)
        apply_dc_filter_xy(state)
        ws = state.workspace
        np.testing.assert_array_equal(ws.dc_sigma_x, sig)
        self.assertEqual(float(np.max(ws.dc_sigma_y)), 0.0)  # p stays y-independent after the x pass
        region = (slice(None), slice(None), slice(cfg.na, cfg.nx - cfg.na))
        # conservative telescoping: the sums over the update region are preserved
        # because the edge fluxes vanish (sigma = 0 there)
        for k in range(5):
            s0, s1 = float(q0[region][k].sum()), float(state.q_stack[region][k].sum())
            self.assertLessEqual(abs(s1 - s0), 1e-12 * max(1.0, abs(s0)), msg=f"q{k + 1}")
        # the step is smeared: the largest one-cell jump of the energy drops
        line0, line1 = q0[4, row, cfg.na : cfg.nx - cfg.na], state.q_stack[4, row, cfg.na : cfg.nx - cfg.na]
        self.assertLess(np.max(np.abs(np.diff(line1))), 0.7 * np.max(np.abs(np.diff(line0))))
        # nothing moved in y-rows that were not touched (all rows identical)
        self.assertEqual(float(np.max(np.abs(state.q_stack[4] - state.q_stack[4][row][None, :]))), 0.0)

    def test_total_variation_decreases_for_a_gibbs_contaminated_step(self):
        for flag in DC_STENCILS:
            cfg, state = _state(dc_stencil_flag=flag)
            x = state.mesh.x
            jump = 0.1 * cfg.p_inlet
            row = cfg.ny // 2
            inner = slice(cfg.na, cfg.nx - cfg.na)
            # clean monotone step: the 2-point filter is a TVD diffusion
            _set_primitives(state, p=_step_profile(cfg, x, jump)[None, :])
            tv0 = _total_variation(state.q_stack[4, row, inner])
            apply_dc_filter_xy(state)
            tv1 = _total_variation(state.q_stack[4, row, inner])
            if flag == 0:
                self.assertLessEqual(tv1, tv0 * (1.0 + 1e-12))
            # step + grid-to-grid oscillation (the Gibbs scenario the filter targets)
            _set_primitives(state, p=_step_profile(cfg, x, jump, osc_amp=0.05)[None, :])
            tv0 = _total_variation(state.q_stack[4, row, inner])
            apply_dc_filter_xy(state)
            tv1 = _total_variation(state.q_stack[4, row, inner])
            self.assertLess(tv1, 0.9 * tv0, msg=f"flag {flag}: TV {tv0} -> {tv1}")


    def test_negative_pressure_keeps_sigma_in_the_unit_interval(self):
        # thesis (3.10): sigma in [0, 1]. With the dilatation sensor a negative
        # pressure gives c0^2 < 0; without the |c0^2| guard r < 0 and sigma > 1
        # (11.3 on this profile).
        for sensor in (0, 1):
            cfg, state = _state(nx=40, ny=16, dc_sensor_flag=sensor)
            x = state.mesh.x
            p = np.where(x > x[cfg.nx // 2], -0.1, cfg.p_inlet)[None, :] * np.ones((cfg.ny, 1))
            u = cfg.mach + 0.1 * (x > x[cfg.nx // 2])[None, :] * np.ones((cfg.ny, 1))
            _set_primitives(state, p=p, u=u)
            sig = dc_sigma(state, 0)
            self.assertTrue(np.all(np.isfinite(sig)), msg=f"sensor {sensor}")
            self.assertGreaterEqual(float(sig.min()), 0.0, msg=f"sensor {sensor}")
            self.assertLessEqual(float(sig.max()), 1.0, msg=f"sensor {sensor}")
            self.assertGreater(float(sig.max()), 0.9, msg=f"sensor {sensor}")  # the jump is detected
            apply_dc_filter_xy(state)
            self.assertTrue(np.all(np.isfinite(state.q_stack)), msg=f"sensor {sensor}")


@unittest.skipUnless(HAS_TORCH, "torch not available")
class TorchCpuParityTests(unittest.TestCase):
    def test_numpy_and_torch_cpu_agree(self):
        for sensor in (0, 1):
            states = {}
            for backend in ("numpy", "torch"):
                cfg, state = _state(backend=backend, device="cpu", dc_sensor_flag=sensor)
                x = np.asarray(state.backend.to_numpy(state.mesh.x))
                y = np.asarray(state.backend.to_numpy(state.mesh.y))
                # x and y steps in p (pressure sensor) AND in u / v (the
                # dilatation sensor sees div, so a y step in v is what makes
                # its y pass active; 0.2 because this fixture has dy ~ 2.9 dx,
                # which scales r by (delta/dy)^2 -- sigma_y ~ 0.95)
                y_step = (y > y[cfg.ny // 2])[:, None] * np.ones((1, cfg.nx))
                p = _step_profile(cfg, x, 0.1 * cfg.p_inlet)[None, :] + 0.05 * cfg.p_inlet * y_step
                u = cfg.mach + 0.05 * (x > x[cfg.nx // 2])[None, :] * np.ones((cfg.ny, 1))
                v = 0.2 * y_step
                _set_primitives(state, p=p, u=u, v=v)
                apply_dc_filter_xy(state)
                states[backend] = state
            n, t = states["numpy"], states["torch"]
            self.assertEqual(type(t.q_stack).__module__.split(".")[0], "torch")
            self.assertLess(float(np.max(np.abs(n.q_stack - t.backend.to_numpy(t.q_stack)))), 1e-14)
            for name in ("dc_sigma_x", "dc_sigma_y"):
                a = getattr(n.workspace, name)
                b = t.backend.to_numpy(getattr(t.workspace, name))
                self.assertGreater(float(a.max()), 0.5, msg=name)  # both passes active (x and y steps)
                self.assertLess(float(np.max(np.abs(a - b))), 1e-14)


def _solver_config(**overrides) -> CaseConfig2D:
    base = dict(nx=56, ny=48, npml=8, mach=0.2, cfl=0.5, source_flag=1, source_amplitude=1e-4,
                total_steps=10, save_every=5, filter_start_time=1.0e9, filter_interval=1, ib_flag=0)
    base.update(overrides)
    return CaseConfig2D(**base)


class SolverTests(unittest.TestCase):
    def test_five_steps_with_zero_sigma_equal_the_unfiltered_run(self):
        for label, kw in (("post-step", {}), ("coupled in-stage", dict(coupled_filter_enabled=True, coupled_flag=1))):
            off = Solver2D.initialize(_solver_config(**kw))
            on = Solver2D.initialize(_solver_config(dc_filter_flag=1, **kw))
            off.run(5)
            on.run(5)
            self.assertLess(float(np.max(np.abs(on.state.p - off.state.p))), 1e-12, msg=label)
            self.assertLess(float(np.max(np.abs(on.state.q_stack - off.state.q_stack))), 1e-12, msg=label)
            ws = on.state.workspace
            # buffers preallocated by ensure_workspace when the flag is on, and still zero
            self.assertIsNotNone(ws.dc_sigma_x)
            self.assertEqual(float(np.max(ws.dc_sigma_x)), 0.0, msg=label)
            self.assertEqual(float(np.max(ws.dc_sigma_y)), 0.0, msg=label)
            self.assertIsNone(off.state.workspace.dc_sigma_x)

    def test_active_filter_stays_finite_and_is_recorded(self):
        for sensor in (0, 1):
            solver = Solver2D.initialize(_solver_config(dc_filter_flag=1, dc_sensor_flag=sensor,
                                                        dc_threshold=1e-9, source_amplitude=0.05))
            solver.run(8)
            diag = solver.diagnostics()
            self.assertEqual(diag["has_nan"], 0.0)
            ws = solver.state.workspace
            self.assertGreater(float(np.max(ws.dc_sigma_x)), 0.1)
            self.assertLessEqual(float(np.max(ws.dc_sigma_x)), 1.0)
            self.assertGreaterEqual(float(np.min(ws.dc_sigma_x)), 0.0)


@unittest.skipUnless(HAS_CUDA, "CUDA torch not available")
class CudaGraphParityTests(unittest.TestCase):
    def test_graph_and_eager_steppers_agree_with_the_filter_active(self):
        kw = dict(backend="torch", device="cuda", stage_kernel="reference", dc_filter_flag=1,
                  dc_threshold=1e-10, source_amplitude=0.05, coupled_flag=1, coupled_filter_enabled=True)
        eager = Solver2D.initialize(_solver_config(use_cuda_graphs=False, **kw))
        graph = Solver2D.initialize(_solver_config(use_cuda_graphs=True, **kw))
        eager.run(6)
        graph.run(6)
        self.assertTrue(graph.graph_stepper)  # graphs were actually used
        pe = eager.state.backend.to_numpy(eager.state.p)
        pg = graph.state.backend.to_numpy(graph.state.p)
        self.assertLess(float(np.max(np.abs(pe - pg))), 1e-13)
        se = eager.state.backend.to_numpy(eager.state.workspace.dc_sigma_x)
        sg = graph.state.backend.to_numpy(graph.state.workspace.dc_sigma_x)
        self.assertGreater(int((se > 0).sum()), 0)  # the filter was active inside the graphed steps
        self.assertLess(float(np.max(np.abs(se - sg))), 1e-13)
        self.assertEqual(graph.diagnostics()["has_nan"], 0.0)


if __name__ == "__main__":
    unittest.main()
