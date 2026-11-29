"""Thesis 3.4.3 / appendix F body-force models (``body_force_model``).

Locks the three opt-in alternatives to the influence-matrix method (IMM,
``"imm"``, the default path): ``"feedback"`` (BF1-1, Goldstein
feedback forcing (A36)), ``"direct"`` (BF1-2, direct forcing (A37)) and
``"penalization"`` (BF3, volume penalisation (A38)-(A39)) with the thesis
coefficients (3.29) alpha_BF = -10, beta_BF = 0, gamma_BF = 1, mu_BF = 0.005.

Cadence: the Lagrangian models default to the ``"frozen"`` cadence (force
evaluated once per step from the pre-step state, re-applied at every forcing
call of the step; feedback integral advanced once per step by dt) and offer
``"per_call"`` (re-evaluation at every call, per-call time weight); the
penalisation's per-call relaxation carries the call's time weight so a
coupled step relaxes by exp(-dt/mu) like the thesis source term (exact over
step pairs).

Checks: every model runs on tiny N-S and Euler cylinders (numpy) with
coupled / once-per-step forcing and both cadences; exactly zero force for a
resting fluid, a still body and Ma 0; the frozen cadence's semantics (same
force at every call of a step, evaluated from the pre-step state with the
current geometry, step force = calls x force, integral once per step) and its
guards (no step opened / more calls than the cadence produces -> clear
errors, the CUDA-graph warm-up situation); the penalisation's per-step
relaxation ratio; the Re 40 Ma 0.2 wall-condition error ordering imm <
direct < penalization (thesis Table 13 for BF2-1 / BF1-2 / BF3; values
after 80 steps on the 96x96 dx 0.05 grid: 4.6e-4 / 1.2e-2 / 4.8e-2 - the
Fig. 50(a) bands 5e-3..1e-2 and 1e-2..5e-2 for BF1-2 / BF3; BF1-1 is
1.1e-2 here, NOT the thesis's IMM-level 1e-4: an open discrepancy); the
formulas of each model against independent evaluations; the "direct"
scalings; the open-shape error of the penalisation; moving bodies rebuild
their cached data; the checkpoint helpers; torch-CPU vs numpy parity.
"""

from __future__ import annotations

import math
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pycartcaas.core2d import CaseConfig2D, Solver2D  # noqa: E402
from pycartcaas.core2d import ib as ibmod  # noqa: E402
from pycartcaas.core2d.solid_damping import interior_mask_field, solid_sigma_field  # noqa: E402
from pycartcaas.core2d.state import State2D  # noqa: E402


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


MODELS = ("imm", "feedback", "direct", "penalization")
ALTERNATIVES = ("feedback", "direct", "penalization")
LAGRANGIAN = ("feedback", "direct")

# dx == dy == 0.05, D = 1 cylinder (20 cells per diameter), ds = dx/0.95 -> 60 points.
GRID = dict(nx=96, ny=96, npml=8, length_x=4.0, length_y=4.0, cylinder_radius=0.5, cylinder_points=60,
            cfl=0.5, solid_damping_flag=0, filter_start_time=1.0e9, source_flag=0, total_steps=5)
NS = dict(**GRID, mach=0.2, ns_flag=1, reynolds=40.0, coupled_flag=1)
EULER = dict(**GRID, mach=0.2, ns_flag=0, coupled_flag=1)


def _cfg(base: dict, **overrides) -> CaseConfig2D:
    return CaseConfig2D(**{**base, **overrides})


def _resting_state(cfg: CaseConfig2D) -> tuple[State2D, ibmod.IBData]:
    state = State2D.allocate(cfg)
    state.u[:] = 0.0
    state.v[:] = 0.0
    ib = ibmod.build_cylinder_ib(cfg, state)
    return state, ib


def _perturbed_state(cfg: CaseConfig2D, seed: int = 7) -> tuple[State2D, ibmod.IBData]:
    state = State2D.allocate(cfg)
    rng = np.random.default_rng(seed)
    b = state.backend
    state.u[:] = b.asarray(cfg.mach + 0.05 * rng.standard_normal(state.shape))
    state.v[:] = b.asarray(0.05 * rng.standard_normal(state.shape))
    state.rho[:] = b.asarray(1.0 + 0.01 * rng.standard_normal(state.shape))
    ib = ibmod.build_cylinder_ib(cfg, state)
    return state, ib


def _independent_error(ib, state):
    """rho V_fw - rho V_w at the Lagrangian points from ``interpolate_to_points`` (N-S both components, Euler normal)."""

    cfg = state.config
    rho_u = ibmod.interpolate_to_points(ib, state, state.rho * state.u)
    rho_v = ibmod.interpolate_to_points(ib, state, state.rho * state.v)
    rho1 = ibmod.interpolate_to_points(ib, state, state.rho)
    if cfg.ns_flag == 1:
        return rho_u - rho1 * ib.surf_uvw[:, 0], rho_v - rho1 * ib.surf_uvw[:, 1]
    n = ib.normals
    return (rho_u * n[:, 0] + rho_v * n[:, 1]) - rho1 * (ib.surf_uvw[:, :2] * n[:, :2]).sum(axis=1), None


def _expected_force(ib, cfg, model, e_x, e_y, integral):
    """F_L ON THE FLUID of (A36)/(A37) in the "cell" scaling for the given error and (already advanced) integral."""

    if model == "feedback":
        if cfg.ns_flag == 1:
            fx = (cfg.bf_alpha * integral[:, 0] + cfg.bf_beta * e_x) * ib.cell_s
            fy = (cfg.bf_alpha * integral[:, 1] + cfg.bf_beta * e_y) * ib.cell_s
            return fx, fy
        fn = (cfg.bf_alpha * integral[:, 0] + cfg.bf_beta * e_x) * ib.cell_s
    else:
        if cfg.ns_flag == 1:
            return (cfg.bf_gamma * cfg.delta * ib.cell_s * (-e_x) / cfg.dt,
                    cfg.bf_gamma * cfg.delta * ib.cell_s * (-e_y) / cfg.dt)
        fn = cfg.bf_gamma * cfg.delta * ib.cell_s * (-e_x) / cfg.dt
    return fn * ib.normals[:, 0], fn * ib.normals[:, 1]


class BodyForceModelSmokeTests(unittest.TestCase):
    def test_every_model_runs_five_steps_on_ns_and_euler_cylinders(self):
        for base in (NS, EULER):
            for model in MODELS:
                for coupled in (1, 0):
                    cadences = ("frozen", "per_call") if model in LAGRANGIAN else (None,)
                    for cadence in cadences:
                        with self.subTest(ns_flag=base["ns_flag"], model=model, coupled_flag=coupled, cadence=cadence):
                            solver = Solver2D.initialize(_cfg(base, body_force_model=model, coupled_flag=coupled))
                            if cadence:
                                solver.ib.bf_cadence = cadence
                            solver.run(5)
                            diag = solver.diagnostics()
                            self.assertEqual(diag["has_nan"], 0.0)
                            self.assertTrue(math.isfinite(float(solver.cl)) and math.isfinite(float(solver.cd)))
                            self.assertTrue(np.all(np.isfinite(solver.state.p)))
                            # the impulsively started stream pushes on the body: a non-zero drag
                            self.assertGreater(abs(float(solver.cd)), 0.0)
                            hist = solver.force_history()
                            self.assertEqual(hist["cd"].size, 5)
                            self.assertTrue(np.all(np.isfinite(hist["cd"])))
                            l2, linf = ibmod.wall_velocity_error(solver.ib, solver.state)
                            self.assertTrue(math.isfinite(float(l2)) and float(linf) >= float(l2) >= 0.0)

    def test_imm_dispatch_has_no_side_effects_from_the_alternatives(self):
        solver = Solver2D.initialize(_cfg(NS, body_force_model="imm"))
        solver.run(2)
        self.assertIsNone(solver.ib.feedback_integral)
        self.assertIsNone(solver.ib.frozen_snapshot)
        self.assertIsNone(solver.ib.frozen_force_x)
        self.assertFalse(solver.ib.frozen_pending)
        self.assertNotIn("penal_mask", solver.ib.dev)
        self.assertNotIn("direct_scale", solver.ib.dev)
        self.assertEqual(ibmod.body_force_model(solver.config), "imm")
        # the IMM is not guarded: extra forcing calls after a step are allowed (diagnostic loops)
        for _ in range(8):
            ibmod.forcing_solver(solver.ib, solver.state)

    def test_body_force_model_resolver_and_config_validation(self):
        class _Legacy:
            pass

        self.assertEqual(ibmod.body_force_model(_Legacy()), "imm")
        with self.assertRaises(ValueError):
            CaseConfig2D(**NS, body_force_model="brinkman")
        with self.assertRaises(ValueError):
            CaseConfig2D(**NS, body_force_model="penalization", bf_mu=0.0)
        state, ib = _resting_state(_cfg(EULER))
        with self.assertRaises(ValueError):
            ibmod.forcing_solver_model(ib, state, "brinkman")

    def test_cadence_resolver(self):
        state, ib = _resting_state(_cfg(NS))
        self.assertEqual(ib.bf_cadence, ibmod.DEFAULT_BF_CADENCE)
        self.assertEqual(ibmod.DEFAULT_BF_CADENCE, "frozen")
        self.assertEqual(ibmod.bf_cadence(ib, state.config), "frozen")  # CaseConfig2D has no bf_cadence attribute
        ib.bf_cadence = "per_call"
        self.assertEqual(ibmod.bf_cadence(ib, state.config), "per_call")
        # a (future) config attribute takes precedence over the IBData switch
        self.assertEqual(ibmod.bf_cadence(ib, types.SimpleNamespace(bf_cadence="frozen")), "frozen")
        ib.bf_cadence = "stale"
        with self.assertRaises(ValueError):
            ibmod.bf_cadence(ib, state.config)
        # the state reference lets begin_step_force(ib) find its state
        self.assertIs(ib.state_ref(), state)


class ZeroForceAtRestTests(unittest.TestCase):
    def test_all_models_give_exactly_zero_force_for_resting_fluid_still_body_mach_zero(self):
        # Euler (ns_flag=1 requires mach > 0): u = v = 0 everywhere, U_w = 0, Ma = 0.
        for model in MODELS:
            for cadence in (("frozen", "per_call") if model in LAGRANGIAN else (None,)):
                with self.subTest(model=model, cadence=cadence):
                    cfg = _cfg(EULER, mach=0.0, body_force_model=model)
                    state, ib = _resting_state(cfg)
                    if cadence:
                        ib.bf_cadence = cadence
                    ibmod.begin_step_force(ib, state)  # opens the "step" of the three raw calls below
                    for _ in range(3):
                        cl, cd = ibmod.forcing_solver(ib, state)
                        self.assertEqual(float(cl), 0.0)
                        self.assertEqual(float(cd), 0.0)
                    self.assertEqual(float(np.abs(state.u).max()), 0.0)
                    self.assertEqual(float(np.abs(state.v).max()), 0.0)
                    if model == "feedback":
                        self.assertEqual(ib.feedback_integral.shape, (cfg.cylinder_points, 2))
                        self.assertEqual(float(np.abs(ib.feedback_integral).max()), 0.0)

    def test_solver_steps_at_rest_leave_only_drp_round_off(self):
        # A full step differentiates uniform fluxes with the DRP7 stencil whose
        # antisymmetric taps cancel only to round-off (~1e-17 velocities), so the
        # forces after solver steps are round-off, not exact zeros (all models alike).
        for model in MODELS:
            with self.subTest(model=model):
                solver = Solver2D.initialize(_cfg(EULER, mach=0.0, body_force_model=model))
                solver.run(3)
                self.assertLess(abs(float(solver.cl)), 1.0e-14)
                self.assertLess(abs(float(solver.cd)), 1.0e-14)
                self.assertLess(float(np.abs(solver.state.u).max()), 1.0e-15)


class FrozenCadenceTests(unittest.TestCase):
    """Frozen-cadence semantics: one evaluation per step from the pre-step state, re-applied at every call."""

    def _run_and_check(self, base, model, coupled, steps=3):
        cfg = _cfg(base, body_force_model=model, coupled_flag=coupled, bf_beta=0.4)
        solver = Solver2D.initialize(cfg)
        ib, state = solver.ib, solver.state
        self.assertEqual(ib.bf_cadence, "frozen")
        integral = np.zeros((cfg.cylinder_points, 2))
        for n in range(steps):
            # pre-step state (what the frozen force is evaluated from, before the LDDRK step)
            e_x, e_y = _independent_error(ib, state)
            if model == "feedback":
                integral[:, 0] += cfg.dt * e_x
                if cfg.ns_flag == 1:
                    integral[:, 1] += cfg.dt * e_y
            fx, fy = _expected_force(ib, cfg, model, e_x, e_y, integral)
            solver.step()
            calls = (6 if (n + 1) % 2 == 1 else 5) if coupled == 1 else 1  # 6/5 stages on odd/even steps
            with self.subTest(ns_flag=cfg.ns_flag, model=model, coupled=coupled, step=n + 1):
                self.assertFalse(ib.frozen_pending)
                self.assertEqual(ib.forcing_calls, calls)
                np.testing.assert_allclose(ib.frozen_force_x, fx, rtol=1.0e-12, atol=1.0e-18)
                np.testing.assert_allclose(ib.frozen_force_y, fy, rtol=1.0e-12, atol=1.0e-18)
                # the last call applied the frozen force, and every call of the step applied the same one
                np.testing.assert_array_equal(ib.last_force_x, ib.frozen_force_x)
                np.testing.assert_allclose(ib.step_force_x, calls * ib.frozen_force_x, rtol=1.0e-12, atol=1.0e-18)
                np.testing.assert_allclose(ib.step_force_y, calls * ib.frozen_force_y, rtol=1.0e-12, atol=1.0e-18)
                if model == "feedback":
                    np.testing.assert_allclose(ib.feedback_integral, integral, rtol=1.0e-12, atol=1.0e-18)
                # the solver's cd is the sum over the step's calls (IMM convention, -2/Ma^2 scaling)
                expect_cd = -(calls * fx.sum()) * 2.0 / cfg.mach**2
                self.assertAlmostEqual(float(solver.cd), float(expect_cd), delta=1.0e-9 * max(1.0, abs(float(expect_cd))))
        return solver

    def test_frozen_force_is_the_pre_step_evaluation_reapplied_at_every_call(self):
        for base in (NS, EULER):
            for model in LAGRANGIAN:
                for coupled in (1, 0):
                    self._run_and_check(base, model, coupled)

    def test_snapshot_buffers_are_persistent_and_in_place(self):
        solver = Solver2D.initialize(_cfg(NS, body_force_model="direct"))
        solver.run(1)
        snap, fx = solver.ib.frozen_snapshot, solver.ib.frozen_force_x
        self.assertEqual(tuple(snap.shape), (3,) + tuple(solver.state.shape))
        solver.run(2)
        self.assertIs(solver.ib.frozen_snapshot, snap)
        self.assertIs(solver.ib.frozen_force_x, fx)
        # the snapshot holds the pre-step (rho u, rho v, rho) of the LAST step: re-taking it now changes it
        before = np.array(snap[0])
        ibmod.take_frozen_snapshot(solver.ib, solver.state)
        np.testing.assert_array_equal(snap[0], solver.state.rho * solver.state.u)
        self.assertTrue(solver.ib.frozen_pending)
        self.assertGreater(float(np.abs(np.array(snap[0]) - before).max()), 0.0)

    def test_raw_call_without_an_opened_step_raises(self):
        for model in LAGRANGIAN:
            with self.subTest(model=model):
                state, ib = _perturbed_state(_cfg(NS, body_force_model=model))
                with self.assertRaisesRegex(RuntimeError, "begin_step_force"):
                    ibmod.forcing_solver(ib, state)
                # opening the step makes the same call valid
                ibmod.begin_step_force(ib, state)
                cl, cd = ibmod.forcing_solver(ib, state)
                self.assertTrue(math.isfinite(float(cl)) and math.isfinite(float(cd)))

    def test_more_calls_than_the_cadence_produces_are_refused(self):
        # The CUDA-graph stepper's warm-up passes / replays drive the step body without
        # apply_body_moving -> begin_step_force; the guard turns that into a clear error.
        for model, cadence, coupled, guarded in (
            ("direct", "frozen", 1, True), ("direct", "frozen", 0, True),
            ("feedback", "frozen", 1, True), ("feedback", "per_call", 1, True), ("feedback", "per_call", 0, True),
            ("direct", "per_call", 1, False), ("penalization", None, 1, False),
        ):
            with self.subTest(model=model, cadence=cadence, coupled=coupled):
                solver = Solver2D.initialize(_cfg(NS, body_force_model=model, coupled_flag=coupled))
                if cadence:
                    solver.ib.bf_cadence = cadence
                solver.run(2)
                limit = 6 if coupled == 1 else 1
                extra_ok = limit - solver.ib.forcing_calls  # calls the guard still accepts in this "step"
                if guarded:
                    for _ in range(extra_ok):
                        ibmod.forcing_solver(solver.ib, solver.state)
                    with self.assertRaisesRegex(RuntimeError, "use_cuda_graphs=False"):
                        ibmod.forcing_solver(solver.ib, solver.state)
                else:
                    for _ in range(extra_ok + 3):
                        ibmod.forcing_solver(solver.ib, solver.state)
                # a new step resets the counter
                solver.step()
                self.assertEqual(solver.diagnostics()["has_nan"], 0.0)

    def test_frozen_coupled_direct_with_peskin_kernel_warns_and_diverges(self):
        # The frozen correction is re-applied 6/5 times per coupled step: smooth-mode factor |1 - N c|,
        # c = gamma h mean(A ds) = 0.38 for Peskin's kernel (pair amplification 1.14 -> divergence,
        # at t ~ 1.25 here and by t = 2.5 on a dx 0.04 grid), 0.35 for the smoothed
        # kernel (0.87, stable). coupled_flag=0 is stable for both.
        gains = {}
        for flag, coupled, cadence, expect_warn in ((5, 1, "frozen", True), (5, 0, "frozen", False),
                                                    (105, 1, "frozen", False), (5, 1, "per_call", False)):
            cfg = _cfg(NS, body_force_model="direct", distri_flag=flag, coupled_flag=coupled)
            solver = Solver2D.initialize(cfg)
            solver.ib.bf_cadence = cadence
            gains[flag] = ibmod.frozen_direct_gain(solver.ib, solver.state)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                solver.step()
                solver.step()  # the flag makes it a one-shot warning
            stability = [w for w in caught if issubclass(w.category, RuntimeWarning) and "linearly unstable" in str(w.message)]
            with self.subTest(flag=flag, coupled=coupled, cadence=cadence):
                self.assertEqual(len(stability), 1 if expect_warn else 0, [str(w.message) for w in caught])
                if expect_warn:
                    self.assertIn("coupled_flag=0", str(stability[0].message))
                    diverged = False
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        for _ in range(150):
                            solver.step()
                            if solver.diagnostics()["has_nan"] == 1.0 or abs(float(solver.cd)) > 1.0e6:
                                diverged = True
                                break
                    self.assertTrue(diverged, "frozen + coupled + Peskin direct forcing was expected to diverge")
                else:
                    solver.run(60)
                    self.assertEqual(solver.diagnostics()["has_nan"], 0.0)
        self.assertTrue(0.36 < gains[5] < 0.40, gains)
        self.assertTrue(0.33 < gains[105] < 0.37, gains)
        self.assertGreater(abs(1 - 6 * gains[5]) * abs(1 - 5 * gains[5]), 1.0)
        self.assertLess(abs(1 - 6 * gains[105]) * abs(1 - 5 * gains[105]), 1.0)

    def test_frozen_matches_an_explicit_cadence_emulation(self):
        # Emulate the frozen cadence: evaluate the force from the pre-step state, then apply it with
        # apply_point_forces at every forcing call of the step (monkeypatched forcing_solver).
        import pycartcaas.core2d.solver as solmod

        frozen = {}

        def frozen_forcing(ib, state):
            return ibmod.apply_point_forces(ib, state, frozen["fx"], frozen["fy"])

        for model in LAGRANGIAN:
            cfg = _cfg(NS, body_force_model=model)
            ref = Solver2D.initialize(cfg)
            ref.ib.bf_cadence = "per_call"  # bypassed below; keeps the real path out of the emulation
            integral = np.zeros((cfg.cylinder_points, 2))
            orig_ib, orig_sol = ibmod.forcing_solver, solmod.forcing_solver
            try:
                for _ in range(12):
                    e_x, e_y = ibmod.interpolated_momentum_error(ref.ib, ref.state)
                    if model == "feedback":
                        integral[:, 0] += cfg.dt * e_x
                        integral[:, 1] += cfg.dt * e_y
                    frozen["fx"], frozen["fy"] = _expected_force(ref.ib, cfg, model, e_x, e_y, integral)
                    ibmod.forcing_solver = solmod.forcing_solver = frozen_forcing
                    ref.step()
                    ibmod.forcing_solver, solmod.forcing_solver = orig_ib, orig_sol
            finally:
                ibmod.forcing_solver, solmod.forcing_solver = orig_ib, orig_sol
            new = Solver2D.initialize(cfg)
            new.run(12)
            with self.subTest(model=model):
                np.testing.assert_allclose(new.state.u, ref.state.u, rtol=0.0, atol=2.0e-14)
                np.testing.assert_allclose(new.state.p, ref.state.p, rtol=0.0, atol=2.0e-14)
                np.testing.assert_allclose(new.force_history()["cd"], ref.force_history()["cd"], rtol=1.0e-11, atol=0.0)


class PenalizationTests(unittest.TestCase):
    def _radius(self, state: State2D) -> np.ndarray:
        x = np.asarray(state.mesh_x)
        y = np.asarray(state.mesh_y)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        return np.hypot(xx, yy)

    def test_interior_stays_at_rest_in_a_uniform_stream(self):
        cfg = _cfg(NS, reynolds=150.0, body_force_model="penalization")
        solver = Solver2D.initialize(cfg)
        solver.run(20)
        r = self._radius(solver.state)
        h = cfg.delta
        deep = r < cfg.cylinder_radius - 2.5 * h  # beyond the delta-kernel half width
        self.assertGreater(int(deep.sum()), 100)
        vmag = np.hypot(solver.state.u, solver.state.v)
        self.assertLess(float(vmag[deep].max()), 1.0e-3)
        mask = ibmod.penalization_mask(solver.ib, solver.state) > 0.0
        # the mask edge is smeared by the post-step filter and the exterior
        # stream: still far below the free-stream speed 0.2
        self.assertLess(float(vmag[mask].max()), 2.0e-2)
        self.assertEqual(solver.diagnostics()["has_nan"], 0.0)
        # without the filter the whole mask is pinned to ~1 % of the stream: the relaxation of a
        # step is exp(-dt/mu) = 0.016 (thesis mu, dt/mu = 4.2), so the edge cells inside the
        # smeared IB band keep that fraction of what the exterior pushes in per step (2.5e-3 here;
        # a relaxation of exp(-6 dt/mu) ~ 1e-11 per step would pin them to 1e-4)
        solver = Solver2D.initialize(_cfg(NS, reynolds=150.0, body_force_model="penalization", filter_enabled=False))
        solver.run(20)
        mask = ibmod.penalization_mask(solver.ib, solver.state) > 0.0
        vmag = np.hypot(solver.state.u, solver.state.v)
        self.assertLess(float(vmag[mask].max()), 5.0e-3)
        self.assertLess(float(vmag[deep].max()), 1.0e-3)

    def test_per_step_relaxation_is_exp_minus_dt_over_mu(self):
        # thesis (A38) source term: the interior relaxes by exp(-dt/mu) PER STEP whatever the
        # forcing cadence (applying dt/mu at every coupled call would give exp(-6 dt/mu)).
        base = dict(**GRID, mach=0.2, ns_flag=1, reynolds=150.0, filter_enabled=False, body_force_model="penalization")
        for mu, coupled in ((1.0, 1), (1.0, 0), (0.05, 1)):
            cfg = CaseConfig2D(**base, coupled_flag=coupled, bf_mu=mu)
            solver = Solver2D.initialize(cfg)
            r = self._radius(solver.state)
            deep = r < cfg.cylinder_radius - 3.0 * cfg.delta
            u0 = float(solver.state.u[deep].mean())
            solver.step()  # 6-stage step (step 1)
            u1 = float(solver.state.u[deep].mean())
            solver.step()  # 5-stage step
            u2 = float(solver.state.u[deep].mean())
            ratio = cfg.dt / mu
            step1 = math.exp(-12.0 / 11.0 * ratio) if coupled == 1 else math.exp(-ratio)
            with self.subTest(mu=mu, coupled=coupled):
                self.assertAlmostEqual(u1 / u0, step1, delta=2.0e-4 * step1 + 1.0e-4)
                self.assertAlmostEqual(u2 / u0, math.exp(-2.0 * ratio), delta=1.0e-3 * math.exp(-2.0 * ratio) + 1.0e-4)
                self.assertGreater(abs(u1 / u0 - math.exp(-6.0 * ratio)), 0.05)  # not dt/mu at every call
        # the factor itself carries the call weight
        cfg = CaseConfig2D(**base, coupled_flag=1, bf_mu=0.05)
        state, ib = _resting_state(cfg)
        self.assertAlmostEqual(ibmod.penalization_factor(ib, cfg), 1.0 - math.exp(-ibmod.forcing_call_weight(cfg) / 0.05), places=15)
        cfg0 = CaseConfig2D(**base, coupled_flag=0, bf_mu=0.05)
        self.assertAlmostEqual(ibmod.penalization_factor(ib, cfg0), 1.0 - math.exp(-cfg0.dt / 0.05), places=15)

    def test_mask_is_the_polygon_interior(self):
        cfg = _cfg(NS, body_force_model="penalization", solid_damping_margin=0.0)
        state, ib = _resting_state(cfg)
        mask = interior_mask_field(state, ib.points, ib.points_per_body)
        r = self._radius(state)
        self.assertTrue(np.all(r[mask] < cfg.cylinder_radius))
        self.assertTrue(np.all(mask[r < cfg.cylinder_radius - cfg.delta]))
        # equals the damping support at zero margin (same inside test)
        sigma = solid_sigma_field(state, ib.points, ib.points_per_body)
        np.testing.assert_array_equal(mask, sigma > 0.0)
        dev_mask = ibmod.penalization_mask(ib, state)
        np.testing.assert_array_equal(np.asarray(dev_mask) > 0.0, mask)
        self.assertEqual(float(np.asarray(dev_mask).max()), 1.0)

    def test_force_report_is_the_applied_momentum_change_per_unit_time(self):
        cfg = _cfg(NS, body_force_model="penalization")
        state, ib = _perturbed_state(cfg)
        u0, v0, rho0 = state.u.copy(), state.v.copy(), state.rho.copy()
        cl, cd = ibmod.forcing_solver(ib, state)
        mask = ibmod.penalization_mask(ib, state) > 0.0
        fac = ibmod.penalization_factor(ib, cfg)
        self.assertAlmostEqual(fac, 1.0 - math.exp(-(2.0 * cfg.dt / 11.0) / cfg.bf_mu), places=15)
        du = np.where(mask, -u0 * fac, 0.0)  # body at rest
        dv = np.where(mask, -v0 * fac, 0.0)
        np.testing.assert_allclose(state.u - u0, du, rtol=0.0, atol=1.0e-15)
        np.testing.assert_allclose(state.v - v0, dv, rtol=0.0, atol=1.0e-15)
        # outside the mask only the 1-ulp primitives round trip of
        # update_conservative_variables -> update_fluxes (shared with the IMM path)
        self.assertLess(float(np.abs((state.u - u0)[~mask]).max()), 1.0e-15)
        area = cfg.dx * cfg.dy
        self.assertAlmostEqual(float(cd), float((rho0 * du).sum() * area / cfg.dt), delta=1.0e-12)
        self.assertAlmostEqual(float(cl), float((rho0 * dv).sum() * area / cfg.dt), delta=1.0e-12)
        np.testing.assert_array_equal(state.rho, rho0)
        # conservative variables rebuilt from the corrected velocities
        np.testing.assert_allclose(state.q["q2"], state.rho * state.u, rtol=0.0, atol=1.0e-15)
        # no Lagrangian point forces exist for this model
        self.assertIsNone(ib.last_force_x)
        self.assertIsNone(ib.step_force_x)

    def test_explicit_scheme_is_the_literal_increment(self):
        cfg = _cfg(NS, body_force_model="penalization", bf_mu=0.05)  # w/mu = (2 dt/11)/mu = 0.076
        state, ib = _perturbed_state(cfg)
        ib.penalization_scheme = "explicit"
        u0 = state.u.copy()
        ibmod.forcing_solver(ib, state)
        mask = ibmod.penalization_mask(ib, state) > 0.0
        w = ibmod.forcing_call_weight(cfg)
        np.testing.assert_allclose((state.u - u0)[mask], -u0[mask] * (w / cfg.bf_mu), rtol=1.0e-14, atol=0.0)
        ib.penalization_scheme = "implicit"
        with self.assertRaises(ValueError):
            ibmod.forcing_solver(ib, state)

    def test_open_shape_and_empty_mask_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            plate = ibmod.write_shapes_file(Path(tmp) / "plate.dat", [ibmod.flat_plate_points(1.0, 21)])
            base = dict(nx=64, ny=64, npml=8, length_x=2.4, length_y=2.4, centre=(0.0, 0.0, 0.0), mach=0.2,
                        source_flag=0, filter_start_time=1.0e9)
            cfg = CaseConfig2D(**base, shape_file=str(plate), shape_closed=False, body_force_model="penalization")
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state)
            with self.assertRaisesRegex(ValueError, "closed body"):
                ibmod.forcing_solver(ib, state)
            # a "closed" collinear plate has no interior either
            cfg = CaseConfig2D(**base, shape_file=str(plate), shape_closed=True, body_force_model="penalization")
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state)
            with self.assertRaisesRegex(ValueError, "no mesh node lies inside"):
                ibmod.forcing_solver(ib, state)
            # the Lagrangian models work on the open plate
            for model in ("imm", "feedback", "direct"):
                cfg = CaseConfig2D(**base, shape_file=str(plate), shape_closed=False, body_force_model=model)
                state = State2D.allocate(cfg)
                ib = ibmod.build_cylinder_ib(cfg, state)
                ibmod.begin_step_force(ib, state)
                cl, cd = ibmod.forcing_solver(ib, state)
                self.assertTrue(math.isfinite(float(cl)) and math.isfinite(float(cd)))


class FeedbackAndDirectFormulaTests(unittest.TestCase):
    def test_forcing_call_weight(self):
        cfg = _cfg(NS, coupled_flag=0)
        self.assertEqual(ibmod.forcing_call_weight(cfg), cfg.dt)
        cfg = _cfg(NS, coupled_flag=1)  # default 6/5 alternation: 11 calls per step pair
        self.assertEqual(ibmod.forcing_call_weight(cfg), 2.0 * cfg.dt / 11.0)
        cfg = _cfg(NS, coupled_flag=1, lddrk_alternate=False, lddrk_stages=5)
        self.assertEqual(ibmod.forcing_call_weight(cfg), cfg.dt / 5.0)
        self.assertIs(ibmod.feedback_integral_weight, ibmod.forcing_call_weight)  # alias

    def test_per_call_feedback_force_follows_a36_on_ns_and_euler(self):
        for base in (NS, EULER):
            cfg = _cfg(base, body_force_model="feedback", bf_alpha=-10.0, bf_beta=0.7, coupled_flag=0)
            state, ib = _perturbed_state(cfg)
            ib.bf_cadence = "per_call"
            e_x, e_y = _independent_error(ib, state)
            u0 = state.u.copy()
            ibmod.begin_step_force(ib, state)
            cl, cd = ibmod.forcing_solver(ib, state)
            w = cfg.dt
            if cfg.ns_flag == 1:
                integral = np.column_stack([w * e_x, w * e_y])
            else:
                integral = np.column_stack([w * e_x, np.zeros_like(e_x)])
            fx, fy = _expected_force(ib, cfg, "feedback", e_x, e_y, integral)
            with self.subTest(ns_flag=cfg.ns_flag):
                np.testing.assert_allclose(ib.feedback_integral, integral, rtol=1.0e-13, atol=1.0e-18)
                np.testing.assert_allclose(ib.last_force_x, fx, rtol=1.0e-12, atol=1.0e-16)
                np.testing.assert_allclose(ib.last_force_y, fy, rtol=1.0e-12, atol=1.0e-16)
                self.assertAlmostEqual(float(cd), float(fx.sum()), delta=1.0e-12)
                self.assertAlmostEqual(float(cl), float(fy.sum()), delta=1.0e-12)
                # spread like the IMM: u += dt S^T F / rho
                expect_du = cfg.dt * (ib.spread.T @ fx).reshape(state.shape) / state.rho
                np.testing.assert_allclose(state.u - u0, expect_du, rtol=1.0e-11, atol=1.0e-16)
                # the next step's call keeps accumulating the (now changed) live error
                e2_x, _ = _independent_error(ib, state)
                ibmod.begin_step_force(ib, state)
                ibmod.forcing_solver(ib, state)
                np.testing.assert_allclose(ib.feedback_integral[:, 0], integral[:, 0] + w * e2_x, rtol=1.0e-12, atol=1.0e-18)

    def test_per_call_direct_force_is_the_cell_scaled_imm_rhs(self):
        for base in (NS, EULER):
            cfg = _cfg(base, body_force_model="direct", bf_gamma=0.8)
            state, ib = _perturbed_state(cfg)
            ib.bf_cadence = "per_call"
            if cfg.ns_flag == 1:
                du_dt, dv_dt, _ = ibmod.get_ns_du_dt(ib, state)
                fx = cfg.bf_gamma * cfg.delta * ib.cell_s * du_dt
                fy = cfg.bf_gamma * cfg.delta * ib.cell_s * dv_dt
            else:
                fn = cfg.bf_gamma * cfg.delta * ib.cell_s * ibmod.get_normal_du_dt(ib, state)
                fx, fy = fn * ib.normals[:, 0], fn * ib.normals[:, 1]
            cl, cd = ibmod.forcing_solver(ib, state)  # stateless: no opened step needed
            with self.subTest(ns_flag=cfg.ns_flag):
                np.testing.assert_allclose(ib.last_force_x, fx, rtol=1.0e-13, atol=1.0e-16)
                np.testing.assert_allclose(ib.last_force_y, fy, rtol=1.0e-13, atol=1.0e-16)
                self.assertAlmostEqual(float(cd), float(fx.sum()), delta=1.0e-12)
                self.assertAlmostEqual(float(cl), float(fy.sum()), delta=1.0e-12)
                scale = ibmod.direct_force_scale(ib, state)
                np.testing.assert_allclose(scale, cfg.bf_gamma * cfg.delta * ib.cell_s, rtol=0.0, atol=0.0)

    def test_direct_diagonal_scaling(self):
        cfg = _cfg(NS, body_force_model="direct", bf_gamma=1.0)
        state, ib = _perturbed_state(cfg)
        ib.bf_cadence = "per_call"
        ib.direct_scaling = "diagonal"
        scale = ibmod.direct_force_scale(ib, state)
        np.testing.assert_allclose(scale, 1.0 / np.diagonal(ib.matrix), rtol=0.0, atol=0.0)
        # the diagonal is (sum phi^2)^2/h^2 up to the 1e-12 regularisation:
        # ~7-9 times the "cell" scale h*ds at dx/ds = 0.95
        ratio = scale / (cfg.delta * ib.cell_s)
        self.assertTrue(np.all(ratio > 6.0) and np.all(ratio < 10.0), ratio)
        ib.direct_scaling = "row_sum"
        ib.dev.pop("direct_scale")
        with self.assertRaises(ValueError):
            ibmod.forcing_solver(ib, state)

    def test_direct_diagonal_scaling_is_unstable_at_gamma_one_and_usable_at_0p3(self):
        # per-call cadence (the diagonal form is a Jacobi iteration; the frozen cadence re-applies
        # the over-correction 6x per step and diverges even at gamma 0.3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            solver = Solver2D.initialize(_cfg(NS, body_force_model="direct", bf_gamma=1.0))
            solver.ib.bf_cadence = "per_call"
            solver.ib.direct_scaling = "diagonal"
            blew_up = False
            for _ in range(10):
                solver.step()
                if not math.isfinite(float(solver.cd)) or abs(float(solver.cd)) > 1.0e6:
                    blew_up = True
                    break
            self.assertTrue(blew_up, "the Jacobi-scaled direct forcing at gamma=1 was expected to diverge")
        solver = Solver2D.initialize(_cfg(NS, body_force_model="direct", bf_gamma=0.3))
        solver.ib.bf_cadence = "per_call"
        solver.ib.direct_scaling = "diagonal"
        solver.run(20)
        self.assertEqual(solver.diagnostics()["has_nan"], 0.0)
        l2_diag = float(ibmod.wall_velocity_error(solver.ib, solver.state)[0])
        self.assertTrue(math.isfinite(l2_diag) and l2_diag < 0.1)

    def test_checkpoint_helpers_make_the_feedback_resume_exact(self):
        cfg = _cfg(NS, body_force_model="feedback")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.npz"
            a = Solver2D.initialize(cfg)
            a.run(4)
            extras = ibmod.body_force_checkpoint_extras(a.ib, a.state)
            self.assertEqual(set(extras), {ibmod.FEEDBACK_INTEGRAL_CHECKPOINT_KEY})
            a.save_state(path, extra=extras)
            a.run(2)
            # resumed WITH the integral: bit-exact continuation
            b = Solver2D.initialize(cfg)
            loaded = b.load_state(path)
            self.assertTrue(ibmod.restore_body_force_extras(b.ib, b.state, loaded))
            np.testing.assert_array_equal(b.ib.feedback_integral, extras[ibmod.FEEDBACK_INTEGRAL_CHECKPOINT_KEY])
            b.run(2)
            np.testing.assert_array_equal(b.state.u, a.state.u)
            np.testing.assert_array_equal(b.state.p, a.state.p)
            self.assertEqual(float(b.cd), float(a.cd))
            # resumed WITHOUT it: the integral restarts from zero and the trajectory differs
            c = Solver2D.initialize(cfg)
            c.load_state(path)
            self.assertFalse(ibmod.restore_body_force_extras(c.ib, c.state, {}))
            c.run(2)
            self.assertGreater(float(np.abs(c.state.u - a.state.u).max()), 1.0e-6)
            # the other models have nothing to store
            d = Solver2D.initialize(_cfg(NS, body_force_model="direct"))
            d.run(1)
            self.assertEqual(ibmod.body_force_checkpoint_extras(d.ib, d.state), {})
            with self.assertRaises(ValueError):
                ibmod.restore_body_force_extras(d.ib, d.state, {ibmod.FEEDBACK_INTEGRAL_CHECKPOINT_KEY: np.zeros((3, 2))})


class WallErrorOrderingTests(unittest.TestCase):
    def test_re40_wall_error_orders_imm_direct_penalization(self):
        # thesis Table 13 / Fig. 50(a): BF2-1 (IMM) best, BF1-2 (direct) ~5e-3..1e-2, BF3 (penalisation)
        # ~1e-2..5e-2. On this grid after 80 steps (t = 1.7) with the default
        # (frozen) cadence: imm 4.6e-4, direct 1.2e-2, penalization 4.8e-2 - the thesis ordering and
        # bands for these three. BF1-1 (feedback) is 1.1e-2 here, 10-25x the IMM up to t = 12 in every
        # cadence and for every stable gain (alpha -10 / -100; -1000 diverges at CFL 0.5), whereas the
        # thesis plots it at the IMM level (~1e-4): an open discrepancy, so only finiteness and the
        # penalisation bound are asserted for it.
        l2 = {}
        for model in MODELS:
            solver = Solver2D.initialize(_cfg(NS, body_force_model=model))
            solver.run(80)
            self.assertEqual(solver.diagnostics()["has_nan"], 0.0, model)
            l2[model] = float(ibmod.wall_velocity_error(solver.ib, solver.state)[0])
        self.assertLess(l2["imm"], l2["direct"], l2)
        self.assertLess(l2["direct"], l2["penalization"], l2)
        self.assertTrue(math.isfinite(l2["feedback"]) and l2["feedback"] < l2["penalization"], l2)
        self.assertLess(l2["imm"], 1.5e-3, l2)
        self.assertTrue(3.0e-3 < l2["direct"] < 3.0e-2, l2)  # Fig. 50(a) BF1-2 band (with margin)
        self.assertTrue(1.0e-2 < l2["penalization"] < 8.0e-2, l2)  # Fig. 50(a) BF3 band (with margin)


class MovingBodyModelTests(unittest.TestCase):
    MOVING = dict(**GRID, mach=0.2, ns_flag=1, reynolds=100.0, coupled_flag=1, body_moving_flag=1,
                  aratio=0.2, fratio=1.0, f0=0.3, body_start_time=0.0, filter_enabled=False)

    def test_models_follow_a_moving_body(self):
        for model in ALTERNATIVES:
            for cadence in (("frozen", "per_call") if model in LAGRANGIAN else (None,)):
                with self.subTest(model=model, cadence=cadence):
                    solver = Solver2D.initialize(_cfg(self.MOVING, body_force_model=model, total_steps=3))
                    if cadence:
                        solver.ib.bf_cadence = cadence
                    first_dev = None
                    if model == "penalization":
                        first_dev = ibmod.penalization_mask(solver.ib, solver.state)
                    solver.run(3)
                    self.assertEqual(solver.diagnostics()["has_nan"], 0.0)
                    self.assertTrue(math.isfinite(float(solver.cl)))
                    # body motion clears ib.dev: the model data were rebuilt from the moved geometry
                    self.assertIn("body_v", solver.ib.dev)
                    self.assertGreater(float(np.asarray(solver.ib.dev["body_v"])), 0.0)  # moving upwards at t = 3 dt
                    if model == "penalization":
                        self.assertIsNot(solver.ib.dev["penal_mask"], first_dev)
                    if model == "feedback":
                        self.assertEqual(solver.ib.feedback_integral.shape, (GRID["cylinder_points"], 2))
                    if cadence == "frozen":
                        # the step's force was evaluated once (6-stage step 3) with the moved geometry
                        self.assertEqual(solver.ib.forcing_calls, 6)
                        np.testing.assert_allclose(solver.ib.step_force_y, 6 * solver.ib.frozen_force_y, rtol=1.0e-12, atol=1.0e-18)

    def test_frozen_force_uses_the_moved_geometry_and_the_pre_step_fluid(self):
        # Order: body motion -> effect windows -> momentum error (pre-step fluid, new wall velocity
        # and points) -> point force -> LDDRK step.
        cfg = _cfg(self.MOVING, body_force_model="direct", total_steps=3)
        solver = Solver2D.initialize(cfg)
        solver.run(2)
        ib, state = solver.ib, solver.state
        rhou_pre, rhov_pre, rho_pre = state.rho * state.u, state.rho * state.v, state.rho.copy()
        solver.step()
        # the moved geometry (new points / surf_uvw / spread) interpolating the pre-step fields
        e_x, e_y = ibmod.interpolated_momentum_error(ib, state, fields=(rhou_pre, rhov_pre, rho_pre))
        fx = cfg.bf_gamma * cfg.delta * ib.cell_s * (-np.asarray(e_x)) / cfg.dt
        fy = cfg.bf_gamma * cfg.delta * ib.cell_s * (-np.asarray(e_y)) / cfg.dt
        np.testing.assert_allclose(ib.frozen_force_x, fx, rtol=1.0e-12, atol=1.0e-18)
        np.testing.assert_allclose(ib.frozen_force_y, fy, rtol=1.0e-12, atol=1.0e-18)
        self.assertGreater(float(np.abs(fy).max()), 0.0)


@unittest.skipUnless(_torch_available(), "torch not installed")
class TorchParityTests(unittest.TestCase):
    def test_torch_cpu_matches_numpy_for_every_model(self):
        for base in (NS, EULER):
            for model in ALTERNATIVES:
                for cadence in (("frozen", "per_call") if model in LAGRANGIAN else (None,)):
                    results = {}
                    for backend in ("numpy", "torch"):
                        cfg = _cfg(base, body_force_model=model, bf_beta=0.5, backend=backend, device="cpu")
                        state, ib = _perturbed_state(cfg, seed=3)
                        if cadence:
                            ib.bf_cadence = cadence
                        ibmod.begin_step_force(ib, state)
                        cl, cd = ibmod.forcing_solver(ib, state)
                        cl2, cd2 = ibmod.forcing_solver(ib, state)  # second call: frozen re-application / integral / cached data
                        b = state.backend
                        results[backend] = (b.to_numpy(state.u).copy(), b.to_numpy(state.v).copy(),
                                            float(cl), float(cd), float(cl2), float(cd2))
                    u_np, v_np, cl_np, cd_np, cl2_np, cd2_np = results["numpy"]
                    u_t, v_t, cl_t, cd_t, cl2_t, cd2_t = results["torch"]
                    with self.subTest(ns_flag=base["ns_flag"], model=model, cadence=cadence):
                        np.testing.assert_allclose(u_t, u_np, rtol=1.0e-13, atol=1.0e-15)
                        np.testing.assert_allclose(v_t, v_np, rtol=1.0e-13, atol=1.0e-15)
                        for a, bb in ((cl_t, cl_np), (cd_t, cd_np), (cl2_t, cl2_np), (cd2_t, cd2_np)):
                            self.assertAlmostEqual(a, bb, delta=1.0e-13 * max(1.0, abs(bb)))

    def test_torch_cpu_solver_steps_match_numpy(self):
        for model in ALTERNATIVES:
            fields = {}
            for backend in ("numpy", "torch"):
                solver = Solver2D.initialize(_cfg(NS, body_force_model=model, backend=backend, device="cpu"))
                solver.run(3)
                b = solver.state.backend
                fields[backend] = (b.to_numpy(solver.state.u).copy(), b.to_numpy(solver.state.p).copy(),
                                   float(solver.cl), float(solver.cd))
            with self.subTest(model=model):
                np.testing.assert_allclose(fields["torch"][0], fields["numpy"][0], rtol=1.0e-12, atol=1.0e-14)
                np.testing.assert_allclose(fields["torch"][1], fields["numpy"][1], rtol=1.0e-12, atol=1.0e-14)
                self.assertAlmostEqual(fields["torch"][3], fields["numpy"][3], delta=1.0e-11 * max(1.0, abs(fields["numpy"][3])))


if __name__ == "__main__":
    unittest.main()
