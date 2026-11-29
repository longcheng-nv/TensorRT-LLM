"""Thesis chapter-3 immersed-boundary operator tests.

Locks (i) the default "dense" operator mode to the reference assembly (dense
matrix from the windowed weights == scalar oracle bit for bit, BLAS Gram,
dense/CSR runtime forms), (ii) the opt-in "sparse" windowed assembly against
the dense oracle, (iii) the vectorised 1-D delta kernel against the scalar
``math`` reference, (iv) the (2 na + 1)-cell effect window on uniform
and stretched meshes, (v) the per-call / per-step Lagrangian force buffers
(``last_force`` vs ``step_force``, the latter consistent with ``cl_ib`` under
coupled forcing), (vi) the wall-velocity-error diagnostic of thesis
(3.23)-(3.24), (vii) the body-area / open-shape geometry and the opt-in
inertial-term area, (viii) moving-body smokes in both modes and torch parity.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pycartcaas.core2d import CaseConfig2D, Solver2D  # noqa: E402
from pycartcaas.core2d import ib as ibmod  # noqa: E402
from pycartcaas.core2d.body_moving import apply_body_moving, initialize_body_motion  # noqa: E402
from pycartcaas.core2d.mesh import Mesh2D, get_mesh_size_2d  # noqa: E402
from pycartcaas.core2d.state import State2D  # noqa: E402


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


# dx == dy == 0.1 fixtures (36 x 28 physical cells).
SMALL = dict(nx=48, ny=40, npml=6, length_x=3.6, length_y=2.8, cylinder_radius=0.3, cylinder_points=16)


def _random_points(cfg: CaseConfig2D, state: State2D, count: int, rng: np.random.Generator) -> np.ndarray:
    """Points over the whole mesh, including windows clipped by the domain edge."""

    xs = state.backend.to_numpy(state.mesh_x)
    ys = state.backend.to_numpy(state.mesh_y)
    pts = np.zeros((count, 3))
    pts[:, 0] = rng.uniform(xs[0] - 0.5 * cfg.delta, xs[-1] + 0.5 * cfg.delta, count)
    pts[:, 1] = rng.uniform(ys[0] - 0.5 * cfg.delta, ys[-1] + 0.5 * cfg.delta, count)
    return pts


def _reference_window(j: np.ndarray, na: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Reference window: start = j - (na-1), end = start + 2 na (inclusive), clamped."""

    start = j - (na - 1)
    return np.maximum(0, start), np.minimum(n - 1, start + 2 * na)


def _stretched_config(**overrides) -> CaseConfig2D:
    """A stretched-mode config whose nx/ny equal the generated mesh (the
    declared 100x100 is replaced by the shape of the generated mesh)."""

    base = CaseConfig2D(
        mesh_mode="stretched",
        mesh_smoothing_enabled=True,
        mesh_smoothing_basis_flag=2,
        nx=100,
        ny=100,
        npml=4,
        cylinder_radius=0.5,
        cylinder_points=32,
        length_x=12.0,
        length_y=12.0,
        q0=((1.008, 1.008), (1.008, 1.008), (1.0, 1.0)),
        solid_relative_position=(6.0, 6.0, 0.0),
        l_ref=(1.0, 1.0, 0.0),
        uniform_grid_ratio=(4.5, 1.5, 0.0),
        **overrides,
    )
    ny, nx = Mesh2D.from_stretched(base).shape
    return dataclasses.replace(base, nx=nx, ny=ny)


class DistributionKernelTests(unittest.TestCase):
    def test_distribution_1d_matches_scalar_for_all_flags(self):
        rng = np.random.default_rng(2026)
        r = np.concatenate([rng.uniform(0.0, 3.0, 20000), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]])
        for flag in (2, 3, 4, 5, 105):
            with self.subTest(flag=flag):
                vec = ibmod.distribution_1d(r, flag)
                ref = np.array([ibmod._phi_scalar(float(x), flag) for x in r])
                self.assertTrue(np.array_equal(vec, ref), f"flag {flag}: {int(np.sum(vec != ref))} mismatches")
                self.assertTrue(np.all(vec[r > 2.5] == 0.0))

    def test_distribution_1d_partition_of_unity(self):
        # Peskin-type kernels sum to one over the lattice; the operator tests
        # on uniform fields rely on it.
        for flag in (2, 3, 4, 5, 105):
            for shift in (0.0, 0.17, 0.5, 0.83):
                r = np.abs(np.arange(-6, 7) + shift)
                self.assertAlmostEqual(float(ibmod.distribution_1d(r, flag).sum()), 1.0, places=13, msg=f"flag {flag}")

    def test_scalar_distribution_unchanged(self):
        point = np.zeros(3)
        self.assertAlmostEqual(ibmod.distribution(point, point, 0.5, 0, 2), 4.0)
        self.assertEqual(ibmod.distribution(point, np.array([1.0, 0.0, 0.0]), 0.5, 0, 2), 0.0)
        self.assertEqual(ibmod.distribution(point, point, 0.5, 0, 105), ibmod._phi_scalar(0.0, 105) ** 2 / 0.25)


class EffectWindowTests(unittest.TestCase):
    def test_uniform_window_matches_reference_formula(self):
        cfg = CaseConfig2D(**SMALL)
        state = State2D.allocate(cfg)
        mx = state.backend.to_numpy(state.mesh_x)
        my = state.backend.to_numpy(state.mesh_y)
        rng = np.random.default_rng(3)
        pts = np.zeros((200, 3))
        pts[:, 0] = rng.uniform(mx[0], mx[-1], 200)
        pts[:, 1] = rng.uniform(my[0], my[-1], 200)
        ranges = ibmod.get_effect_range(pts, state)
        # Reference formula: j = floor((x - x_block0)/h) counted from the first block node.
        jx = np.floor((pts[:, 0] - mx[0]) / cfg.delta).astype(int)
        jy = np.floor((pts[:, 1] - my[0]) / cfg.delta).astype(int)
        x0, x1 = _reference_window(jx, cfg.na, cfg.nx)
        y0, y1 = _reference_window(jy, cfg.na, cfg.ny)
        self.assertTrue(np.array_equal(ranges[:, 0], x0))
        self.assertTrue(np.array_equal(ranges[:, 1], x1))
        self.assertTrue(np.array_equal(ranges[:, 2], y0))
        self.assertTrue(np.array_equal(ranges[:, 3], y1))
        self.assertTrue(np.all(ranges[:, 4:] == 0))
        interior = (ranges[:, 0] > 0) & (ranges[:, 1] < cfg.nx - 1)
        self.assertTrue(np.all(ranges[interior, 1] - ranges[interior, 0] == 2 * cfg.na))
        # the located node brackets the point: x_j <= x < x_{j+1}
        centre = ranges[:, 0] + cfg.na - 1
        ok = interior & (centre + 1 < cfg.nx)
        self.assertTrue(np.all(mx[centre[ok]] <= pts[ok, 0]))
        self.assertTrue(np.all(pts[ok, 0] < mx[centre[ok] + 1]))

    def test_window_covers_kernel_support_also_for_na3(self):
        # A 2 na window would truncate the flag-105 support (2.5 h) at na=3; 2 na + 1 cells must not.
        rng = np.random.default_rng(5)
        for na in (4, 3):
            for flag in (105, 5, 4, 3, 2):
                cfg = CaseConfig2D(**SMALL, distri_flag=flag, na=na)
                state = State2D.allocate(cfg)
                mx = state.backend.to_numpy(state.mesh_x)
                my = state.backend.to_numpy(state.mesh_y)
                pts = np.zeros((60, 3))
                pts[:, 0] = rng.uniform(mx[8], mx[-9], 60)
                pts[:, 1] = rng.uniform(my[8], my[-9], 60)
                ranges = ibmod.get_effect_range(pts, state)
                wide = ranges.copy()
                wide[:, 0] -= 3
                wide[:, 1] += 3
                wide[:, 2] -= 3
                wide[:, 3] += 3
                dense = ibmod._build_spread_operator(pts, ranges, state)
                dense_wide = ibmod._build_spread_operator(pts, wide, state)
                with self.subTest(na=na, flag=flag):
                    self.assertTrue(np.array_equal(dense, dense_wide), "window truncates nonzero weights")

    def test_stretched_ranges_match_computational_index(self):
        cfg = _stretched_config()
        state = State2D.allocate(cfg)
        self.assertEqual(state.shape, (cfg.ny, cfg.nx))
        ib = ibmod.build_cylinder_ib(cfg, state)
        mesh_size = get_mesh_size_2d(cfg)
        starts, cuts = mesh_size.start_end, mesh_size.cut_points
        axes = (state.backend.to_numpy(state.mesh_x), state.backend.to_numpy(state.mesh_y))
        ties = 0
        for i, point in enumerate(ib.points):
            for axis, (lo, hi, n) in enumerate(((0, 1, cfg.nx), (2, 3, cfg.ny))):
                # segment-based index formula (mesh-size start_end / cut_points, 1-based -> 0-based)
                reference_start = starts[axis, 0] + math.floor((point[axis] - cuts[axis, 1]) / cfg.delta) - (cfg.na - 1)
                i0 = cfg.npml + reference_start - 1
                got_lo, got_hi = int(ib.effect_range[i, lo]), int(ib.effect_range[i, hi])
                if float(np.min(np.abs(axes[axis] - point[axis]))) < 1e-9 * cfg.delta:
                    # the point sits on a node (cylinder points at x = cos(pi/2) R ~ 1e-17):
                    # FLOOR and searchsorted may resolve the round-off tie differently;
                    # either window covers the whole kernel support (checked below)
                    ties += 1
                    self.assertLessEqual(abs(got_lo - max(0, i0)), 1)
                    self.assertLessEqual(abs(got_hi - min(n - 1, i0 + 2 * cfg.na)), 1)
                else:
                    self.assertEqual(got_lo, max(0, i0))
                    self.assertEqual(got_hi, min(n - 1, i0 + 2 * cfg.na))
        self.assertLess(ties, ib.points.shape[0] // 4)
        wide = ib.effect_range.copy()
        wide[:, 0] -= 3
        wide[:, 1] += 3
        wide[:, 2] -= 3
        wide[:, 3] += 3
        self.assertTrue(np.array_equal(ibmod._build_spread_operator(ib.points, ib.effect_range, state),
                                       ibmod._build_spread_operator(ib.points, wide, state)))
        # the stretched-mode IB is runnable (operators sized by state.shape)
        for mode in ("dense", "sparse"):
            solver = Solver2D.initialize(dataclasses.replace(cfg, mach=0.2, coupled_flag=1, total_steps=2))
            if mode == "sparse":
                solver.ib.operator_mode = "sparse"
                ibmod.refresh_ib_operators(solver.ib, solver.state)
            solver.run(steps=2)
            with self.subTest(mode=mode):
                self.assertEqual(solver.ib.spread.shape, (32, cfg.ny * cfg.nx))
                self.assertTrue(np.all(np.isfinite(solver.state.p)))
                self.assertTrue(math.isfinite(float(solver.cl)))


class OperatorAssemblyTests(unittest.TestCase):
    def test_windowed_weights_match_scalar_oracle_bit_for_bit(self):
        rng = np.random.default_rng(7)
        for flag in (105, 5, 2):
            cfg = CaseConfig2D(**SMALL, distri_flag=flag)
            state = State2D.allocate(cfg)
            pts = _random_points(cfg, state, 40, rng)
            ranges = ibmod.get_effect_range(pts, state)
            width = 2 * cfg.na + 1
            clipped = (ranges[:, 1] - ranges[:, 0] + 1 < width) | (ranges[:, 3] - ranges[:, 2] + 1 < width)
            self.assertGreater(int(clipped.sum()), 0, "fixture must exercise clipped edge windows")
            oracle = ibmod._build_spread_operator(pts, ranges, state)
            weights, cols = ibmod.build_spread_windows(pts, ranges, state)
            self.assertEqual(weights.shape, (40, width * width))
            dense = ibmod.dense_spread_from_windows(weights, cols, cfg.ny * cfg.nx)
            with self.subTest(flag=flag, check="dense from windows == oracle"):
                self.assertTrue(np.array_equal(dense, oracle))
                self.assertTrue(np.array_equal(np.signbit(dense), np.signbit(oracle)))
            data, indices, indptr = ibmod.csr_arrays_from_windows(weights, cols)
            with self.subTest(flag=flag, check="csr structure"):
                for l in range(pts.shape[0]):
                    row_cols = indices[indptr[l] : indptr[l + 1]]
                    self.assertTrue(np.array_equal(row_cols, np.flatnonzero(oracle[l])))
                    self.assertTrue(np.array_equal(data[indptr[l] : indptr[l + 1]], oracle[l, row_cols]))
            normals = rng.normal(size=(40, 3))
            normals[:, 2] = 0.0
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            for ns_flag in (0, 1):
                with self.subTest(flag=flag, ns_flag=ns_flag, check="effect matrix"):
                    a_dense = ibmod._effect_matrix_from_spread(oracle, normals, cfg.delta, ns_flag=ns_flag)
                    gram = ibmod._gram_from_csr_arrays(data, indices, indptr, 40)
                    a_sparse = ibmod._effect_matrix_from_gram(gram, normals, cfg.delta, ns_flag=ns_flag)
                    np.testing.assert_allclose(a_sparse, a_dense, rtol=1e-13, atol=0.0)

    def test_default_mode_is_the_legacy_dense_assembly(self):
        cfg = CaseConfig2D(**SMALL)
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        self.assertEqual(ib.operator_mode, "dense")
        self.assertIsInstance(ib.spread, np.ndarray)
        self.assertTrue(np.shares_memory(ib.spread, ib.spread_t))
        self.assertEqual(ib.spread.shape, (16, cfg.ny * cfg.nx))
        oracle = ibmod._build_spread_operator(ib.points, ib.effect_range, state)
        self.assertTrue(np.array_equal(ib.spread, oracle))
        legacy_matrix = ibmod._effect_matrix_from_spread(oracle, ib.normals, cfg.delta, ns_flag=cfg.ns_flag)
        self.assertTrue(np.array_equal(ib.matrix, legacy_matrix))
        self.assertIsNone(ib.inertial_area)
        # the dense-mode semantics other tests rely on: spread_t is a view of spread
        ib.spread[:] = 0.0
        self.assertEqual(float(np.abs(ib.spread_t).max()), 0.0)

    def test_operator_mode_resolution(self):
        cfg = CaseConfig2D(**SMALL)
        self.assertEqual(ibmod.resolve_operator_mode(cfg), "dense")
        self.assertEqual(ibmod.resolve_operator_mode(cfg, "sparse"), "sparse")
        self.assertEqual(ibmod.resolve_operator_mode(None), "dense")

        class _Cfg:
            ib_operator = "sparse"

        self.assertEqual(ibmod.resolve_operator_mode(_Cfg()), "sparse")
        with self.assertRaises(ValueError):
            ibmod.resolve_operator_mode(cfg, "banded")
        saved = ibmod.DEFAULT_IB_OPERATOR
        try:
            ibmod.DEFAULT_IB_OPERATOR = "sparse"
            self.assertEqual(ibmod.resolve_operator_mode(cfg), "sparse")
        finally:
            ibmod.DEFAULT_IB_OPERATOR = saved
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        ib.operator_mode = "banded"
        with self.assertRaises(ValueError):
            ibmod.refresh_ib_operators(ib, state)

    def test_sparse_mode_is_opt_in_and_matches_dense(self):
        import scipy.sparse as sp

        rng = np.random.default_rng(11)
        perturb_u = 0.05 * rng.standard_normal((SMALL["ny"], SMALL["nx"]))
        perturb_v = 0.05 * rng.standard_normal((SMALL["ny"], SMALL["nx"]))
        results = {}
        for mode in ("dense", "sparse"):
            for ns_flag in (0, 1):
                extra = dict(ns_flag=1, reynolds=100.0) if ns_flag else {}
                cfg = CaseConfig2D(**SMALL, mach=0.2, **extra)
                state = State2D.allocate(cfg)
                ib = ibmod.build_cylinder_ib(cfg, state, operator_mode=mode)
                if mode == "sparse":
                    self.assertIsInstance(ib.spread, sp.csr_matrix)
                    self.assertIsInstance(ib.spread_t, sp.csr_matrix)
                    oracle = ibmod._build_spread_operator(ib.points, ib.effect_range, state)
                    self.assertTrue(np.array_equal(ib.spread.toarray(), oracle))
                    self.assertTrue(np.array_equal(ib.spread_t.toarray(), oracle.T))
                    self.assertIsInstance(ib.spread @ np.ones(oracle.shape[1]), np.ndarray)
                state.u[:] = 0.2 + perturb_u
                state.v[:] = perturb_v
                cl, cd = ibmod.forcing_solver(ib, state)
                results[mode, ns_flag] = (np.asarray(ib.matrix).copy(), state.u.copy(), state.v.copy(), float(cl), float(cd))
        for ns_flag in (0, 1):
            m_d, u_d, v_d, cl_d, cd_d = results["dense", ns_flag]
            m_s, u_s, v_s, cl_s, cd_s = results["sparse", ns_flag]
            with self.subTest(ns_flag=ns_flag):
                np.testing.assert_allclose(m_s, m_d, rtol=1e-13, atol=0.0)
                np.testing.assert_allclose(u_s, u_d, rtol=1e-14, atol=1e-15)
                np.testing.assert_allclose(v_s, v_d, rtol=1e-14, atol=1e-15)
                self.assertAlmostEqual(cl_s, cl_d, delta=1e-12 * max(1.0, abs(cl_d)))
                self.assertAlmostEqual(cd_s, cd_d, delta=1e-12 * max(1.0, abs(cd_d)))

    @unittest.skipUnless(_torch_available(), "torch not installed")
    def test_torch_operators_match_scipy_structure_in_both_modes(self):
        import scipy.sparse as sp
        import torch

        for mode in ("dense", "sparse"):
            cfg = CaseConfig2D(**SMALL, backend="torch", device="cpu")
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state, operator_mode=mode)
            oracle = ibmod._build_spread_operator(ib.points, ib.effect_range, state)
            host = sp.csr_matrix(oracle)
            host_t = host.T.tocsr()
            with self.subTest(mode=mode):
                self.assertEqual(ib.spread.layout, torch.sparse_csr)
                self.assertEqual(ib.spread_t.layout, torch.sparse_csr)
                self.assertTrue(np.array_equal(ib.spread.to_dense().numpy(), oracle))
                self.assertTrue(np.array_equal(ib.spread_t.to_dense().numpy(), oracle.T))
                self.assertTrue(np.array_equal(ib.spread.crow_indices().numpy(), host.indptr))
                self.assertTrue(np.array_equal(ib.spread.col_indices().numpy(), host.indices))
                self.assertTrue(np.array_equal(ib.spread.values().numpy(), host.data))
                self.assertTrue(np.array_equal(ib.spread_t.crow_indices().numpy(), host_t.indptr))
                self.assertTrue(np.array_equal(ib.spread_t.col_indices().numpy(), host_t.indices))
                self.assertTrue(np.array_equal(ib.spread_t.values().numpy(), host_t.data))

    def test_sparse_refresh_is_fast_on_600_grid(self):
        cfg = CaseConfig2D(nx=600, ny=600, npml=24, length_x=10.0, length_y=10.0, cylinder_radius=0.5, cylinder_points=100)
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state, operator_mode="sparse")
        t0 = time.perf_counter()
        ibmod.refresh_ib_operators(ib, state)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, f"refresh_ib_operators took {elapsed:.3f} s")
        self.assertEqual(ib.spread.shape, (100, 600 * 600))

    def test_build_spread_windows_rejects_too_wide_ranges(self):
        cfg = CaseConfig2D(**SMALL)
        state = State2D.allocate(cfg)
        pts = np.array([[0.0, 0.0, 0.0]])
        ranges = ibmod.get_effect_range(pts, state)
        ranges[0, 1] = ranges[0, 0] + 2 * cfg.na + 1
        with self.assertRaises(ValueError):
            ibmod.build_spread_windows(pts, ranges, state)
        # narrower (hand-made, e.g. 2 na wide) ranges are accepted and only cover their cells
        narrow = ibmod.get_effect_range(pts, state)
        narrow[0, 1] -= 1
        narrow[0, 3] -= 1
        weights, cols = ibmod.build_spread_windows(pts, narrow, state)
        dense = ibmod.dense_spread_from_windows(weights, cols, cfg.ny * cfg.nx)
        self.assertTrue(np.array_equal(dense, ibmod._build_spread_operator(pts, narrow, state)))


class WallVelocityErrorTests(unittest.TestCase):
    def _ns_config(self, **extra) -> CaseConfig2D:
        return CaseConfig2D(**SMALL, ns_flag=1, reynolds=100.0, mach=0.2, **extra)

    def test_zero_error_when_fluid_matches_wall_velocity(self):
        for ns_flag in (1, 0):
            cfg = self._ns_config() if ns_flag == 1 else CaseConfig2D(**SMALL, mach=0.2)
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state)
            state.u[:] = 0.3
            state.v[:] = -0.1
            ib.surf_uvw[:, 0] = 0.3
            ib.surf_uvw[:, 1] = -0.1
            ib.dev.clear()
            l2, linf = ibmod.wall_velocity_error(ib, state)
            with self.subTest(ns_flag=ns_flag):
                self.assertLess(float(l2), 1e-13)
                self.assertLess(float(linf), 1e-13)

    def test_error_equals_wall_speed_for_fluid_at_rest(self):
        cfg = self._ns_config()
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        state.u[:] = 0.0
        state.v[:] = 0.0
        ib.surf_uvw[:, 0] = 0.3
        ib.surf_uvw[:, 1] = -0.4
        ib.dev.clear()
        l2, linf = ibmod.wall_velocity_error(ib, state)
        self.assertIsInstance(l2, np.floating)
        self.assertAlmostEqual(float(l2), 0.5, places=13)
        self.assertAlmostEqual(float(linf), 0.5, places=13)

    def test_euler_error_uses_normal_component(self):
        cfg = CaseConfig2D(**SMALL, mach=0.2)
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        state.u[:] = 0.0
        state.v[:] = 0.0
        ib.surf_uvw[:, 1] = 0.5
        ib.dev.clear()
        l2, linf = ibmod.wall_velocity_error(ib, state)
        ny_ = ib.normals[:, 1]
        self.assertAlmostEqual(float(linf), 0.5 * float(np.max(np.abs(ny_))), places=13)
        self.assertAlmostEqual(float(l2), 0.5 * math.sqrt(float(np.mean(ny_**2))), places=13)

    def test_interpolate_to_points_is_delta_squared_spread(self):
        cfg = CaseConfig2D(**SMALL)
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        field = np.outer(np.cos(state.backend.to_numpy(state.mesh_y)), np.sin(state.backend.to_numpy(state.mesh_x)))
        got = ibmod.interpolate_to_points(ib, state, field)
        expect = cfg.delta**2 * (ib.spread @ field.reshape(-1))
        np.testing.assert_allclose(got, expect, rtol=0.0, atol=0.0)
        self.assertEqual(got.shape, (cfg.cylinder_points,))

    def test_forcing_records_last_and_step_force_vectors(self):
        for cfg in (CaseConfig2D(**SMALL, mach=0.2), self._ns_config()):
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state)
            cl, cd = ibmod.forcing_solver(ib, state)
            with self.subTest(ns_flag=cfg.ns_flag):
                self.assertEqual(ib.last_force_x.shape, (cfg.cylinder_points,))
                self.assertEqual(ib.step_force_y.shape, (cfg.cylinder_points,))
                self.assertEqual(float(cd), float(ib.last_force_x.sum()))
                self.assertEqual(float(cl), float(ib.last_force_y.sum()))
                # one call since allocation: the step accumulation equals the last call
                self.assertTrue(np.array_equal(ib.step_force_x, ib.last_force_x))
                self.assertTrue(np.array_equal(ib.step_force_y, ib.last_force_y))
                self.assertGreater(float(np.abs(ib.last_force_x).max()), 0.0)


class StepForceTests(unittest.TestCase):
    BASE = dict(nx=64, ny=56, npml=8, length_x=4.8, length_y=4.0, cylinder_radius=0.5, cylinder_points=40, mach=0.2,
                cfl=0.5, solid_damping_flag=0, filter_enabled=False)

    def _check_solver(self, cfg: CaseConfig2D, steps: int = 4):
        solver = Solver2D.initialize(cfg)
        scale = 2.0 / cfg.mach**2
        omega = 2.0 * np.pi * cfg.fratio * cfg.f0
        for k in range(steps):
            solver.step()
            step_x = solver.ib.step_force_x
            step_y = solver.ib.step_force_y
            if cfg.body_moving_flag == 1 and cfg.mach != 0.0:
                phase = solver.time - cfg.body_start_time
                inertial_y = -0.25 * np.pi * omega * omega * cfg.aratio * np.sin(omega * phase) * 2.0 / cfg.mach**2
            else:
                inertial_y = 0.0
            with self.subTest(step=k + 1, coupled=cfg.coupled_flag, moving=cfg.body_moving_flag):
                np.testing.assert_allclose(-float(step_y.sum()) * scale + inertial_y, float(solver.cl_ib), rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(-float(step_x.sum()) * scale, float(solver.cd_ib), rtol=1e-12, atol=1e-13)
                if cfg.coupled_flag == 1:
                    # 5-6 forcing calls per step: the last call alone is not the step force
                    self.assertFalse(np.array_equal(step_y, solver.ib.last_force_y))
                else:
                    self.assertTrue(np.array_equal(step_y, solver.ib.last_force_y))
                    self.assertTrue(np.array_equal(step_x, solver.ib.last_force_x))
        return solver

    def test_step_force_matches_cl_ib_under_coupled_forcing(self):
        # 4 steps cover both LDDRK stage parities (6 and 5 forcing calls per step)
        self._check_solver(CaseConfig2D(**self.BASE, coupled_flag=1))
        self._check_solver(CaseConfig2D(**self.BASE, coupled_flag=1, body_moving_flag=1, aratio=0.2, fratio=1.0, f0=0.3,
                                        body_start_time=0.0))
        self._check_solver(CaseConfig2D(**self.BASE, coupled_flag=1, ns_flag=1, reynolds=150.0))

    def test_step_force_equals_last_force_without_coupling(self):
        self._check_solver(CaseConfig2D(**self.BASE, coupled_flag=0))

    def test_begin_step_force_zeroes_in_place_and_apply_body_moving_opens_step(self):
        cfg = CaseConfig2D(**SMALL, mach=0.2)
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        ibmod.begin_step_force(ib)  # no buffers yet: no-op
        self.assertIsNone(ib.step_force_x)
        ibmod.forcing_solver(ib, state)
        ibmod.forcing_solver(ib, state)
        step_x, step_y, last_y = ib.step_force_x, ib.step_force_y, ib.last_force_y
        self.assertFalse(np.array_equal(step_y, last_y))  # two calls accumulated
        motion = initialize_body_motion(ib)
        apply_body_moving(ib, motion, cfg, time=0.1, dt=cfg.dt, cl=0.0, cd=0.0)  # body_moving_flag=0 path
        self.assertIs(ib.step_force_x, step_x)
        self.assertIs(ib.step_force_y, step_y)
        self.assertEqual(float(np.abs(step_x).max()), 0.0)
        self.assertEqual(float(np.abs(step_y).max()), 0.0)
        self.assertIs(ib.last_force_y, last_y)
        self.assertGreater(float(np.abs(last_y).max()), 0.0)
        ibmod.forcing_solver(ib, state)
        self.assertTrue(np.array_equal(ib.step_force_y, ib.last_force_y))


class GeometryTests(unittest.TestCase):
    def test_body_area_square_and_plate(self):
        with tempfile.TemporaryDirectory() as tmp:
            square = ibmod.write_shapes_file(Path(tmp) / "square.dat", [ibmod.square_points(1.0, 10)])
            plate = ibmod.write_shapes_file(Path(tmp) / "plate.dat", [ibmod.flat_plate_points(1.0, 21)])
            base = dict(nx=64, ny=64, npml=8, length_x=4.8, length_y=4.8, centre=(0.0, 0.0, 0.0))
            cfg = CaseConfig2D(**base, shape_file=str(square))
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state)
            self.assertEqual(ib.points.shape[0], 40)
            self.assertAlmostEqual(ib.body_area, 1.0, places=12)
            # counter-clockwise listing -> outward normals
            self.assertTrue(np.all(np.sum(ib.normals[:, :2] * ib.points[:, :2], axis=1) > 0.0))
            self.assertAlmostEqual(float(ib.cell_s.sum()), 4.0, places=12)

            cfg = CaseConfig2D(**base, shape_file=str(plate), shape_closed=False)
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state)
            self.assertEqual(ib.body_area, 0.0)
            self.assertEqual(ib.points.shape[0], 21)
            np.testing.assert_allclose(ib.normals[:, 1], -1.0, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(ib.normals[:, 0], 0.0, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(ib.cell_s, 0.05, rtol=1e-12, atol=0.0)  # last point: distance to predecessor

            closed_cfg = CaseConfig2D(**base, shape_file=str(plate))
            state = State2D.allocate(closed_cfg)
            closed_ib = ibmod.build_cylinder_ib(closed_cfg, state)
            self.assertAlmostEqual(float(closed_ib.cell_s[-1]), 1.0, places=12)  # wrap-around chord
            self.assertEqual(closed_ib.body_area, 0.0)  # collinear shoelace

    def test_builtin_cylinder_area_is_exactly_quarter_pi(self):
        cfg = CaseConfig2D(**{**SMALL, "cylinder_radius": 0.5})
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        self.assertEqual(ib.body_area, 0.25 * np.pi)

    def test_shape_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            cyl = ibmod.cylinder_points(0.5, 32)
            sq3 = np.column_stack([ibmod.square_points(0.8, 8), np.full(32, 0.25)])
            path = ibmod.write_shapes_file(Path(tmp) / "multi.dat", [cyl, sq3])
            pts, ppb = ibmod.read_shapes_file(path)
            self.assertEqual(ppb.tolist(), [32, 32])
            self.assertTrue(np.array_equal(pts[:32, :2], cyl))
            self.assertTrue(np.array_equal(pts[32:], sq3))
            self.assertAlmostEqual(ibmod.polygon_area(pts, ppb), 0.5 * 32 * 0.25 * math.sin(2 * math.pi / 32) + 0.64, places=13)
            with self.assertRaises(ValueError):
                ibmod.write_shapes_file(Path(tmp) / "bad.dat", [np.zeros((3, 4))])

    def test_shape_helpers(self):
        self.assertEqual(ibmod.lagrangian_count(math.pi, 1.0 / 60.0), 179)
        self.assertEqual(ibmod.lagrangian_count(4.0, 0.02, 1.0), 200)
        with self.assertRaises(ValueError):
            ibmod.lagrangian_count(1.0, 0.0)
        sq = ibmod.square_points(1.0, 4)
        self.assertEqual(sq.shape, (16, 2))
        self.assertFalse(np.any(np.signbit(sq) & (sq == 0.0)))
        plate = ibmod.flat_plate_points(1.0, 5)
        np.testing.assert_allclose(plate[:, 0], [-0.5, -0.25, 0.0, 0.25, 0.5])
        self.assertEqual(ibmod.cylinder_points(0.5, 8).shape, (8, 2))
        # examples front end re-exports the library names
        from examples.thesis_ch3 import shapes as shapes_mod

        self.assertIs(shapes_mod.square_points, ibmod.square_points)
        self.assertIs(shapes_mod.write_shapes_file, ibmod.write_shapes_file)

    def test_open_shape_geometry_follows_zero_thickness_rules(self):
        # a curved open arc: end-point treatment differs from the closed wrap
        theta = np.linspace(0.0, math.pi / 2.0, 6)
        pts = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(6)])
        normals, cell_s = ibmod.surface_geometry(pts, np.array([6]), closed=False)
        edge0 = pts[2] - pts[0]
        np.testing.assert_allclose(normals[0, :2], [edge0[1], -edge0[0]] / np.linalg.norm(edge0))
        edge_last = pts[5] - pts[4]
        np.testing.assert_allclose(normals[5, :2], [edge_last[1], -edge_last[0]] / np.linalg.norm(edge_last))
        self.assertAlmostEqual(cell_s[5], float(np.linalg.norm(pts[5] - pts[4])))
        closed_normals, closed_cell_s = ibmod.surface_geometry(pts, np.array([6]), closed=True)
        self.assertAlmostEqual(closed_cell_s[5], float(np.linalg.norm(pts[5] - pts[0])))
        np.testing.assert_allclose(closed_normals[1:5], normals[1:5])

    def test_euler_forcing_invariant_to_normal_sign(self):
        cfg = CaseConfig2D(**SMALL, mach=0.2)
        state_a = State2D.allocate(cfg)
        state_b = State2D.allocate(cfg)
        ib_a = ibmod.build_cylinder_ib(cfg, state_a)
        ib_b = ibmod.build_cylinder_ib(cfg, state_b)
        flip = np.arange(cfg.cylinder_points) % 3 == 0
        ib_b.normals[flip] *= -1.0
        ibmod.refresh_ib_operators(ib_b, state_b)
        cl_a, cd_a = ibmod.forcing_solver(ib_a, state_a)
        cl_b, cd_b = ibmod.forcing_solver(ib_b, state_b)
        np.testing.assert_allclose(state_b.u, state_a.u, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(state_b.v, state_a.v, rtol=0.0, atol=1e-14)
        self.assertAlmostEqual(float(cl_b), float(cl_a), places=12)
        self.assertAlmostEqual(float(cd_b), float(cd_a), places=12)


class MovingBodyTests(unittest.TestCase):
    MOVING = dict(**SMALL, mach=0.2, body_moving_flag=1, aratio=0.2, fratio=1.0, f0=0.3, body_start_time=0.0,
                  total_steps=3, filter_enabled=False)

    def test_three_step_moving_body_smoke_in_both_modes(self):
        import scipy.sparse as sp

        results = {}
        for mode in ("dense", "sparse"):
            solver = Solver2D.initialize(CaseConfig2D(**self.MOVING))
            initial = solver.ib.points.copy()
            if mode == "sparse":
                solver.ib.operator_mode = "sparse"
                ibmod.refresh_ib_operators(solver.ib, solver.state)
            solver.run(steps=3)
            if mode == "sparse":
                self.assertIsInstance(solver.ib.spread, sp.csr_matrix)
            else:
                self.assertIsInstance(solver.ib.spread, np.ndarray)
            self.assertTrue(np.all(np.isfinite(solver.state.u)))
            self.assertTrue(np.all(np.isfinite(solver.state.p)))
            self.assertGreater(float(np.max(np.abs(solver.ib.points[:, 1] - initial[:, 1]))), 0.0)
            self.assertEqual(solver.ib.step_force_y.shape, (SMALL["cylinder_points"],))
            self.assertEqual(solver.diagnostics()["has_nan"], 0.0)
            results[mode] = (float(solver.cl), float(solver.cd), solver.state.p.copy())
        np.testing.assert_allclose(results["sparse"][0], results["dense"][0], rtol=1e-10)
        np.testing.assert_allclose(results["sparse"][1], results["dense"][1], rtol=1e-10)
        np.testing.assert_allclose(results["sparse"][2], results["dense"][2], rtol=1e-12, atol=1e-14)

    def test_inertial_term_defaults_to_legacy_constant(self):
        t = 0.37
        for radius in (0.3, 0.5):
            cfg = CaseConfig2D(**{**self.MOVING, "cylinder_radius": radius})
            state = State2D.allocate(cfg)
            ib = ibmod.build_cylinder_ib(cfg, state)
            self.assertIsNone(ib.inertial_area)
            motion = initialize_body_motion(ib)
            _ix, iy = apply_body_moving(ib, motion, cfg, time=t, dt=cfg.dt, cl=0.0, cd=0.0)
            omega = 2.0 * np.pi * cfg.fratio * cfg.f0
            legacy = -0.25 * np.pi * omega * omega * cfg.aratio * np.sin(omega * t) * 2.0 / cfg.mach**2
            with self.subTest(radius=radius):
                self.assertEqual(iy, legacy)  # the legacy 0.25*pi, bit for bit, for ANY radius
            self.assertTrue(ib.spread is None and ib.spread_t is None)
        # opt-in: geometric / explicit area
        cfg = CaseConfig2D(**{**self.MOVING, "cylinder_radius": 0.3})
        state = State2D.allocate(cfg)
        ib = ibmod.build_cylinder_ib(cfg, state)
        motion = initialize_body_motion(ib)
        omega = 2.0 * np.pi * cfg.fratio * cfg.f0
        ib.inertial_area = ib.body_area
        _ix, iy_geo = apply_body_moving(ib, motion, cfg, time=t, dt=cfg.dt, cl=0.0, cd=0.0)
        self.assertAlmostEqual(iy_geo, -math.pi * 0.09 * omega * omega * cfg.aratio * np.sin(omega * t) * 2.0 / cfg.mach**2, places=12)
        ib.inertial_area = 1.0  # the thesis's unit square cylinder
        _ix, iy_square = apply_body_moving(ib, motion, cfg, time=t, dt=cfg.dt, cl=0.0, cd=0.0)
        self.assertAlmostEqual(iy_square, -omega * omega * cfg.aratio * np.sin(omega * t) * 2.0 / cfg.mach**2, places=12)

    def test_inertial_area_resolution(self):
        cfg = CaseConfig2D(**SMALL)
        self.assertIsNone(ibmod.resolve_inertial_area(cfg, 0.7))
        self.assertIsNone(ibmod.resolve_inertial_area(None, 0.7))

        class _Geo:
            inertial_area = "geometric"

        class _Num:
            inertial_area = 1.0

        class _Legacy:
            inertial_area = "legacy"

        class _Bad:
            inertial_area = "circle"

        self.assertEqual(ibmod.resolve_inertial_area(_Geo(), 0.7), 0.7)
        self.assertEqual(ibmod.resolve_inertial_area(_Num(), 0.7), 1.0)
        self.assertIsNone(ibmod.resolve_inertial_area(_Legacy(), 0.7))
        with self.assertRaises(ValueError):
            ibmod.resolve_inertial_area(_Bad(), 0.7)


@unittest.skipUnless(_torch_available(), "torch not installed")
class TorchParityTests(unittest.TestCase):
    def test_torch_cpu_forcing_call_matches_numpy_in_both_modes(self):
        for mode in ("dense", "sparse"):
            results = {}
            for backend in ("numpy", "torch"):
                cfg = CaseConfig2D(**SMALL, mach=0.2, backend=backend, device="cpu")
                state = State2D.allocate(cfg)
                ib = ibmod.build_cylinder_ib(cfg, state, operator_mode=mode)
                rng_local = np.random.default_rng(11)
                perturb_u = 0.05 * rng_local.standard_normal(state.shape)
                perturb_v = 0.05 * rng_local.standard_normal(state.shape)
                state.u[:] = state.backend.asarray(0.2 + perturb_u)
                state.v[:] = state.backend.asarray(perturb_v)
                cl, cd = ibmod.forcing_solver(ib, state)
                results[backend] = (
                    state.backend.to_numpy(state.u).copy(),
                    state.backend.to_numpy(state.v).copy(),
                    float(cl),
                    float(cd),
                    state.backend.to_numpy(ib.last_force_x).copy(),
                    state.backend.to_numpy(ib.step_force_x).copy(),
                )
            u_np, v_np, cl_np, cd_np, fx_np, sx_np = results["numpy"]
            u_t, v_t, cl_t, cd_t, fx_t, sx_t = results["torch"]
            with self.subTest(mode=mode):
                np.testing.assert_allclose(u_t, u_np, rtol=1e-14, atol=1e-15)
                np.testing.assert_allclose(v_t, v_np, rtol=1e-14, atol=1e-15)
                np.testing.assert_allclose(fx_t, fx_np, rtol=1e-12, atol=1e-14)
                np.testing.assert_allclose(sx_t, fx_t, rtol=0.0, atol=0.0)
                self.assertAlmostEqual(cl_t, cl_np, delta=1e-12 * max(1.0, abs(cl_np)))
                self.assertAlmostEqual(cd_t, cd_np, delta=1e-12 * max(1.0, abs(cd_np)))


if __name__ == "__main__":
    unittest.main()
