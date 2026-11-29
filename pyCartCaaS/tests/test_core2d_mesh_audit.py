"""Mesh and metric locks for ``pycartcaas/core2d/mesh.py``.

The locks cover:

1. ``Mesh2D.uniform_cartesian`` metrics for ``dx != dy`` (every operator uses
   the single computational spacing ``config.delta``, so ``xi_x = delta/dx``,
   ``eta_y = delta/dy``, ``jacobian = dx*dy/delta**2``; exact ones for dx == dy);
   a uniform stream must be an exact steady state and the flux-path divergence
   of a smooth field must be isotropic.
2. ``transform_coordinate_2d`` against an analytic sinh mapping (4th order).
3. ``smooth_axis``: the geometric far-end spacing for bases 2/3/4, the flag-1
   end-slope revision confined to basis 1, the algebraically consistent basis-3
   coefficients (a sign-flipped trailing term violates ``x(mu2) = x2``),
   explicit left/right far ends, and the monotonicity guard of
   ``Mesh2D.from_stretched``.
4. ``get_mesh_size_2d``: the ``l_ref <= 1e-18`` uniform-length fallback.
5. ``build_block_stretched_axis`` / ``block_stretched_mesh_2d`` for the axis
   parameters of the Re=1000 and Re=200 cylinder examples (dislocation-free
   spacing ratios, symmetry, constant PML spacing).
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D
from pycartcaas.core2d.fluxes import update_conservative_variables, update_primitive_variables
from pycartcaas.core2d.lddrk import evaluate_stage_sources, lddrk_stage_count, lddrk_step_2d
from pycartcaas.core2d.mesh import (
    Mesh2D,
    block_stretched_mesh_2d,
    build_block_stretched_axis,
    check_monotone_axis,
    get_mesh_size_2d,
    mesh_axis_2d,
    smooth_axis,
    transform_coordinate_2d,
    uniform_metric_ratios,
)
from pycartcaas.core2d.state import State2D
from pycartcaas.stencil import AA33, drp7


def _anisotropic_config(**overrides) -> CaseConfig2D:
    """The equivalence-fingerprint grid: dx = 6/28, dy = 4/24, delta = dy."""

    base = dict(nx=40, ny=36, npml=6, cylinder_points=16, source_amplitude=0.0)
    base.update(overrides)
    return CaseConfig2D(**base)


def _scattering_block_config(q: float, basis: int) -> CaseConfig2D:
    """The strict-scattering block (l_ref=1, ratio (4.5, 1.5), 12x12, R=0.5, 314 points)."""

    return CaseConfig2D(
        mesh_mode="stretched",
        mesh_smoothing_enabled=True,
        mesh_smoothing_basis_flag=basis,
        nx=64,
        ny=64,
        npml=24,
        length_x=12.0,
        length_y=12.0,
        solid_relative_position=(6.0, 6.0, 0.0),
        l_ref=(1.0, 1.0, 0.0),
        uniform_grid_ratio=(4.5, 1.5, 0.0),
        cylinder_radius=0.5,
        cylinder_points=314,
        q0=((q, q), (q, q), (1.0, 1.0)),
    )


def _small_block_config(basis: int) -> CaseConfig2D:
    """The 8x8 smoothing fixture of tests/test_core2d_strict.py."""

    return CaseConfig2D(
        mesh_mode="stretched",
        mesh_smoothing_enabled=True,
        mesh_smoothing_basis_flag=basis,
        nx=32,
        ny=28,
        npml=4,
        cylinder_points=12,
        length_x=8.0,
        length_y=8.0,
        q0=((1.01, 1.01), (1.01, 1.01), (1.0, 1.0)),
        solid_relative_position=(4.0, 4.0, 0.0),
        l_ref=(1.0, 1.0, 0.0),
        uniform_grid_ratio=(0.5, 0.5, 0.0),
    )


def _smoothed_axis(config: CaseConfig2D, axis: int, basis: int, *, pass_delta: bool = True):
    size = get_mesh_size_2d(config)
    n = (size.n1, size.n2)[axis]
    x, dx = mesh_axis_2d(n, config.npml, size.start_end[axis], size.cut_points[axis], size.delta_xyz, config.q0[axis])
    smoothed, _ = smooth_axis(
        x, n, config.npml, size.start_end[axis], size.cut_points[axis], size.delta_xyz, config.q0[axis],
        config.l_ref[axis], config.uniform_grid_ratio[axis], basis, delta=dx if pass_delta else None,
    )
    return smoothed, dx, size, n


def _drp7_modified_wavenumber(k: float, h: float) -> float:
    """Exact DRP7 interior response to sin(kx) on spacing h: d/dx -> kbar cos(kx)."""

    return sum(AA33[3 + j] * math.sin(j * k * h) for j in range(-3, 4)) / h


def _legacy_build_axis(uni_lo, uni_hi, dom_lo, dom_hi, dx, ratio, npml):
    """A naive builder that restarts the stretch at the nominal block edge (the dislocation reference)."""

    uni_n = round((uni_hi - uni_lo) / dx)
    nodes = uni_lo + dx * np.arange(uni_n + 1)
    left = []
    pos, d = uni_lo, dx
    while pos > dom_lo:
        d *= ratio
        pos -= d
        left.append(pos)
    right = []
    pos, d = uni_hi, dx
    while pos < dom_hi:
        d *= ratio
        pos += d
        right.append(pos)
    x = np.concatenate([np.array(left[::-1]), nodes, np.array(right)])
    d_left = x[1] - x[0]
    d_right = x[-1] - x[-2]
    return np.concatenate([x[0] - d_left * np.arange(npml, 0, -1), x, x[-1] + d_right * np.arange(1, npml + 1)])


def _ratio_window_deviation(x: np.ndarray, ratio: float) -> float:
    """Largest excursion of consecutive spacing ratios outside [1/ratio, ratio]."""

    d = np.diff(x)
    r = d[1:] / d[:-1]
    return float(np.max(np.maximum(r - ratio, 1.0 / ratio - r)))


class UniformMetricTests(unittest.TestCase):
    def test_equal_spacing_keeps_exact_unit_metrics(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12, length_x=6.0, length_y=5.0)
        self.assertEqual(config.dx, 0.25)
        self.assertEqual(config.dy, 0.25)
        self.assertEqual(config.delta, config.dx)

        mesh = Mesh2D.uniform_cartesian(config)

        self.assertEqual(mesh.shape, (28, 32))
        self.assertTrue(np.all(mesh.jacobian == 1.0))
        self.assertTrue(np.all(mesh.xi_x == 1.0))
        self.assertTrue(np.all(mesh.eta_y == 1.0))
        self.assertEqual(uniform_metric_ratios(config), (1.0, 1.0, 1.0, 1.0))

    def test_anisotropic_spacing_uses_delta_on_both_axes(self):
        config = _anisotropic_config()
        dx, dy, delta = config.dx, config.dy, config.delta
        self.assertAlmostEqual(dx, 6.0 / 28.0)
        self.assertAlmostEqual(dy, 4.0 / 24.0)
        self.assertEqual(delta, dy)

        mesh = Mesh2D.uniform_cartesian(config)

        self.assertEqual(mesh.xi_x.shape, (config.nx,))
        self.assertEqual(mesh.eta_y.shape, (config.ny,))
        self.assertEqual(mesh.jacobian.shape, (config.ny, config.nx))
        self.assertTrue(np.all(mesh.xi_x == delta / dx))
        self.assertTrue(np.all(mesh.eta_y == delta / dy))
        self.assertTrue(np.all(mesh.jacobian == (dx / delta) * (dy / delta)))
        # The physical spacing is recovered from the computational one.
        np.testing.assert_allclose(mesh.xi_x * dx, delta, rtol=1.0e-15)
        np.testing.assert_allclose(mesh.eta_y * dy, delta, rtol=1.0e-15)
        np.testing.assert_allclose(mesh.jacobian[0, 0], dx / dy, rtol=1.0e-15)
        # delta_x/delta_y stay the physical spacings.
        self.assertTrue(np.all(mesh.delta_x == dx))
        self.assertTrue(np.all(mesh.delta_y == dy))
        # The default case is anisotropic by 7.7% in y.
        default = CaseConfig2D()
        self.assertAlmostEqual(default.dy / default.dx - 1.0, 0.0769, places=3)
        self.assertEqual(default.delta, default.dx)
        default_mesh = Mesh2D.uniform_cartesian(default)
        self.assertTrue(np.all(default_mesh.xi_x == 1.0))
        np.testing.assert_allclose(default_mesh.eta_y, default.dx / default.dy, rtol=1.0e-15)

    def test_state_allocation_picks_up_the_metrics(self):
        config = _anisotropic_config()
        state = State2D.allocate(config)
        np.testing.assert_allclose(state.mesh.jacobian, config.dx / config.dy, rtol=1.0e-15)
        # delta_override steers the computational spacing and hence the metrics.
        override = _anisotropic_config(delta_override=0.1)
        mesh = Mesh2D.uniform_cartesian(override)
        np.testing.assert_allclose(mesh.xi_x, 0.1 / override.dx, rtol=1.0e-15)
        np.testing.assert_allclose(mesh.eta_y, 0.1 / override.dy, rtol=1.0e-15)

    def test_uniform_stream_is_an_exact_steady_state(self):
        for mach in (0.0, 0.2, 0.3):
            with self.subTest(mach=mach):
                config = _anisotropic_config(mach=mach)
                state = State2D.allocate(config)
                time = 0.0
                for iteration in range(6):
                    update_conservative_variables(state)
                    evaluate_stage_sources(state)
                    lddrk_step_2d(state, time, stages=lddrk_stage_count(config, iteration), ib=None)
                    update_primitive_variables(state)
                    time += config.dt
                self.assertLess(float(np.max(np.abs(state.u - mach))), 1.0e-14)
                self.assertLess(float(np.max(np.abs(state.v))), 1.0e-14)
                self.assertLess(float(np.max(np.abs(state.rho - 1.0))), 1.0e-14)
                self.assertLess(float(np.max(np.abs(state.p - config.p_inlet))), 1.0e-14)
                sumsq_au = sum(float(np.sum(state.au[name] ** 2)) for name in state.au)
                self.assertLess(sumsq_au, 1.0e-28)

    def test_flux_path_divergence_is_isotropic(self):
        """d(rho u)/dx and d(rho v)/dy through F/G + DRP7(delta) on dx != dy.

        With unit metrics the x-derivative on this grid would be 28.0% too
        large (dx/delta = 1.2857) while y would be correct to 6.5e-5.
        """

        config = _anisotropic_config()
        state = State2D.allocate(config)
        eps = 1.0e-3
        k = 2.0 * math.pi / (16.0 * max(config.dx, config.dy))
        x, y = state.mesh_x, state.mesh_y
        errors = {}
        for axis in ("x", "y"):
            state.rho[:] = 1.0
            state.p[:] = config.p_inlet
            state.u[:] = 0.0
            state.v[:] = 0.0
            if axis == "x":
                state.u[:] = (eps * np.sin(k * x))[None, :]
            else:
                state.v[:] = (eps * np.sin(k * y))[:, None]
            update_conservative_variables(state)
            jacobian = state.mesh.jacobian
            if axis == "x":
                numeric = drp7(state.f_stack, config.delta, axis=-1)[0] / jacobian
                analytic = (eps * k * np.cos(k * x))[None, :] * np.ones_like(jacobian)
                modified = (eps * _drp7_modified_wavenumber(k, config.dx) * np.cos(k * x))[None, :] * np.ones_like(jacobian)
                interior = (slice(None), slice(3, config.nx - 3))
            else:
                numeric = drp7(state.g_stack, config.delta, axis=-2)[0] / jacobian
                analytic = (eps * k * np.cos(k * y))[:, None] * np.ones_like(jacobian)
                modified = (eps * _drp7_modified_wavenumber(k, config.dy) * np.cos(k * y))[:, None] * np.ones_like(jacobian)
                interior = (slice(3, config.ny - 3), slice(None))
            errors[axis] = float(np.max(np.abs(numeric[interior] - analytic[interior]))) / (eps * k)
            # Exact agreement with the DRP7 response for the PHYSICAL spacing of
            # that axis locks the metric scaling to round-off.
            np.testing.assert_allclose(numeric[interior], modified[interior], rtol=1.0e-10, atol=1.0e-13 * eps * k)
        # Same tolerance on both axes: the DRP7 truncation error at k*dx = 0.39
        # and k*dy = 0.31 (1.6e-4 and 6.5e-5), nothing metric-related.
        for axis in ("x", "y"):
            with self.subTest(axis=axis):
                self.assertLess(errors[axis], 5.0e-4)


class CoordinateTransformTests(unittest.TestCase):
    def _sinh_metric_error(self, delta: float):
        n = int(round(2.0 / delta))
        xi = delta * np.arange(-n, n + 1)
        x = np.sinh(xi)
        y = np.linspace(-1.0, 1.0, 21)
        jacobian, xi_x, eta_y = transform_coordinate_2d(x, y, delta)
        exact = 1.0 / np.cosh(xi)
        rel = np.abs(xi_x - exact) / exact
        return rel, jacobian, xi_x, eta_y, x, y

    def test_sinh_metric_is_fourth_order_and_reference_shaped(self):
        rel_coarse, jacobian, xi_x, eta_y, x, y = self._sinh_metric_error(0.05)
        rel_fine, _, _, _, _, _ = self._sinh_metric_error(0.025)
        interior_coarse = float(np.max(rel_coarse[3:-3]))
        interior_fine = float(np.max(rel_fine[3:-3]))
        self.assertLess(interior_coarse, 1.0e-7)
        self.assertGreater(interior_coarse / interior_fine, 12.0)  # measured 16.0
        # The one-sided DRP closures at the outer ends are evaluated too (full
        # axis including the PML frame).
        self.assertLess(float(np.max(rel_coarse)), 1.0e-5)  # measured 1.6e-6 on the end rows
        self.assertEqual(xi_x.shape, x.shape)
        self.assertEqual(eta_y.shape, y.shape)
        # jacobian[j, i] = x_xi[i]*y_eta[j] laid out as (ny, nx); xi_x = 1/x_xi.
        x_xi = drp7(x, 0.05)
        y_eta = drp7(y, 0.05)
        self.assertTrue(np.array_equal(jacobian, np.outer(y_eta, x_xi)))
        self.assertTrue(np.array_equal(xi_x, 1.0 / x_xi))
        self.assertTrue(np.array_equal(eta_y, 1.0 / y_eta))
        self.assertEqual(jacobian.shape, (y.size, x.size))


class MeshSmoothingTests(unittest.TestCase):
    def test_mesh_axis_end_spacings_follow_segment_exponents(self):
        """delta[0] = delta_xyz*q**(start_end[0]-1), delta[-1] = delta_xyz*q**(n-start_end[1]+1)."""

        config = _scattering_block_config(1.008, 2)
        size = get_mesh_size_2d(config)
        for axis in (0, 1):
            n = (size.n1, size.n2)[axis]
            start_end = size.start_end[axis]
            _, dx = mesh_axis_2d(n, config.npml, start_end, size.cut_points[axis], size.delta_xyz, config.q0[axis])
            n_left = int(start_end[0])
            n_right = int(start_end[2] - start_end[1] + 1)
            self.assertEqual(dx[0], size.delta_xyz * config.q0[axis][0] ** (n_left - 1))
            self.assertEqual(dx[-1], size.delta_xyz * config.q0[axis][1] ** n_right)

    def test_reference_basis3_coefficients_violate_the_end_point(self):
        """Basis-3 coefficients with the sign-flipped trailing term ``- m - 1`` (``reference_text``) vs the
        solution of the four end conditions (``+ m + 1``): only the latter satisfies x(m) = x2."""

        def coefficients(x1, x2, k2, m, reference_text):
            em = math.exp(-m)
            p = (m + 2.0) * (1.0 - em - m) / m + m
            tail = (-m - 1.0) if reference_text else (m + 1.0)
            q = (m + 2.0) * ((x2 - x1) * em - m) / m - k2 * em + tail
            c = q / p
            a = (m * q / p + k2 * em - m - 1.0) / (m**2 + 2.0 * m)
            return a, 1.0 - c, c, x1 - c

        def residuals(coef, x1, x2, k2, m):
            a, b, c, d = coef
            x = lambda mu: (a * mu * mu + b * mu + c) * math.exp(mu) + d  # noqa: E731
            dx = lambda mu: (a * mu * mu + (2.0 * a + b) * mu + b + c) * math.exp(mu)  # noqa: E731
            return x(0.0) - x1, dx(0.0) - 1.0, x(m) - x2, dx(m) - k2

        for x1, x2, k2, m in ((3.25, 6.0, 1.8, 2.0), (1.0, 5.0, 3.0, 2.5), (0.6, 2.0, 1.3, 1.0)):
            with self.subTest(x1=x1, x2=x2, k2=k2, m=m):
                reference = residuals(coefficients(x1, x2, k2, m, True), x1, x2, k2, m)
                fixed = residuals(coefficients(x1, x2, k2, m, False), x1, x2, k2, m)
                self.assertGreater(abs(reference[2]), 1.0)  # x(m) misses x2 by O(1-10)
                self.assertLess(max(abs(r) for r in fixed), 1.0e-9)

    def test_basis3_axes_are_monotone_and_hit_the_cut_points(self):
        for q in (1.001, 1.008, 1.02):
            config = _scattering_block_config(q, 3)
            for axis in (0, 1):
                with self.subTest(q0=q, axis="xy"[axis]):
                    smoothed, dx, size, n = _smoothed_axis(config, axis, 3)
                    spacing = np.diff(smoothed)
                    self.assertTrue(np.all(spacing > 0.0))
                    cut = size.cut_points[axis]
                    first, last = config.npml, config.npml + n - 1
                    self.assertAlmostEqual(smoothed[first], cut[0], places=9)
                    self.assertAlmostEqual(smoothed[last], cut[3], places=9)
                    # End slope x'(mu2) = k2 = the geometric far-end spacing
                    # (one-sided difference carries the x'' half-cell term).
                    self.assertAlmostEqual((smoothed[last + 1] - smoothed[last]) / dx[-1], 1.0, delta=0.02)
                    self.assertAlmostEqual((smoothed[first] - smoothed[first - 1]) / dx[0], 1.0, delta=0.02)
                    ratios = spacing[1:] / spacing[:-1]
                    self.assertLess(float(np.max(np.maximum(ratios, 1.0 / ratios))), 1.03)

    def test_delta_keyword_matches_the_geometric_formula(self):
        config = _scattering_block_config(1.008, 3)
        with_delta, _, _, _ = _smoothed_axis(config, 0, 3, pass_delta=True)
        without_delta, _, _, _ = _smoothed_axis(config, 0, 3, pass_delta=False)
        self.assertTrue(np.array_equal(with_delta, without_delta))

    def test_bases_2_3_4_target_their_own_far_end(self):
        """The right segment ends at cut_points[3], not at -cut_points[0] (q0=1.001 has 96 vs 95 stretch cells)."""

        config = _scattering_block_config(1.001, 2)
        size = get_mesh_size_2d(config)
        cut = size.cut_points[0]
        self.assertGreater(abs(cut[3] + cut[0]), 1.0e-3)  # far ends differ
        for basis in (2, 3, 4):
            with self.subTest(basis=basis):
                smoothed, _, _, n = _smoothed_axis(config, 0, basis)
                self.assertAlmostEqual(smoothed[config.npml], cut[0], places=9)
                self.assertAlmostEqual(smoothed[config.npml + n - 1], cut[3], places=9)

    def test_smoothing_matrix_is_monotone_or_guarded(self):
        """Bases 1-4 x q0 {1.001, 1.008, 1.02} on the scattering block.

        Every combination is strictly monotone except basis 4 at q0 = 1.001
        (y axis): with k1 = 1 the basis-4 slope is
        (1 - mu + (3a+b) mu^2 + a mu^3) e^mu, a cubic truncation of e^-mu that
        changes sign over the long (mu2 = 3.4), weakly stretched y zone; that
        is a property of the basis function itself, and ``from_stretched``
        refuses the folded axis instead of returning a negative Jacobian.
        """

        expected_sizes = {1.001: (1123, 1240), 1.008: (809, 1197), 1.02: (671, 1159)}
        for q in (1.001, 1.008, 1.02):
            for basis in (1, 2, 3, 4):
                config = _scattering_block_config(q, basis)
                with self.subTest(q0=q, basis=basis):
                    if (q, basis) == (1.001, 4):
                        with self.assertRaisesRegex(ValueError, "y-axis is not strictly increasing"):
                            Mesh2D.from_stretched(config)
                        continue
                    mesh = Mesh2D.from_stretched(config)
                    self.assertEqual(mesh.shape, expected_sizes[q])
                    self.assertTrue(np.all(np.diff(mesh.x) > 0.0))
                    self.assertTrue(np.all(np.diff(mesh.y) > 0.0))
                    self.assertGreater(float(np.min(mesh.jacobian)), 0.0)
                    self.assertTrue(np.all(np.isfinite(mesh.jacobian)))

    def test_small_block_fixture_bases(self):
        """The 8x8 fixture: bases 1-3 allocate; basis 4 folds (min spacing -0.80) and is rejected."""

        digests = {1: -4.6965132046, 2: -4.6464642941, 3: -5.1732083140}
        for basis in (1, 2, 3):
            with self.subTest(basis=basis):
                mesh = Mesh2D.from_stretched(_small_block_config(basis))
                self.assertTrue(np.all(np.diff(mesh.x) > 0.0))
                self.assertAlmostEqual(float(np.sum(mesh.x)), digests[basis], places=7)
        with self.assertRaisesRegex(ValueError, "not strictly increasing"):
            Mesh2D.from_stretched(_small_block_config(4))

    def test_check_monotone_axis_reports_the_first_fold(self):
        check_monotone_axis(np.array([0.0, 1.0, 2.5]), "x", "ok")
        with self.assertRaisesRegex(ValueError, r"nodes 2->3: 2\.5 -> 2\.5"):
            check_monotone_axis(np.array([0.0, 1.0, 2.5, 2.5, 3.0]), "x", "ctx")


class MeshSizeTests(unittest.TestCase):
    def test_zero_l_ref_axis_uses_max_l_ref_for_its_uniform_block(self):
        config = CaseConfig2D(
            mesh_mode="stretched",
            nx=64,
            ny=64,
            npml=8,
            length_x=8.0,
            length_y=8.0,
            solid_relative_position=(4.0, 4.0, 0.0),
            l_ref=(2.0, 0.0, 0.0),
            uniform_grid_ratio=(1.0, 0.5, 0.0),
            cylinder_radius=0.5,
            cylinder_points=64,
            q0=((1.01, 1.01), (1.01, 1.01), (1.0, 1.0)),
        )
        size = get_mesh_size_2d(config)
        delta = 2.0 * math.pi * 0.5 / 64
        self.assertAlmostEqual(size.delta_xyz, delta)
        # y: uniform length = max(l_ref)*0.5 = 1.0 -> ceil((0 + 2*1.0)/delta) uniform cells (not 0).
        self.assertEqual(size.start_end[1, 1] - size.start_end[1, 0], math.ceil(2.0 / delta))
        self.assertEqual(size.start_end[1, 1] - size.start_end[1, 0], 41)
        # x: l_ref*ratio = 2.0 -> ceil((2 + 2*2.0)/delta).
        self.assertEqual(size.start_end[0, 1] - size.start_end[0, 0], math.ceil(6.0 / delta))
        self.assertEqual((size.n1, size.n2), (161, 138))
        self.assertEqual(size.start_end[2].tolist(), [1, 1, 1])

    def test_sizes_with_positive_l_ref_are_unchanged(self):
        expected = {
            1.001: (1192, 1075, [[97, 1097, 1192], [338, 738, 1075]]),
            1.008: (1149, 761, [[75, 1075, 1149], [181, 581, 761]]),
            1.02: (1111, 623, [[56, 1056, 1111], [112, 512, 623]]),
        }
        for q, (n1, n2, start_end) in expected.items():
            with self.subTest(q0=q):
                size = get_mesh_size_2d(_scattering_block_config(q, 2))
                self.assertEqual((size.n1, size.n2), (n1, n2))
                self.assertEqual(size.start_end[:2].tolist(), start_end)
                self.assertAlmostEqual(size.delta_xyz, 2.0 * math.pi * 0.5 / 314)


class BlockStretchedAxisTests(unittest.TestCase):
    RE1000_X = (-1.0, 2.0, -6.0, 10.0, 0.003, 1.008, 24)
    RE1000_Y = (-2.0, 2.0, -10.0, 10.0, 0.003, 1.008, 24)
    RE200_X = (-1.0, 2.0, -10.0, 10.0, 0.01, 1.01, 24)
    RE200_Y = (-1.0, 1.0, -10.0, 10.0, 0.01, 1.01, 24)

    def _check_axis(self, args, *, n_total: int):
        x, info = build_block_stretched_axis(*args)
        ratio, npml = args[5], args[6]
        self.assertEqual(x.size, n_total)
        self.assertEqual(info.n_total, n_total)
        self.assertEqual(info.n_physical + 2 * npml, n_total)
        self.assertTrue(np.all(np.diff(x) > 0.0))
        # Continuity of the spacing ratios (the dislocation check).
        self.assertLess(_ratio_window_deviation(x, ratio), 1.0e-12)  # measured <= 1.9e-13
        self.assertAlmostEqual(info.max_spacing_ratio, ratio, delta=1.0e-9)
        # PML nodes: constant spacing equal to the adjacent physical cell.
        pml_lo = np.diff(x[: npml + 1])
        pml_hi = np.diff(x[-(npml + 1):])
        self.assertLess(float(np.ptp(pml_lo)), 1.0e-14)
        self.assertLess(float(np.ptp(pml_hi)), 1.0e-14)
        self.assertAlmostEqual(float(pml_lo[0]), info.pml_spacing_lo, delta=1.0e-15)
        self.assertAlmostEqual(float(pml_hi[0]), info.pml_spacing_hi, delta=1.0e-15)
        # Domain coverage and block placement.
        self.assertLessEqual(info.physical_lo, args[2])
        self.assertGreaterEqual(info.physical_hi, args[3])
        self.assertAlmostEqual(info.spacing_min, args[4], delta=1.0e-15)
        block = x[npml + info.n_stretch_lo : npml + info.n_stretch_lo + info.n_uniform_cells + 1]
        self.assertAlmostEqual(float(block[0]), info.block_lo, delta=1.0e-15)
        self.assertAlmostEqual(float(block[-1]), info.block_hi, delta=1.0e-12)
        self.assertLess(float(np.ptp(np.diff(block))), 1.0e-14)
        return x, info

    def test_re1000_parameters_are_dislocation_free(self):
        x, info_x = self._check_axis(self.RE1000_X, n_total=1772)
        self.assertEqual(info_x.block_hi_adjustment, 0.0)
        y, info_y = self._check_axis(self.RE1000_Y, n_total=2160)
        # 4/0.003 = 1333.33 cells: snap moves uni_hi to 1.999 and says so.
        self.assertEqual(info_y.n_uniform_cells, 1333)
        self.assertAlmostEqual(info_y.block_hi, 1.999, delta=1.0e-12)
        self.assertAlmostEqual(info_y.block_hi_adjustment, -0.001, delta=1.0e-12)
        self.assertEqual(info_y.block_lo_adjustment, 0.0)
        self.assertEqual((info_y.n_stretch_lo, info_y.n_stretch_hi), (389, 389))
        self.assertAlmostEqual(float(np.max(np.abs(y + y[::-1]))), 0.001, delta=1.0e-9)
        # The naive builder restarts the stretch at y = +2 after generating
        # the last uniform node at 1.999: consecutive ratios 1.34 then 0.76.
        legacy = _legacy_build_axis(*self.RE1000_Y)
        legacy_ratios = np.diff(legacy)[1:] / np.diff(legacy)[:-1]
        self.assertGreater(float(np.max(legacy_ratios)), 1.3)
        self.assertLess(float(np.min(legacy_ratios)), 0.8)
        self.assertGreater(_ratio_window_deviation(legacy, 1.008), 0.3)

    def test_symmetric_snap_keeps_a_symmetric_block_symmetric(self):
        y, info = build_block_stretched_axis(*self.RE1000_Y, snap="symmetric")
        self.assertEqual(info.snap_mode, "symmetric")
        self.assertAlmostEqual(info.block_lo, -1.9995, delta=1.0e-12)
        self.assertAlmostEqual(info.block_hi, 1.9995, delta=1.0e-12)
        self.assertAlmostEqual(info.block_lo_adjustment, 0.0005, delta=1.0e-12)
        self.assertAlmostEqual(info.block_hi_adjustment, -0.0005, delta=1.0e-12)
        self.assertEqual(info.n_total, 2160)
        self.assertLess(float(np.max(np.abs(y + y[::-1]))), 1.0e-12)
        self.assertLess(_ratio_window_deviation(y, 1.008), 1.0e-12)
        self.assertAlmostEqual(info.max_spacing_ratio, 1.008, delta=1.0e-9)

    def test_re200_parameters(self):
        _, info_x = self._check_axis(self.RE200_X, n_total=800)
        self.assertEqual(info_x.block_hi_adjustment, 0.0)
        self.assertEqual((info_x.n_stretch_lo, info_x.n_stretch_hi), (231, 220))
        y, info_y = self._check_axis(self.RE200_Y, n_total=711)
        self.assertEqual(info_y.block_hi_adjustment, 0.0)
        self.assertEqual(info_y.n_uniform_cells, 200)
        self.assertLess(float(np.max(np.abs(y + y[::-1]))), 1.0e-12)
        self.assertEqual((info_y.n_stretch_lo, info_y.n_stretch_hi), (231, 231))
        y_sym, _ = build_block_stretched_axis(*self.RE200_Y, snap="symmetric")
        self.assertTrue(np.array_equal(y, y_sym))

    def test_ratio_one_extends_the_uniform_spacing(self):
        x, info = build_block_stretched_axis(-1.0, 2.0, -6.0, 10.0, 0.003, 1.0, 24)
        self.assertLess(float(np.ptp(np.diff(x))), 1.0e-14)
        self.assertAlmostEqual(info.max_spacing_ratio, 1.0, delta=1.0e-11)
        self.assertEqual(info.n_total, 5383)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "integer multiple"):
            build_block_stretched_axis(*self.RE1000_Y, snap=False)
        build_block_stretched_axis(*self.RE200_Y, snap=False)  # 200 cells exactly
        with self.assertRaisesRegex(ValueError, "ratio must be >= 1"):
            build_block_stretched_axis(-1.0, 1.0, -5.0, 5.0, 0.01, 0.99, 4)
        with self.assertRaisesRegex(ValueError, "inside the domain"):
            build_block_stretched_axis(-1.0, 1.0, -0.5, 5.0, 0.01, 1.01, 4)
        with self.assertRaisesRegex(ValueError, "dx must be positive"):
            build_block_stretched_axis(-1.0, 1.0, -5.0, 5.0, 0.0, 1.01, 4)
        with self.assertRaisesRegex(ValueError, "uni_hi must exceed uni_lo"):
            build_block_stretched_axis(1.0, 1.0, -5.0, 5.0, 0.01, 1.01, 4)
        with self.assertRaisesRegex(ValueError, "snap must be"):
            build_block_stretched_axis(-1.0, 1.0, -5.0, 5.0, 0.01, 1.01, 4, snap="lo")

    def test_block_mesh_2d_matches_transform_and_from_arrays(self):
        x, _ = build_block_stretched_axis(*self.RE200_X)
        y, _ = build_block_stretched_axis(*self.RE200_Y)
        mesh = block_stretched_mesh_2d(x, y, 0.01)
        jacobian, xi_x, eta_y = transform_coordinate_2d(x, y, 0.01)
        self.assertEqual(mesh.shape, (y.size, x.size))
        self.assertTrue(np.array_equal(mesh.jacobian, jacobian))
        self.assertTrue(np.array_equal(mesh.xi_x, xi_x))
        self.assertTrue(np.array_equal(mesh.eta_y, eta_y))
        self.assertTrue(np.array_equal(mesh.delta_x, np.gradient(x)))
        self.assertTrue(np.array_equal(mesh.delta_y, np.gradient(y)))
        self.assertGreater(float(np.min(mesh.jacobian)), 0.0)
        # Inside the uniform block the metrics are unity to DRP7 round-off.
        inner = mesh.jacobian[300:400, 300:500]
        np.testing.assert_allclose(inner, 1.0, rtol=1.0e-9)
        with self.assertRaisesRegex(ValueError, "x-axis is not strictly increasing"):
            block_stretched_mesh_2d(x[::-1], y, 0.01)


if __name__ == "__main__":
    unittest.main()
