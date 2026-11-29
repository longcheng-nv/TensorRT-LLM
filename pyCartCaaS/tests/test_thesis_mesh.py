"""Thesis 3.2.2 analytic ("解析") stretched axis: ``build_analytic_stretched_axis`` and ``analytic_mesh_2d``.

Locks (thesis equations (3.1)-(3.5), Cheng Long BUAA PhD thesis, p. 61-63; smoothing basis 2
of ``smooth_axis`` as the reference for what the thesis leaves open):

1. the five constraints (3.2)-(3.4) hold on both sides - from the returned
   coefficients, from the nodes themselves (no xi^2 term) and from finite
   differences of the nodes (5-point one-sided stencils, exact for a quartic);
2. ``k2_mode="revised"`` (default) uses the revised end slope
   (``a2 == 0``, ``k2 = 4 (x2-x1-k1 xi0)/xi0 + k1``) and, with the
   default polynomial PML continuation, reproduces EVERY node of
   ``Mesh2D.from_stretched(mesh_smoothing_basis_flag=2)`` including the PML;
   ``k2_mode="geometric"`` (thesis text) uses ``k2 = q0**N`` = the last geometric
   spacing / dx; both estimates are reported; their order flips near k2 ~ 36;
3. layout: strictly increasing nodes; polynomial PML = the quartic continued
   (``x''`` continuous, no junction), tangent/chord PML = constant spacing (C1
   junction); geometric and analytic axes share node count / block / outer
   physical nodes;
4. the analytic metric equals the central difference of the nodes up to the
   exact quartic truncation term ``x''' dx^2 / 6`` and the DRP7 metric of the
   same nodes to round-off inside the segments;
5. the ``min_metric`` guard: on the thesis DNC meshes (domain [-100, 100], q0
   1.008, dx 0.01-0.017) the thesis-text k2 gives cells finer than dx (metric
   0.62-0.99) and raises, the revised k2 keeps the metric >= 1;
6. ``analytic_mesh_2d`` shapes/orientation (``jacobian[j, i] = dydeta[j] *
   dxdxi[i]``, ``xi_x = 1/dxdxi``, ``eta_y = 1/dydeta``);
7. solver: a pressure pulse on an asymmetric analytic mesh propagated with the
   analytic metric agrees with the DRP7 metric of the same nodes to 1e-4 of its
   amplitude (wrong metrics differ by O(1)); the uniform stream is kept to
   round-off with the metric-consistent filter (metric-insensitive smoke); with
   the J*Q filter form the revised-k2 polynomial axis leaves < 0.1x the
   geometric mesh's spurious residual while a constant-spacing PML behind the
   revised k2 is worse than the geometric mesh and the thesis-text k2 gives no
   robust gain.

Fixtures: symmetric block [-1, 1], domain [-3, 3], dx 0.1, npml 8, q0 1.05 (N = 14
stretched cells per side, 65 nodes); asymmetric block [-0.6, 1.0] x [-0.8, 0.8],
domain [-3.5, 3.0] x [-3.0, 3.2], q0 1.05 / 1.06 (65 x 62 nodes).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D  # noqa: E402
from pycartcaas.core2d.mesh import (  # noqa: E402
    AnalyticStretchedAxisInfo,
    Mesh2D,
    analytic_mesh_2d,
    block_stretched_mesh_2d,
    build_analytic_stretched_axis,
    build_block_stretched_axis,
    revised_end_slope,
    get_mesh_size_2d,
    quartic_stretch_coefficients,
    transform_coordinate_2d,
)
from pycartcaas.core2d.solver import Solver2D  # noqa: E402

UNI_LO, UNI_HI, DOM_LO, DOM_HI = -1.0, 1.0, -3.0, 3.0
DX = 0.1
Q0 = 1.05
NPML = 8
K1 = 1.0
MODES = ("revised", "geometric")

# One-sided 5-point stencils (exact for polynomials of degree <= 4).
D1_FWD = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / 12.0
D2_FWD = np.array([35.0, -104.0, 114.0, -56.0, 11.0]) / 12.0


def _build(k2_mode: str = "revised", **kw):
    return build_analytic_stretched_axis(UNI_LO, UNI_HI, DOM_LO, DOM_HI, DX, Q0, NPML, k2_mode=k2_mode, **kw)


def _asymmetric_axes(**kw):
    x, mx, ix = build_analytic_stretched_axis(-0.6, 1.0, -3.5, 3.0, DX, 1.05, NPML, **kw)
    y, my, iy = build_analytic_stretched_axis(-0.8, 0.8, -3.0, 3.2, DX, 1.06, NPML, **kw)
    return (x, mx, ix), (y, my, iy)


def _side_offsets(x: np.ndarray, info: AnalyticStretchedAxisInfo, side: str, with_pml: bool = False) -> np.ndarray:
    """Side-local offsets ``offset(xi_j) = sign (x_j - x1)``, j = 0..N (+ npml), ordered away from the block."""

    j_lo = info.npml + info.n_stretch_lo
    j_hi = j_lo + info.n_uniform_cells
    extra = info.npml if with_pml else 0
    if side == "hi":
        seg = x[j_hi : j_hi + info.n_stretch_hi + extra + 1]
        return seg - x[j_hi]
    seg = x[j_lo - info.n_stretch_lo - extra : j_lo + 1][::-1]
    return x[j_lo] - seg


def _side(info: AnalyticStretchedAxisInfo, side: str) -> tuple[float, float, float, float, int]:
    """(a1, a2, k2, xi0, n) of one side."""

    return (
        getattr(info, f"a1_{side}"),
        getattr(info, f"a2_{side}"),
        getattr(info, f"k2_{side}"),
        getattr(info, f"xi0_{side}"),
        getattr(info, f"n_stretch_{side}"),
    )


def _span(info: AnalyticStretchedAxisInfo, side: str) -> float:
    if side == "hi":
        return info.physical_hi - info.block_hi
    return info.block_lo - info.physical_lo


class QuarticConstraintTests(unittest.TestCase):
    def test_constraints_from_coefficients_both_sides_both_modes(self):
        for mode in MODES:
            x, dxdxi, info = _build(mode)
            for side in ("lo", "hi"):
                with self.subTest(mode=mode, side=side):
                    a1, a2, k2, xi0, n = _side(info, side)
                    self.assertEqual(xi0, n * DX)
                    span = _span(info, side)
                    # (3.2): x(0) = x1 (offset form: a5 = x1), x(xi0) = x2
                    self.assertLess(abs(a1 * xi0**4 + a2 * xi0**3 + K1 * xi0 - span), 1.0e-12)
                    # (3.3): x'(0) = k1 = 1 (a4 = k1), x'(xi0) = k2
                    self.assertLess(abs(4.0 * a1 * xi0**3 + 3.0 * a2 * xi0**2 + K1 - k2), 1.0e-12)
                    # (3.4): x''(0) = 2 a3 = 0 <=> the nodes carry NO xi^2 term: every physical node of the
                    # side equals a1 xi^4 + a2 xi^3 + k1 xi, and the central second difference at xi = dx is
                    # the exact quartic value 6 a2 dx + 14 a1 dx^2 (a xi^2 term would add a constant 2 a3)
                    off = _side_offsets(x, info, side)
                    xi = DX * np.arange(off.size, dtype=float)
                    np.testing.assert_allclose(off, a1 * xi**4 + a2 * xi**3 + K1 * xi, rtol=0.0, atol=1.0e-12)
                    d2_dx = (off[2] - 2.0 * off[1] + off[0]) / DX**2
                    self.assertLess(abs(d2_dx - (6.0 * a2 * DX + 14.0 * a1 * DX**2)), 1.0e-10)
                    # (3.5) closed form
                    c1, c2 = quartic_stretch_coefficients(span, xi0, K1, k2)
                    self.assertEqual((a1, a2), (c1, c2))
                    self.assertAlmostEqual(a1, ((k2 - K1) * xi0 - 3.0 * (span - K1 * xi0)) / xi0**4, places=14)
                    self.assertAlmostEqual(a2, (-(k2 - K1) * xi0 + 4.0 * (span - K1 * xi0)) / xi0**3, places=14)

    def test_constraints_from_node_finite_differences(self):
        """5-point one-sided stencils are exact for the quartic: x'(0)=1, x''(0)=0, x'(xi0)=k2, x''(xi0)=d2x_at_xi0."""

        for mode in MODES:
            x, dxdxi, info = _build(mode)
            for side in ("lo", "hi"):
                with self.subTest(mode=mode, side=side):
                    off = _side_offsets(x, info, side)
                    a1, a2, k2, xi0, n = _side(info, side)
                    self.assertEqual(off.size, n + 1)
                    self.assertGreaterEqual(n, 4)
                    self.assertEqual(off[0], 0.0)
                    self.assertLess(abs(off[-1] - _span(info, side)), 1.0e-12)
                    d1_0 = float(D1_FWD @ off[:5]) / DX
                    d2_0 = float(D2_FWD @ off[:5]) / DX**2
                    self.assertLess(abs(d1_0 - K1), 1.0e-12)
                    self.assertLess(abs(d2_0), 1.0e-11)  # round-off of eps*|x|/dx^2
                    d1_end = -float(D1_FWD @ off[-5:][::-1]) / DX
                    d2_end = float(D2_FWD @ off[-5:][::-1]) / DX**2
                    self.assertLess(abs(d1_end - k2), 1.0e-12)
                    d2_analytic = 12.0 * a1 * xi0**2 + 6.0 * a2 * xi0
                    self.assertLess(abs(d2_end - d2_analytic), 1.0e-10)
                    self.assertAlmostEqual(abs(d2_analytic), getattr(info, f"d2x_at_xi0_{side}"), places=14)
                    # the block junction node: the central second difference across it is O(dx) in the
                    # thesis-text mode (x''' jumps by 6 a2) and O(dx^2) in the revised mode (a2 = 0: x''' is
                    # continuous too, only x'''' = 24 a1 jumps)
                    j = info.npml + info.n_stretch_lo + (info.n_uniform_cells if side == "hi" else 0)
                    d2_cross = (x[j + 1] - 2.0 * x[j] + x[j - 1]) / DX**2
                    self.assertLess(abs(d2_cross), abs(a2) * DX + abs(a1) * DX**2 + 1.0e-12)
                    if mode == "revised":
                        self.assertLess(abs(d2_cross), abs(a1) * DX**2 + 1.0e-12)

    def test_revised_k2_mode_gives_a2_zero_and_reports_both_estimates(self):
        x_g, m_g, geo = _build("geometric")
        x_f, m_f, fo = _build("revised")
        for side in ("lo", "hi"):
            with self.subTest(side=side):
                a1_f, a2_f, k2_f, xi0, n = _side(fo, side)
                self.assertLess(abs(a2_f), 1.0e-12)
                span = _span(fo, side)
                k2_revised = 4.0 * (span - K1 * xi0) / xi0 + K1  # revised end slope (a2 = 0)
                self.assertAlmostEqual(k2_f, k2_revised, places=12)
                self.assertAlmostEqual(k2_f, revised_end_slope(span, xi0, K1), places=14)
                # a1 = (span - xi0)/xi0^4 >= 0 and the slope 1 + 4 a1 xi^3 >= 1 everywhere
                self.assertAlmostEqual(a1_f, (span - K1 * xi0) / xi0**4, places=12)
                self.assertGreater(a1_f, 0.0)
                # both estimates are reported in both modes
                self.assertEqual(getattr(fo, f"k2_geometric_{side}"), Q0**n)
                self.assertEqual(getattr(geo, f"k2_geometric_{side}"), Q0**n)
                self.assertEqual(getattr(geo, f"k2_{side}"), Q0**n)
                self.assertAlmostEqual(getattr(geo, f"k2_revised_{side}"), k2_revised, places=12)
                self.assertAlmostEqual(getattr(fo, f"k2_revised_{side}"), k2_revised, places=12)
                # weak stretch (k2 ~ 2): the revised end is steeper, roughly 2 k2_geometric - 1
                self.assertGreater(k2_f, getattr(geo, f"k2_{side}"))
                self.assertLess(abs(k2_f - (2.0 * Q0**n - 1.0)), 0.3 * (Q0**n - 1.0))
        self.assertEqual(fo.metric_min, 1.0)
        # same block, outer physical nodes and node count; different interior stretched nodes
        self.assertEqual(x_g.size, x_f.size)
        self.assertLess(abs(fo.physical_hi - geo.physical_hi), 1.0e-12)
        self.assertLess(abs(fo.physical_lo - geo.physical_lo), 1.0e-12)
        self.assertGreater(float(np.max(np.abs(x_g[NPML:-NPML] - x_f[NPML:-NPML]))), 1.0e-3)

    def test_geometric_k2_is_the_last_geometric_spacing_over_dx(self):
        x_geo, geo = build_block_stretched_axis(UNI_LO, UNI_HI, DOM_LO, DOM_HI, DX, Q0, NPML)
        _, _, info = _build("geometric")
        last_hi = (x_geo[-NPML - 1] - x_geo[-NPML - 2]) / DX
        last_lo = (x_geo[NPML + 1] - x_geo[NPML]) / DX
        self.assertAlmostEqual(info.k2_hi, last_hi, places=12)
        self.assertAlmostEqual(info.k2_lo, last_lo, places=12)
        self.assertEqual(info.k2_hi, Q0**geo.n_stretch_hi)
        self.assertEqual(info.geometric, geo)
        self.assertEqual(info.pml_spacing_mode, "tangent")  # thesis-text k2 resolves the PML rule to 'tangent'

    def test_revised_mode_reproduces_mesh2d_from_stretched_basis_2_including_the_pml(self):
        """k2_mode='revised' + pml_spacing='polynomial' (the defaults) == smoothing basis 2 on EVERY node."""

        for q in (1.03, 1.1):
            cfg = CaseConfig2D(
                mesh_mode="stretched", mesh_smoothing_enabled=True, mesh_smoothing_basis_flag=2,
                q0=((q, q), (q, q), (1.0, 1.0)), npml=8, length_x=8.0, length_y=6.0,
                solid_relative_position=(3.0, 3.0, 0.0), l_ref=(1.0, 1.0, 0.0),
                uniform_grid_ratio=(1.0, 1.0, 0.0), cylinder_radius=0.5, cylinder_points=60,
            )
            size = get_mesh_size_2d(cfg)
            mesh = Mesh2D.from_stretched(cfg)
            delta = size.delta_xyz
            for axis, (coord, metric_1d) in enumerate(((mesh.x, 1.0 / mesh.xi_x), (mesh.y, 1.0 / mesh.eta_y))):
                with self.subTest(q=q, axis=axis):
                    cp = size.cut_points[axis]
                    se = size.start_end[axis]
                    # block = [cut_points[1], cut_points[2]]; the domain edges are the geometric outer nodes
                    # (nudged inward by 1e-9 so the 'until covered' loop reproduces the get_mesh_size_2d counts)
                    x_an, m_an, info = build_analytic_stretched_axis(
                        cp[1], cp[2], cp[0] + 1.0e-9, cp[3] - 1.0e-9, delta, q, cfg.npml, snap=False
                    )
                    self.assertEqual((info.k2_mode, info.pml_spacing_mode), ("revised", "polynomial"))
                    self.assertEqual((info.n_stretch_lo, info.n_stretch_hi), (int(se[0] - 1), int(se[2] - se[1])))
                    self.assertEqual(x_an.size, coord.size)
                    np.testing.assert_allclose(x_an, coord, rtol=0.0, atol=1.0e-14)
                    self.assertFalse(info.n_stretch_lo == info.n_stretch_hi and axis == 0)  # asymmetric x sides
                    # the DRP7 metric from_stretched computes vs the analytic one: 1e-5..1e-4 (closures/junction)
                    self.assertLess(float(np.max(np.abs(metric_1d / m_an - 1.0))), 2.0e-4)
                    inner = slice(cfg.npml + 3, x_an.size - cfg.npml - 3)
                    j_lo = cfg.npml + info.n_stretch_lo
                    j_hi = j_lo + info.n_uniform_cells
                    rel = np.abs(metric_1d / m_an - 1.0)
                    rel[j_lo - 3 : j_lo + 4] = 0.0
                    rel[j_hi - 3 : j_hi + 4] = 0.0
                    self.assertLess(float(np.max(rel[inner])), 1.0e-11)


class AxisLayoutTests(unittest.TestCase):
    def test_nodes_increasing_and_shared_with_geometric(self):
        x_geo, geo = build_block_stretched_axis(UNI_LO, UNI_HI, DOM_LO, DOM_HI, DX, Q0, NPML)
        for mode in MODES:
            x, dxdxi, info = _build(mode)
            with self.subTest(mode=mode):
                self.assertTrue(np.all(np.diff(x) > 0.0))
                self.assertTrue(np.all(dxdxi > 0.0))
                self.assertGreaterEqual(info.metric_min, 1.0)
                self.assertEqual(info.metric_min, float(dxdxi.min()))
                self.assertEqual(info.metric_max, float(dxdxi.max()))
                self.assertEqual(x.size, dxdxi.size)
                self.assertEqual(x.size, x_geo.size)
                self.assertEqual(info.n_total, x.size)
                self.assertEqual(info.n_physical, x.size - 2 * NPML)
                self.assertEqual((info.n_stretch_lo, info.n_stretch_hi), (geo.n_stretch_lo, geo.n_stretch_hi))
                self.assertEqual(info.n_uniform_cells, geo.n_uniform_cells)
                self.assertEqual(info.n_uniform_cells, 20)
                self.assertEqual(info.n_stretch_hi, 14)
                j_lo = NPML + info.n_stretch_lo
                block = slice(j_lo, j_lo + info.n_uniform_cells + 1)
                self.assertTrue(np.array_equal(x[block], x_geo[block]))
                self.assertTrue(np.all(dxdxi[block] == 1.0))
                self.assertLess(abs(x[NPML] - x_geo[NPML]), 1.0e-12)
                self.assertLess(abs(x[-NPML - 1] - x_geo[-NPML - 1]), 1.0e-12)
                self.assertEqual(x[NPML], info.physical_lo)
                self.assertEqual(x[-NPML - 1], info.physical_hi)
                self.assertAlmostEqual(dxdxi[-NPML - 1], info.k2_hi, places=12)
                self.assertAlmostEqual(dxdxi[NPML], info.k2_lo, places=12)
                d = np.diff(x)
                self.assertEqual(info.spacing_min, float(d.min()))
                self.assertEqual(info.spacing_max, float(d.max()))
                r = d[1:] / d[:-1]
                self.assertAlmostEqual(info.max_spacing_ratio, float(np.max(np.maximum(r, 1.0 / r))), places=15)
                self.assertAlmostEqual(info.pml_spacing_hi, float(x[-NPML] - x[-NPML - 1]), places=13)
                self.assertAlmostEqual(info.pml_spacing_lo, float(x[NPML] - x[NPML - 1]), places=13)
                # mirror symmetry of the symmetric fixture
                np.testing.assert_allclose(x, -x[::-1], atol=1.0e-13)
                np.testing.assert_allclose(dxdxi, dxdxi[::-1], rtol=1.0e-13)

    def test_polynomial_pml_continues_the_quartic(self):
        """Default (revised k2): the PML nodes ARE the quartic at xi = xi0 + j dx, j = 1 .. npml."""

        x, dxdxi, info = _build("revised")
        self.assertEqual(info.pml_spacing_mode, "polynomial")
        for side in ("lo", "hi"):
            with self.subTest(side=side):
                a1, a2, k2, xi0, n = _side(info, side)
                off = _side_offsets(x, info, side, with_pml=True)
                self.assertEqual(off.size, n + NPML + 1)
                xi = DX * np.arange(off.size, dtype=float)
                np.testing.assert_allclose(off, a1 * xi**4 + a2 * xi**3 + K1 * xi, rtol=0.0, atol=1.0e-12)
                metric = 4.0 * a1 * xi**3 + 3.0 * a2 * xi**2 + K1
                seg = dxdxi[-NPML - n - 1 :] if side == "hi" else dxdxi[: NPML + n + 1][::-1]
                np.testing.assert_allclose(seg, metric, rtol=1.0e-12)
                # no junction: x'' continuous through the outer physical node (central second difference =
                # exact quartic x''(xi0) + 2 a1 dx^2), the jump bookkeeping is zero, the spacing keeps growing
                d2_cross = (off[n + 1] - 2.0 * off[n] + off[n - 1]) / DX**2
                self.assertLess(abs(d2_cross - (12.0 * a1 * xi0**2 + 6.0 * a2 * xi0 + 2.0 * a1 * DX**2)), 1.0e-9)
                self.assertEqual(getattr(info, f"pml_d2x_jump_{side}"), 0.0)
                self.assertGreater(getattr(info, f"d2x_at_xi0_{side}"), 1.0)
                self.assertTrue(np.all(np.diff(np.diff(off)) > 0.0))
                self.assertGreater(getattr(info, f"pml_spacing_{side}"), k2 * DX)  # beyond the tangent spacing
        self.assertGreater(info.metric_max, info.k2_hi)
        # the thesis-text k2 (a1 < 0) turns its slope DOWN past xi0: the polynomial continuation dips below 1
        # at the outer PML node of this fixture (guard) and folds back for npml >= 16
        with self.assertRaises(ValueError) as cm:
            _build("geometric", pml_spacing="polynomial")
        self.assertIn("k2_mode='revised'", str(cm.exception))
        xg, mg, ig = _build("geometric", pml_spacing="polynomial", min_metric=None)
        self.assertLess(ig.metric_min, 1.0)
        self.assertGreater(ig.metric_min, 0.99)
        self.assertEqual(ig.metric_min, float(mg[0]))
        with self.assertRaises(ValueError):
            build_analytic_stretched_axis(UNI_LO, UNI_HI, DOM_LO, DOM_HI, DX, Q0, 16, k2_mode="geometric",
                                          pml_spacing="polynomial", min_metric=None)

    def test_tangent_and_chord_pml_rules(self):
        x_t, m_t, it = _build("geometric")  # resolves to 'tangent'
        x_c, m_c, ic = _build("geometric", pml_spacing="chord")
        x_ft, m_ft, ift = _build("revised", pml_spacing="tangent")
        self.assertEqual((it.pml_spacing_mode, ic.pml_spacing_mode, ift.pml_spacing_mode), ("tangent", "chord", "tangent"))
        for x, m, info in ((x_t, m_t, it), (x_ft, m_ft, ift)):
            d = np.diff(x)
            np.testing.assert_allclose(d[:NPML], info.k2_lo * DX, rtol=1.0e-12)
            np.testing.assert_allclose(d[-NPML:], info.k2_hi * DX, rtol=1.0e-12)
            self.assertAlmostEqual(info.pml_spacing_hi, info.k2_hi * DX, places=14)
            self.assertTrue(np.all(m[:NPML] == info.k2_lo))
            self.assertTrue(np.all(m[-NPML:] == info.k2_hi))
            # C1 junction: x'' jumps from the analytic value to zero
            self.assertEqual(info.pml_d2x_jump_hi, info.d2x_at_xi0_hi)
            self.assertGreater(info.pml_d2x_jump_hi, 0.0)
            # the chord of the last physical cell is shorter than the tangent spacing by the exact quartic
            # Taylor remainder x'' dx^2/2 - x''' dx^3/6 + x'''' dx^4/24 at xi0
            chord_hi = d[-NPML - 1]
            self.assertLess(chord_hi, info.pml_spacing_hi)
            xi0, a1, a2 = info.xi0_hi, info.a1_hi, info.a2_hi
            x2d = 12.0 * a1 * xi0**2 + 6.0 * a2 * xi0
            x3d = 24.0 * a1 * xi0 + 6.0 * a2
            x4d = 24.0 * a1
            remainder = x2d * DX**2 / 2.0 - x3d * DX**3 / 6.0 + x4d * DX**4 / 24.0
            self.assertLess(abs((info.pml_spacing_hi - chord_hi) - remainder), 1.0e-12)
        # chord: the build_block_stretched_axis rule (adjacent physical cell)
        d_c = np.diff(x_c)
        np.testing.assert_allclose(d_c[-NPML:], d_c[-NPML - 1], rtol=1.0e-12)
        np.testing.assert_allclose(d_c[:NPML], d_c[NPML], rtol=1.0e-12)
        self.assertAlmostEqual(ic.pml_spacing_hi, d_c[-NPML - 1], places=15)
        self.assertTrue(np.all(m_c[-NPML:] == ic.pml_spacing_hi / DX))
        # same physical nodes as the tangent variant, different PML; the chord metric sits ~x''(xi0) dx / 2
        # below k2 -> one-node blip at the junction (k2 at the outer node)
        self.assertTrue(np.array_equal(x_c[NPML:-NPML], x_t[NPML:-NPML]))
        self.assertTrue(np.array_equal(m_c[NPML:-NPML], m_t[NPML:-NPML]))
        blip = it.k2_hi - m_c[-1]
        self.assertGreater(blip, 0.4 * ic.pml_d2x_jump_hi * DX)
        j_hi = NPML + it.n_stretch_lo + it.n_uniform_cells
        self.assertTrue(np.all(np.diff(m_t[j_hi:]) >= 0.0))
        self.assertFalse(np.all(np.diff(m_c[j_hi:]) >= 0.0))
        # the revised k2 end slope is steeper than the thesis-text one, so its tangent PML is coarser
        self.assertGreater(ift.pml_spacing_hi, it.pml_spacing_hi)

    def test_analytic_metric_matches_central_difference_to_second_order(self):
        """(x_{i+1} - x_{i-1}) / 2dx = x'(xi_i) + x'''(xi_i) dx^2 / 6 EXACTLY for a quartic."""

        for mode in MODES:
            x, dxdxi, info = _build(mode)
            with self.subTest(mode=mode):
                fd = (x[2:] - x[:-2]) / (2.0 * DX)
                err = fd - dxdxi[1:-1]
                j_lo = NPML + info.n_stretch_lo
                j_hi = j_lo + info.n_uniform_cells
                polynomial = info.pml_spacing_mode == "polynomial"
                # every node whose two neighbours lie inside the same quartic segment (PML included when
                # the quartic continues through it)
                hi_nodes = range(j_hi + 1, x.size - 1 if polynomial else x.size - NPML - 1)
                lo_nodes = range(1 if polynomial else NPML + 1, j_lo)
                for side, a1, a2, nodes in (("hi", info.a1_hi, info.a2_hi, hi_nodes), ("lo", info.a1_lo, info.a2_lo, lo_nodes)):
                    for i in nodes:
                        xi_local = abs(i - (j_hi if side == "hi" else j_lo)) * DX
                        x3 = 24.0 * a1 * xi_local + 6.0 * a2
                        self.assertLess(abs(err[i - 1] - x3 * DX**2 / 6.0), 1.0e-11, msg=f"{mode} {side} node {i}")
                worst = float(np.max(np.abs(err[NPML : x.size - NPML - 2])))
                self.assertLess(worst, 0.05)
                self.assertGreater(worst, 1.0e-4)
                np.testing.assert_allclose(err[j_lo : j_hi - 1], 0.0, atol=1.0e-13)
                if not polynomial:
                    # C1 PML junction: the central difference straddles the quartic and the linear PML,
                    # error = -(k2 dx - chord)/(2 dx) with the exact remainder; PML interior exact
                    xi0, a1, a2 = info.xi0_hi, info.a1_hi, info.a2_hi
                    remainder = ((12.0 * a1 * xi0**2 + 6.0 * a2 * xi0) * DX**2 / 2.0
                                 - (24.0 * a1 * xi0 + 6.0 * a2) * DX**3 / 6.0 + 24.0 * a1 * DX**4 / 24.0)
                    self.assertLess(abs(err[x.size - NPML - 2] + remainder / (2.0 * DX)), 1.0e-12)
                    np.testing.assert_allclose(err[: NPML - 1], 0.0, atol=1.0e-13)
                    np.testing.assert_allclose(err[x.size - NPML - 1 :], 0.0, atol=1.0e-13)

    def test_drp7_metric_of_the_analytic_nodes_is_exact_inside_the_segments(self):
        """DRP7 (4th order) is exact for a quartic: the two metric definitions coincide away from junctions/closures."""

        x, dxdxi, info = _build("revised")
        _, xi_x, _ = transform_coordinate_2d(x, x, DX)
        rel = np.abs((1.0 / xi_x) / dxdxi - 1.0)
        j_lo = NPML + info.n_stretch_lo
        j_hi = j_lo + info.n_uniform_cells
        # the quartic runs from the block edge to the outer PML node: exact everywhere except the three
        # one-sided closure nodes at each end and the block junction (x'''' jumps by 24 a1)
        self.assertLess(float(np.max(rel[j_hi + 3 : x.size - 3])), 1.0e-12)
        self.assertLess(float(np.max(rel[3 : j_lo - 2])), 1.0e-12)
        self.assertLess(float(np.max(rel[j_lo + 3 : j_hi - 2])), 1.0e-13)
        # block junction: x'''' jumps by 24 a1 (= 11 here) -> DRP7 error O(a1 dx^4), measured 3.6e-5
        self.assertGreater(float(np.max(rel[j_hi - 3 : j_hi + 3])), 1.0e-9)
        self.assertLess(float(np.max(rel[j_hi - 3 : j_hi + 3])), 1.0e-4)
        self.assertLess(float(np.max(rel)), 1.0e-2)  # the closure nodes (metric ratio up to ~8 there)
        # thesis-text k2 with the tangent PML: C1 junction error O(x'' dx^2) at the outer physical node
        x_g, m_g, ig = _build("geometric")
        _, xi_x_g, _ = transform_coordinate_2d(x_g, x_g, DX)
        rel_g = np.abs((1.0 / xi_x_g) / m_g - 1.0)
        self.assertLess(float(np.max(rel_g[j_hi + 3 : x.size - NPML - 3])), 1.0e-12)
        self.assertLess(float(np.max(rel_g[j_hi - 3 : j_hi + 3])), 5.0e-4)  # C2 junction: O(a2 dx^3)
        self.assertEqual(int(np.argmax(rel_g)), x.size - NPML - 1)  # the outer physical node (PML junction)
        self.assertGreater(float(np.max(rel_g)), 1.0e-4)

    def test_validation_and_edge_cases(self):
        with self.assertRaises(ValueError):
            build_analytic_stretched_axis(UNI_LO, UNI_HI, DOM_LO, DOM_HI, DX, Q0, NPML, k2_mode="thesis")
        with self.assertRaises(ValueError):
            build_analytic_stretched_axis(UNI_LO, UNI_HI, DOM_LO, DOM_HI, DX, Q0, NPML, pml_spacing="invalid")
        with self.assertRaises(ValueError):
            quartic_stretch_coefficients(1.0, 0.0, 1.0, 2.0)
        with self.assertRaises(ValueError):
            revised_end_slope(1.0, 0.0)
        # a block touching the domain boundary on one side: no stretched segment there (all PML rules)
        for pml_spacing in ("polynomial", "tangent", "chord"):
            x, dxdxi, info = build_analytic_stretched_axis(-1.0, 1.0, -1.0, 3.0, DX, Q0, 4, pml_spacing=pml_spacing)
            self.assertEqual(info.n_stretch_lo, 0)
            self.assertEqual((info.k2_lo, info.a1_lo, info.a2_lo, info.xi0_lo), (1.0, 0.0, 0.0, 0.0))
            self.assertEqual((info.k2_geometric_lo, info.k2_revised_lo), (1.0, 1.0))
            self.assertEqual((info.pml_spacing_lo, info.pml_d2x_jump_lo, info.d2x_at_xi0_lo), (DX, 0.0, 0.0))
            self.assertTrue(np.all(dxdxi[: 4 + 21] == 1.0))
            self.assertTrue(np.all(np.diff(x) > 0.0))
        # npml = 0 (the thesis Fig. 28 geometry: block l_ref (1 + 2 uniform_grid_ratio) = 3) and snap="symmetric"
        x0, m0, i0 = build_analytic_stretched_axis(-1.5, 1.5, -5.0, 5.0, 0.0166, 1.01, 0, snap="symmetric")
        self.assertEqual((i0.npml, x0.size, i0.n_uniform_cells, i0.n_stretch_hi), (0, 410, 181, 114))
        self.assertAlmostEqual(i0.block_hi, -i0.block_lo, places=15)
        self.assertEqual((i0.pml_spacing_lo, i0.pml_spacing_hi), (0.0, 0.0))
        self.assertEqual(m0[-1], i0.k2_hi)
        self.assertAlmostEqual(i0.k2_hi, 4.4744, places=3)
        self.assertAlmostEqual(i0.k2_geometric_hi, 3.1091, places=3)
        # analytic_mesh_2d validation
        x, dxdxi, _ = _build("revised")
        with self.assertRaises(ValueError):
            analytic_mesh_2d(x, dxdxi[:-1], x, dxdxi)
        with self.assertRaises(ValueError):
            analytic_mesh_2d(x[::-1], dxdxi, x, dxdxi)
        bad = dxdxi.copy()
        bad[3] = 0.0
        with self.assertRaises(ValueError):
            analytic_mesh_2d(x, bad, x, dxdxi)

    def test_thesis_dnc_mesh_metric_guard_and_k2_crossover(self):
        """Thesis Table 9-11 meshes: domain [-100, 100], q0 1.008, npml 60, block [-2, 2]."""

        # dx 0.01: the thesis-text k2 drives the quartic slope to 0.62 (cells finer than dx) -> rejected;
        # the revised k2 keeps the metric >= 1 and is here the SMALLER, smoother end slope (k2 ~ 69 vs 79)
        with self.assertRaises(ValueError) as cm:
            build_analytic_stretched_axis(-2.0, 2.0, -100.0, 100.0, 0.01, 1.008, 60, k2_mode="geometric")
        msg = str(cm.exception)
        self.assertIn("finer than the computational spacing", msg)
        self.assertIn("k2_mode='revised'", msg)
        x_g, m_g, ig = build_analytic_stretched_axis(-2.0, 2.0, -100.0, 100.0, 0.01, 1.008, 60,
                                                     k2_mode="geometric", min_metric=None)
        self.assertLess(ig.metric_min, 0.63)
        self.assertGreater(ig.metric_min, 0.61)
        self.assertLess(ig.a2_hi, 0.0)
        self.assertTrue(np.all(np.diff(x_g) > 0.0))
        x_f, m_f, fi = build_analytic_stretched_axis(-2.0, 2.0, -100.0, 100.0, 0.01, 1.008, 60)
        self.assertEqual(fi.metric_min, 1.0)
        self.assertTrue(np.all(np.diff(m_f[x_f.size // 2 :]) >= 0.0))  # slope monotone away from the block
        self.assertEqual((fi.n_stretch_hi, x_f.size), (549, 1619))
        self.assertLess(fi.k2_hi, fi.k2_geometric_hi)
        self.assertAlmostEqual(fi.k2_hi, 68.98, places=1)
        self.assertAlmostEqual(fi.k2_geometric_hi, 79.40, places=1)
        self.assertLess(fi.d2x_at_xi0_hi, 12.0 * ig.a1_hi * ig.xi0_hi**2 + 6.0 * ig.a2_hi * ig.xi0_hi)
        # dx 0.017: metric 0.988 (rejected); dx 0.04: both modes valid, revised end steeper (22.9 vs 20.5)
        with self.assertRaises(ValueError):
            build_analytic_stretched_axis(-2.0, 2.0, -100.0, 100.0, 0.017, 1.008, 60, k2_mode="geometric")
        _, _, i17 = build_analytic_stretched_axis(-2.0, 2.0, -100.0, 100.0, 0.017, 1.008, 60,
                                                  k2_mode="geometric", min_metric=None)
        self.assertAlmostEqual(i17.metric_min, 0.988, places=2)
        for mode in MODES:
            _, _, i4 = build_analytic_stretched_axis(-2.0, 2.0, -100.0, 100.0, 0.04, 1.008, 60, k2_mode=mode)
            self.assertAlmostEqual(i4.metric_min, 1.0, places=12)
        self.assertGreater(i4.k2_revised_hi, i4.k2_geometric_hi)
        # the crossover of the two estimates sits near k2_geometric ~ 36 (q0 -> 1 limit: 4 (k-1)/ln k - 3 = k)
        k = 36.3
        self.assertLess(abs(4.0 * (k - 1.0) / np.log(k) - 3.0 - k), 0.1)
        # a lower min_metric bound is honoured
        _, _, iw = build_analytic_stretched_axis(-2.0, 2.0, -100.0, 100.0, 0.01, 1.008, 60,
                                                 k2_mode="geometric", min_metric=0.6)
        self.assertEqual(iw.metric_min, ig.metric_min)


class AnalyticMesh2DTests(unittest.TestCase):
    def test_metric_shapes_and_orientation(self):
        x, dxdxi, _ = _build("revised")
        y, dydeta, _ = build_analytic_stretched_axis(-0.5, 0.5, -2.0, 2.5, DX, 1.08, NPML)
        mesh = analytic_mesh_2d(x, dxdxi, y, dydeta)
        self.assertIsInstance(mesh, Mesh2D)
        self.assertEqual(mesh.shape, (y.size, x.size))
        self.assertEqual(mesh.jacobian.shape, (y.size, x.size))
        self.assertEqual(mesh.xi_x.shape, x.shape)
        self.assertEqual(mesh.eta_y.shape, y.shape)
        self.assertTrue(np.array_equal(mesh.jacobian, np.outer(dydeta, dxdxi)))
        self.assertTrue(np.array_equal(mesh.xi_x, 1.0 / dxdxi))
        self.assertTrue(np.array_equal(mesh.eta_y, 1.0 / dydeta))
        j, i = 5, 50
        self.assertEqual(mesh.jacobian[j, i], dydeta[j] * dxdxi[i])
        self.assertTrue(np.array_equal(mesh.delta_x, np.gradient(x)))
        self.assertTrue(np.array_equal(mesh.delta_y, np.gradient(y)))
        # the same nodes through the DRP7 route differ only at the closures / block junctions (the y axis
        # with q0 1.08 has the larger x'''' jump: measured 1.5e-4 away from the closure rows)
        drp = block_stretched_mesh_2d(x, y, DX)
        self.assertEqual(drp.shape, mesh.shape)
        inner = (slice(3, y.size - 3), slice(3, x.size - 3))
        self.assertLess(float(np.max(np.abs(drp.jacobian[inner] / mesh.jacobian[inner] - 1.0))), 1.0e-3)


def _solver_config(nx: int, ny: int, **overrides) -> CaseConfig2D:
    base = dict(
        nx=nx, ny=ny, npml=NPML, delta_override=DX, mesh_mode="uniform", mach=0.3, cfl=0.5,
        ib_flag=0, source_flag=0, perturbation_flag=0, total_steps=5, save_every=5,
        filter_enabled=True, filter_interval=1, filter_stencil_flag=2, filter_sigma=0.2,
        filter_start_time=1.0e9, coupled_flag=1,
    )
    base.update(overrides)
    return CaseConfig2D(**base)


def _run(mesh: Mesh2D, steps: int, **overrides):
    config = _solver_config(mesh.shape[1], mesh.shape[0], total_steps=steps, save_every=steps, **overrides)
    solver = Solver2D.initialize(config, mesh=mesh)
    solver.run(steps)
    return solver, config


def _uniform_stream_residual(mesh: Mesh2D, steps: int = 5, **overrides) -> dict[str, float]:
    solver, config = _run(mesh, steps, **overrides)
    s = solver.state
    return {
        "u": float(np.max(np.abs(s.u - config.mach))),
        "v": float(np.max(np.abs(s.v))),
        "p": float(np.max(np.abs(s.p - config.p_inlet))),
        "rho": float(np.max(np.abs(s.rho - 1.0))),
        "cl": float(solver.cl),
        "cd": float(solver.cd),
    }


def _pulse(mesh: Mesh2D, steps: int = 40) -> np.ndarray:
    solver, config = _run(
        mesh, steps, mach=0.0, source_flag=1, source_amplitude=1.0e-3, source_width=0.3, source_x=0.2,
        source_y=0.0, filter_interval=2,
    )
    return np.asarray(solver.state.p) - config.p_inlet


class SolverOnAnalyticMeshTests(unittest.TestCase):
    def test_pulse_propagation_matches_the_drp7_metric_of_the_same_nodes(self):
        """The analytic Jacobian is physically right: a pulse propagated with it equals the DRP7-metric result.

        Asymmetric revised-k2 mesh (65 x 62 nodes, N 18/14 and 14/15, k2 2.9-3.6), Ma 0, Gaussian
        pressure pulse at (0.2, 0), 40 steps (t = 2, the front has crossed the stretched zones):
        measured max|p_analytic - p_drp7| / max|p'| 1.9e-5 (2.2e-5 at t = 1, 1.8e-5 at t = 3), while a
        reversed metric gives 0.73 and a constant (mean) metric 1.9 - the uniform-stream smoke below
        cannot tell these apart, this test can.
        """

        (x, mx, ix), (y, my, iy) = _asymmetric_axes()
        self.assertNotEqual(ix.n_stretch_lo, ix.n_stretch_hi)
        self.assertNotEqual(iy.n_stretch_lo, iy.n_stretch_hi)
        p_an = _pulse(analytic_mesh_2d(x, mx, y, my))
        p_drp = _pulse(block_stretched_mesh_2d(x, y, DX))
        amp = float(np.max(np.abs(p_an)))
        self.assertGreater(amp, 1.0e-4)
        self.assertFalse(np.isnan(p_an).any())
        self.assertLess(float(np.max(np.abs(p_an - p_drp))) / amp, 1.0e-4)
        p_rev = _pulse(analytic_mesh_2d(x, mx[::-1].copy(), y, my[::-1].copy()))
        p_cst = _pulse(analytic_mesh_2d(x, np.full_like(mx, mx.mean()), y, np.full_like(my, my.mean())))
        self.assertGreater(float(np.max(np.abs(p_rev - p_drp))) / amp, 0.1)
        self.assertGreater(float(np.max(np.abs(p_cst - p_drp))) / amp, 0.1)

    def test_uniform_stream_smoke_is_metric_insensitive(self):
        """Plumbing/NaN smoke only: a uniform stream is preserved to round-off for ANY positive metric.

        The flux derivatives vanish identically for constant F/G, so this cannot validate the Jacobian
        (the garbage metric passes equally) - see the pulse test for that.
        """

        x, dxdxi, _ = _build("revised")
        rng = np.random.default_rng(7)
        garbage = dxdxi * rng.uniform(0.5, 2.0, size=dxdxi.size)
        for label, mesh in (("analytic", analytic_mesh_2d(x, dxdxi, x, dxdxi)),
                            ("garbage metric", analytic_mesh_2d(x, garbage, x, garbage))):
            res = _uniform_stream_residual(mesh, steps=5)
            for key in ("u", "v", "p", "rho"):
                with self.subTest(mesh=label, key=key):
                    self.assertLess(res[key], 1.0e-12)
            self.assertEqual((res["cl"], res["cd"]), (0.0, 0.0))

    def test_jq_filter_form_residuals_by_k2_mode_and_pml_rule(self):
        """filter_metric_consistent=False filters J*Q: every metric kink is a weak spurious source.

        Measured max|p - p_inf| after 5 steps on the symmetric fixture (Ma 0.3, CFL 0.5, sigma 0.2 every
        step): geometric nodes + DRP7 metric 1.30e-3; revised k2 + polynomial PML (default) 3.4e-5
        (DRP7 metric of the same nodes 1.9e-5); revised k2 + tangent PML 9.7e-3 (x''(xi0) = 4.0 at a C1
        junction); thesis-text k2 + tangent PML 5.9e-4, + chord 1.35e-3. Over ten configurations
        (q0 1.01-1.05, dx 0.04-0.1, symmetric/asymmetric, npml 8-24, 5-60 steps) the default axis stays
        25-570x below the geometric mesh, the revised k2 with a constant PML 5-10x ABOVE it and the
        thesis-text k2 at 0.3-1.7x of it (fixture dependent: no robust gain). The asymmetric fixture
        (dx 0.1) is checked as a second configuration.
        """

        x_geo, _ = build_block_stretched_axis(UNI_LO, UNI_HI, DOM_LO, DOM_HI, DX, Q0, NPML)
        res_geo = _uniform_stream_residual(block_stretched_mesh_2d(x_geo, x_geo, DX), filter_metric_consistent=False)
        x_f, m_f, _ = _build("revised")
        res_f = _uniform_stream_residual(analytic_mesh_2d(x_f, m_f, x_f, m_f), filter_metric_consistent=False)
        res_f_drp = _uniform_stream_residual(block_stretched_mesh_2d(x_f, x_f, DX), filter_metric_consistent=False)
        x_ft, m_ft, _ = _build("revised", pml_spacing="tangent")
        res_ft = _uniform_stream_residual(analytic_mesh_2d(x_ft, m_ft, x_ft, m_ft), filter_metric_consistent=False)
        x_g, m_g, _ = _build("geometric")
        res_g = _uniform_stream_residual(analytic_mesh_2d(x_g, m_g, x_g, m_g), filter_metric_consistent=False)
        self.assertGreater(res_geo["p"], 1.0e-3)
        self.assertLess(res_geo["p"], 2.0e-3)
        for key in ("u", "v", "p", "rho"):
            with self.subTest(key=key):
                self.assertGreater(res_geo[key], 1.0e-6)
                self.assertLess(res_f[key], 0.1 * res_geo[key])
                self.assertLess(res_f_drp[key], 0.1 * res_geo[key])
                self.assertGreater(res_ft[key], res_geo[key])
        self.assertLess(res_f["p"], 1.0e-4)
        self.assertGreater(res_f["p"], 1.0e-6)
        self.assertGreater(res_ft["p"], 5.0e-3)
        # thesis-text k2 + tangent PML: smaller than the geometric mesh on THIS fixture, not in general
        self.assertLess(res_g["p"], res_geo["p"])
        self.assertGreater(res_g["p"], 0.3 * res_geo["p"])
        # second configuration: the asymmetric fixture
        (xa, mxa, _), (ya, mya, _) = _asymmetric_axes()
        xga, _ = build_block_stretched_axis(-0.6, 1.0, -3.5, 3.0, DX, 1.05, NPML)
        yga, _ = build_block_stretched_axis(-0.8, 0.8, -3.0, 3.2, DX, 1.06, NPML)
        res_geo_a = _uniform_stream_residual(block_stretched_mesh_2d(xga, yga, DX), filter_metric_consistent=False)
        res_f_a = _uniform_stream_residual(analytic_mesh_2d(xa, mxa, ya, mya), filter_metric_consistent=False)
        self.assertGreater(res_geo_a["p"], 1.0e-4)
        self.assertLess(res_f_a["p"], 0.1 * res_geo_a["p"])


if __name__ == "__main__":
    unittest.main()
