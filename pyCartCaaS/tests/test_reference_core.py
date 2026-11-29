import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas import BaselineConfig, run_baseline
from pycartcaas.conservative import conservative_to_primitive, primitive_to_conservative
from pycartcaas.halo import fill_periodic_halo
from pycartcaas.lddrk import coefficients
from pycartcaas.mesh import FieldLayout
from pycartcaas.stencil import drp7
from pycartcaas.gpu_path import gpu_port_order


class ReferenceCoreTests(unittest.TestCase):
    def test_drp7_sinusoid_is_accurate_on_interior(self):
        n = 96
        dx = 2.0 * math.pi / n
        x = (np.arange(n) + 0.5) * dx
        f = np.sin(x)
        expected = np.cos(x)

        actual = drp7(f, dx)
        err = np.max(np.abs(actual[6:-6] - expected[6:-6]))
        self.assertLess(err, 1.0e-5)

    def test_lddrk_coefficients_match_expected_stage_count(self):
        alpha5, beta5, c5 = coefficients(5)
        alpha6, beta6, c6 = coefficients(6)

        self.assertEqual(len(alpha5), 5)
        self.assertEqual(len(beta5), 5)
        self.assertEqual(len(c5), 5)
        self.assertEqual(len(alpha6), 6)
        self.assertEqual(len(beta6), 6)
        self.assertEqual(len(c6), 6)

    def test_single_rank_periodic_halo_fill(self):
        layout = FieldLayout(nx=8, ny=1, nz=1, na=2)
        field = np.zeros(layout.shape)
        field[layout.interior] = np.arange(8).reshape(1, 1, 8)

        fill_periodic_halo(field, layout.na, axes=(-1,))

        z = layout.na
        y = layout.na
        self.assertTrue(np.array_equal(field[z, y, :2], np.array([6.0, 7.0])))
        self.assertTrue(np.array_equal(field[z, y, -2:], np.array([0.0, 1.0])))

    def test_primitive_conservative_roundtrip(self):
        rho = np.ones((2, 2, 2)) * 1.2
        u = np.ones_like(rho) * 0.3
        v = np.ones_like(rho) * -0.1
        w = np.ones_like(rho) * 0.05
        p = np.ones_like(rho) * 101325.0

        q = primitive_to_conservative(rho, u, v, w, p)
        primitive = conservative_to_primitive(q["q1"], q["q2"], q["q3"], q["q4"], q["q5"])

        self.assertTrue(np.allclose(primitive["rho"], rho))
        self.assertTrue(np.allclose(primitive["u"], u))
        self.assertTrue(np.allclose(primitive["v"], v))
        self.assertTrue(np.allclose(primitive["w"], w))
        self.assertTrue(np.allclose(primitive["p"], p))


    def test_baseline_runs_on_cpu(self):
        result = run_baseline(BaselineConfig(nx=48, steps=3))

        self.assertEqual(result["nx"], 48.0)
        self.assertEqual(result["steps"], 3.0)
        self.assertLess(result["mass_error"], 1.0e-10)
        self.assertGreater(result["linf"], 0.1)

    def test_gpu_port_order_starts_with_regular_kernels(self):
        order = gpu_port_order()

        self.assertEqual(order[0].name, "DRP7 derivatives")
        self.assertEqual(order[1].name, "LDDRK recurrence")
        self.assertIn("IBM", order[-1].name)


if __name__ == "__main__":
    unittest.main()
