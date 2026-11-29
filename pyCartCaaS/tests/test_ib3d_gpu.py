"""Exact-operator Torch influence solves on CPU and optional CUDA."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pycartcaas.core3d.ib_gpu import TorchInfluenceSolve

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional Torch package unavailable")
class TorchInfluenceTests(unittest.TestCase):
    def _check(self, device):
        rng = np.random.default_rng(187)
        operator = sparse.random(48, 110, density=.15, random_state=187, data_rvs=rng.standard_normal)
        matrix = (operator @ operator.T + sparse.eye(48) * .1).tocsc()
        solver = TorchInfluenceSolve(matrix, device=device, tolerance=1e-11)
        cpu = splu(matrix)
        for columns in (None, 3):
            rhs = rng.normal(size=48 if columns is None else (48, columns))
            if columns:
                rhs[:, 1] *= 1e-15
                rhs[:, 2] = 0
            original = rhs.copy()
            solution, residual, corrections = solver.solve(rhs)
            self.assertLess(residual, 1e-11)
            self.assertEqual(solution.dtype, np.float64)
            self.assertEqual(solution.shape, rhs.shape)
            np.testing.assert_allclose(solution, cpu.solve(rhs), rtol=1e-10, atol=1e-12)
            np.testing.assert_array_equal(rhs, original)
            self.assertGreaterEqual(corrections, 0)
            self.assertLess(max(solver.last_column_residuals), 1e-11)
        zero, relative, count = solver.solve(np.zeros((48, 3)))
        np.testing.assert_array_equal(zero, 0)
        self.assertEqual((relative, count), (0., 0))
        self.assertEqual(solver.solve_count, 3)

    def test_cpu_vector_and_three_rhs(self):
        self._check("cpu")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_vector_and_three_rhs(self):
        self._check("cuda:0")

    def test_singular_matrix_fails_without_regularization(self):
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.assertRaisesRegex(RuntimeError, "Singular"):
                TorchInfluenceSolve(np.ones((8, 8)), device=device)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_boundary_hook_reuses_factor_and_matches_corrected_field(self):
        from pycartcaas.geometry3d import generate_surface
        from pycartcaas.core3d.ib import ImmersedBoundary3D
        mesh = generate_surface({"type": "sphere", "radius": .5}, .3)
        axis = -1.6 + (np.arange(16) + .5) * .2
        axes = (axis, axis, axis)
        cpu = ImmersedBoundary3D(mesh, axes, ns_flag=1, linear_solver="direct")
        gpu = ImmersedBoundary3D(mesh, axes, ns_flag=1, linear_solver="torch")
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
        initial = np.zeros((5, 16, 16, 16))
        initial[0] = 1.
        initial[1] = .05 + .01 * np.sin(np.pi * x)
        initial[2] = -.02 + .005 * y
        initial[3] = .01
        initial[4] = 1 / (1.4 * .4) + .5 * np.sum(initial[1:4] ** 2, axis=0)
        expected = initial.copy()
        cpu_diag = cpu.apply(expected, .02, 0.)
        actual = torch.tensor(initial, dtype=torch.float64, device="cuda:0")
        gpu_diag = gpu.apply(actual, .02, 0.)
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(gpu_diag["force"], cpu_diag["force"], rtol=1e-10, atol=1e-11)
        self.assertLess(gpu_diag["wall_error_max"], 1e-10)
        self.assertLess(gpu_diag["linear_relative_residual"], 1e-10)
        factor = gpu._torch_solver
        repeated = torch.tensor(initial, dtype=torch.float64, device="cuda:0")
        gpu.apply(repeated, .02, 1.)
        self.assertIs(gpu._torch_solver, factor)
        self.assertEqual(gpu.factorizations, 1)
        self.assertEqual(gpu.operator_builds, 1)

    def test_invalid_operator_and_rhs_are_rejected(self):
        for matrix in (np.ones((2, 3)), np.array([[np.nan]]), np.empty((0, 0)), np.eye(2, dtype=complex)):
            with self.assertRaises(ValueError):
                TorchInfluenceSolve(matrix, device="cpu")
        solver = TorchInfluenceSolve(np.eye(3), device="cpu")
        for rhs in (np.ones(2), np.array([1., np.inf, 0.]), np.ones((3, 0)), np.ones(3, dtype=complex)):
            with self.assertRaises(ValueError):
                solver.solve(rhs)


if __name__ == "__main__":
    unittest.main()
