"""Same-operator CUDA exact-density projection against the CPU reference."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pycartcaas.core3d.ib_gpu_exact import TorchExactIBProjector
from pycartcaas.core3d.ib import ImmersedBoundary3D, build_delta_operators
from pycartcaas.geometry3d import generate_surface
from pycartcaas.core3d.state import primitive

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "Optional CUDA backend unavailable")
class ExactCUDAProjectionTests(unittest.TestCase):
    device = "cuda:5" if torch is not None and torch.cuda.is_available() and torch.cuda.device_count() > 5 else "cuda:0"

    def _state(self, axes):
        z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
        rho = 1. + .12 * np.sin(x) + .08 * np.cos(y + .4 * z)
        velocity = np.stack((.06 + .02 * np.cos(x), -.01 + .015 * np.sin(y), .02 * np.cos(z)))
        pressure = 1 / 1.4 + .005 * np.cos(x - z)
        q = np.concatenate((rho[None], rho[None] * velocity,
                            (pressure / .4 + .5 * rho * np.sum(velocity ** 2, axis=0))[None]))
        return q

    def _parity(self, ns_flag, gram_backend="auto", periodic=False):
        if periodic:
            axis = (np.arange(16) + .5) * .2
            axes = (axis, axis, axis)
            mesh = generate_surface({"type": "sphere", "radius": .25, "center": [.12, 1.6, 1.6],
                                     "mesher": "fibonacci"}, .18)
            kwargs = dict(periodic_axes=("x",), translation_velocity=(.01, .002, -.003),
                          rotation_center=(.12, 1.6, 1.6))
        else:
            axis = -1.6 + (np.arange(16) + .5) * .2
            axes = (axis, axis, axis)
            mesh = generate_surface({"type": "sphere", "radius": .5, "mesher": "fibonacci"}, .3)
            kwargs = dict(omega=(.02, .03, .07), translation_velocity=(.01, -.02, .005),
                          rotation_center=(.03, -.02, .01))
        cpu = ImmersedBoundary3D(mesh, axes, ns_flag=ns_flag, density_mode="exact", distribution_flag=3,
                                 tolerance=1e-10, **kwargs)
        physical_time, dt = .37, .02
        cpu._update_operators(physical_time)
        projector = TorchExactIBProjector(cpu.operators, cpu.normals, ns_flag, self.device,
                        tolerance=1e-10, points=cpu.points, gram_backend=gram_backend)
        initial = self._state(axes)
        expected = initial.copy()
        cpu_diag = cpu.apply(expected, dt, physical_time)
        q = torch.tensor(initial, dtype=torch.float64, device=self.device)
        center = cpu.rotation_center + cpu.translation_velocity * physical_time
        diagnostic, point_force = projector.apply(q, dt, cpu.wall_velocity, center)
        actual = q.cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=3e-11)
        np.testing.assert_allclose(point_force, cpu.last_point_force, rtol=3e-9, atol=3e-11)
        for key in ("force", "torque", "work_rate", "surface_work_rate", "projection_dissipation_rate",
                    "momentum_trace_wall_error", "force_balance_error", "torque_balance_error"):
            np.testing.assert_allclose(diagnostic[key], cpu_diag[key], rtol=3e-8, atol=3e-11)
        self.assertLess(diagnostic["wall_error_max"], 1e-10)
        self.assertLess(diagnostic["linear_relative_residual"], 1e-10)
        self.assertLess(diagnostic["exact_energy_identity_error"], 1e-12)
        np.testing.assert_allclose(primitive(actual)[2], primitive(initial)[2], atol=3e-15)
        delta = (actual - initial).reshape(5, -1)
        force = -delta[1:4].sum(axis=1) * cpu.operators.cell_volume / dt
        work = delta[4].sum() * cpu.operators.cell_volume / dt
        np.testing.assert_allclose(force, diagnostic["force"], atol=2e-13)
        self.assertAlmostEqual(work, diagnostic["work_rate"], delta=1e-12)
        self.assertEqual(projector.factorizations, 1)
        self.assertEqual(projector.apply_count, 1)
        self.assertEqual(q.dtype, torch.float64)
        return projector, initial, cpu

    def test_variable_density_ns_moving_wall(self):
        self._parity(1)

    def test_variable_density_euler_normal_constraint(self):
        self._parity(0)

    def test_dense_rhs_assembly_is_the_same_operator(self):
        projector, _, _ = self._parity(1, gram_backend="dense_rhs")
        self.assertEqual(projector.gram_backend, "dense_rhs")

    def test_cached_geometry_refactors_when_density_changes(self):
        projector, initial, cpu = self._parity(1)
        rho, velocity, pressure = primitive(initial)
        z, y, x = np.meshgrid(cpu.axes[2], cpu.axes[1], cpu.axes[0], indexing="ij")
        new_rho = rho * (1 + .1 * np.cos(2 * x - y + z))
        second = np.concatenate((new_rho[None], new_rho[None] * velocity,
                    (pressure / .4 + .5 * new_rho * np.sum(velocity ** 2, axis=0))[None]))
        expected = second.copy()
        cpu.apply(expected, .02, .37)
        q = torch.tensor(second, dtype=torch.float64, device=self.device)
        center = cpu.rotation_center + .37 * cpu.translation_velocity
        diagnostic, _ = projector.apply(q, .02, cpu.wall_velocity, center)
        np.testing.assert_allclose(q.cpu().numpy(), expected, rtol=2e-10, atol=3e-11)
        self.assertEqual(projector.factorizations, 2)
        self.assertEqual(projector.apply_count, 2)
        self.assertLess(diagnostic["velocity_trace_wall_error"], 1e-10)

    def test_periodic_wrapped_active_indices_and_torque(self):
        self._parity(1, periodic=True)

    def test_invalid_state_and_dense_cost_guard(self):
        projector, initial, cpu = self._parity(1)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            projector.apply(torch.tensor(initial), .02, cpu.wall_velocity, cpu.rotation_center)
        with self.assertRaisesRegex(ValueError, "max_dense_bytes"):
            TorchExactIBProjector(cpu.operators, cpu.normals, 1, self.device, max_dense_bytes=1)
        q = torch.tensor(initial, dtype=torch.float64, device=self.device)
        index = int(cpu.operators.active_indices[0])
        q.reshape(5, -1)[0, index] = -1
        with self.assertRaises(FloatingPointError):
            projector.apply(q, .02, cpu.wall_velocity, cpu.rotation_center)

    def test_singular_inconsistent_constraint_fails_without_mutation(self):
        axis = -1.6 + (np.arange(16) + .5) * .2
        points = np.array([[.1, .2, .3], [.1, .2, .3]])
        operators = build_delta_operators(points, (axis, axis, axis), np.ones(2), distribution_flag=3)
        normals = np.array([[0., 0., 1.], [0., 0., 1.]])
        projector = TorchExactIBProjector(operators, normals, 1, self.device, points=points)
        initial = self._state((axis, axis, axis))
        q = torch.tensor(initial, dtype=torch.float64, device=self.device)
        with self.assertRaises(RuntimeError):
            projector.apply(q, .02, np.array([[.02, 0., 0.], [-.01, 0., 0.]]), np.zeros(3))
        np.testing.assert_array_equal(q.cpu().numpy(), initial)


if __name__ == "__main__":
    unittest.main()
