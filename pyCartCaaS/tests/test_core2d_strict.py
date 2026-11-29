import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d import CaseConfig2D, Solver2D, distribution
from pycartcaas.core2d.body_moving import apply_body_moving, initialize_body_motion
from pycartcaas.core2d.ib import IBData, forcing_solver, get_normal_du_dt, models_2d, read_shapes_file, rotate_body
from pycartcaas.core2d.filter import basic_filter, filter_conservative, revise_conservative_variables
from pycartcaas.core2d.lddrk import flux_derivative_with_virtual_boundary
from pycartcaas.core2d.mesh import Mesh2D, get_mesh_size_2d
from pycartcaas.core2d.pml import absorbing_coefficients, pml_source
from pycartcaas.core2d.fluxes import update_conservative_variables
from pycartcaas.core2d.state import State2D
from examples.run_core2d_strict_scattering import paper_initial_pulse_config, run_case


class Solver2DStrictTests(unittest.TestCase):
    def test_distribution_flag_2_matches_hat_center(self):
        point = np.array([0.0, 0.0, 0.0])
        self.assertAlmostEqual(distribution(point, point, 0.5, 0, 2), 4.0)
        self.assertEqual(distribution(point, np.array([1.0, 0.0, 0.0]), 0.5, 0, 2), 0.0)

    def test_read_shapes_file(self):
        text = """1
4
1 0 0
0 1 0
-1 0 0
0 -1 0
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ShapesFile.dat"
            path.write_text(text, encoding="utf-8")
            points, points_per_body = read_shapes_file(path)

        self.assertEqual(points.shape, (4, 3))
        self.assertEqual(points_per_body.tolist(), [4])

    def test_models_2d_rotates_and_computes_normals(self):
        points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        shaped, normals, cell_s, l_ref, r_pml0 = models_2d(
            points,
            np.array([4]),
            aoa_degrees=0.0,
            centre=np.zeros(3),
        )

        self.assertTrue(np.allclose(shaped, points))
        self.assertEqual(normals.shape, points.shape)
        self.assertTrue(np.all(cell_s > 0.0))
        self.assertAlmostEqual(l_ref[0], 2.0)
        self.assertAlmostEqual(r_pml0, 1.0)

    def test_rotate_body_uses_reference_angle_sign(self):
        rotated = rotate_body(np.array([1.0, 0.0, 0.0]), np.zeros(3), 90.0)

        self.assertAlmostEqual(rotated[0], 0.0, places=12)
        self.assertAlmostEqual(rotated[1], -1.0, places=12)

    def test_absorbing_coefficients_are_zero_inside(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        state = State2D.allocate(config)
        sigma_x, sigma_y = absorbing_coefficients(state)
        physical = config.physical_slice

        self.assertGreater(float(np.max(sigma_x[:, : config.npml])), 0.0)
        self.assertGreater(float(np.max(sigma_y[: config.npml, :])), 0.0)
        self.assertEqual(float(np.max(sigma_x[physical])), 0.0)
        self.assertEqual(float(np.max(sigma_y[physical])), 0.0)

    def test_delta_override_wins_all_three_roles(self):
        # Injected-mesh configs state the computational-space spacing
        # directly instead of faking length_x/length_y to steer config.dx/dy.
        config = CaseConfig2D(
            nx=32, ny=28, npml=4, cylinder_points=12,
            delta_override=0.01, cfl=0.5, mach=0.3,
        )
        self.assertEqual(config.delta, 0.01)
        self.assertAlmostEqual(config.dt, 0.5 * 0.01 / 1.3, places=15)

    def test_delta_override_must_be_positive(self):
        with self.assertRaises(ValueError):
            CaseConfig2D(nx=32, ny=28, npml=4, delta_override=0.0)

    def test_uniform_mesh_metrics_are_explicit(self):
        # dx != dy (6/24 vs 4/20): the uniform mesh carries the metrics that
        # make config.delta the computational spacing on BOTH axes
        # (xi_x = delta/dx, eta_y = delta/dy, J = x_xi*y_eta); every operator
        # differentiates with delta = min(dx, dy), so unit metrics would be wrong.
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        mesh = Mesh2D.uniform_cartesian(config)

        self.assertEqual(mesh.shape, (28, 32))
        delta = config.delta
        self.assertTrue(np.allclose(mesh.xi_x, delta / config.dx))
        self.assertTrue(np.allclose(mesh.eta_y, delta / config.dy))
        self.assertTrue(np.allclose(mesh.jacobian, (config.dx / delta) * (config.dy / delta)))

        # dx == dy: exactly unit metrics.
        iso = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12, length_x=6.0, length_y=5.0)
        mesh_iso = Mesh2D.uniform_cartesian(iso)
        self.assertEqual(iso.dx, iso.dy)
        self.assertTrue(np.all(mesh_iso.jacobian == 1.0))
        self.assertTrue(np.all(mesh_iso.xi_x == 1.0))
        self.assertTrue(np.all(mesh_iso.eta_y == 1.0))

    def test_segmented_mesh_size_uniform_q0(self):
        config = CaseConfig2D(
            nx=32,
            ny=28,
            npml=4,
            cylinder_points=12,
            length_x=8.0,
            length_y=8.0,
            q0=((1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
            solid_relative_position=(4.0, 4.0, 0.0),
            l_ref=(1.0, 1.0, 0.0),
            uniform_grid_ratio=(1.0, 1.0, 0.0),
        )
        size = get_mesh_size_2d(config)

        self.assertGreater(size.n1, 0)
        self.assertGreater(size.n2, 0)
        self.assertEqual(size.start_end[2, 0], 1)

    def test_stretched_mesh_can_be_allocated_for_valid_parameters(self):
        config = CaseConfig2D(
            mesh_mode="stretched",
            nx=32,
            ny=28,
            npml=4,
            cylinder_points=12,
            length_x=8.0,
            length_y=8.0,
            q0=((1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
            solid_relative_position=(4.0, 4.0, 0.0),
            l_ref=(1.0, 1.0, 0.0),
            uniform_grid_ratio=(1.0, 1.0, 0.0),
        )
        state = State2D.allocate(config)

        self.assertEqual(state.mesh.shape, state.shape)
        self.assertTrue(np.all(np.isfinite(state.mesh.jacobian)))

    def test_logistic_smoothed_mesh_can_be_allocated(self):
        config = CaseConfig2D(
            mesh_mode="stretched",
            mesh_smoothing_enabled=True,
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
        state = State2D.allocate(config)

        self.assertEqual(state.mesh.shape, state.shape)
        self.assertTrue(np.all(np.isfinite(state.mesh.jacobian)))

    def test_all_smoothed_mesh_basis_can_be_allocated(self):
        def make(basis):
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

        for basis in (1, 2, 3):
            with self.subTest(basis=basis):
                state = State2D.allocate(make(basis))
                self.assertTrue(np.all(np.isfinite(state.mesh.jacobian)))
                self.assertTrue(np.all(np.diff(np.asarray(state.mesh.x)) > 0.0))
                self.assertTrue(np.all(np.diff(np.asarray(state.mesh.y)) > 0.0))
        # Basis 4 (exp-weighted cubic) folds the axis on this long, weakly
        # stretched fixture (min spacing -0.80, which a finiteness check alone
        # would accept); the monotonicity guard must reject it instead of
        # handing a negative Jacobian to the solver.
        with self.subTest(basis=4):
            with self.assertRaises(ValueError):
                State2D.allocate(make(4))

    def test_stretched_ib_effect_range_uses_computational_index(self):
        config = CaseConfig2D(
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
        )
        state = State2D.allocate(config)
        ib = __import__("pycartcaas.core2d.ib", fromlist=["build_cylinder_ib"]).build_cylinder_ib(config, state)

        ix_center = ib.effect_range[0, 0] + config.na - 1
        iy_center = ib.effect_range[0, 2] + config.na - 1
        self.assertLess(abs(state.mesh_x[ix_center] - ib.points[0, 0]), 2.0 * config.delta)
        self.assertLess(abs(state.mesh_y[iy_center] - ib.points[0, 1]), 2.0 * config.delta)

    def test_pml_source_populates_s_and_sau(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        state = State2D.allocate(config)
        update_conservative_variables(state)
        state.au["au11"][:, : config.npml] = 1.0
        sigma_x, sigma_y = absorbing_coefficients(state)
        pml_source(state, sigma_x, sigma_y)

        self.assertGreater(float(np.max(np.abs(state.s["q1"]))), 0.0)
        self.assertGreater(float(np.max(np.abs(state.sau["sau11"]))), 0.0)

    def test_pml_beta_reference_uses_jacobi_on_stretched_metrics(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12, mach=0.2)
        state = State2D.allocate(config)
        jacobian = np.ones(state.shape) * 2.0
        xi_x = np.ones(config.nx) * 3.0
        state.mesh = Mesh2D.from_arrays(
            x=state.mesh_x,
            y=state.mesh_y,
            jacobian=jacobian,
            xi_x=xi_x,
            eta_y=np.ones(config.ny),
        )
        p_ref = config.p_inlet
        rho_ref = config.rho_inlet
        e_ref = p_ref / (config.gamma - 1.0) + 0.5 * rho_ref * config.mach**2
        references = {
            "q1": rho_ref * config.mach,
            "q2": rho_ref * config.mach**2 + p_ref,
            "q3": 0.0,
            "q4": 0.0,
            "q5": config.mach * (e_ref + p_ref),
        }
        for name, reference in references.items():
            state.f[name][:] = xi_x.reshape(1, -1) * jacobian * reference
        sigma_x = np.zeros(state.shape)
        sigma_y = np.zeros(state.shape)
        sigma_x[:, : config.npml] = 1.0

        pml_source(state, sigma_x, sigma_y)

        for name in ("q1", "q2", "q5"):
            self.assertLess(float(np.max(np.abs(state.s[name]))), 1.0e-12)

    def test_qfgh_respects_jacobi_metric(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        state = State2D.allocate(config)
        state.mesh = Mesh2D.from_arrays(
            x=state.mesh_x,
            y=state.mesh_y,
            jacobian=np.ones(state.shape) * 2.0,
            xi_x=np.ones(config.nx),
            eta_y=np.ones(config.ny),
        )
        update_conservative_variables(state)

        self.assertTrue(np.allclose(state.q["q1"], 2.0 * state.rho))
        self.assertTrue(np.allclose(state.p, config.p_inlet))

    def test_basic_filter_leaves_constant_line_nearly_unchanged(self):
        line = np.ones(32)
        filtered = basic_filter(line, stencil_flag=2)

        self.assertTrue(np.allclose(filtered[4:-4], 0.0, atol=1.0e-12))

    def test_filter_conservative_reduces_checkerboard_energy(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        state = State2D.allocate(config)
        update_conservative_variables(state)
        checker = ((np.indices(state.shape).sum(axis=0) % 2) * 2 - 1) * 1.0e-5
        state.q["q5"] += checker
        before = float(np.linalg.norm(state.q["q5"] - np.mean(state.q["q5"])))
        filter_conservative(state, time=0.0, axis=0)
        filter_conservative(state, time=0.0, axis=1)
        after = float(np.linalg.norm(state.q["q5"] - np.mean(state.q["q5"])))

        self.assertLess(after, before)

    def test_revise_conservative_variables_rebuilds_q_from_primitive(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        state = State2D.allocate(config)
        state.u += 0.01
        revise_conservative_variables(state)

        self.assertTrue(np.allclose(state.q["q2"], state.mesh.jacobian * state.rho * state.u))

    def test_euler_ib_uses_no_penetration_normal_force(self):
        config = CaseConfig2D(nx=32, ny=28, npml=4, cylinder_points=12)
        state = State2D.allocate(config)
        state.u[:] = 1.0
        state.v[:] = 0.0
        ib = IBData(
            points=np.array([[0.0, 0.0, 0.0]]),
            normals=np.array([[0.0, 1.0, 0.0]]),
            cell_s=np.array([1.0]),
            effect_range=np.array([[config.npml, config.npml + 2 * config.na - 1, config.npml, config.npml + 2 * config.na - 1, 0, 0]]),
            matrix=np.eye(1),
            surf_uvw=np.zeros((1, 3)),
            points_per_body=np.array([1]),
        )

        self.assertAlmostEqual(float(get_normal_du_dt(ib, state)[0]), 0.0, places=12)
        u_before = state.u.copy()
        v_before = state.v.copy()
        forcing_solver(ib, state)

        self.assertTrue(np.allclose(state.u, u_before))
        self.assertTrue(np.allclose(state.v, v_before))

    def test_coupled_filter_flag_runs_inside_lddrk(self):
        config = CaseConfig2D(
            nx=32,
            ny=28,
            npml=4,
            total_steps=1,
            cylinder_points=12,
            source_amplitude=1.0e-5,
            coupled_filter_enabled=True,
            filter_sigma=0.05,
        )
        solver = Solver2D.initialize(config)
        diagnostics = solver.run(steps=1)

        self.assertEqual(diagnostics["has_nan"], 0.0)

    def test_virtual_flux_derivative_preserves_shape(self):
        field = np.ones((12, 16)) * 2.0
        derivative = flux_derivative_with_virtual_boundary(field, 0.1, axis=-1, reference_value=2.0, na=4)

        self.assertEqual(derivative.shape, field.shape)
        self.assertLess(float(np.max(np.abs(derivative))), 1.0e-10)

    def test_strict_solver_smoke(self):
        config = CaseConfig2D(
            nx=32,
            ny=28,
            npml=4,
            total_steps=2,
            save_every=1,
            cylinder_points=12,
            source_amplitude=1.0e-4,
        )
        solver = Solver2D.initialize(config)
        diagnostics = solver.run(steps=2)

        self.assertEqual(diagnostics["iteration"], 2.0)
        self.assertEqual(diagnostics["has_nan"], 0.0)
        self.assertGreater(diagnostics["mass"], 0.0)

    def test_source_flag_1_initializes_pressure_pulse(self):
        config = CaseConfig2D(
            nx=32,
            ny=28,
            npml=4,
            total_steps=1,
            save_every=1,
            cylinder_points=12,
            source_flag=1,
            source_amplitude=1.0e-4,
        )
        solver = Solver2D.initialize(config)

        self.assertGreater(float(np.max(np.abs(solver.state.p - config.p_inlet))), 0.0)
        self.assertTrue(np.allclose(solver.state.rho, config.rho_inlet))

    def test_source_flag_2_enters_continuity_source(self):
        config = CaseConfig2D(
            nx=32,
            ny=28,
            npml=4,
            total_steps=1,
            save_every=1,
            cylinder_points=12,
            source_flag=2,
            source_amplitude=1.0e-4,
        )
        solver = Solver2D.initialize(config)

        self.assertTrue(np.allclose(solver.state.p, config.p_inlet))
        self.assertTrue(np.allclose(solver.state.rho, config.rho_inlet))
        solver.step()
        self.assertGreater(float(np.max(np.abs(solver.state.rho - config.rho_inlet))), 0.0)

    def test_perturbation_flag_injects_once(self):
        config = CaseConfig2D(
            nx=32,
            ny=28,
            npml=4,
            total_steps=2,
            save_every=1,
            cylinder_points=12,
            source_flag=0,
            perturbation_flag=1,
            total_time=0.01,
            source_amplitude=1.0e-5,
        )
        solver = Solver2D.initialize(config)
        before = solver.state.p.copy()
        solver.step()
        after = solver.state.p

        self.assertGreater(float(np.max(np.abs(after - before))), 0.0)

    def test_strict_solver_accepts_shape_file_geometry(self):
        text = """1
4
0.2 0.0 0.0
0.0 0.2 0.0
-0.2 0.0 0.0
0.0 -0.2 0.0
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ShapesFile.dat"
            path.write_text(text, encoding="utf-8")
            config = CaseConfig2D(
                nx=32,
                ny=28,
                npml=4,
                total_steps=1,
                save_every=1,
                shape_file=str(path),
            )
            solver = Solver2D.initialize(config)
            diagnostics = solver.run(steps=1)

        self.assertEqual(solver.ib.points.shape[0], 4)
        self.assertEqual(diagnostics["has_nan"], 0.0)

    def test_body_moving_forced_oscillation_updates_shape_and_surface_velocity(self):
        config = CaseConfig2D(
            body_moving_flag=1,
            aratio=0.1,
            fratio=1.0,
            f0=1.0,
            body_start_time=0.0,
            cylinder_points=12,
        )
        state = State2D.allocate(config)
        ib = __import__("pycartcaas.core2d.ib", fromlist=["build_cylinder_ib"]).build_cylinder_ib(config, state)
        motion = initialize_body_motion(ib)
        initial_y = ib.points[:, 1].copy()
        apply_body_moving(ib, motion, config, time=0.25, dt=config.dt, cl=0.0, cd=0.0)

        self.assertFalse(np.allclose(ib.points[:, 1], initial_y))
        self.assertGreater(float(np.max(np.abs(ib.surf_uvw[:, 1]))), 0.0)

    def test_body_moving_free_oscillation_runs(self):
        config = CaseConfig2D(
            body_moving_flag=2,
            mach=0.1,
            ux_reduced=5.0,
            uy_reduced=5.0,
            m_ratio=10.0,
            cylinder_points=12,
        )
        state = State2D.allocate(config)
        ib = __import__("pycartcaas.core2d.ib", fromlist=["build_cylinder_ib"]).build_cylinder_ib(config, state)
        motion = initialize_body_motion(ib)
        apply_body_moving(ib, motion, config, time=0.1, dt=config.dt, cl=0.1, cd=0.05)

        self.assertTrue(np.all(np.isfinite(ib.points)))
        self.assertTrue(np.all(np.isfinite(ib.surf_uvw)))

    def test_strict_case_writes_outputs(self):
        config = CaseConfig2D(
            nx=32,
            ny=28,
            npml=4,
            total_steps=1,
            save_every=1,
            cylinder_points=12,
            source_amplitude=1.0e-4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            gif = run_case(config, Path(tmp))
            self.assertTrue(gif.exists())
            self.assertTrue((Path(tmp) / "pressure_timeseries.npy").exists())

    def test_paper_initial_pulse_config_uses_section_441_parameters(self):
        config = paper_initial_pulse_config()

        self.assertAlmostEqual(config.cfl, 0.5)
        self.assertAlmostEqual(config.mach, 0.0)
        self.assertAlmostEqual(config.length_x, 12.0)
        self.assertAlmostEqual(config.length_y, 12.0)
        self.assertAlmostEqual(config.source_amplitude, 1.0e-5)
        self.assertAlmostEqual(config.source_gaussian_b, -25.0 * np.log(2.0))
        self.assertAlmostEqual(config.source_x, 4.0)
        self.assertAlmostEqual(config.source_y, 0.0)
        self.assertEqual(config.source_flag, 1)
        self.assertAlmostEqual(config.cylinder_radius, 0.5)
        self.assertEqual(config.mesh_mode, "stretched")
        self.assertTrue(config.mesh_smoothing_enabled)
        self.assertEqual(config.mesh_smoothing_basis_flag, 2)
        self.assertEqual(config.q0[0], (1.001, 1.001))
        self.assertEqual(config.uniform_grid_ratio, (4.5, 1.5, 0.0))
        self.assertEqual(config.filter_stencil_flag, 2)
        self.assertAlmostEqual(config.filter_sigma, 0.3)
        self.assertFalse(config.coupled_filter_enabled)
        self.assertEqual(config.distri_flag, 105)
        self.assertEqual(config.solid_damping_flag, 0)  # undamped by default
        self.assertEqual(config.npml, 50)
        self.assertAlmostEqual(config.sigma0, 20.0)
        self.assertEqual(config.nx - 2 * config.npml, 1192)
        self.assertEqual(config.ny - 2 * config.npml, 1075)
        self.assertEqual(config.cylinder_points, 314)
        self.assertAlmostEqual(config.delta, 2.0 * np.pi * config.cylinder_radius / config.cylinder_points)
        self.assertAlmostEqual(
            0.01 / (2.0 * np.pi * config.cylinder_radius / config.cylinder_points),
            1.0,
            delta=1.0e-3,
        )


if __name__ == "__main__":
    unittest.main()
