"""Geometry/topology and actual mesh-sizing tests for the 3D surface module."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pycartcaas.geometry3d import SurfaceMesh, generate_surface, load_geometry, remesh_surface, save_mesh


class SurfaceGeometryTests(unittest.TestCase):
    def test_fibonacci_sphere_continuous_sizing_and_topology(self):
        counts = []
        center, radius = np.array([.2, -.3, .1]), .5
        for h in (.05, .0575, .07):
            mesh = generate_surface({"type": "sphere", "radius": radius, "center": center.tolist(),
                                     "mesher": "fibonacci"}, h)
            report = mesh.quality_report()
            counts.append(len(mesh.vertices))
            expected = round(8 * np.pi * radius ** 2 / (np.sqrt(3) * h * h))
            self.assertEqual(len(mesh.vertices), expected)
            self.assertTrue(report["closed"])
            self.assertEqual(report["inconsistent_interior_edges"], 0)
            self.assertEqual(report["nonmanifold_edges"], 0)
            self.assertEqual(report["vertices"] - report["edges"] + report["triangles"], 2)
            self.assertLess(report["edge_cv"], .15)
            self.assertGreater(report["minimum_angle_degrees"], 30)
            self.assertLess(abs(report["edge_mean_relative_target_error"]), .15)
            np.testing.assert_allclose(np.linalg.norm(mesh.vertices - center, axis=1), radius, atol=2e-15)
        self.assertEqual(counts, [1451, 1097, 740])
        self.assertGreater(counts[0], counts[1])
        self.assertGreater(counts[1], counts[2])

    def test_fibonacci_sampling_alias_and_default_unchanged(self):
        sampled = generate_surface({"type": "sphere", "sampling": "fibonacci"}, .0575)
        default = generate_surface({"type": "sphere"}, .0575)
        self.assertEqual(len(sampled.vertices), 1097)
        self.assertEqual(len(default.vertices), 2562)
        self.assertEqual(sampled.metadata["sampling"], "fibonacci")
        with self.assertRaises(ValueError):
            generate_surface({"type": "sphere", "mesher": "unknown"}, .1)
        with self.assertRaises(ValueError):
            generate_surface({"type": "sphere", "mesher": "fibonacci", "relaxation_iterations": -1}, .1)

    def test_sphere_uniformity_projection_and_quadrature(self):
        center, radius = np.array([.2, -.3, .1]), .5
        mesh = generate_surface({"type": "sphere", "radius": radius, "center": center.tolist()}, .13)
        report = mesh.quality_report()
        self.assertTrue(report["closed"])
        self.assertEqual(report["inconsistent_interior_edges"], 0)
        self.assertLess(report["edge_cv"], .1)
        self.assertGreater(report["minimum_angle_degrees"], 45)
        np.testing.assert_allclose(np.linalg.norm(mesh.vertices - center, axis=1), radius, atol=2e-15)
        self.assertLess(abs(report["surface_area"] / (4 * np.pi * radius ** 2) - 1), .03)
        points, normal, area = mesh.vertex_quadrature()
        self.assertTrue(np.all(area > 0))
        np.testing.assert_allclose(area.sum(), mesh.areas.sum(), atol=1e-13)
        self.assertTrue(np.all(np.sum(normal * (points - center), axis=1) > .49))

    def test_car_watertight_shared_rims_and_uniform_sizing(self):
        mesh = generate_surface({"type": "car", "length": 2, "width": .8, "height": .7}, .12)
        report = mesh.quality_report()
        self.assertTrue(report["closed"])
        self.assertEqual(report["components"], 1)
        self.assertEqual(report["inconsistent_interior_edges"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertLess(report["edge_cv"], .2)
        self.assertGreater(report["minimum_angle_degrees"], 15)
        np.testing.assert_allclose(np.ptp(mesh.vertices, axis=0), [2, .8, .7], atol=1e-12)
        # Euler characteristic of a closed genus-zero car surface.
        self.assertEqual(report["vertices"] - report["edges"] + report["triangles"], 2)

    def test_rotor_open_midsurfaces_and_rigid_transform(self):
        spec = {"type": "rotor", "B": 3, "tip_radius": 1., "root_radius": .2,
                "chord": .35, "pitch_degrees": 18, "camber": .03}
        mesh = generate_surface(spec, .1)
        report = mesh.quality_report()
        self.assertFalse(report["closed"])
        self.assertEqual(report["components"], 3)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertEqual(report["inconsistent_interior_edges"], 0)
        self.assertLess(report["edge_cv"], .22)
        self.assertTrue(mesh.metadata["zero_thickness"])
        self.assertFalse(mesh.metadata["shaft"])
        theta = .4
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        moved = mesh.transformed(rotation, [1., 2., 3.])
        np.testing.assert_allclose(moved.areas, mesh.areas, rtol=1e-13)
        np.testing.assert_allclose(moved.normals, mesh.normals @ rotation.T, atol=1e-13)
        self.assertGreater(np.ptp(mesh.vertices[:, 2]), .05)

    def test_obj_stl_json_round_trip_and_binary_solid_header(self):
        mesh = generate_surface({"type": "sphere"}, .25)
        with tempfile.TemporaryDirectory() as directory:
            for ext, tolerance in (("obj", 1e-14), ("json", 1e-14), ("stl", 1e-7)):
                path = Path(directory) / f"surface.{ext}"
                save_mesh(mesh, path)
                if ext == "stl":
                    data = path.read_bytes()
                    path.write_bytes(b"solid binary STL".ljust(80, b" ") + data[80:])
                restored = load_geometry(path)
                self.assertEqual(restored.quality_report()["triangles"], len(mesh.faces))
                self.assertEqual(restored.quality_report()["boundary_edges"], 0)
                np.testing.assert_allclose(restored.areas.sum(), mesh.areas.sum(), rtol=tolerance)
            path = Path(directory) / "analytic.json"
            path.write_text(json.dumps({"type": "rotor", "blades": 2, "target_edge": .2}))
            self.assertEqual(load_geometry(path).quality_report()["components"], 2)

    def test_obj_polygon_negative_indices_and_ascii_stl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plate.obj"
            path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n")
            mesh = load_geometry(path, .2)
            self.assertEqual(mesh.quality_report()["nonmanifold_edges"], 0)
            self.assertGreater(len(mesh.faces), 10)
            np.testing.assert_allclose(mesh.areas.sum(), 1., atol=1e-12)
            self.assertLess(mesh.quality_report()["edge_max"], .4)
            path = Path(directory) / "triangle.stl"
            path.write_text("solid plate\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid\n")
            tri = load_geometry(path)
            np.testing.assert_allclose(tri.areas, [.5])

    def test_remesh_preserves_closed_topology_and_scales_edges(self):
        coarse = generate_surface({"type": "sphere", "radius": .5}, .3)
        finer = remesh_surface(coarse, .12, iterations=3)
        report = finer.quality_report()
        self.assertTrue(report["closed"])
        self.assertEqual(report["inconsistent_interior_edges"], 0)
        self.assertEqual(report["vertices"] - report["edges"] + report["triangles"], 2)
        self.assertGreater(len(finer.faces), len(coarse.faces))
        self.assertLess(report["edge_mean"], coarse.quality_report()["edge_mean"])
        # Projection onto the supplied triangle surface preserves its area.
        np.testing.assert_allclose(finer.areas.sum(), coarse.areas.sum(), rtol=.025)

    def test_import_coarsening_removes_redundant_boundary_vertices(self):
        dense = generate_surface({"type": "rotor", "blades": 1, "radius": 1.,
                                  "root_radius": .2, "chord": .35, "pitch_degrees": 18}, .04)
        coarse = remesh_surface(dense, .15)
        self.assertLess(len(coarse.vertices), len(dense.vertices) / 3)
        self.assertLess(coarse.quality_report()["edge_cv"], .3)
        self.assertGreater(coarse.quality_report()["edge_mean"], .09)
        self.assertEqual(coarse.quality_report()["components"], 1)
        self.assertEqual(coarse.quality_report()["nonmanifold_edges"], 0)
        # Straight rim points can disappear; actual rectangle corners cannot.
        np.testing.assert_allclose(coarse.vertices.min(axis=0), dense.vertices.min(axis=0), atol=1e-12)
        np.testing.assert_allclose(coarse.vertices.max(axis=0), dense.vertices.max(axis=0), atol=1e-12)
        np.testing.assert_allclose(coarse.areas.sum(), dense.areas.sum(), atol=1e-12)

    def test_invalid_geometry_is_rejected(self):
        for h in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                generate_surface({"type": "sphere"}, h)
        with self.assertRaises(ValueError):
            generate_surface({"type": "rotor", "root_radius": 2}, .2)
        with self.assertRaises(ValueError):
            generate_surface({"type": "sphere", "radius": -1}, .2)
        with self.assertRaises(ValueError):
            SurfaceMesh(np.zeros((3, 3)), [[0, 1, 2]])
        with self.assertRaises(ValueError):
            generate_surface({"type": "sphere"}, 1e-8)
        for spec in ({"type": "sphere", "center": [np.nan, 0, 0]},
                     {"type": "car", "center": [0, np.inf, 0]},
                     {"type": "rotor", "axis": [0, np.nan, 1]},
                     {"type": "rotor", "axis": [0, 0, 0]}):
            with self.assertRaises(ValueError):
                generate_surface(spec, .2)

    def test_nonplanar_obj_polygon_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nonplanar.obj"
            path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 .2\nv 0 1 0\nf 1 2 3 4\n")
            with self.assertRaisesRegex(ValueError, "planar"):
                load_geometry(path, .2)

    def test_coarse_geometry_retains_topology_and_input_axis(self):
        axis = np.array([1., 0., 2.])
        mesh = generate_surface({"type": "rotor", "axis": axis}, 1.)
        np.testing.assert_array_equal(axis, [1., 0., 2.])
        self.assertEqual(mesh.quality_report()["components"], 3)
        self.assertEqual(mesh.quality_report()["nonmanifold_edges"], 0)
        sphere = generate_surface({"type": "sphere"}, 1.)
        self.assertTrue(sphere.quality_report()["closed"])
        self.assertEqual(sphere.quality_report()["vertices"], 12)


if __name__ == "__main__":
    unittest.main()
