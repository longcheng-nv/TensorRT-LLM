"""Physical axes, true volume extraction and saved-time rendering checks."""
from pathlib import Path
import json
import importlib.util
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pycartcaas.core3d.render_long3d import (
    inspect_frames, isosurface_geometry, plane_intersections, rigid_pose,
    render_long_animations, write_long_run_html,
    plane_solid_masks,
)


def write_frames(directory):
    directory = Path(directory)
    (directory / "frames").mkdir()
    case = {"case": "sphere_ns", "geometry": {"type": "sphere", "radius": .3},
            "surface_edge": .25, "omega": [0., 0., .5], "rotation_center": [0., 0., 0.],
            "config": {"nx": 32, "ny": 24, "nz": 20}, "end_time": .4}
    (directory / "case.json").write_text(json.dumps(case))
    (directory / "report.json").write_text(json.dumps({"status": "passed", "time": .4}))
    x, y, z = np.linspace(-1.6, 1.6, 18), np.linspace(-1.5, 1.5, 16), np.linspace(-1.4, 1.4, 14)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    for index, time in enumerate((0., .4)):
        q = np.exp(-((xx-.1*time)**2+yy**2+zz**2))
        values = {"time": time, "iteration": index*4, "x": x, "y": y, "z": z,
                  "xy_z": z[len(z)//2], "xz_y": y[len(y)//2], "yz_x": x[len(x)//2],
                  "vortex_x": x, "vortex_y": y, "vortex_z": z, "q_criterion_3d": q,
                  "vorticity_magnitude_3d": 2*q, "speed_3d": q*0+.3,
                  "solid_mask_3d": xx**2+yy**2+zz**2 < .3**2}
        values["solid_mask_xy"] = xx[len(z)//2]**2+yy[len(z)//2]**2+values["xy_z"]**2 < .3**2
        values["solid_mask_xz"] = xx[:,len(y)//2]**2+values["xz_y"]**2+zz[:,len(y)//2]**2 < .3**2
        values["solid_mask_yz"] = values["yz_x"]**2+yy[:,:,len(x)//2]**2+zz[:,:,len(x)//2]**2 < .3**2
        for plane, shape in (("xy", (len(y), len(x))), ("xz", (len(z), len(x))), ("yz", (len(z), len(y)))):
            values[f"pressure_{plane}"] = np.full(shape, (.02 if index else -.01))
            values[f"speed_{plane}"] = np.full(shape, .3+.01*index)
        np.savez_compressed(directory / "frames" / f"frame_{index:06d}.npz", **values)
    return sorted((directory / "frames").glob("*.npz"))


class LongRenderingTests(unittest.TestCase):
    def test_true_surface_maps_nonuniform_zyx_indices_to_physical_xyz(self):
        x = np.linspace(-1, 1, 39)**3 * 2
        y = np.linspace(-1.8, 1.8, 33)
        z = np.linspace(-1.5, 1.5, 35)
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        value = (xx-.15)**2+(yy+.2)**2+(zz-.1)**2
        surface = isosurface_geometry(value, x, y, z, .6**2)
        radii = np.linalg.norm(surface["vertices"]-[.15, -.2, .1], axis=1)
        self.assertGreater(len(surface["faces"]), 300)
        self.assertLess(np.max(np.abs(radii-.6)), .016)
        self.assertEqual(surface["marching_step_size"], 1)
        edges = np.sort(np.concatenate([surface["faces"][:, [0, 1]], surface["faces"][:, [1, 2]], surface["faces"][:, [2, 0]]]), axis=1)
        self.assertTrue(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))

    def test_surface_budget_uses_connected_coarser_extraction_and_empty_is_legal(self):
        x = np.linspace(-1.5, 1.5, 34)
        zz, yy, xx = np.meshgrid(x, x, x, indexing="ij")
        value = np.exp(-(xx**2+yy**2+zz**2))
        surface = isosurface_geometry(value, x, x, x, .5, max_faces=250)
        self.assertLessEqual(len(surface["faces"]), 250)
        self.assertGreater(surface["marching_step_size"], 1)
        empty = isosurface_geometry(value*0, x, x, x, .5)
        self.assertEqual(empty["vertices"].shape, (0, 3))
        with self.assertRaisesRegex(ValueError, "positive"):
            isosurface_geometry(value, x, x, x, 0.)

    def test_absolute_rigid_pose_and_plane_intersection(self):
        vertices = np.array([[1., 0., -1.], [1., 0., 1.], [0., 1., 1.]])
        moved = rigid_pose(vertices, [0., 0., np.pi/2], 1., [0., 0., 0.])
        np.testing.assert_allclose(moved[:, :2], [[0., 1.], [0., 1.], [-1., 0.]], atol=1e-15)
        segments = plane_intersections(vertices, [[0, 1, 2]], 0, 1, 2, 0.)
        np.testing.assert_allclose(segments, [[[1., 0.], [.5, .5]]])

    def test_fictitious_solid_interior_does_not_create_a_vortex_shell(self):
        axis = np.linspace(-1., 1., 24)
        zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
        solid = xx**2+yy**2+zz**2 < .45**2
        volume = np.zeros_like(xx)
        volume[solid] = 100.
        unmasked = isosurface_geometry(volume, axis, axis, axis, 10.)
        masked = isosurface_geometry(volume, axis, axis, axis, 10., solid_mask=solid)
        self.assertGreater(len(unmasked["faces"]), 0)
        self.assertEqual(len(masked["faces"]), 0)
        self.assertEqual(masked["masked_solid_voxels"], int(solid.sum()))
        with self.assertRaisesRegex(ValueError, "solid_mask_3d"):
            isosurface_geometry(volume, axis, axis, axis, 10., solid_mask=solid[0])

    def test_global_fixed_limits_positive_threshold_and_source_clock(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_frames(temporary)
            info = inspect_frames(paths)
            self.assertEqual(info["frame_times"], [0., .4])
            self.assertEqual(info["fixed_pressure_limits"], [-.02, .02])
            self.assertEqual(info["fixed_speed_limits"], [0., .31])
            self.assertGreater(info["fixed_isovalue"], 0.)
            self.assertEqual(info["iso_field"], "q_criterion_3d")
            self.assertEqual(info["solid_interior_display_only_mask"]["frames_with_plane_masks"], 2)
            self.assertEqual(len(info["source_frames"][0]["sha256"]), 64)
            explicit = inspect_frames(paths, iso_field="vorticity_magnitude_3d", iso_level=.5)
            self.assertEqual(explicit["fixed_isovalue"], .5)
            self.assertEqual(explicit["threshold_selection"]["method"], "explicit_fixed_isovalue")
            empty_threshold = inspect_frames(paths, iso_level=50.)
            self.assertTrue(empty_threshold["threshold_exceeds_or_equals_recorded_maximum"])
            with self.assertRaisesRegex(ValueError, "increasing"):
                inspect_frames(list(reversed(paths)))

    def test_missing_3d_field_and_wrong_slice_shape_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_frames(temporary)
            with np.load(paths[0]) as frame:
                values = {key: frame[key] for key in frame.files if key not in ("q_criterion_3d", "vorticity_magnitude_3d")}
            np.savez_compressed(paths[0], **values)
            with self.assertRaisesRegex(ValueError, "slices cannot substitute"):
                inspect_frames(paths)
            values["q_criterion_3d"] = np.zeros((len(values["z"]), len(values["y"]), len(values["x"])))
            values["pressure_yz"] = values["pressure_yz"].T
            np.savez_compressed(paths[0], **values)
            with self.assertRaisesRegex(ValueError, "pressure_yz"):
                inspect_frames(paths)

    def test_plane_solid_masks_share_physical_intersection_lines_and_do_not_modify_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_frames(temporary)
            with np.load(paths[0]) as frame:
                values = {key: frame[key] for key in frame.files}
            original = values["pressure_xy"].copy()
            masks, present = plane_solid_masks(values)
            self.assertTrue(present)
            self.assertTrue(masks["xy"].any())
            np.testing.assert_array_equal(values["pressure_xy"], original)
            iy = int(np.argmin(abs(values["y"]-values["xz_y"])))
            values["solid_mask_xy"] = values["solid_mask_xy"].copy()
            values["solid_mask_xy"][iy, 0] ^= True
            with self.assertRaisesRegex(ValueError, "intersection line"):
                plane_solid_masks(values)

    def test_gray_solid_pressure_does_not_set_exterior_fixed_colour_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_frames(temporary)
            for path in paths:
                with np.load(path) as frame:
                    values = {key: frame[key] for key in frame.files}
                for plane in ("xy", "xz", "yz"):
                    values[f"pressure_{plane}"] = values[f"pressure_{plane}"].copy()
                    values[f"pressure_{plane}"][values[f"solid_mask_{plane}"]] = 100.
                np.savez_compressed(path, **values)
            info = inspect_frames(paths, iso_level=.5)
            self.assertEqual(info["fixed_pressure_limits"], [-.02, .02])
            self.assertEqual(info["raw_plane_pressure_abs_maximum_including_solid"], 100.)

    def test_three_movies_contain_actual_frames_and_separate_true_surface(self):
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("Movie encoding dependency unavailable")
        with tempfile.TemporaryDirectory() as temporary:
            write_frames(temporary)
            result = render_long_animations(temporary, fps=4, dpi=37, iso_level=.5, max_isosurface_faces=1000)
            self.assertEqual(result["status"], "rendered")
            self.assertEqual(set(result["products"]), {"pressure", "speed", "vortex"})
            self.assertFalse(result["time_interpolation"])
            self.assertFalse(result["derivatives_computed_by_renderer"])
            self.assertEqual(result["products"]["vortex"]["nonempty_surface_frames"], 2)
            for product in result["products"].values():
                self.assertEqual(product["frame_times"], [0., .4])
                reader = imageio.get_reader(str(Path(temporary) / product["movie"]), format="ffmpeg")
                try:
                    self.assertEqual(reader.count_frames(), 2)
                    shape = reader.get_data(0).shape
                    self.assertTrue(shape[0] % 2 == shape[1] % 2 == 0)
                finally:
                    reader.close()
                from PIL import Image
                with Image.open(Path(temporary) / product["gif"]) as image:
                    self.assertEqual(image.n_frames, 2)
            path = write_long_run_html(temporary)
            self.assertIn("真实三维涡等值面", path.read_text())
            self.assertIn("PML_implemented=false", path.read_text())
            self.assertFalse((Path(temporary) / "index.html").exists())


if __name__ == "__main__":
    unittest.main()
