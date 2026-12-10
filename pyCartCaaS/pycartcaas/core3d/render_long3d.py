"""Render saved orthogonal slices and actual 3-D vortex isosurfaces on CPU.

The input volume is a visualization sample of derivatives computed on the CFD
grid. No derivative, flow interpolation in time, or missing history is invented
here. ``marching_cubes`` operates in index space, then each axis is mapped back
to its physical coordinates; nonuniform display samples are supported.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np


PLANES = {"xy": (0, 1, 2, "xy_z"), "xz": (0, 2, 1, "xz_y"), "yz": (1, 2, 0, "yz_x")}
VOLUME_FIELDS = ("q_criterion_3d", "vorticity_magnitude_3d")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _axis(value, name):
    axis = np.asarray(value, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must be a finite strictly increasing physical axis")
    return axis


def _finite(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have finite values and shape {shape}")
    return array


def rigid_pose(vertices, omega, time, center):
    """Apply the physical absolute phase Ωt to the reference surface."""
    omega, center = np.asarray(omega, float), np.asarray(center, float)
    if omega.shape != (3,) or center.shape != (3,) or not np.isfinite(np.r_[omega, center, time]).all():
        raise ValueError("finite rotation omega/center/time are required")
    speed = np.linalg.norm(omega)
    if speed == 0:
        return np.asarray(vertices, float).copy()
    axis = omega / speed
    cross = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
    angle = speed * float(time)
    matrix = np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)
    return (np.asarray(vertices, float) - center) @ matrix.T + center


def plane_intersections(vertices, faces, horizontal, vertical, normal, location):
    """Return triangle/plane intersection segments in physical 2-D axes."""
    triangles = np.asarray(vertices)[np.asarray(faces)]
    distances = triangles[..., normal] - location
    tolerance = max(np.ptp(vertices, axis=0).max(), 1.) * 1e-12
    segments = []
    candidates = np.flatnonzero((distances.min(axis=1) <= tolerance) & (distances.max(axis=1) >= -tolerance))
    for index in candidates:
        points = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = distances[index, a], distances[index, b]
            if abs(da) <= tolerance:
                points.append(triangles[index, a])
            if da * db < 0:
                points.append(triangles[index, a] + da / (da - db) * (triangles[index, b] - triangles[index, a]))
        distinct = []
        for point in points:
            if all(np.linalg.norm(point - prior) > tolerance for prior in distinct):
                distinct.append(point)
        if len(distinct) == 2:
            segments.append(np.asarray(distinct)[:, [horizontal, vertical]])
        elif len(distinct) == 3:  # A coplanar triangle: display its real edges.
            segments.extend(np.asarray(distinct)[[a, b]][:, [horizontal, vertical]] for a, b in ((0, 1), (1, 2), (2, 0)))
    return np.asarray(segments).reshape((-1, 2, 2))


def isosurface_geometry(volume, x, y, z, level, *, max_faces=50000, solid_mask=None):
    """Extract an actual 3-D scalar isosurface, with a bounded display mesh.

    Coarsening increases marching-cubes step size, keeping connected faces;
    it never drops arbitrary triangles to fit the face budget.
    """
    from skimage.measure import marching_cubes
    x, y, z = (_axis(value, name) for value, name in ((x, "vortex_x"), (y, "vortex_y"), (z, "vortex_z")))
    volume = _finite(volume, (len(z), len(y), len(x)), "3-D vortex scalar")
    if not math.isfinite(level) or level <= 0 or isinstance(max_faces, bool) or int(max_faces) != max_faces or max_faces < 4:
        raise ValueError("A positive fixed isovalue and max_faces>=4 are required")
    mask = _solid_mask(solid_mask, volume.shape)
    if mask.any():
        volume = volume.copy()
        volume[mask] = 0.
    empty = {"vertices": np.empty((0, 3)), "faces": np.empty((0, 3), dtype=np.int64), "marching_step_size": 1,
             "masked_solid_voxels": int(mask.sum())}
    if not float(volume.min()) < level < float(volume.max()):
        return empty
    step, maximum = 1, max(1, min(volume.shape) - 1)
    while True:
        try:
            indices, faces, _, _ = marching_cubes(volume, level=level, step_size=step,
                                                 mask=~mask, allow_degenerate=False)
        except (RuntimeError, ValueError) as error:
            if "No surface found" in str(error) or "Surface level must be" in str(error):
                return {**empty, "marching_step_size": step}
            raise
        if len(faces) <= max_faces:
            break
        if step >= maximum:
            raise ValueError("Cannot meet isosurface face budget without removing connected faces")
        step = min(maximum, max(step + 1, math.ceil(step * math.sqrt(len(faces) / max_faces))))
    # marching_cubes vertices are z/y/x indices. The physical axes may be nonuniform.
    vertices = np.column_stack((np.interp(indices[:, 2], np.arange(len(x)), x),
                                np.interp(indices[:, 1], np.arange(len(y)), y),
                                np.interp(indices[:, 0], np.arange(len(z)), z)))
    return {"vertices": vertices, "faces": faces, "marching_step_size": step,
            "masked_solid_voxels": int(mask.sum())}


def _solid_mask(value, shape):
    if value is None:
        return np.zeros(shape, dtype=bool)
    value = np.asarray(value)
    if value.shape != shape or not np.isin(value, [0, 1]).all():
        raise ValueError(f"solid_mask_3d must be boolean/binary with shape {shape}")
    return value.astype(bool, copy=False)


def plane_solid_masks(frame):
    """Validate display-only solid masks, including all three shared lines."""
    axes = [np.asarray(frame[axis]) for axis in "xyz"]
    present = [f"solid_mask_{plane}" in frame for plane in PLANES]
    if any(present) and not all(present):
        raise ValueError("All three solid_mask_xy/xz/yz are required together")
    masks = {plane: _solid_mask(frame[f"solid_mask_{plane}"] if all(present) else None,
             (len(axes[vertical]), len(axes[horizontal]))) for plane, (horizontal, vertical, _, _) in PLANES.items()}
    if not all(present):
        return masks, False
    indices = []
    for axis, position in zip(axes, ("yz_x", "xz_y", "xy_z")):
        value = float(frame[position])
        index = int(np.argmin(abs(axis-value)))
        if abs(float(axis[index])-value) > 1e-10*max(float(np.ptp(axis)), 1.):
            raise ValueError("A physical slice intersection is absent from its recorded display axis")
        indices.append(index)
    ix, iy, iz = indices
    if not (np.array_equal(masks["xy"][iy], masks["xz"][iz]) and
            np.array_equal(masks["xy"][:, ix], masks["yz"][iz]) and
            np.array_equal(masks["xz"][:, ix], masks["yz"][:, iy])):
        raise ValueError("Solid masks disagree on a recorded physical plane intersection line")
    return masks, True


def inspect_frames(paths, *, iso_field="auto", iso_level=None, positive_percentile=95.):
    """Validate the full recorded interval and choose fixed display limits."""
    if not paths:
        raise ValueError("No saved CFD frames")
    if not 0 < positive_percentile < 100:
        raise ValueError("positive_percentile must be between zero and 100")
    times, iterations, records, samples = [], [], [], []
    pressure_max = speed_max = volume_max = 0.
    raw_pressure_max = raw_speed_max = 0.
    selected = None if iso_field == "auto" else iso_field
    masked_frames = 0
    plane_masked_frames = 0
    if selected is not None and selected not in VOLUME_FIELDS:
        raise ValueError(f"iso_field must be auto or one of {VOLUME_FIELDS}")
    for path in paths:
        with np.load(path, allow_pickle=False) as frame:
            axes = [_axis(frame[name], name) for name in "xyz"]
            times.append(float(frame["time"]))
            iterations.append(int(frame["iteration"]))
            if selected is None:
                selected = next((name for name in VOLUME_FIELDS if name in frame), None)
                if selected is None:
                    raise ValueError("True 3-D vortex rendering requires q_criterion_3d or vorticity_magnitude_3d; slices cannot substitute")
            masks, has_plane_masks = plane_solid_masks(frame)
            plane_masked_frames += int(has_plane_masks)
            for plane, (horizontal, vertical, _, position) in PLANES.items():
                shape = (len(axes[vertical]), len(axes[horizontal]))
                pressure = _finite(frame[f"pressure_{plane}"], shape, f"pressure_{plane}")
                speed = _finite(frame[f"speed_{plane}"], shape, f"speed_{plane}")
                if np.any(speed < 0) or not math.isfinite(float(frame[position])):
                    raise ValueError("speed must be nonnegative and slice positions finite")
                raw_pressure_max = max(raw_pressure_max, float(np.abs(pressure).max()))
                raw_speed_max = max(raw_speed_max, float(speed.max()))
                exterior = ~masks[plane]
                if exterior.any():
                    pressure_max = max(pressure_max, float(np.abs(pressure[exterior]).max()))
                    speed_max = max(speed_max, float(speed[exterior].max()))
            vx, vy, vz = (_axis(frame[f"vortex_{axis}"], f"vortex_{axis}") for axis in "xyz")
            volume = _finite(frame[selected], (len(vz), len(vy), len(vx)), selected)
            solid = _solid_mask(frame["solid_mask_3d"] if "solid_mask_3d" in frame else None, volume.shape)
            masked_frames += int("solid_mask_3d" in frame)
            outside = volume[~solid]
            volume_max = max(volume_max, float(outside.max()) if outside.size else 0.)
            values = volume.ravel()
            # Deterministic bounded sampling is only for an optional display threshold.
            values = values[::max(1, math.ceil(len(values) / 8192))]
            sampled_solid = solid.ravel()[::max(1, math.ceil(volume.size / 8192))]
            samples.append(values[(values > 0) & ~sampled_solid].astype(np.float64))
            records.append({"path": str(Path(path).resolve()), "sha256": _sha256(path),
                            "time": times[-1], "iteration": iterations[-1],
                            "vortex_shape_zyx": list(volume.shape), "vortex_dtype": str(volume.dtype),
                            "masked_solid_voxels": int(solid.sum())})
    if not np.isfinite(times).all() or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("At least two strictly increasing actual frame times are required")
    explicit_threshold = iso_level is not None
    if iso_level is None:
        positive = np.concatenate(samples)
        if not len(positive):
            raise ValueError("No positive 3-D scalar samples for a vortex isosurface")
        iso_level = float(np.percentile(positive, positive_percentile))
        if iso_level >= volume_max:
            iso_level = volume_max * .5
        threshold_source = {"method": "fixed_global_positive_sample_percentile", "percentile": positive_percentile,
                            "maximum_samples_per_frame": 8192, "not_a_physical_acceptance_threshold": True}
    else:
        threshold_source = {"method": "explicit_fixed_isovalue"}
    if not math.isfinite(iso_level) or iso_level <= 0:
        raise ValueError("Fixed vortex threshold must be finite and positive")
    if not explicit_threshold and iso_level >= volume_max:
        raise ValueError("Automatic vortex threshold must be below the recorded maximum")
    return {"frame_times": times, "frame_iterations": iterations, "source_frames": records,
            "fixed_pressure_limits": [-max(pressure_max, 1e-12), max(pressure_max, 1e-12)],
            "fixed_speed_limits": [0., max(speed_max, 1e-12)], "iso_field": selected,
            "color_limit_source": "One fixed range over all recorded times and exterior plane samples; only source solid-mask interior excluded, no exterior values clipped",
            "raw_plane_pressure_abs_maximum_including_solid": raw_pressure_max,
            "raw_plane_speed_maximum_including_solid": raw_speed_max,
            "fixed_isovalue": float(iso_level), "threshold_selection": threshold_source,
            "recorded_volume_maximum": volume_max,
            "threshold_exceeds_or_equals_recorded_maximum": iso_level >= volume_max,
            "solid_exclusion": {"frames_with_solid_mask": masked_frames, "frames": len(paths),
                "method": "Set solid interior scalar to zero and exclude solid voxels from marching-cubes cells; visualization only"},
            "solid_interior_display_only_mask": {"original_frames_modified": False,
                "plane_sources": ["solid_mask_xy", "solid_mask_xz", "solid_mask_yz"], "volume_source": "solid_mask_3d",
                "frames_with_plane_masks": plane_masked_frames, "frames_with_volume_mask": masked_frames,
                "three_plane_intersection_lines_consistent": True, "slice_solid_color": "#c3c8be",
                "meaning": "Closed-solid interior is gray in pressure/speed slices; source CFD fields remain intact. This does not remove external startup waves."}}


def _body(directory, case, maximum_faces=8000):
    from ..geometry3d import generate_surface, load_geometry
    path = directory / "surface.obj"
    if path.exists():
        mesh = load_geometry(path)
        description = "Stored reference geometry surface.obj"
    elif case.get("bodies") is not None:
        from .bodies import build_bodies_mesh
        mesh = build_bodies_mesh(case)
        description = "Input bodies at the stored simulation surface_edge"
    else:
        geometry = case["geometry"]
        source = directory / geometry if isinstance(geometry, str) else geometry
        mesh = load_geometry(source, case["surface_edge"]) if isinstance(source, Path) else generate_surface(source, case["surface_edge"])
        description = "Input geometry at the stored simulation surface_edge"
    if len(mesh.faces) > maximum_faces and isinstance(case.get("geometry"), dict):
        edge = float(case["surface_edge"]) * math.sqrt(len(mesh.faces) / maximum_faces) * 1.05
        mesh = generate_surface(case["geometry"], edge)
        description = "Same analytic body regenerated at a coarser display edge; CFD mesh unchanged"
    return mesh, {"method": description, "vertices": len(mesh.vertices), "faces": len(mesh.faces)}


def render_long_animations(directory, *, fps=12, dpi=90, max_frames=None, iso_field="auto",
                           iso_level=None, positive_percentile=95., max_isosurface_faces=50000,
                           gif_max_frames=180):
    """Write three separate MP4/GIF products using actual recorded times."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError("Install imageio-ffmpeg or ffmpeg; source CFD frames remain available")
    directory = Path(directory).resolve()
    if not math.isfinite(fps) or fps <= 0 or dpi <= 0 or gif_max_frames < 2:
        raise ValueError("positive fps/dpi and gif_max_frames>=2 are required")
    paths = sorted((directory / "frames").glob("frame_*.npz"))
    if max_frames is not None:
        if isinstance(max_frames, bool) or max_frames < 2:
            raise ValueError("max_frames must be at least two")
        if max_frames < len(paths):
            paths = [paths[i] for i in np.unique(np.linspace(0, len(paths)-1, max_frames).astype(int))]
    case = _read(directory / "case.json")
    if iso_level is None:
        iso_level = case.get("vortex_isovalue")
    inspection = inspect_frames(paths, iso_field=iso_field, iso_level=iso_level, positive_percentile=positive_percentile)
    mesh, body_info = _body(directory, case)
    geometry_center = case["geometry"].get("center", mesh.metadata.get("center", [0., 0., 0.])) if isinstance(case.get("geometry"), dict) else mesh.metadata.get("center", [0., 0., 0.])
    center = np.asarray(case.get("rotation_center", geometry_center), float)
    omega = np.asarray(case.get("omega", [0., 0., 0.]), float)
    from .bodies import vertex_poser
    poser = vertex_poser(directory, case, mesh)   # several rigid bodies: each with its own motion
    gif_indices = np.unique(np.linspace(0, len(paths)-1, min(len(paths), gif_max_frames)).astype(int)).tolist()
    products = {}
    for mode, basename in (("pressure", "pressure_slices"), ("speed", "speed_slices"), ("vortex", "vortex_3d")):
        dimensions = (15, 5) if mode != "vortex" else (10, 8)
        # yuv420p requires even raster dimensions, including nondefault DPI.
        even_dimensions = tuple(2*math.ceil(length*dpi/2)/dpi for length in dimensions)
        fig = plt.figure(figsize=even_dimensions, constrained_layout=True)
        if mode == "vortex":
            axes = [fig.add_subplot(111, projection="3d")]
            norm = None
        else:
            axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]
            norm = Normalize(*inspection[f"fixed_{mode}_limits"])
            scalar_cmap = plt.get_cmap("RdBu_r" if mode == "pressure" else "viridis").copy()
            scalar_cmap.set_bad("#c3c8be")
            fig.colorbar(ScalarMappable(norm=norm, cmap=scalar_cmap),
                         ax=axes, shrink=.8, label="p − p∞ (instantaneous static pressure)" if mode == "pressure" else "|u|")
        title = fig.suptitle("")
        movie, gif, poster = directory / f"{basename}.mp4", directory / f"{basename}.gif", directory / f"{basename}_poster.png"
        writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=2300,
                             extra_args=["-pix_fmt", "yuv420p", "-threads", "2"])
        previews, surface_records = [], []
        with writer.saving(fig, str(movie), dpi=dpi):
            for index, path in enumerate(paths):
                with np.load(path, allow_pickle=False) as frame:
                    time = float(frame["time"])
                    vertices = poser(time) if poser is not None else rigid_pose(mesh.vertices, omega, time, center)
                    for ax in axes:
                        ax.clear()
                    if mode != "vortex":
                        coordinates = [frame[name] for name in "xyz"]
                        masks, _ = plane_solid_masks(frame)
                        for ax, (plane, (horizontal, vertical, normal, position)) in zip(axes, PLANES.items()):
                            displayed = np.ma.array(frame[f"{mode}_{plane}"], mask=masks[plane], copy=False)
                            ax.pcolormesh(coordinates[horizontal], coordinates[vertical], displayed,
                                          shading="nearest", cmap=scalar_cmap,
                                          norm=norm, rasterized=True)
                            segments = plane_intersections(vertices, mesh.faces, horizontal, vertical, normal, float(frame[position]))
                            if len(segments):
                                ax.add_collection(LineCollection(segments, colors="#25351b", linewidths=.8))
                            ax.set(xlabel="xyz"[horizontal], ylabel="xyz"[vertical],
                                   title=f'{plane.upper()} plane, {"xyz"[normal]}={float(frame[position]):.4g}')
                            ax.set_aspect("equal")
                    else:
                        x, y, z = (frame[f"vortex_{name}"] for name in "xyz")
                        surface = isosurface_geometry(frame[inspection["iso_field"]], x, y, z,
                                                      inspection["fixed_isovalue"], max_faces=max_isosurface_faces,
                                                      solid_mask=frame["solid_mask_3d"] if "solid_mask_3d" in frame else None)
                        ax = axes[0]
                        if len(surface["faces"]):
                            ax.add_collection3d(Poly3DCollection(surface["vertices"][surface["faces"]],
                                facecolors="#3093b9", linewidths=0., alpha=.4, shade=True))
                        else:
                            ax.text2D(.03, .94, "No surface at this fixed threshold", transform=ax.transAxes)
                        ax.add_collection3d(Poly3DCollection(vertices[mesh.faces], facecolors="#8aba38",
                                                            linewidths=0., alpha=.98, shade=True))
                        lower = np.array([x[0], y[0], z[0]])
                        upper = np.array([x[-1], y[-1], z[-1]])
                        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(z[0], z[-1]),
                               xlabel="x", ylabel="y", zlabel="z")
                        ax.set_box_aspect(upper - lower)
                        ax.view_init(elev=25, azim=-58)
                        label = "Q" if inspection["iso_field"] == "q_criterion_3d" else "|ω|"
                        ax.set_title(f'True 3-D isosurface: {label}={inspection["fixed_isovalue"]:.6g} (fixed)')
                        surface_records.append({"time": time, "vertices": len(surface["vertices"]),
                                                "faces": len(surface["faces"]), "marching_step_size": surface["marching_step_size"],
                                                "masked_solid_voxels": surface["masked_solid_voxels"]})
                    title.set_text(f'{case.get("case", directory.name)} | t={time:.6f}, step={int(frame["iteration"])} | '
                                   f'actual saved CFD state | {mode}' + ('\nGray: solid interior (display mask only)' if mode != "vortex" else ''))
                    writer.grab_frame()
                    if index in gif_indices:
                        fig.canvas.draw()
                        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
                        width = 900 if mode != "vortex" else 650
                        image = Image.fromarray(rgb).resize((width, round(width * fig.get_figheight() / fig.get_figwidth())))
                        previews.append(image.quantize(colors=128))
                    if index == len(paths) - 1:
                        fig.savefig(poster, dpi=dpi)
                    if index % 10 == 0:
                        print(f"render_long3d: {directory.name} {mode} {index+1}/{len(paths)}, t={time:.6g}", flush=True)
        plt.close(fig)
        # GIF is a preview. Its exact selected source times are recorded below.
        frame_durations = [max(20, round(1000 * (gif_indices[i+1] - gif_indices[i]) / fps))
                           for i in range(len(gif_indices)-1)] + [max(20, round(1000 / fps))]
        previews[0].save(gif, save_all=True, append_images=previews[1:], duration=frame_durations, loop=0)
        product = {"movie": movie.name, "gif": gif.name, "poster": poster.name, "frames": len(paths),
                   "frame_times": inspection["frame_times"], "fps": fps,
                   "gif_frame_times": [inspection["frame_times"][i] for i in gif_indices],
                   "sha256": {p.name: _sha256(p) for p in (movie, gif, poster)}}
        if mode == "vortex":
            product.update({"surface_frames": surface_records, "nonempty_surface_frames": sum(r["faces"] > 0 for r in surface_records),
                            "meaning": "Marching-cubes isosurface of a real 3-D scalar volume, not a 2-D plane or an extruded slice"})
        else:
            product["planes"] = list(PLANES)
        products[mode] = product
    result = {"schema": "pycartcaas.recorded-long-flow-animation.v1", "status": "rendered", **inspection,
              "products": products, "body_visualization": body_info,
              "rigid_pose": {"omega": omega.tolist(), "center": center.tolist(), "phase": "absolute Ωt"},
              "time_interpolation": False, "derivatives_computed_by_renderer": False,
              "surface_topology_notes": "Display isosurfaces may terminate at ROI or solid-mask boundaries. Every marching-cubes integer step is recorded; no connected component is silently removed.",
              "meaning": "Saved CFD planes and downsampled 3-D derivative fields only. Fixed clip-wide scalar limits and vortex threshold. Playback time is distinct from simulation time."}
    cfg = case.get("config", {})
    reference_velocity = cfg.get("reference_velocity")
    if reference_velocity is None:
        reference_velocity = np.linalg.norm(cfg.get("freestream_velocity", [cfg.get("mach", 0.), 0., 0.]))
    reference_length = cfg.get("reference_length", 1.)
    if inspection["iso_field"] == "q_criterion_3d" and reference_velocity > 0 and reference_length > 0:
        result["threshold_physical_scale"] = {"reference_velocity": float(reference_velocity), "reference_length": float(reference_length),
            "Q_level_over_Uref_over_Lref_squared": inspection["fixed_isovalue"]/(reference_velocity/reference_length)**2,
            "meaning": "Fixed display threshold; its value does not establish physical convergence or feature resolution"}
    if products["vortex"]["nonempty_surface_frames"] == 0:
        result["status"] = "rendered_without_nonempty_vortex_surface"
    _write(directory / "animations_long3d.json", result)
    return result


def write_long_run_html(directory):
    """Write a per-run report, preserving the older short-run index.html."""
    directory = Path(directory).resolve()
    case, report, animation = (_read(directory / name) for name in ("case.json", "report.json", "animations_long3d.json"))
    esc = html.escape
    names = {"pressure": "压力云图：XY / XZ / YZ 三正交切面", "speed": "速度模云图：XY / XZ / YZ 三正交切面", "vortex": "真实三维涡等值面"}
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三维长程加密计算与三类实际流场动画</title><style>body{font:16px/1.6 system-ui;max-width:1300px;margin:32px auto;padding:0 20px;background:#f4f6f8;color:#24333d}video,img{width:100%;height:auto}section,pre{padding:18px;background:white;margin:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}.note{padding:16px;background:#fff1d6;border-left:5px solid #c68c21}a{color:#1765a2}</style><h1>三维长程加密计算与实际流场动画</h1>'''
    cfg = case["config"]
    page += f'<p>{esc(case["case"])} · {cfg["nx"]}×{cfg["ny"]}×{cfg["nz"]} · t={report.get("time")} · 状态 {esc(report.get("status", "unknown"))}</p>'
    boundary=cfg.get("boundary_condition","sponge")
    if boundary=="nonlinear_pml":
        page += '<p class="note"><b>boundary_type=nonlinear_pml。</b> 采用博士论文附录D A20–A23的三方向辅助变量与轴向均流修正，随主流场同步RK推进。N-S物理区保留应力与热传导，吸收层采用论文选择的Euler形式（层内无粘），并非完整热N-S坐标拉伸PML。有限网格/层厚的反射需由独立验证测量。</p>'
    elif boundary=="sponge":
        page += '<p class="note"><b>boundary_type=sponge；PML_implemented=false；本组数据未使用PML。</b> 守恒变量海绵源−σ(Q−Q∞)和三层冻结远场rim。初场/远场不匹配启动源修复与吸收边界反射验收是两个独立问题。</p>'
    else:
        page += '<p class="note"><b>boundary_type='+esc(boundary)+'</b>；以实际case.json配置为准。</p>'
    boundary_test = next((parent/"boundary_verification/report.json" for parent in directory.parents if (parent/"boundary_verification/report.json").is_file()), None)
    if boundary_test is not None:
        import os
        from urllib.parse import quote
        page += '<p><a href="'+quote(os.path.relpath(boundary_test, directory), safe="/")+'">限定设置的平面脉冲回波测量</a></p>'
    page += '<p>实际背景六阶滤波σ='+esc(str(cfg.get("filter_sigma")))+'，filter_reference_dt='+esc(str(case.get("filter_reference_dt")))+'；ADCF阈值='+esc(str(cfg.get("dc_filter_threshold")))+'。背景滤波按参考时间缩放，ADCF仍在每次RK投影前施加；数值高频阻尼不是物理黏性。</p>'
    page += '<p class="note">压力为瞬时静压减背景静压，包含水动力与声学成分；速度图为真实速度模。源solid_mask_xy/xz/yz将闭合实体内部显示为灰色，它不是外部流体；三条公共交线掩码须一致。原始NPZ压力、速度及外部波形完全保留，显示掩码不是旧边界入射波的主因或修复。三维涡面来自原生CFD导数后降采样的体标量，使用全段固定正阈值，绝不是切面替代品。实体内部按保存的solid_mask_3d排除；涡面可能在实体或显示ROI边界截断。降采样及明确记录的marching-cubes步长限制显示分辨率，不能据此认定所有细尺度都已解析。所有帧对应已保存时刻，未合成中间流场。单个加密分辨率及有限时窗不建立网格收敛、统计平稳或工程远场噪声精度。</p>'
    page += '<p class="note">固定涡面阈值：'+esc(str(animation["iso_field"]))+' = '+esc(str(animation["fixed_isovalue"]))+'；物理尺度记录：'+esc(json.dumps(animation.get("threshold_physical_scale", animation["threshold_selection"]), ensure_ascii=False))+'。阈值全段不变；低于阈值的空帧如实显示。</p>'
    from .render3d import _cror_pressure_media, _cror_vortex_media
    page += _cror_pressure_media(directory) + _cror_vortex_media(directory)
    for mode, product in animation["products"].items():
        page += f'<section><h2>{names[mode]}</h2><video controls loop preload="metadata" poster="{esc(product["poster"])}"><source src="{esc(product["movie"])}" type="video/mp4"></video><p><a href="{esc(product["movie"])}">MP4</a> · <a href="{esc(product["gif"])}">GIF预览</a> · {product["frames"]}实际帧</p></section>'
    for name, label in (("history.png", "载荷与直接静压历史"), ("spectrum.png", "有限窗口频谱"), ("surface.png", "表面网格")):
        if (directory / name).exists():
            page += f'<section><h2>{label}</h2><img src="{name}" alt="{label}"></section>'
    links = [name for name in ("case.json", "report.json", "animations_long3d.json", "render_validation.json", "decomposition.json", "resource_plan.json", "history.csv", "probes.npz", "spectrum.json", "mesh_quality.json", "surface.obj", "checkpoint/manifest.json") if (directory / name).exists()]
    page += '<p>' + ' · '.join(f'<a href="{name}">{name}</a>' for name in links) + '</p>'
    page += '<details><summary>固定阈值、实际帧时间与数据来源</summary><pre>' + esc(json.dumps({k: v for k, v in animation.items() if k != "products"}, indent=2, ensure_ascii=False)) + '</pre></details>'
    page += '<details><summary>完整计算与内存记录</summary><pre>' + esc(json.dumps(report, indent=2, ensure_ascii=False)) + '</pre></details></html>'
    (directory / "longrun.html").write_text(page)
    return directory / "longrun.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fps", type=float, default=12.)
    parser.add_argument("--dpi", type=int, default=90)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--iso-field", choices=("auto",) + VOLUME_FIELDS, default="auto")
    parser.add_argument("--iso-level", type=float)
    parser.add_argument("--max-isosurface-faces", type=int, default=50000)
    args = parser.parse_args()
    result = render_long_animations(args.directory, fps=args.fps, dpi=args.dpi, max_frames=args.max_frames,
        iso_field=args.iso_field, iso_level=args.iso_level, max_isosurface_faces=args.max_isosurface_faces)
    write_long_run_html(args.directory)
    print(json.dumps({"status": result["status"], "frames": len(result["frame_times"]), "fixed_isovalue": result["fixed_isovalue"]}, indent=2))


__all__ = ["render_long_animations", "write_long_run_html", "inspect_frames", "isosurface_geometry", "rigid_pose", "plane_intersections", "plane_solid_masks"]
