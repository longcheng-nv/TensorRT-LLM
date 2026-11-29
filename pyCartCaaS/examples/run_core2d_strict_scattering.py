"""Run the strict single-rank 2D CartCaaS-Py scattering path.

Case: 2nd CAA Workshop Category 1 Problem 2 (dissertation section 4.4.1), a
Gaussian pressure pulse at (4, 0) in quiescent fluid (Ma = 0) scattered by a
rigid cylinder of radius 0.5 at the origin, on a stretched mesh over [-6, 6]^2
with 50 PML cells, CFL 0.5, up to t = 10 (parameters in
:func:`paper_initial_pulse_config`). Defaults: sub-stage coupled IB forcing,
metric-consistent filter, no interior solid damping.

Outputs (default ``output/core2d_strict_scattering/``, ``--output`` overrides):
``pressure_fields/pressure_step_*.npy``, ``pressure_timeseries.npy``,
``diagnostics.npy``, ``probe_pressure_history.csv`` / ``.png`` (probes A/B/C at
r = 5, 90/135/180 deg), ``color_limits.txt``, ``pressure_scattering.gif`` and
``pressure_scattering_contours.gif``. ``compare_scattering_with_exact.py``
compares the probe histories with the exact solution.

Run:
    python examples/run_core2d_strict_scattering.py [--backend torch --device cuda --cuda-graphs]

Options: ``--no-coupled`` (once-per-step IB forcing), ``--damping`` (interior
solid damping), ``--no-damping`` (no interior damping, i.e. the default stated
explicitly; it cannot be combined with ``--damping``).
"""

from __future__ import annotations

import sys
import os
import math
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / ".matplotlib"))

from pycartcaas.core2d import CaseConfig2D, Solver2D
from pycartcaas.core2d.mesh import get_mesh_size_2d

COLOR_LIMIT_PERCENTILE = 99.8
CONTOUR_MIN_FRACTION = 0.2
CONTOUR_LINE_COUNT_PER_SIGN = 15
CONTOUR_FILL_LEVEL_COUNT = 41
GRID_LINE_TARGET = 80
PROBE_SAMPLE_INTERVAL = 10
COLORBAR_TICK_COUNT = 20
PROBES = (
    ("A", math.pi / 2.0, 5.0),
    ("B", 3.0 * math.pi / 4.0, 5.0),
    ("C", math.pi, 5.0),
)


def paper_initial_pulse_config(*, coupled: bool = True, solid_damping: bool = False,
                               backend: str = "numpy", device: str = "cpu",
                               use_cuda_graphs: bool = False) -> CaseConfig2D:
    """Parameters from dissertation section 4.4.1, using CFL=0.5.

    The mesh keeps the [-6, 6]^2 domain of that section, uses a uniform block
    covering [-5, 5] x [-2, 2], and applies q0=1.001 stretching outside that block.
    This is the 2nd CAA Workshop Category 1 Problem 2 (pulse at (4,0),
    B = 25 ln 2, rigid cylinder of radius 0.5); an exact solution exists and
    the probes A/B/C (r=5, 90/135/180 deg) are the workshop points.

    Defaults: ``coupled_flag=1`` (sub-stage IB forcing; once-per-step forcing,
    ``coupled=False``, under-predicts the scattered wave by 11-33% against
    the exact solution, coupled forcing gives 0.3-1% max error) and the
    metric-consistent filter (it avoids the non-causal 3e-4 pressure plateaus
    that the Jacobian-weighted filter generates at the mesh-block junctions).
    Interior solid damping is off by default, as in the thesis, which leaves
    the fictitious fluid inside the body to the governing equations (probe
    errors 0.75 / 0.33 / 0.97 % of the exact peak at A / B / C);
    ``solid_damping=True`` / ``--damping`` switches it on (0.75 / 0.32 / 0.88 %).
    """

    npml = 50
    length = 12.0
    cylinder_radius = 0.5
    dx = 0.01
    physical_cells = round(length / dx)
    cylinder_points = round(2.0 * math.pi * cylinder_radius / dx)
    delta_xyz = 2.0 * math.pi * cylinder_radius / cylinder_points
    cfl = 0.5
    total_time = 10.0
    dt = cfl * delta_xyz
    total_steps = math.ceil(total_time / dt)
    save_every = max(1, total_steps // 60)
    cfg = CaseConfig2D(
        nx=physical_cells + 2 * npml,
        ny=physical_cells + 2 * npml,
        npml=npml,
        sigma0=20.0,
        length_x=length,
        length_y=length,
        mesh_mode="stretched",
        mesh_smoothing_enabled=True,
        mesh_smoothing_basis_flag=2,
        q0=((1.001, 1.001), (1.001, 1.001), (1.0, 1.0)),
        solid_relative_position=(0.5 * length, 0.5 * length, 0.0),
        l_ref=(1.0, 1.0, 0.0),
        uniform_grid_ratio=(4.5, 1.5, 0.0),
        cfl=cfl,
        mach=0.0,
        total_steps=total_steps,
        save_every=save_every,
        cylinder_radius=cylinder_radius,
        cylinder_points=cylinder_points,
        source_amplitude=1.0e-5,
        source_width=math.sqrt(0.5 / (25.0 * math.log(2.0))),
        source_x=4.0,
        source_y=0.0,
        source_flag=1,
        perturbation_flag=0,
        filter_sigma=0.3,
        gif_fps=12,
        coupled_flag=1 if coupled else 0,
        solid_damping_flag=1 if solid_damping else 0,
        backend=backend,
        device=device,
        use_cuda_graphs=use_cuda_graphs,
    )
    size = get_mesh_size_2d(cfg)
    return replace(cfg, nx=size.n1 + 2 * npml, ny=size.n2 + 2 * npml)


def _diverging_rgb(scaled: np.ndarray) -> np.ndarray:
    """Blue-white-red colormap with fixed normalized limits."""

    scaled = np.clip(scaled, -1.0, 1.0)
    rgb = np.empty((*scaled.shape, 3), dtype=np.float64)
    positive = scaled >= 0.0
    negative = ~positive
    rgb[positive, 0] = 255.0
    rgb[positive, 1] = 255.0 * (1.0 - scaled[positive])
    rgb[positive, 2] = 255.0 * (1.0 - scaled[positive])
    rgb[negative, 0] = 255.0 * (1.0 + scaled[negative])
    rgb[negative, 1] = 255.0 * (1.0 + scaled[negative])
    rgb[negative, 2] = 255.0
    return rgb.astype(np.uint8)


def pressure_to_image(pressure: np.ndarray, p_ref: float, limit: float, *, scale: int = 4) -> Image.Image:
    return Image.fromarray(_diverging_rgb((pressure - p_ref) / limit), mode="RGB").resize(
        (pressure.shape[1] * scale, pressure.shape[0] * scale)
    )


def colorbar_image(width: int, height: int, limit: float) -> Image.Image:
    bar_width = max(18, width // 28)
    margin = max(8, width // 80)
    values = np.linspace(1.0, -1.0, height).reshape(height, 1)
    bar = np.repeat(_diverging_rgb(values), bar_width, axis=1)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    x0 = margin
    canvas[:, x0 : x0 + bar_width, :] = bar
    # Fixed ticks and labels at +limit, 0, -limit. Values do not change per frame.
    for y in (0, height // 2, height - 1):
        canvas[max(0, y - 1) : min(height, y + 2), x0 + bar_width : x0 + bar_width + 6, :] = 0
    image = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    labels = ((f"+{limit:.2e}", 2), ("0", height // 2 - 5), (f"-{limit:.2e}", height - 12))
    for label, y in labels:
        draw.text((x0 + bar_width + 10, y), label, fill=(0, 0, 0), font=font)
    draw.text((x0, 14), "p - p0", fill=(0, 0, 0), font=font)
    return image


def grid_line_step(config: CaseConfig2D) -> int:
    return max(1, min(config.nx, config.ny) // GRID_LINE_TARGET)


def draw_grid_overlay(image: Image.Image, config: CaseConfig2D, scale: int = 4) -> None:
    draw = ImageDraw.Draw(image)
    step = grid_line_step(config)
    line_color = (85, 85, 85)
    for ix in range(0, config.nx, step):
        x = ix * scale
        draw.line((x, 0, x, image.height), fill=line_color, width=1)
    for iy in range(0, config.ny, step):
        y = iy * scale
        draw.line((0, y, image.width, y), fill=line_color, width=1)


def draw_geometry_overlay(
    image: Image.Image,
    config: CaseConfig2D,
    *,
    mesh_x: np.ndarray | None = None,
    mesh_y: np.ndarray | None = None,
    scale: int = 4,
) -> None:
    draw = ImageDraw.Draw(image)
    nx = config.nx
    ny = config.ny
    npml = config.npml
    # Physical-zone boundary. Everything outside this box is PML.
    left = npml * scale
    top = npml * scale
    right = (nx - npml) * scale
    bottom = (ny - npml) * scale
    draw.rectangle((left, top, right, bottom), outline=(20, 20, 20), width=max(1, scale))
    font = ImageFont.load_default()
    draw.text((left + 6, top + 6), "physical zone", fill=(20, 20, 20), font=font)
    draw.text((8, 8), "PML", fill=(20, 20, 20), font=font)

    if mesh_x is not None and mesh_y is not None:
        cx = np.interp(0.0, mesh_x, np.arange(mesh_x.size)) * scale
        cy = np.interp(0.0, mesh_y, np.arange(mesh_y.size)) * scale
        radius = abs(np.interp(config.cylinder_radius, mesh_x, np.arange(mesh_x.size)) - cx / scale) * scale
    else:
        cx = (npml + (config.nx - 2 * npml) / 2.0 - 0.5) * scale
        cy = (npml + (config.ny - 2 * npml) / 2.0 - 0.5) * scale
        radius = config.cylinder_radius / config.delta * scale
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=(0, 0, 0), width=max(2, scale))
    draw.text((cx + radius + 4, cy - 8), "cylinder", fill=(0, 0, 0), font=font)


def render_scale(config: CaseConfig2D) -> int:
    return max(1, min(4, 1400 // max(config.nx, config.ny)))


def compose_frame(
    pressure: np.ndarray,
    p_ref: float,
    limit: float,
    config: CaseConfig2D,
    *,
    mesh_x: np.ndarray | None = None,
    mesh_y: np.ndarray | None = None,
) -> Image.Image:
    scale = render_scale(config)
    pressure_image = pressure_to_image(pressure, p_ref, limit, scale=scale)
    draw_grid_overlay(pressure_image, config, scale=scale)
    draw_geometry_overlay(pressure_image, config, mesh_x=mesh_x, mesh_y=mesh_y, scale=scale)
    bar = colorbar_image(max(112, pressure_image.width // 5), pressure_image.height, limit)
    combined = Image.new("RGB", (pressure_image.width + bar.width, pressure_image.height), "white")
    combined.paste(pressure_image, (0, 0))
    combined.paste(bar, (pressure_image.width, 0))
    return combined


def contour_frame(
    pressure: np.ndarray,
    p_ref: float,
    limit: float,
    config: CaseConfig2D,
    *,
    mesh_x: np.ndarray | None = None,
    mesh_y: np.ndarray | None = None,
) -> Image.Image:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    stride = max(1, math.ceil(max(pressure.shape) / 500))
    perturbation = (pressure - p_ref)[::stride, ::stride]
    if mesh_x is not None and mesh_y is not None:
        x_plot = mesh_x[::stride]
        y_plot = mesh_y[::stride]
    else:
        x_plot = np.arange(perturbation.shape[1])
        y_plot = np.arange(perturbation.shape[0])
    negative_levels = np.linspace(-limit, -CONTOUR_MIN_FRACTION * limit, CONTOUR_LINE_COUNT_PER_SIGN)
    positive_levels = np.linspace(CONTOUR_MIN_FRACTION * limit, limit, CONTOUR_LINE_COUNT_PER_SIGN)
    fill_levels = np.linspace(-limit, limit, CONTOUR_FILL_LEVEL_COUNT)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    contour = ax.contourf(x_plot, y_plot, perturbation, levels=fill_levels, cmap="seismic", extend="both")
    grid_step = grid_line_step(config)
    if mesh_x is not None and mesh_y is not None:
        grid_x = mesh_x[::grid_step]
        grid_y = mesh_y[::grid_step]
        ax.vlines(grid_x, y_plot[0], y_plot[-1], colors="0.35", linewidth=0.25, alpha=0.35)
        ax.hlines(grid_y, x_plot[0], x_plot[-1], colors="0.35", linewidth=0.25, alpha=0.35)
    else:
        ax.vlines(np.arange(0, config.nx, grid_step), 0, config.ny, colors="0.35", linewidth=0.25, alpha=0.35)
        ax.hlines(np.arange(0, config.ny, grid_step), 0, config.nx, colors="0.35", linewidth=0.25, alpha=0.35)
    ax.contour(x_plot, y_plot, perturbation, levels=np.concatenate([negative_levels, positive_levels]), colors="black", linewidths=0.35)
    if mesh_x is not None and mesh_y is not None:
        box_x = mesh_x[config.npml]
        box_y = mesh_y[config.npml]
        box_width = mesh_x[config.nx - config.npml - 1] - box_x
        box_height = mesh_y[config.ny - config.npml - 1] - box_y
    else:
        box_x = config.npml / stride
        box_y = config.npml / stride
        box_width = (config.nx - 2 * config.npml) / stride
        box_height = (config.ny - 2 * config.npml) / stride
    physical_box = Rectangle((box_x, box_y), box_width, box_height, fill=False, edgecolor="black", linewidth=1.1)
    ax.add_patch(physical_box)
    if mesh_x is not None and mesh_y is not None:
        circle_x = 0.0
        circle_y = 0.0
        circle_radius = config.cylinder_radius
    else:
        circle_x = (config.npml + (config.nx - 2 * config.npml) / 2.0 - 0.5) / stride
        circle_y = (config.npml + (config.ny - 2 * config.npml) / 2.0 - 0.5) / stride
        circle_radius = config.cylinder_radius / config.delta / stride
    ax.add_patch(
        Circle(
            (circle_x, circle_y),
            circle_radius,
            fill=False,
            edgecolor="black",
            linewidth=1.2,
        )
    )
    ax.text(box_x, box_y, "physical zone", fontsize=7, color="black")
    ax.text(x_plot[0], y_plot[0], "PML", fontsize=7, color="black")
    ax.set_aspect("equal")
    if mesh_x is None or mesh_y is None:
        ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("p - p0")
    colorbar.set_ticks(np.linspace(-limit, limit, COLORBAR_TICK_COUNT))
    fig.tight_layout(pad=0.1)
    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def save_gif(images: list[Image.Image], path: Path, fps: int) -> None:
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / fps),
        loop=0,
    )


def probe_coordinates() -> list[tuple[str, float, float]]:
    return [(name, radius * math.cos(theta), radius * math.sin(theta)) for name, theta, radius in PROBES]


def bilinear_sample(field: np.ndarray, x: np.ndarray, y: np.ndarray, x_probe: float, y_probe: float) -> float:
    ix = int(np.searchsorted(x, x_probe) - 1)
    iy = int(np.searchsorted(y, y_probe) - 1)
    ix = max(0, min(ix, len(x) - 2))
    iy = max(0, min(iy, len(y) - 2))
    x0, x1 = x[ix], x[ix + 1]
    y0, y1 = y[iy], y[iy + 1]
    tx = (x_probe - x0) / (x1 - x0)
    ty = (y_probe - y0) / (y1 - y0)
    return float(
        (1.0 - tx) * (1.0 - ty) * field[iy, ix]
        + tx * (1.0 - ty) * field[iy, ix + 1]
        + (1.0 - tx) * ty * field[iy + 1, ix]
        + tx * ty * field[iy + 1, ix + 1]
    )


def save_probe_history(output_dir: Path, times: np.ndarray, histories: dict[str, list[float]]) -> None:
    csv_path = output_dir / "probe_pressure_history.csv"
    with csv_path.open("w", encoding="utf-8") as stream:
        stream.write("t,A_p_prime,B_p_prime,C_p_prime\n")
        for idx, time in enumerate(times):
            stream.write(
                f"{time:.16e},{histories['A'][idx]:.16e},{histories['B'][idx]:.16e},{histories['C'][idx]:.16e}\n"
            )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    labels = {
        "A": "A (theta=90 deg, Rp=5)",
        "B": "B (theta=135 deg, Rp=5)",
        "C": "C (theta=180 deg, Rp=5)",
    }
    for name in ("A", "B", "C"):
        ax.plot(times, histories[name], linewidth=1.6, label=labels[name])
    ax.axhline(0.0, color="0.4", linewidth=0.8)
    ax.set_xlabel("t")
    ax.set_ylabel("acoustic pressure p' = p - p0")
    ax.set_title("Probe pressure histories, section 4.4.1 initial pulse scattering")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "probe_pressure_history.png")
    plt.close(fig)


def run_case(config: CaseConfig2D, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = output_dir / "pressure_fields"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_dir.glob("pressure_step_*.npy"):
        old_frame.unlink()
    solver = Solver2D.initialize(config)
    b = solver.state.backend
    mesh_x_host = b.to_numpy(solver.state.mesh_x).copy()
    mesh_y_host = b.to_numpy(solver.state.mesh_y).copy()
    saved_steps = list(range(0, config.total_steps + 1, config.save_every))
    pressure_series = np.lib.format.open_memmap(
        output_dir / "pressure_timeseries.npy",
        mode="w+",
        dtype=np.float64,
        shape=(len(saved_steps), *solver.state.p.shape),
    )
    diagnostics: list[dict[str, float]] = []
    probe_times: list[float] = []
    histories = {name: [] for name, _, _ in probe_coordinates()}
    frame_percentiles: list[float] = []
    frame_index = 0
    print(
        f"Running {config.total_steps} steps on {config.nx}x{config.ny} grid, "
        f"save_every={config.save_every}, frames={len(saved_steps)}, "
        f"probe_sample_interval={PROBE_SAMPLE_INTERVAL}",
        flush=True,
    )
    for step in range(config.total_steps + 1):
        if step % PROBE_SAMPLE_INTERVAL == 0 or step == config.total_steps:
            probe_times.append(float(solver.time))
            p_host = b.to_numpy(solver.state.p)
            for name, x_probe, y_probe in probe_coordinates():
                histories[name].append(
                    bilinear_sample(p_host, mesh_x_host, mesh_y_host, x_probe, y_probe)
                    - config.p_inlet
                )
        if step % config.save_every == 0:
            diag = solver.diagnostics()
            if diag["has_nan"] != 0.0:
                raise FloatingPointError(f"strict Core2D path produced NaN at step {step}: {diag}")
            pressure = b.to_numpy(solver.state.p).copy()
            pressure_series[frame_index, :, :] = pressure
            np.save(frame_dir / f"pressure_step_{step:04d}.npy", pressure)
            diagnostics.append(diag)
            frame_percentiles.append(float(np.percentile(np.abs(pressure - config.p_inlet), COLOR_LIMIT_PERCENTILE)))
            print(f"saved frame {frame_index + 1}/{len(saved_steps)} at step={step}, t={diag['time']:.6f}", flush=True)
            frame_index += 1
        if step < config.total_steps:
            solver.step()

    pressure_series.flush()
    np.save(output_dir / "diagnostics.npy", np.asarray(diagnostics, dtype=object))
    times_array = np.asarray(probe_times)
    save_probe_history(output_dir, times_array, histories)
    limit = max(1.0e-10, max(frame_percentiles))
    (output_dir / "color_limits.txt").write_text(
        f"pressure_delta_min={-limit:.16e}\n"
        f"pressure_delta_max={limit:.16e}\n"
        f"fixed_percentile={COLOR_LIMIT_PERCENTILE:.1f}\n",
        encoding="utf-8",
    )
    pressure_series_read = np.load(output_dir / "pressure_timeseries.npy", mmap_mode="r")
    mesh_x = mesh_x_host
    mesh_y = mesh_y_host
    images = [compose_frame(np.asarray(frame), config.p_inlet, limit, config, mesh_x=mesh_x, mesh_y=mesh_y) for frame in pressure_series_read]
    contour_images = [contour_frame(np.asarray(frame), config.p_inlet, limit, config, mesh_x=mesh_x, mesh_y=mesh_y) for frame in pressure_series_read]
    gif_path = output_dir / "pressure_scattering.gif"
    contour_gif_path = output_dir / "pressure_scattering_contours.gif"
    save_gif(images, gif_path, config.gif_fps)
    save_gif(contour_images, contour_gif_path, config.gif_fps)
    return gif_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Strict Core2D acoustic scattering benchmark (CAA Workshop II, Cat.1 Prob.2)")
    parser.add_argument("--no-coupled", action="store_true", help="once-per-step IB forcing (coupled_flag=0)")
    parser.add_argument("--damping", action="store_true",
                        help="interior solid damping (off by default, as in the thesis)")
    parser.add_argument("--no-damping", action="store_true",
                        help="keep the default explicitly: no interior damping")
    parser.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--output", default=None, help="output directory (default: output/core2d_strict_scattering)")
    args = parser.parse_args()
    if args.damping and args.no_damping:
        raise SystemExit("--damping and --no-damping are mutually exclusive")
    out = Path(args.output) if args.output else ROOT / "output" / "core2d_strict_scattering"
    path = run_case(
        paper_initial_pulse_config(coupled=not args.no_coupled, solid_damping=args.damping,
                                   backend=args.backend, device=args.device, use_cuda_graphs=args.cuda_graphs),
        out,
    )
    print(path)
