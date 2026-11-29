"""Thesis Fig. 31 reproduction: inviscid flat plate at AoA 5 deg with / without the adaptive discontinuity-capturing filter.

Cheng Long, BUAA PhD thesis section 3.2.3 (thesis p. 64-67 = PDF p. 94-97): Euler equations, zero-thickness
flat plate of chord 1 at 5 deg angle of attack, Ma 0.2, background filter sigma_sf = 1.0 every step (Table 5
step 4a), detector threshold r_th = 1e-5 with the optimised 4-point stencil (3.9). The THESIS reports that
without the ADCF the computation diverges from the leading-edge singularity even with sigma_sf = 1, and
that with it the run stays stable with sigma^DC > 0 only near the leading / trailing edge (the white
line of Fig. 31).

STATUS (verification runs to t = 20): the divergence is NOT reproduced on this
set-up. The ADCF-off plate stays stable and converges towards a steady state at dx 0.01 (coupled and
once-per-step forcing), dx 0.005, with the hat kernel and with a 200-point plate; the
ADCF-on run is stable with sigma^DC > 0 on ~20 cells, all within 0.1 chord of the leading edge (as the
thesis's white region). The thesis leaves the mesh, CFL, kernel, point count, domain, filter cadence,
forcing coupling and start-up unspecified, so its set-up differs in some unknown way. The driver
therefore never presents Fig. 31 as confirmed: every run is classified against the thesis's
expectation (``outcome`` in ``adcf_summary.json``: "reproduced ..." / "NOT reproduced ..." /
"inconclusive ..."), the unspecified parameters are listed next to the driver's choices
(``thesis_unspecified`` / ``driver_choices``), the sigma^DC localisation is measured
(``sigma_dc_localisation``: cells, fraction within 0.1 chord of the LE / TE, max distance from the
edges), and the colour range actually plotted is labelled - the thesis colour bar 0.25-0.35 (far field
~0.3) cannot be a streamwise velocity in c_inf units at u_inf = Ma = 0.2, so when the data fall outside
it the DATA range is used and said so. Knobs for a reproduction sweep: ``--filter-interval`` (e.g. 2 =
filter every second step), ``--cfl``, ``--filter-sigma`` (< 1), ``--dc-threshold``, ``--kernel``,
``--n-points``, ``--no-coupled``, ``--dx``.

Set-up on the strict Core2D path: ``ns_flag=0``, plate from ``shapes.write_flat_plate_shape`` with
``n_points = round(0.95 chord/dx)`` (``shape_closed=False``, Euler normal-only forcing, in-stage coupled
forcing), physical domain ``[-domain, domain]^2`` (default 3) with the uniform block
``[-block_x, block_x] x [-block_y, block_y]`` (default [-0.75, 0.75] x [-0.5, 0.5]) at ``dx`` (0.01) and
the thesis 3.2.2 analytic quartic stretch (``q0`` 1.02, revised end slope) outside, 24 PML
nodes, CFL 0.5, uniform impulsive start, no interior damping (open shape), background filter every
``--filter-interval`` steps (1 = thesis Table 5). ``--adcf on|off`` sets ``dc_filter_flag`` (threshold
``--dc-threshold`` 1e-5, ``dc_stencil_flag=2``).

The loop stops at the first NaN (checked every ``--nan-check-every`` steps) and records the blow-up
time; a rolling copy of the last finite u / sigma fields is kept so the state just before the blow-up is
saved. Outputs (``--output``, default ``output/thesis_ch3/adcf_plate_{on,off}``): ``snapshots/snap_*.npz``
(u, v, p, sigma_dc_x, sigma_dc_y over the physical region, float32, at ``--snapshot-times``),
``snapshots/last_finite.npz``, ``adcf_summary.json`` (blow-up time, ``outcome``, max|u| and the fraction
of physical cells with sigma^DC > 0 vs time, ``sigma_dc_localisation``, ``u_range_used``,
``thesis_unspecified`` / ``driver_choices``, timing, grid), ``fig31_panel.png`` (u contours in
[-0.5, 0.5]^2 with the plate drawn, the sigma^DC > 0 region as a contour line and the colour range
labelled) and, when ``--compare-dir`` names the run of the other setting, the two-panel
``fig31_comparison.png``.

    python examples/thesis_ch3/run_adcf_plate.py --adcf off
    python examples/thesis_ch3/run_adcf_plate.py --adcf on --compare-dir output/thesis_ch3/adcf_plate_off
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time as walltime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / ".matplotlib"))

from pycartcaas.core2d import CaseConfig2D, Solver2D  # noqa: E402
from pycartcaas.core2d import ib as ibmod  # noqa: E402
from pycartcaas.core2d.dc_filter import dc_workspace_buffers  # noqa: E402
from pycartcaas.core2d.mesh import analytic_mesh_2d, block_stretched_mesh_2d, build_analytic_stretched_axis  # noqa: E402
from examples.thesis_ch3.shapes import lagrangian_count, write_flat_plate_shape  # noqa: E402

OUTPUT_ROOT = ROOT / "output" / "thesis_ch3"
HERE = Path(__file__).resolve().parent
# Fig. 31 colour bar. It is NOT consistent with u in c_inf units at u_inf = Ma = 0.2 (the thesis's far
# field sits at ~0.3), so it is used only when the plotted data actually fall inside it, and the panel
# title always says which range is shown (``choose_u_range``).
THESIS_U_RANGE = (0.25, 0.35)
EDGE_RADIUS = 0.1  # "near the leading / trailing edge": within this distance (chord fraction) of the edge


def thesis_unspecified() -> list[str]:
    """The Fig. 31 set-up parameters that the thesis does not state."""

    return ["mesh spacing", "CFL", "delta kernel and plate points", "domain / PML", "filter cadence",
            "forcing coupling", "start-up", "time of the divergence"]


def choose_u_range(u: np.ndarray, thesis_range: tuple[float, float] = THESIS_U_RANGE) -> tuple[float, float, bool]:
    """Colour range of a u panel: the thesis colour bar when at least 5 % of the plotted cells fall inside
    it, else the DATA range; the flag tells which one (the fallback is never presented as the thesis's)."""

    u = np.asarray(u, dtype=float)
    finite = np.isfinite(u)
    if not finite.any():
        return float(thesis_range[0]), float(thesis_range[1]), True
    inside = float(np.mean((u[finite] >= thesis_range[0]) & (u[finite] <= thesis_range[1])))
    if inside >= 0.05:
        return float(thesis_range[0]), float(thesis_range[1]), True
    lo, hi = float(np.nanmin(u)), float(np.nanmax(u))
    if hi - lo < 1e-12:
        lo, hi = lo - 1e-3, hi + 1e-3
    return lo, hi, False


def sigma_dc_localisation(sigma_x: np.ndarray, sigma_y: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                          plate: np.ndarray, radius: float = EDGE_RADIUS) -> dict:
    """Where sigma^DC > 0 sits: cell count, max sigma, fraction of those cells within ``radius`` of the
    leading edge ``plate[0]`` / trailing edge ``plate[1]``, and the largest distance from the nearer edge."""

    sig = np.maximum(np.asarray(sigma_x, dtype=float), np.asarray(sigma_y, dtype=float))
    jj, ii = np.nonzero(sig > 0.0)
    out = {"cells": int(jj.size), "max_sigma": float(sig.max()) if sig.size else 0.0, "radius": float(radius),
           "fraction_within_0p1_of_le": None, "fraction_within_0p1_of_te": None, "max_distance_from_edges": None}
    if jj.size == 0:
        return out
    px, py = np.asarray(xs)[ii], np.asarray(ys)[jj]
    d_le = np.hypot(px - plate[0, 0], py - plate[0, 1])
    d_te = np.hypot(px - plate[1, 0], py - plate[1, 1])
    out.update(fraction_within_0p1_of_le=float(np.mean(d_le <= radius)), fraction_within_0p1_of_te=float(np.mean(d_te <= radius)),
               max_distance_from_edges=float(np.minimum(d_le, d_te).max()))
    return out


def classify_outcome(adcf_on: bool, blow_up_time: float | None, final_time: float, total_time: float,
                     completed: bool, loc: dict) -> str:
    """Verdict of one run against the thesis's Fig. 31 expectation (never a silent '-')."""

    if blow_up_time is not None:
        if adcf_on:
            return f"NOT reproduced: diverged at t = {blow_up_time:.3f} WITH the ADCF (thesis: stable)"
        return f"reproduced: diverged at t = {blow_up_time:.3f} without the ADCF (thesis: diverges)"
    if not completed:
        return f"inconclusive: stopped at t = {final_time:.3f} < --total-time {total_time:g} without a blow-up (short run)"
    if adcf_on:
        if loc.get("cells", 0) == 0:
            return f"reproduced (stable to t = {final_time:.3f}) but sigma_DC never activated (thesis: sigma_DC > 0 near the edges)"
        return (f"reproduced: stable to t = {final_time:.3f}; sigma_DC > 0 on {loc['cells']} cells, "
                f"{100.0 * loc['fraction_within_0p1_of_le']:.0f} % within {loc['radius']:g} chord of the leading edge "
                "(thesis: stable, sigma_DC localised at the LE / TE)")
    return (f"NOT reproduced: stable to t = {final_time:.3f} WITHOUT the ADCF (thesis: diverges from the leading-edge "
            "singularity even with sigma_sf = 1)")


def symmetric_block(half: float, dx: float) -> float:
    n_half = int(round(half / dx))
    if n_half < 1:
        raise ValueError("the uniform block must be at least one cell on each side of the origin")
    return n_half * dx


def build_mesh(args: argparse.Namespace):
    bx = symmetric_block(args.block_x, args.dx)
    by = symmetric_block(args.block_y, args.dx)
    if bx >= args.domain or by >= args.domain:
        raise ValueError("the uniform block must lie inside the domain")
    x, dxdxi, ix = build_analytic_stretched_axis(-bx, bx, -args.domain, args.domain, args.dx, args.q0, args.npml, k2_mode="revised")
    y, dydeta, iy = build_analytic_stretched_axis(-by, by, -args.domain, args.domain, args.dx, args.q0, args.npml, k2_mode="revised")
    mesh = analytic_mesh_2d(x, dxdxi, y, dydeta) if args.metrics == "analytic" else block_stretched_mesh_2d(x, y, args.dx)
    info = {"block": [[-bx, bx], [-by, by]], "nx": int(x.size), "ny": int(y.size), "n_stretch_x": int(ix.n_stretch_hi),
            "n_stretch_y": int(iy.n_stretch_hi), "k2_x": float(ix.k2_hi), "k2_y": float(iy.k2_hi),
            "metric_max_x": float(ix.metric_max), "metric_max_y": float(iy.metric_max), "metrics": args.metrics}
    return mesh, x, y, info


def build_config(args: argparse.Namespace, nx: int, ny: int, shape_file: str) -> CaseConfig2D:
    dt = args.cfl * args.dx / (1.0 + args.mach)
    return CaseConfig2D(
        nx=nx, ny=ny, npml=args.npml, delta_override=args.dx, mesh_mode="uniform",
        cfl=args.cfl, mach=args.mach, gamma=1.4, ns_flag=0,
        total_steps=max(1, int(round(args.total_time / dt))), save_every=max(1, int(round(0.5 / dt))),
        shape_file=shape_file, shape_closed=False, aoa_degrees=args.aoa, centre=(0.0, 0.0, 0.0),
        distri_flag=args.kernel, source_flag=0, perturbation_flag=0, body_moving_flag=0,
        coupled_flag=0 if args.no_coupled else 1, solid_damping_flag=0, ib_heat_flag=0,
        filter_enabled=True, coupled_filter_enabled=bool(args.coupled_filter), filter_interval=args.filter_interval, filter_stencil_flag=2,
        filter_sigma=args.filter_sigma, filter_sigma_floor=args.filter_sigma, filter_schedule="step", filter_start_time=1.0e30,
        filter_metric_consistent=(args.filter_form == "metric"),
        dc_filter_flag=1 if args.adcf == "on" else 0, dc_threshold=args.dc_threshold, dc_stencil_flag=2, dc_sensor_flag=0,
        sigma0=20.0, pml_alpha=4.0, total_time=args.total_time,
        backend=args.backend, device=args.device, use_cuda_graphs=not args.no_cuda_graphs, stage_kernel=args.stage_kernel,
    )


def plate_segment(args: argparse.Namespace) -> np.ndarray:
    """End points of the rotated plate (for drawing)."""

    a = -math.radians(args.aoa)
    ends = np.array([[-0.5, 0.0], [0.5, 0.0]])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return ends @ rot.T


def panel_window(snap: dict) -> np.ndarray:
    """The u field of a snapshot restricted to the plotted window [-0.5, 0.5]^2."""

    xs, ys = snap["x"], snap["y"]
    return snap["u"][np.ix_(np.abs(ys) <= 0.5, np.abs(xs) <= 0.5)]


def range_label(lo: float, hi: float, is_thesis: bool) -> str:
    """How the plotted u colour range relates to the thesis colour bar (never silently the fallback)."""

    if is_thesis:
        return f"u range {lo:.2f}..{hi:.2f} (thesis Fig. 31 colour bar)"
    return f"u range {lo:.3f}..{hi:.3f} (DATA range; the thesis bar {THESIS_U_RANGE[0]:g}..{THESIS_U_RANGE[1]:g} would clip this field)"


def draw_panel(ax, snap: dict, plate: np.ndarray, title: str, u_range: tuple[float, float, bool] | None = None,
               label_range: bool = True):
    """u contours in [-0.5, 0.5]^2 with the plate and the sigma^DC > 0 contour; the title states the colour
    range used (the thesis bar only when the data fall inside it, else the data range, labelled as such).
    ``u_range`` = ``(lo, hi, is_thesis)`` shares one range between panels (``make_comparison``, which then
    carries the label in the figure title: ``label_range=False``)."""

    import matplotlib.pyplot as plt  # noqa: F401

    xs, ys = snap["x"], snap["y"]
    si = np.abs(xs) <= 0.5
    sj = np.abs(ys) <= 0.5
    u = snap["u"][np.ix_(sj, si)]
    lo, hi, is_thesis = choose_u_range(u) if u_range is None else u_range
    levels = np.linspace(lo, hi, 21)
    cf = ax.contourf(xs[si], ys[sj], np.clip(u, lo, hi), levels=levels, cmap="viridis", extend="both")
    sig = np.maximum(snap["sigma_dc_x"], snap["sigma_dc_y"])[np.ix_(sj, si)]
    if np.any(sig > 0.0):
        ax.contour(xs[si], ys[sj], (sig > 0.0).astype(float), levels=[0.5], colors="white", linewidths=1.2)
    ax.plot(plate[:, 0], plate[:, 1], color="black", lw=2.0)
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.5, 0.5)
    ax.set_title(title + ("\n" + range_label(lo, hi, is_thesis) if label_range else ""), fontsize=8)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    return cf


def load_snapshot_for_plot(case_dir: Path) -> tuple[dict, str] | None:
    summ_path = case_dir / "adcf_summary.json"
    if not summ_path.exists():
        return None
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    snaps = sorted((case_dir / "snapshots").glob("snap_*.npz"))
    last = case_dir / "snapshots" / "last_finite.npz"
    if summ.get("blow_up_time") is not None and last.exists():
        path = last
        tag = f"last finite state t = {summ.get('last_finite_time'):.3f} (blow-up at t = {summ['blow_up_time']:.3f})"
    elif snaps:
        path = snaps[-1]
        tag = "t = {:.3f}".format(float(np.load(path)["time"]))
    elif last.exists():
        # stable run without requested snapshots: the final state
        path = last
        tag = "t = {:.3f}".format(float(np.load(path)["time"]))
    else:
        return None
    with np.load(path) as d:
        snap = {k: d[k] for k in d.files}
    return snap, tag


def make_comparison(on_dir: Path, off_dir: Path, plate: np.ndarray, out_path: Path) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    off = load_snapshot_for_plot(off_dir)
    on = load_snapshot_for_plot(on_dir)
    if off is None or on is None:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    # one colour range for both panels (one colour bar): chosen from the two plotted fields together
    shared = choose_u_range(np.concatenate([panel_window(off[0]).ravel(), panel_window(on[0]).ravel()]))
    draw_panel(axes[0], off[0], plate, f"(a) Without ADCF, {off[1]}", u_range=shared, label_range=False)
    cf = draw_panel(axes[1], on[0], plate, f"(b) ADCF, {on[1]} (white: sigma_DC > 0)", u_range=shared, label_range=False)
    fig.colorbar(cf, ax=axes, shrink=0.8, label="u")
    fig.suptitle("Flat plate Ma 0.2, AoA 5 deg, r_th 1e-5, sigma_sf 1 (thesis Fig. 31)\n" + range_label(*shared), fontsize=10)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def run(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output) if args.output else OUTPUT_ROOT / f"adcf_plate_{args.adcf}"
    snap_dir = output_dir / "snapshots"
    output_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(exist_ok=True)
    plate = plate_segment(args)
    if args.plot_only:
        ok = make_comparison(output_dir, Path(args.compare_dir), plate, output_dir / "fig31_comparison.png") if args.compare_dir else False
        print(f"plot-only: comparison {'written' if ok else 'not possible'}", flush=True)
        return {"plot_only": True, "comparison": ok}
    for old in snap_dir.glob("*.npz"):
        old.unlink()

    mesh, x_host, y_host, mesh_info = build_mesh(args)
    n_points = args.n_points or max(2, lagrangian_count(1.0, args.dx, args.ds_ratio))
    shape_path = write_flat_plate_shape(output_dir / "plate_shape.dat", chord=1.0, n_points=n_points)
    config = build_config(args, x_host.size, y_host.size, str(shape_path))
    previous_operator = ibmod.DEFAULT_IB_OPERATOR
    ibmod.DEFAULT_IB_OPERATOR = args.ib_operator
    try:
        solver = Solver2D.initialize(config, mesh=mesh)
    finally:
        ibmod.DEFAULT_IB_OPERATOR = previous_operator
    state = solver.state
    b = state.backend
    xp = b.xp
    py, px = config.physical_slice
    dt = config.dt
    total_steps = config.total_steps if args.steps is None else args.steps
    ws = dc_workspace_buffers(state)  # sigma^DC buffers (zero when the filter is off)
    n_phys = (config.ny - 2 * config.npml) * (config.nx - 2 * config.npml)
    snapshot_steps = {max(1, int(round(t / dt))): t for t in args.snapshot_times}
    np.savez(output_dir / "mesh_axes.npz", x=x_host[px], y=y_host[py], x_full=x_host, y_full=y_host, dx=args.dx, npml=args.npml)
    np.savez(output_dir / "ib_points.npz", points=solver.ib.points, normals=solver.ib.normals, cell_s=solver.ib.cell_s)

    def snapshot(path: Path) -> None:
        np.savez(path, time=solver.time, iteration=solver.iteration, x=x_host[px], y=y_host[py],
                 u=b.to_numpy(state.u[py, px]).astype(np.float32), v=b.to_numpy(state.v[py, px]).astype(np.float32),
                 p=b.to_numpy(state.p[py, px]).astype(np.float32),
                 sigma_dc_x=b.to_numpy(ws.dc_sigma_x[py, px]).astype(np.float32),
                 sigma_dc_y=b.to_numpy(ws.dc_sigma_y[py, px]).astype(np.float32), plate=plate)

    keep_u = b.zeros(state.u.shape); keep_sx = b.zeros(state.u.shape); keep_sy = b.zeros(state.u.shape)
    keep_p = b.zeros(state.u.shape); keep_v = b.zeros(state.u.shape)
    keep_time = 0.0
    series = {"t": [], "max_abs_u": [], "p_min": [], "p_max": [], "frac_sigma_x_pos": [], "frac_sigma_y_pos": []}
    blow_up_time = None
    path_name = None
    print(f"ADCF plate ({args.adcf}): grid {config.nx}x{config.ny} (physical {config.nx - 2 * args.npml}x{config.ny - 2 * args.npml}), "
          f"dx={args.dx:g}, dt={dt:.6f}, steps={total_steps}, plate points={n_points}, AoA={args.aoa:g}, Ma={args.mach:g}, "
          f"sigma_sf={args.filter_sigma:g} every {config.filter_interval} step(s), r_th={args.dc_threshold:g}, "
          f"coupled={config.coupled_flag}, backend={config.backend}/{config.device}",
          flush=True)
    t_wall0 = walltime.time()
    interval_t0 = t_wall0
    log_every = max(1, int(round(args.log_every / dt)))
    for step in range(1, total_steps + 1):
        solver.step()
        if path_name is None:
            path_name = "cuda-graph" if solver.graph_stepper else "eager"
            print(f"  solver path: {path_name}", flush=True)
        check = step % args.nan_check_every == 0 or step == total_steps or step in snapshot_steps
        if check:
            diag = solver.diagnostics()
            max_u = float(xp.max(xp.abs(state.u[py, px])))
            fx = float((ws.dc_sigma_x[py, px] > 0.0).sum()) / n_phys
            fy = float((ws.dc_sigma_y[py, px] > 0.0).sum()) / n_phys
            if diag["has_nan"] or not math.isfinite(max_u):
                blow_up_time = float(solver.time)
                print(f"  !! NaN at step {step}, t={solver.time:.4f} -> blow-up recorded; last finite state t={keep_time:.4f}", flush=True)
                state.u[...] = keep_u; state.v[...] = keep_v; state.p[...] = keep_p
                ws.dc_sigma_x[...] = keep_sx; ws.dc_sigma_y[...] = keep_sy
                saved_time = solver.time
                solver.time = keep_time
                snapshot(snap_dir / "last_finite.npz")
                solver.time = saved_time
                break
            series["t"].append(float(solver.time)); series["max_abs_u"].append(max_u)
            series["p_min"].append(float(diag["p_min"])); series["p_max"].append(float(diag["p_max"]))
            series["frac_sigma_x_pos"].append(fx); series["frac_sigma_y_pos"].append(fy)
            keep_u[...] = state.u; keep_v[...] = state.v; keep_p[...] = state.p
            keep_sx[...] = ws.dc_sigma_x; keep_sy[...] = ws.dc_sigma_y
            keep_time = float(solver.time)
            if step in snapshot_steps:
                snapshot(snap_dir / f"snap_{len(list(snap_dir.glob('snap_*.npz'))):03d}.npz")
            if step % log_every == 0 or step == total_steps:
                elapsed = walltime.time() - interval_t0; interval_t0 = walltime.time()
                print(f"  step {step:6d}/{total_steps}  t={solver.time:8.4f}  p=[{diag['p_min']:.4f},{diag['p_max']:.4f}]  "
                      f"max|u|={max_u:.4f}  sigmaDC>0: {100 * fx:.3f}% / {100 * fy:.3f}%  nan={int(diag['has_nan'])}  "
                      f"({elapsed / log_every * 1000.0:.1f} ms/step)", flush=True)
    wall = walltime.time() - t_wall0
    if blow_up_time is None:
        snapshot(snap_dir / "last_finite.npz")
        keep_time = float(solver.time)
    # verdict against the thesis's expectation (the sigma fields hold the last finite state after a blow-up)
    completed = blow_up_time is None and solver.iteration >= config.total_steps
    loc = sigma_dc_localisation(b.to_numpy(ws.dc_sigma_x[py, px]), b.to_numpy(ws.dc_sigma_y[py, px]), x_host[px], y_host[py], plate)
    outcome = classify_outcome(args.adcf == "on", blow_up_time, float(solver.time), args.total_time, completed, loc)
    with np.load(snap_dir / "last_finite.npz") as d:
        xs_, ys_ = d["x"], d["y"]
        u_win = d["u"][np.ix_(np.abs(ys_) <= 0.5, np.abs(xs_) <= 0.5)]
    u_lo, u_hi, u_is_thesis = choose_u_range(u_win)
    summary = {
        "adcf": args.adcf == "on", "dc_threshold": args.dc_threshold, "dx": args.dx, "aoa_deg": args.aoa, "mach": args.mach,
        "cfl": args.cfl, "filter_sigma": args.filter_sigma, "filter_interval": int(config.filter_interval),
        "filter_form": args.filter_form, "coupled": config.coupled_flag,
        "outcome": outcome, "completed": bool(completed), "sigma_dc_localisation": loc,
        "u_range_used": {"lo": u_lo, "hi": u_hi, "is_thesis_colour_bar": bool(u_is_thesis), "thesis_colour_bar": list(THESIS_U_RANGE)},
        "thesis_unspecified": thesis_unspecified(),
        "driver_choices": {"dx": args.dx, "cfl": args.cfl, "kernel_distri_flag": args.kernel, "n_plate_points": int(n_points),
                           "ds_ratio": args.ds_ratio, "domain_half_width": args.domain, "npml": args.npml, "q0": args.q0,
                           "filter_sigma": args.filter_sigma, "filter_interval": int(config.filter_interval),
                           "coupled_forcing": int(config.coupled_flag), "start": "uniform impulsive", "total_time": args.total_time},
        "blow_up_time": blow_up_time, "last_finite_time": keep_time, "final_time": float(solver.time), "steps": int(solver.iteration),
        "total_steps_requested": int(total_steps), "dt": dt, "nx": config.nx, "ny": config.ny, "n_plate_points": int(n_points),
        "path": path_name, "ms_per_step": 1000.0 * wall / max(solver.iteration, 1), "mesh": mesh_info,
        "max_abs_u_final": (series["max_abs_u"][-1] if series["max_abs_u"] else None),
        "sigma_dc_positive_fraction_final": (max(series["frac_sigma_x_pos"][-1], series["frac_sigma_y_pos"][-1]) if series["t"] else None),
        "series": series, "config": dataclasses.asdict(config), "args": vars(args), "output_dir": str(output_dir),
        "thesis_expectation": ("stable, sigma_DC > 0 only near the leading / trailing edge" if args.adcf == "on"
                               else "diverges from the leading-edge singularity even with sigma_sf = 1"),
    }
    (output_dir / "adcf_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    # single-panel figure of this run
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded = load_snapshot_for_plot(output_dir)
    if loaded is not None:
        fig, ax = plt.subplots(figsize=(6, 5.5))
        cf = draw_panel(ax, loaded[0], plate, f"{'ADCF' if args.adcf == 'on' else 'Without ADCF'}, {loaded[1]}")
        fig.colorbar(cf, ax=ax, shrink=0.85, label="u")
        fig.tight_layout(); fig.savefig(output_dir / "fig31_panel.png", dpi=120); plt.close(fig)
    if args.compare_dir:
        other = Path(args.compare_dir)
        on_dir, off_dir = (output_dir, other) if args.adcf == "on" else (other, output_dir)
        ok = make_comparison(on_dir, off_dir, plate, output_dir / "fig31_comparison.png")
        print(f"  comparison figure {'written' if ok else 'skipped (other run incomplete)'}: {output_dir / 'fig31_comparison.png'}", flush=True)
    print(f"Done: ADCF {args.adcf}, blow-up {'none' if blow_up_time is None else f'at t={blow_up_time:.4f}'}, final t={solver.time:.4f}, "
          f"{summary['ms_per_step']:.1f} ms/step ({path_name}) -> {output_dir}", flush=True)
    print(f"  outcome vs thesis Fig. 31: {outcome}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adcf", choices=["on", "off"], default="on", help="adaptive discontinuity-capturing filter (thesis Fig. 31 b / a)")
    parser.add_argument("--dc-threshold", type=float, default=1.0e-5, help="r_th of thesis (3.10) (Fig. 31: 1e-5)")
    parser.add_argument("--dx", type=float, default=0.01)
    parser.add_argument("--domain", type=float, default=3.0, help="physical half width (domain [-domain, domain]^2)")
    parser.add_argument("--block-x", type=float, default=0.75, help="uniform block half width in x")
    parser.add_argument("--block-y", type=float, default=0.5, help="uniform block half width in y")
    parser.add_argument("--q0", type=float, default=1.02)
    parser.add_argument("--npml", type=int, default=24)
    parser.add_argument("--metrics", choices=["analytic", "drp7"], default="analytic")
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument("--mach", type=float, default=0.2)
    parser.add_argument("--aoa", type=float, default=5.0)
    parser.add_argument("--kernel", type=int, default=5, help="delta kernel distri_flag (5 = Peskin phi)")
    parser.add_argument("--ds-ratio", type=float, default=0.95)
    parser.add_argument("--n-points", type=int, default=None)
    parser.add_argument("--filter-sigma", type=float, default=1.0, help="background filter strength (thesis Table 5: 1.0)")
    parser.add_argument("--filter-interval", type=int, default=1,
                        help="steps between background filter applications (thesis Table 5: every step)")
    parser.add_argument("--filter-form", choices=["thesis", "metric"], default="thesis")
    parser.add_argument("--coupled-filter", action="store_true")
    parser.add_argument("--no-coupled", action="store_true", help="once-per-step forcing (Table 5 predictor-corrector reading)")
    parser.add_argument("--total-time", type=float, default=20.0)
    parser.add_argument("--snapshot-times", type=float, nargs="*", default=[1.0, 2.0, 5.0, 10.0, 20.0])
    parser.add_argument("--nan-check-every", type=int, default=10)
    parser.add_argument("--log-every", type=float, default=0.5, help="log interval in time units")
    parser.add_argument("--steps", type=int, default=None, help="override the step count (smoke tests)")
    parser.add_argument("--backend", default="torch", choices=["numpy", "torch"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--stage-kernel", default="auto", choices=["auto", "reference", "triton", "cute_dsl"])
    parser.add_argument("--ib-operator", choices=["sparse", "dense"], default="sparse")
    parser.add_argument("--compare-dir", default=None, help="directory of the run with the other --adcf setting (two-panel figure)")
    parser.add_argument("--plot-only", action="store_true", help="only (re)build the comparison figure from existing outputs")
    parser.add_argument("--output", default=None, help="output directory (default output/thesis_ch3/adcf_plate_<on|off>)")
    return parser


def main(argv: list[str] | None = None) -> dict:
    result = run(build_parser().parse_args(argv))
    print({k: result[k] for k in ("adcf", "blow_up_time", "final_time", "steps", "ms_per_step", "path", "nx", "ny", "outcome") if k in result}, flush=True)
    return result


if __name__ == "__main__":
    main()
