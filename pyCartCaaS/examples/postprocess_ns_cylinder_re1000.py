"""Post-process the Re=1000 N-S cylinder run into animations and plots.

Inputs come from ``run_ns_cylinder_re1000_ma03.py`` (p/u/v frames, ::2
downsampled on the stretched mesh + per-step force history). Produces, in the
case output directory:

* ``vorticity_re1000.gif``       normalized vorticity  omega* = omega D / U
                                  (coordinate-aware gradients on the stretched
                                  mesh), near-field view
* ``pressure_fluct_re1000.gif``  p' = p - p_inf contours, near-field view
* ``schlieren_re1000.gif``       schlieren-style |p'| clipped small (gray,
                                  full domain) showing radiated acoustic waves
* ``velocity_re1000.gif``        |u| near-field view
* ``forces_re1000.png``          C_D / C_L history + C_L spectrum (Strouhal)
* ``preview_final_frame.png``    final omega* + p' + schlieren + |u| snapshot
* ``metrics.npz``                St, mean C_D, C_L amplitude

Windows: ``--st-start-time`` / ``--st-end-time`` bound the force statistics
``t_start <= t <= t_end`` (end default: the end of the history);
``--gif-start-time`` / ``--gif-end-time`` select the animated frames - the frame
nearest to each bound (end default: the last frame on disk). The end options
restrict the products of a run that continues past the analysis window, e.g.
statistics over [180,420] and animations over [375,420] of a run to t=700:

    python examples/postprocess_ns_cylinder_re1000.py \
        --case-dir output/ns_cylinder_re1000_ma03_long \
        --st-start-time 180 --st-end-time 420 --gif-start-time 375 --gif-end-time 420

When either end option is given, ``metrics.npz`` additionally records
``st_window`` and ``gif_window`` (the realised [first, last] times). The colour
ranges of the views are set with ``--vort-range``, ``--fluct-range`` and
``--schlieren-range``; ``--gif-stride`` and ``--fps`` control the animations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "examples") not in sys.path:
    sys.path.insert(1, str(ROOT / "examples"))
from frame_times import frame_table  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

P_INF = 1.0 / 1.4  # nondimensional p_inlet = 1/gamma
MACH = 0.3
RADIUS = 0.5
REYNOLDS = 1000


def _add_cylinder(ax) -> None:
    ax.add_patch(Circle((0.0, 0.0), RADIUS, facecolor="0.15", edgecolor="black", lw=1.0, zorder=5))


def render_gif(path, x, y, frames, times, *, cmap, vmin, vmax, title, cbar_label,
               xlim, ylim, fps, dpi=100):
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=dpi)
    mesh = ax.pcolormesh(x, y, frames[0], cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    _add_cylinder(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ttl = ax.set_title(f"{title}\nt = {times[0]:.2f}")
    cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(cbar_label)
    fig.tight_layout()

    def update(k):
        mesh.set_array(frames[k].ravel())
        ttl.set_text(f"{title}\nt = {times[k]:.2f}")
        return mesh, ttl

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {path}")


def stats_mask(t: np.ndarray, t_start: float, t_end: float | None = None) -> np.ndarray:
    """Boolean mask of the statistics window ``t_start <= t`` (``<= t_end`` when given; inclusive bounds)."""

    mask = t >= t_start
    if t_end is not None:
        mask = mask & (t <= t_end)
    return mask


def compute_strouhal(t: np.ndarray, cl: np.ndarray, t_start: float,
                     t_end: float | None = None) -> tuple[float, float, float]:
    """Return (St, f_peak, cl_amplitude) from the cl signal past t_start (and up to t_end when given)."""

    mask = stats_mask(t, t_start, t_end)
    if int(mask.sum()) < 2:
        raise SystemExit(f"statistics window [{t_start:g}, {t_end if t_end is None else f'{t_end:g}'}] "
                         f"holds {int(mask.sum())} history samples (history t in [{t[0]:g}, {t[-1]:g}])")
    ts, cls = t[mask], cl[mask]
    cls = cls - cls.mean()
    dt = ts[1] - ts[0]
    n_pad = 16 * ts.size
    freq = np.fft.rfftfreq(n_pad, dt)
    spec = np.abs(np.fft.rfft(cls * np.hanning(ts.size), n=n_pad))
    spec[0] = 0.0
    f_peak = freq[np.argmax(spec)]
    st = f_peak * 1.0 / MACH  # St = f D / U, D=1, U=Ma (sound-speed units)
    amp = np.sqrt(2.0) * cls.std()
    return st, f_peak, amp


def frame_range(times: np.ndarray, start_time: float, end_time: float | None = None) -> tuple[int, int]:
    """Positions ``(first, last)`` in ``times`` of the animated range.

    ``first`` is the frame nearest to ``start_time`` and ``last`` the frame nearest to
    ``end_time``, or the last frame when ``end_time`` is None (the nearest-frame rule on both sides
    selects 91 frames for the window [375,420] at frame_dt ~ 0.5, whether or not the run stops at
    t=420).
    """
    times = np.asarray(times, dtype=float)
    if times.size == 0:
        raise SystemExit("no frames to animate")
    first = int(np.argmin(np.abs(times - start_time)))
    last = times.size - 1 if end_time is None else int(np.argmin(np.abs(times - end_time)))
    if last < first:
        raise SystemExit(f"animation window [{start_time:g}, {end_time:g}] selects no frame "
                         f"(frames span t in [{times[0]:g}, {times[-1]:g}])")
    return first, last


def select_frames(case: Path, gif_start_time: float, gif_stride: int,
                  gif_end_time: float | None = None) -> tuple[list[int], list[float], float]:
    """(frame indices, their physical times, frame spacing) of the animated frames.

    Frame times come from ``frame_times.frame_table`` (sidecar ``fields/frame_times.npz`` or the
    per-frame diagnostics records), which stays exact for the frames of a resumed run past its
    off-grid ``step == total_steps`` capture (a uniform ``k * t_end / (n_frames - 1)`` spacing would
    mislabel them, by up to ~1 time unit). The animation starts at the frame nearest to
    ``gif_start_time`` and ends at the last frame on disk, or at the frame nearest to
    ``gif_end_time`` when given (see :func:`frame_range`).
    """
    tab = frame_table(case, require=("p", "u", "v"))
    if tab.index.size == 0:
        raise SystemExit(f"{case}: no frames in fields/")
    if not tab.exact:
        print(f"WARNING: {case}: frame times partly assumed [{tab.source}]")
    first, last = frame_range(tab.time, gif_start_time, gif_end_time)
    sel = list(range(first, last + 1, gif_stride))
    return [int(tab.index[j]) for j in sel], [float(tab.time[j]) for j in sel], tab.frame_dt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", default=str(ROOT / "output" / "ns_cylinder_re1000_ma03"))
    parser.add_argument("--gif-start-time", type=float, default=100.0,
                        help="first frame time included in the animations (nearest frame)")
    parser.add_argument("--gif-end-time", type=float, default=None,
                        help="last frame time included in the animations (nearest frame; default: the last frame on disk)")
    parser.add_argument("--gif-stride", type=int, default=1)
    parser.add_argument("--st-start-time", type=float, default=90.0,
                        help="start of the window used for St / mean C_D / C_L amplitude")
    parser.add_argument("--st-end-time", type=float, default=None,
                        help="end of the statistics window (inclusive; default: the end of the history)")
    parser.add_argument("--vort-range", type=float, default=5.0,
                        help="symmetric omega*D/U color range for the vorticity view")
    parser.add_argument("--fluct-range", type=float, default=0.05,
                        help="symmetric p' color range for the fluctuation view")
    parser.add_argument("--schlieren-range", type=float, default=0.006,
                        help="|p'| clip range for the schlieren view")
    parser.add_argument("--fps", type=int, default=15)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.gif_end_time is not None and args.gif_end_time < args.gif_start_time:
        raise SystemExit(f"--gif-end-time {args.gif_end_time:g} precedes --gif-start-time {args.gif_start_time:g}")
    if args.st_end_time is not None and args.st_end_time <= args.st_start_time:
        raise SystemExit(f"--st-end-time {args.st_end_time:g} must exceed --st-start-time {args.st_start_time:g}")

    case = Path(args.case_dir)
    axes = np.load(case / "mesh_axes.npz")
    x, y = axes["x_ds"], axes["y_ds"]
    hist = np.load(case / "history.npz")
    t, cl, cd = hist["t"], hist["cl"], hist["cd"]

    fields = case / "fields"
    n_frames = len(list(fields.glob("p_step_*.npy")))
    # frame k is the k-th capture; its time comes from the run's frame record (exact also after a resume)
    indices, times, frame_dt = select_frames(case, args.gif_start_time, args.gif_stride, args.gif_end_time)
    print(f"{n_frames} frames on disk, frame_dt={frame_dt:.3f}; animating {len(indices)} frames "
          f"{indices[0]}..{indices[-1]} from t={times[0]:.1f} to t={times[-1]:.1f}")

    p_stack = np.stack([np.load(fields / f"p_step_{k:05d}.npy") for k in indices]).astype(np.float64) - P_INF
    vort_stack = np.empty((len(indices),) + p_stack.shape[1:])
    vmag_stack = np.empty_like(vort_stack)
    for i, k in enumerate(indices):
        u = np.load(fields / f"u_step_{k:05d}.npy").astype(np.float64)
        v = np.load(fields / f"v_step_{k:05d}.npy").astype(np.float64)
        # omega = dv/dx - du/dy on the (downsampled) stretched mesh; normalize by U/D.
        vort_stack[i] = (np.gradient(v, x, axis=1) - np.gradient(u, y, axis=0)) / MACH
        vmag_stack[i] = np.sqrt(u**2 + v**2)

    render_gif(
        case / "vorticity_re1000.gif", x, y, vort_stack, times,
        cmap="RdBu_r", vmin=-args.vort_range, vmax=args.vort_range,
        title=f"Cylinder Ma={MACH} Re={REYNOLDS}  |  vorticity  omega* = omega D / U",
        cbar_label="omega D / U", xlim=(-2.0, 9.0), ylim=(-3.0, 3.0), fps=args.fps,
    )
    render_gif(
        case / "pressure_fluct_re1000.gif", x, y, p_stack, times,
        cmap="coolwarm", vmin=-args.fluct_range, vmax=args.fluct_range,
        title=f"Cylinder Ma={MACH} Re={REYNOLDS}  |  pressure fluctuation  p - p_inf",
        cbar_label="p - p_inf", xlim=(-3.0, 8.0), ylim=(-4.0, 4.0), fps=args.fps,
    )
    render_gif(
        case / "schlieren_re1000.gif", x, y, np.abs(p_stack), times,
        cmap="gray_r", vmin=0.0, vmax=args.schlieren_range,
        title=f"Cylinder Ma={MACH} Re={REYNOLDS}  |  schlieren-style |p - p_inf| (clipped)",
        cbar_label="|p - p_inf|", xlim=(-6.0, 10.0), ylim=(-10.0, 10.0), fps=args.fps,
    )
    render_gif(
        case / "velocity_re1000.gif", x, y, vmag_stack, times,
        cmap="turbo", vmin=0.0, vmax=float(np.percentile(vmag_stack, 99.8)),
        title=f"Cylinder Ma={MACH} Re={REYNOLDS}  |  velocity magnitude |u|",
        cbar_label="|u|", xlim=(-3.0, 8.0), ylim=(-4.0, 4.0), fps=args.fps,
    )

    # Forces and Strouhal.
    mask = stats_mask(t, args.st_start_time, args.st_end_time)
    window_label = (f"t>{args.st_start_time:g}" if args.st_end_time is None
                    else f"{args.st_start_time:g}<=t<={args.st_end_time:g}")
    st, f_peak, cl_amp = compute_strouhal(t, cl, args.st_start_time, args.st_end_time)
    mean_cd = float(cd[mask].mean())
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.2), dpi=110)
    axs[0].plot(t, cd, lw=0.8, color="#c23")
    axs[0].set(xlabel="t", ylabel="C_D", title=f"drag coefficient (mean={mean_cd:.3f} for {window_label})")
    axs[0].set_ylim(0.0, 3.0)
    axs[1].plot(t, cl, lw=0.8, color="#26c")
    axs[1].set(xlabel="t", ylabel="C_L", title=f"lift coefficient (amplitude~{cl_amp:.3f})")
    sig = cl[mask] - cl[mask].mean()
    n_pad = 16 * sig.size
    freq = np.fft.rfftfreq(n_pad, t[1] - t[0])
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size), n=n_pad))
    spec[0] = 0.0
    axs[2].plot(freq / MACH, spec / spec.max(), lw=1.0, color="#173")
    axs[2].axvline(st, color="0.4", ls="--", lw=0.8)
    axs[2].set(xlabel="St = f D / U", ylabel="normalized |FFT(C_L)|",
               title=f"lift spectrum: St = {st:.3f}", xlim=(0.0, 1.0))
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(case / "forces_re1000.png")
    plt.close(fig)

    # Final-frame preview.
    fig, axs = plt.subplots(1, 4, figsize=(21.0, 4.6), dpi=110)
    im0 = axs[0].pcolormesh(x, y, vort_stack[-1], cmap="RdBu_r",
                            vmin=-args.vort_range, vmax=args.vort_range, shading="auto")
    axs[0].set(xlim=(-2, 9), ylim=(-3, 3), title="omega D / U")
    im1 = axs[1].pcolormesh(x, y, p_stack[-1], cmap="coolwarm",
                            vmin=-args.fluct_range, vmax=args.fluct_range, shading="auto")
    axs[1].set(xlim=(-3, 8), ylim=(-4, 4), title="p - p_inf")
    im2 = axs[2].pcolormesh(x, y, np.abs(p_stack[-1]), cmap="gray_r",
                            vmin=0.0, vmax=args.schlieren_range, shading="auto")
    axs[2].set(xlim=(-6, 10), ylim=(-10, 10), title="schlieren |p - p_inf|")
    im3 = axs[3].pcolormesh(x, y, vmag_stack[-1], cmap="turbo",
                            vmin=0.0, vmax=float(np.percentile(vmag_stack, 99.8)), shading="auto")
    axs[3].set(xlim=(-3, 8), ylim=(-4, 4), title="|u|")
    for ax, im in zip(axs, (im0, im1, im2, im3)):
        _add_cylinder(ax)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"Cylinder Ma={MACH} Re={REYNOLDS}, final frame t={times[-1]:.1f}")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(case / "preview_final_frame.png")
    plt.close(fig)

    metrics = dict(strouhal=st, f_peak=f_peak, mean_cd=mean_cd, cl_amplitude=cl_amp)
    if args.st_end_time is not None or args.gif_end_time is not None:
        # explicit windows: keep them with the numbers (without end options only the four scalars are stored)
        metrics["st_window"] = np.array([float(t[mask][0]), float(t[mask][-1])])
        metrics["gif_window"] = np.array([times[0], times[-1]])
    np.savez(case / "metrics.npz", **metrics)
    window_note = "" if args.st_end_time is None else f"  [statistics window {window_label}]"
    print(f"St = {st:.4f} (f = {f_peak:.5f}), mean C_D = {mean_cd:.4f}, C_L amplitude = {cl_amp:.4f}{window_note}")


if __name__ == "__main__":
    main()
