"""Post-process the Re=200 N-S cylinder run into report animations and plots.

Inputs come from ``run_ns_cylinder_re200_ma03.py`` (frames on the stretched
mesh + per-step force history). Produces, in the case output directory:

* ``pressure_fluct_re200.gif``   p' = p - p_inf contours (coolwarm, small
                                  symmetric range), near-field view
* ``schlieren_re200.gif``        schlieren-style |p'| clipped to a small range
                                  (gray, full [-10,10] domain) so the acoustic
                                  waves radiated by the shedding are visible
* ``velocity_re200.gif``         |u| near-field view
* ``forces_re200.png``           C_D / C_L history + C_L spectrum (Strouhal)
* ``preview_final_frame.png``    final p' + schlieren + |u| snapshot
* ``metrics.npz``                St, mean C_D, C_L amplitude
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

P_INF = 1.0 / 1.4  # nondimensional p_inlet = 1/gamma
MACH = 0.3
RADIUS = 0.5
REYNOLDS = 200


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


def compute_strouhal(t: np.ndarray, cl: np.ndarray, t_start: float) -> tuple[float, float, float]:
    """Return (St, f_peak, cl_amplitude) from the cl signal past t_start.

    The FFT is zero-padded 16x so the spectral peak (hence St) is resolved far
    below the raw 1/T_window bin width of the statistics window.
    """

    mask = t >= t_start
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", default=str(ROOT / "output" / "ns_cylinder_re200_ma03"))
    parser.add_argument("--gif-start-time", type=float, default=200.0,
                        help="first frame time included in the animations")
    parser.add_argument("--gif-stride", type=int, default=1)
    parser.add_argument("--st-start-time", type=float, default=150.0,
                        help="start of the window used for St / mean C_D")
    parser.add_argument("--fluct-range", type=float, default=0.03,
                        help="symmetric p' color range for the fluctuation view")
    parser.add_argument("--schlieren-range", type=float, default=0.004,
                        help="|p'| clip range for the schlieren view")
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()

    case = Path(args.case_dir)
    axes = np.load(case / "mesh_axes.npz")
    x, y = axes["x"], axes["y"]
    hist = np.load(case / "history.npz")
    t, cl, cd = hist["t"], hist["cl"], hist["cd"]

    frame_files = sorted((case / "pressure_fields").glob("pressure_step_*.npy"))
    n_frames = len(frame_files)
    # Frame k corresponds to t = k * FRAME_DT (frame 0 is the initial state).
    frame_dt = t[-1] / (n_frames - 1)
    first = int(round(args.gif_start_time / frame_dt))
    indices = list(range(min(first, n_frames - 1), n_frames, args.gif_stride))
    times = [k * frame_dt for k in indices]
    print(f"{n_frames} frames on disk, frame_dt={frame_dt:.3f}; animating {len(indices)} frames "
          f"from t={times[0]:.1f} to t={times[-1]:.1f}")

    p_stack = np.stack([np.load(frame_files[k]) for k in indices]).astype(np.float64) - P_INF
    v_files = sorted((case / "velocity_fields").glob("vmag_step_*.npy"))
    v_stack = np.stack([np.load(v_files[k]) for k in indices]).astype(np.float64)

    render_gif(
        case / "pressure_fluct_re200.gif", x, y, p_stack, times,
        cmap="coolwarm", vmin=-args.fluct_range, vmax=args.fluct_range,
        title=f"Cylinder Ma={MACH} Re={REYNOLDS}  |  pressure fluctuation  p - p_inf",
        cbar_label="p - p_inf", xlim=(-3.0, 8.0), ylim=(-4.0, 4.0), fps=args.fps,
    )
    render_gif(
        case / "schlieren_re200.gif", x, y, np.abs(p_stack), times,
        cmap="gray_r", vmin=0.0, vmax=args.schlieren_range,
        title=f"Cylinder Ma={MACH} Re={REYNOLDS}  |  schlieren-style |p - p_inf| (clipped)",
        cbar_label="|p - p_inf|", xlim=(-10.0, 10.0), ylim=(-10.0, 10.0), fps=args.fps,
    )
    render_gif(
        case / "velocity_re200.gif", x, y, v_stack, times,
        cmap="turbo", vmin=0.0, vmax=float(np.percentile(v_stack, 99.8)),
        title=f"Cylinder Ma={MACH} Re={REYNOLDS}  |  velocity magnitude |u|",
        cbar_label="|u|", xlim=(-3.0, 8.0), ylim=(-4.0, 4.0), fps=args.fps,
    )

    # Forces and Strouhal.
    st, f_peak, cl_amp = compute_strouhal(t, cl, args.st_start_time)
    mean_cd = float(cd[t >= args.st_start_time].mean())
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.2), dpi=110)
    axs[0].plot(t, cd, lw=0.8, color="#c23")
    axs[0].set(xlabel="t", ylabel="C_D", title=f"drag coefficient (mean={mean_cd:.3f} for t>{args.st_start_time:g})")
    axs[0].set_ylim(0.0, 3.0)
    axs[1].plot(t, cl, lw=0.8, color="#26c")
    axs[1].set(xlabel="t", ylabel="C_L", title=f"lift coefficient (amplitude~{cl_amp:.3f})")
    mask = t >= args.st_start_time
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
    fig.savefig(case / "forces_re200.png")
    plt.close(fig)

    # Final-frame preview.
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=110)
    im0 = axs[0].pcolormesh(x, y, p_stack[-1], cmap="coolwarm",
                            vmin=-args.fluct_range, vmax=args.fluct_range, shading="auto")
    axs[0].set(xlim=(-3, 8), ylim=(-4, 4), title="p - p_inf")
    im1 = axs[1].pcolormesh(x, y, np.abs(p_stack[-1]), cmap="gray_r",
                            vmin=0.0, vmax=args.schlieren_range, shading="auto")
    axs[1].set(xlim=(-10, 10), ylim=(-10, 10), title="schlieren |p - p_inf|")
    im2 = axs[2].pcolormesh(x, y, v_stack[-1], cmap="turbo",
                            vmin=0.0, vmax=float(np.percentile(v_stack, 99.8)), shading="auto")
    axs[2].set(xlim=(-3, 8), ylim=(-4, 4), title="|u|")
    for ax, im in zip(axs, (im0, im1, im2)):
        _add_cylinder(ax)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"Cylinder Ma={MACH} Re={REYNOLDS}, final frame t={times[-1]:.1f}")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(case / "preview_final_frame.png")
    plt.close(fig)

    np.savez(case / "metrics.npz", strouhal=st, f_peak=f_peak, mean_cd=mean_cd, cl_amplitude=cl_amp)
    print(f"St = {st:.4f} (f = {f_peak:.5f}), mean C_D = {mean_cd:.4f}, C_L amplitude = {cl_amp:.4f}")


if __name__ == "__main__":
    main()
