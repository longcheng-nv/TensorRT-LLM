"""Transversely oscillating cylinder in quiescent fluid (Ma = 0), inviscid Euler.

Case
----
* Free stream Ma = 0 (still fluid), 2D inviscid Euler, strict Core2D path.
* Rigid circular cylinder, diameter D = 1, forced sinusoidal transverse motion
      y_c(t) = Am * sin(W * t),   Am = 0.3*D = 0.3,   W = 0.1
  via the prescribed-motion branch ``body_moving_flag=1``: displacement =
  aratio*sin(2*pi*fratio*f0*(t - t0)) with aratio=0.3, fratio=1, f0=W/(2*pi).
* Period T = 2*pi/W = 62.83; the run covers 2 periods. kD = W*D/c = 0.1, so the
  cylinder is an acoustically compact dipole: the in-domain field is dominated
  by the incompressible oscillatory near field (pressure lobes of opposite
  sign above/below the cylinder), with the radiated wavelength (62.8 D) far
  larger than the domain; the PML absorbs the outgoing component.
* Max wall speed Am*W = 0.03 (Mach 0.03) - linear-acoustics regime.
* The moving body exercises the per-step ``refresh_ib_operators`` rebuild
  (the effect windows and the effect matrix are rebuilt every step and follow
  the instantaneous geometry).
* Uniform mesh dx = 0.08 (12.5 cells across D) on [-6, 6]^2 with 24 PML cells,
  CFL 0.4; sub-stage coupled IB forcing, no interior solid damping, constant
  filter sigma 0.2 every 2 steps.

The script has no command-line options (edit ``oscillating_cylinder_config``
to change the case):
    python examples/run_oscillating_cylinder_ma0.py

Outputs (default ``output/oscillating_cylinder_ma0/``)
------------------------------------------------------
* ``pressure_fields/dp_step_*.npy`` (p - p0) and ``velocity_fields/vmag_step_*.npy``
* ``diagnostics.npy`` (incl. cl/cd = sign-flipped raw force at Ma=0, and y_c)
* ``pressure_dipole.gif``  -- p - p0 with the cylinder drawn at its instantaneous position
* ``velocity_ma0.gif``     -- |u| ditto
* ``oscillating_cylinder_ma0.gif`` -- side-by-side
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from pycartcaas.core2d import CaseConfig2D, Solver2D

OUTPUT_DIR = ROOT / "output" / "oscillating_cylinder_ma0"

AM = 0.3          # oscillation amplitude, 0.3*D
W = 0.1           # angular velocity of the sinusoidal motion
PERIODS = 2.0     # simulated duration in oscillation periods


def oscillating_cylinder_config() -> CaseConfig2D:
    npml = 24
    length = 12.0                     # [-6, 6]^2 physical domain
    dx = 0.08                         # 12.5 cells across D; displacement = 3.75 cells
    n_phys = round(length / dx)
    period = 2.0 * np.pi / W
    total_time = PERIODS * period
    cfl = 0.4
    dt = cfl * dx                     # Ma = 0
    total_steps = int(round(total_time / dt))

    return CaseConfig2D(
        nx=n_phys + 2 * npml,
        ny=n_phys + 2 * npml,
        npml=npml,
        length_x=length,
        length_y=length,
        mesh_mode="uniform",
        cfl=cfl,
        mach=0.0,
        total_steps=total_steps,
        save_every=max(1, total_steps // 100),
        cylinder_radius=0.5,
        cylinder_points=round(2.0 * np.pi * 0.5 / dx),
        # forced transverse oscillation: y = AM*sin(W*t)
        body_moving_flag=1,
        aratio=AM,
        fratio=1.0,
        f0=W / (2.0 * np.pi),
        body_start_time=0.0,
        # still fluid, no acoustic source
        source_flag=0,
        perturbation_flag=0,
        # sub-stage IB forcing; no interior damping (as in the thesis, the
        # fictitious fluid inside the body follows the governing equations).
        coupled_flag=1,
        solid_damping_flag=0,
        # wall speed is Mach 0.03 -> gentle constant filtering suffices
        filter_enabled=True,
        filter_interval=2,
        filter_stencil_flag=2,
        filter_sigma=0.2,
        filter_start_time=1.0e4,
        sigma0=20.0,
        gif_fps=15,
    )


def run_case(config: CaseConfig2D | None = None, output_dir: Path | None = None):
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    config = config or oscillating_cylinder_config()
    solver = Solver2D.initialize(config)
    p0 = config.p_inlet

    py, px = config.physical_slice
    mesh_x = np.asarray(solver.state.mesh_x)[px]
    mesh_y = np.asarray(solver.state.mesh_y)[py]

    dp_frames, v_frames, times, yc_hist, diags = [], [], [], [], []

    def capture():
        s = solver.state
        dp_frames.append((np.asarray(s.p) - p0)[py, px].copy())
        v_frames.append(np.sqrt(np.asarray(s.u) ** 2 + np.asarray(s.v) ** 2)[py, px].copy())
        times.append(solver.time)
        yc_hist.append(AM * np.sin(W * solver.time))

    capture()
    print(
        f"Oscillating cylinder: Am={AM}, W={W}, T={2*np.pi/W:.2f}, "
        f"grid={config.nx}x{config.ny}, dt={config.dt:.4f}, steps={config.total_steps}"
    )
    for step in range(1, config.total_steps + 1):
        solver.step()
        if step % config.save_every == 0 or step == config.total_steps:
            capture()
            d = solver.diagnostics()
            d["y_c"] = yc_hist[-1]
            diags.append(d)
            if (len(diags) % 10) == 1 or step == config.total_steps:
                print(
                    f"  step {step:5d}/{config.total_steps} t={solver.time:7.2f} "
                    f"y_c={d['y_c']:+.3f} |dp|max={np.abs(dp_frames[-1]).max():.2e} "
                    f"cl={d['cl']:+.3e} nan={int(d['has_nan'])}"
                )
            if d["has_nan"]:
                print("  !! NaN, stopping"); break

    _write_outputs(config, mesh_x, mesh_y, dp_frames, v_frames, times, yc_hist, diags, output_dir)
    return {"frames": len(dp_frames), "final": diags[-1] if diags else {}, "output_dir": str(output_dir)}


def _write_outputs(config, mesh_x, mesh_y, dp_frames, v_frames, times, yc_hist, diags, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("pressure_fields", "velocity_fields"):
        d = output_dir / sub
        d.mkdir(exist_ok=True)
        for old in d.glob("*.npy"):
            old.unlink()
    for i, (dp, v) in enumerate(zip(dp_frames, v_frames)):
        np.save(output_dir / "pressure_fields" / f"dp_step_{i:04d}.npy", dp)
        np.save(output_dir / "velocity_fields" / f"vmag_step_{i:04d}.npy", v)
    np.save(output_dir / "diagnostics.npy", np.array(diags, dtype=object))

    dp_stack, v_stack = np.stack(dp_frames), np.stack(v_frames)
    extent = [float(mesh_x[0]), float(mesh_x[-1]), float(mesh_y[0]), float(mesh_y[-1])]
    # symmetric fixed color range for the dipole; skip the initial transient frames
    tail = dp_stack[len(dp_stack) // 4:]
    dp_lim = float(np.percentile(np.abs(tail), 99.5))
    v_hi = float(np.percentile(v_stack[len(v_stack) // 4:], 99.5))

    _render(output_dir / "pressure_dipole.gif", dp_stack, times, yc_hist, extent, config,
            cmap="coolwarm", vmin=-dp_lim, vmax=dp_lim,
            cbar=r"p - p$_0$", title=f"Oscillating cylinder  Am={AM}, W={W}  |  pressure perturbation")
    _render(output_dir / "velocity_ma0.gif", v_stack, times, yc_hist, extent, config,
            cmap="turbo", vmin=0.0, vmax=v_hi,
            cbar="|u|", title=f"Oscillating cylinder  Am={AM}, W={W}  |  velocity magnitude")
    _render_combined(output_dir / "oscillating_cylinder_ma0.gif", dp_stack, v_stack, times,
                     yc_hist, extent, config, dp_lim, v_hi)
    print(f"Wrote GIFs and fields to {output_dir}")


def _cyl(ax, yc, r):
    c = Circle((0.0, yc), r, facecolor="0.15", edgecolor="black", lw=1.2, zorder=5)
    ax.add_patch(c)
    return c


def _render(path, stack, times, ycs, extent, config, *, cmap, vmin, vmax, cbar, title):
    fig, ax = plt.subplots(figsize=(7.4, 6.2), dpi=110)
    im = ax.imshow(stack[0], origin="lower", extent=extent, aspect="equal",
                   cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
    circ = _cyl(ax, ycs[0], config.cylinder_radius)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ttl = ax.set_title(f"{title}\nt = {times[0]:.2f}   y_c = {ycs[0]:+.3f}")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.set_label(cbar)
    fig.tight_layout()

    def update(k):
        im.set_data(stack[k])
        circ.center = (0.0, ycs[k])
        ttl.set_text(f"{title}\nt = {times[k]:.2f}   y_c = {ycs[k]:+.3f}")
        return im, circ, ttl

    FuncAnimation(fig, update, frames=len(stack), interval=1000 / config.gif_fps, blit=False)\
        .save(path, writer=PillowWriter(fps=config.gif_fps))
    plt.close(fig)


def _render_combined(path, dp_stack, v_stack, times, ycs, extent, config, dp_lim, v_hi):
    fig, (axp, axv) = plt.subplots(1, 2, figsize=(12.8, 5.6), dpi=110)
    imp = axp.imshow(dp_stack[0], origin="lower", extent=extent, aspect="equal",
                     cmap="coolwarm", vmin=-dp_lim, vmax=dp_lim, interpolation="bilinear")
    imv = axv.imshow(v_stack[0], origin="lower", extent=extent, aspect="equal",
                     cmap="turbo", vmin=0.0, vmax=v_hi, interpolation="bilinear")
    circs = [_cyl(axp, ycs[0], config.cylinder_radius), _cyl(axv, ycs[0], config.cylinder_radius)]
    for ax in (axp, axv):
        ax.set_xlabel("x"); ax.set_ylabel("y")
    axp.set_title(r"pressure perturbation  p - p$_0$")
    axv.set_title("velocity magnitude  |u|")
    fig.colorbar(imp, ax=axp, fraction=0.046, pad=0.02)
    fig.colorbar(imv, ax=axv, fraction=0.046, pad=0.02)
    sup = fig.suptitle(f"Oscillating cylinder, Ma=0, y_c = {AM}*sin({W}*t)    t = {times[0]:.2f}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    def update(k):
        imp.set_data(dp_stack[k]); imv.set_data(v_stack[k])
        for c in circs:
            c.center = (0.0, ycs[k])
        sup.set_text(f"Oscillating cylinder, Ma=0, y_c = {AM}*sin({W}*t)    t = {times[k]:.2f}")
        return imp, imv, sup

    FuncAnimation(fig, update, frames=len(dp_stack), interval=1000 / config.gif_fps, blit=False)\
        .save(path, writer=PillowWriter(fps=config.gif_fps))
    plt.close(fig)


if __name__ == "__main__":
    print(run_case())
