"""Flow over a stationary circular cylinder at free-stream Mach = 0.3.

This is a *flow-field* test case for the strict single-rank 2D CartCaaS-Py path
(``pycartcaas/core2d``), distinct from the acoustic initial-pulse demo.

Setup
-----
* Uniform free stream ``U = Ma = 0.3`` (non-dimensional, reference sound speed
  ``c_ref = 1``) entering from the left (+x direction).
* A rigid circular cylinder of diameter ``D = 1`` centered at the origin,
  represented by the immersed-boundary (IB) no-penetration slip wall.
* Uniform mesh ``dx = 0.04`` (25 cells across D) on a 12 x 8 physical domain,
  CFL 0.35, t in [0, 10]; high-order filter every 2 steps with sigma 0.5 that
  ramps down after t = 2.
* PML absorbing layers on all sides; the free-stream inlet reference flux is
  handled by the PML correction ``pml_beta = Ma / (1 - Ma^2)``.

Important physics note
----------------------
The strict path solves the *inviscid* 2D Euler equations with a slip-wall IB
(only the wall-normal velocity is forced). It therefore reproduces the
attached, fore/aft-symmetric compressible potential-like flow around the
cylinder and the acoustic start-up transient (which the PML absorbs). It does
**not** model a viscous boundary layer, separation, or Karman vortex shedding —
those need the viscous branch (``ns_flag=1``, see run_ns_cylinder_*).

Default settings (each switchable from the CLI)
-----------------------------------------------
* ``coupled_flag=1``: no-penetration enforced after every LDDRK sub-stage
  (``--no-coupled`` enforces it once per step, which under-predicts scattered
  waves by 10-30% on the exact-solution benchmark).
* ``solid_damping_flag=0``: as in the thesis, the fictitious fluid inside the
  body is left to the governing equations; ``--damping`` enables the Brinkman
  damping of the trapped fluid. Without it the cavity modes of the closed Euler
  cylinder (periods 1.71 / 0.82) ring and radiate: over t in [6, 10] of the
  per-step ``history.npz`` the default configuration (coupled forcing,
  potential start, npml 40) gives a C_D std of 5.87 (0.013 for the IB-only
  force ``cd_ib`` with ``--damping``), a p' rms about the window mean of 7.9e-3
  at (0, 3) (5.0e-4 with damping) and an interior |u| rms (r < 0.45) of 0.14 at
  the final frame / 0.16 averaged over the window frames (0.05 with damping) -
  within the 10 time units of the demo only IB leakage and the filter damp the
  trapped cavity modes. The ringing belongs to the default configuration, so
  every number taken from this demo must state its damping setting.
* potential-flow start with isentropic pressure (smooth start);
  ``--impulsive-start`` starts from the uniform stream instead.
* ``npml=40`` (a 24-cell layer reflects -44 dB at the corners).

``--no-damping`` states the default explicitly (it cannot be combined with
``--damping``); ``--mach``, ``--npml``, ``--backend``, ``--device``,
``--cuda-graphs`` and ``--output`` set the remaining parameters.

Outputs (default ``output/flow_over_cylinder_mach03/``)
-------------------------------------------------------
* ``pressure_fields/pressure_step_*.npy`` and ``velocity_fields/vmag_step_*.npy``
* ``diagnostics.npy``            -- solver diagnostics at every saved frame
* ``history.npz``                -- per-step cl/cd (+ IB / damping parts) and the
  flags that define them
* ``mesh_axes.npz``              -- physical-zone node coordinates + frame times
* ``frame_times.npz``            -- the standard (frame_index, iteration, time, dt)
  sidecar read by ``examples/frame_times.py``
* ``pressure_mach03.gif``        -- pressure field p animation
* ``velocity_mach03.gif``        -- velocity-magnitude |u| animation
* ``flow_over_cylinder_mach03.gif`` -- side-by-side pressure + velocity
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
from matplotlib.patches import Circle, Rectangle

from pycartcaas.core2d import CaseConfig2D, Solver2D
from pycartcaas.core2d.initial_fields import potential_flow_start

OUTPUT_DIR = ROOT / "output" / "flow_over_cylinder_mach03"


def flow_over_cylinder_config(
    mach: float = 0.3,
    *,
    npml: int = 40,
    coupled: bool = True,
    solid_damping: bool = False,
    backend: str = "numpy",
    device: str = "cpu",
    use_cuda_graphs: bool = False,
) -> CaseConfig2D:
    """Uniform-mesh Euler config for external flow over a unit-diameter cylinder."""

    length_x = 12.0
    length_y = 8.0
    dx = 0.04  # 25 cells across D=1; delta-function IB needs >~20 for clean surfaces
    physical_nx = round(length_x / dx)
    physical_ny = round(length_y / dx)

    # Total time long enough for the start-up transient to leave through the PML
    # and the near-field cylinder flow to settle (a few flow-diameters of travel).
    total_time = 10.0
    cfl = 0.35
    delta = dx
    dt = cfl * delta / (1.0 + mach)
    total_steps = int(round(total_time / dt))
    save_every = max(1, total_steps // 100)

    return CaseConfig2D(
        nx=physical_nx + 2 * npml,
        ny=physical_ny + 2 * npml,
        npml=npml,
        length_x=length_x,
        length_y=length_y,
        mesh_mode="uniform",
        cfl=cfl,
        mach=mach,
        gamma=1.4,
        total_steps=total_steps,
        save_every=save_every,
        cylinder_radius=0.5,
        cylinder_points=round(2.0 * np.pi * 0.5 / dx),
        # Pure flow case: no acoustic source pulse, stationary body.
        source_flag=0,
        perturbation_flag=0,
        body_moving_flag=0,
        # fully coupled sub-stage IB forcing (coupled_flag=1);
        # interior solid damping is opt-in only (see module docstring).
        coupled_flag=1 if coupled else 0,
        solid_damping_flag=1 if solid_damping else 0,
        # High-order filter for stability of the compressible start-up.
        # Strategy: start with a LARGE sigma to damp the start-up transient
        # (discontinuity-capturing role), then let the ramp decay it: sigma =
        # filter_sigma while t <= filter_start_time, afterwards
        # max(filter_sigma_floor, filter_sigma*exp(-((T0-t)/T0)^2)).
        filter_enabled=True,
        filter_interval=2,
        filter_stencil_flag=2,
        filter_sigma=0.5,
        filter_start_time=2.0,
        sigma0=20.0,
        gif_fps=15,
        backend=backend,
        device=device,
        use_cuda_graphs=use_cuda_graphs,
    )


def initialize_potential_flow(solver: Solver2D, mach: float, *, isentropic_pressure: bool = True) -> None:
    """Smooth start: compressible potential flow around the cylinder.

    Thin wrapper around :func:`pycartcaas.core2d.initial_fields.potential_flow_start`
    (compressible potential-flow formulas, backend-safe). With
    ``isentropic_pressure=True`` (default) it sets the isentropic pressure
    ``p = p_inlet*rho**gamma`` instead of the uniform ``p = p_inlet``, which
    removes a 17.7% pressure inconsistency at the shoulders (Ma=0.3) and the
    spurious start-up transient it drives.
    """

    potential_flow_start(solver, mach, isentropic_pressure=isentropic_pressure)


def run_case(mach: float = 0.3, config: CaseConfig2D | None = None, use_potential_start: bool = True, output_dir: Path | None = None):
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    config = config or flow_over_cylinder_config(mach)
    solver = Solver2D.initialize(config)
    # Default start: smooth potential flow with isentropic pressure.
    # ``use_potential_start=False`` keeps the uniform stream u=Ma seeded by
    # State2D.allocate (impulsive start).
    if use_potential_start:
        initialize_potential_flow(solver, config.mach)

    py, px = config.physical_slice
    mesh_x = solver.state.backend.to_numpy(solver.state.mesh_x)[px]
    mesh_y = solver.state.backend.to_numpy(solver.state.mesh_y)[py]

    pressure_frames: list[np.ndarray] = []
    velocity_frames: list[np.ndarray] = []
    times: list[float] = []
    diagnostics: list[dict[str, float]] = []

    b = solver.state.backend

    def capture() -> None:
        s = solver.state
        p = b.to_numpy(s.p)[py, px].copy()
        vmag = np.sqrt(b.to_numpy(s.u) ** 2 + b.to_numpy(s.v) ** 2)[py, px].copy()
        pressure_frames.append(p)
        velocity_frames.append(vmag)
        times.append(solver.time)

    capture()  # initial condition
    print(
        f"Flow over cylinder: Ma={config.mach}, grid={config.nx}x{config.ny} "
        f"(physical {config.nx - 2*config.npml}x{config.ny - 2*config.npml}), "
        f"dt={config.dt:.5f}, steps={config.total_steps}, save_every={config.save_every}, "
        f"coupled={config.coupled_flag}, damping={config.solid_damping_flag}, "
        f"start={'potential' if use_potential_start else 'impulsive'}, kernel={config.stage_kernel}"
    )
    for step in range(1, config.total_steps + 1):
        solver.step()
        if step % config.save_every == 0 or step == config.total_steps:
            capture()
            diag = solver.diagnostics()
            diagnostics.append(diag)
            print(
                f"  step {step:5d}/{config.total_steps}  t={solver.time:6.3f}  "
                f"p=[{diag['p_min']:.4f},{diag['p_max']:.4f}]  "
                f"|u|max={velocity_frames[-1].max():.4f}  cd={diag['cd']:+.4e}  "
                f"cl={diag['cl']:+.4e}  nan={int(diag['has_nan'])}"
            )
            if diag["has_nan"]:
                print("  !! NaN detected, stopping early")
                break

    # per-step history first: on disk within a second, before the ~50 s of GIF rendering
    write_force_history(solver, output_dir)
    _write_outputs(config, mesh_x, mesh_y, pressure_frames, velocity_frames, times, diagnostics, output_dir)
    return {
        "frames": len(pressure_frames),
        "final_diagnostics": diagnostics[-1] if diagnostics else {},
        "output_dir": str(output_dir),
    }


def write_force_history(solver: Solver2D, output_dir: Path | None = None) -> Path:
    """Save the per-step force history as ``history.npz`` next to the frames.

    Window statistics of the demo (mean / std of C_D over t in [6, 10]) come
    from this per-step record rather than from the every-``save_every``
    diagnostics. Keys follow the N-S scripts: ``t, dt, cl, cd, cl_ib, cd_ib, cl_damp,
    cd_damp`` plus the flags that decide what ``cl/cd`` contain
    (``solid_damping_flag, coupled_flag, force_includes_damping,
    filter_metric_consistent``). Entry ``i`` is the state after iteration
    ``i + 1`` (``Solver2D.force_history``). The flags come from ``solver.config``.
    """

    config = solver.config
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    hist = {k: np.asarray(v) for k, v in solver.force_history().items() if k not in ("t", "dt")}
    n = int(hist["cd"].size)
    path = output_dir / "history.npz"
    np.savez(
        path,
        t=config.dt * (1.0 + np.arange(n)),
        dt=config.dt,
        solid_damping_flag=int(config.solid_damping_flag),
        coupled_flag=int(config.coupled_flag),
        force_includes_damping=int(bool(getattr(config, "force_includes_damping", True))),
        filter_metric_consistent=int(bool(config.filter_metric_consistent)),
        **hist,
    )
    return path


def _write_outputs(config, mesh_x, mesh_y, pressure_frames, velocity_frames, times, diagnostics, output_dir=None) -> None:
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("pressure_fields", "velocity_fields"):
        d = output_dir / sub
        d.mkdir(exist_ok=True)
        # Clear stale frames from previous runs: a shorter run would otherwise
        # leave leftover high-index .npy files that corrupt post-processing
        # (e.g. sorted(...)[-1] picking a frame from an older, differently
        # shaped grid).
        for old in d.glob("*.npy"):
            old.unlink()

    for i, (p, v) in enumerate(zip(pressure_frames, velocity_frames)):
        np.save(output_dir / "pressure_fields" / f"pressure_step_{i:04d}.npy", p)
        np.save(output_dir / "velocity_fields" / f"vmag_step_{i:04d}.npy", v)
    np.save(output_dir / "diagnostics.npy", np.array(diagnostics, dtype=object))
    # physical-zone node coordinates and the frame times, so that
    # post-processing (probes, interior / exterior masks) needs no re-derivation.
    np.savez(output_dir / "mesh_axes.npz", x=np.asarray(mesh_x, dtype=float), y=np.asarray(mesh_y, dtype=float),
             frame_times=np.asarray(times, dtype=float))
    # the project-standard frame-time sidecar read by examples/frame_times.py (frames are captured at
    # whole iterations, so iteration = round(t / dt) is exact)
    t_arr = np.asarray(times, dtype=float)
    np.savez(output_dir / "frame_times.npz", frame_index=np.arange(t_arr.size, dtype=np.int64),
             iteration=np.rint(t_arr / config.dt).astype(np.int64), time=t_arr, dt=float(config.dt))

    p_stack = np.stack(pressure_frames)
    v_stack = np.stack(velocity_frames)
    extent = [float(mesh_x[0]), float(mesh_x[-1]), float(mesh_y[0]), float(mesh_y[-1])]
    radius = config.cylinder_radius

    # Fixed color ranges across all frames for comparability.
    p_lo, p_hi = np.percentile(p_stack, 0.5), np.percentile(p_stack, 99.5)
    v_hi = np.percentile(v_stack, 99.5)

    _render_field_gif(
        output_dir / "pressure_mach03.gif", p_stack, times, extent, radius,
        cmap="coolwarm", vmin=p_lo, vmax=p_hi, cbar_label="pressure  p",
        title=f"Flow over cylinder  Ma={config.mach}  |  Pressure field",
        fps=config.gif_fps,
    )
    _render_field_gif(
        output_dir / "velocity_mach03.gif", v_stack, times, extent, radius,
        cmap="turbo", vmin=0.0, vmax=v_hi, cbar_label="velocity magnitude  |u|",
        title=f"Flow over cylinder  Ma={config.mach}  |  Velocity magnitude",
        fps=config.gif_fps,
    )
    _render_combined_gif(
        output_dir / "flow_over_cylinder_mach03.gif",
        p_stack, v_stack, times, extent, radius,
        p_lo, p_hi, v_hi, config.mach, fps=config.gif_fps,
    )
    print(f"Wrote GIFs and fields to {output_dir}")


def _add_cylinder(ax, radius: float) -> None:
    ax.add_patch(Circle((0.0, 0.0), radius, facecolor="0.15", edgecolor="black", lw=1.2, zorder=5))


def _render_field_gif(path, stack, times, extent, radius, *, cmap, vmin, vmax, cbar_label, title, fps):
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=110)
    im = ax.imshow(stack[0], origin="lower", extent=extent, aspect="equal",
                   cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
    _add_cylinder(ax, radius)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ttl = ax.set_title(f"{title}\nt = {times[0]:.3f}")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(cbar_label)
    fig.tight_layout()

    def update(k):
        im.set_data(stack[k])
        ttl.set_text(f"{title}\nt = {times[k]:.3f}")
        return im, ttl

    anim = FuncAnimation(fig, update, frames=len(stack), interval=1000 / fps, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def _render_combined_gif(path, p_stack, v_stack, times, extent, radius, p_lo, p_hi, v_hi, mach, *, fps):
    fig, (axp, axv) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=110)
    imp = axp.imshow(p_stack[0], origin="lower", extent=extent, aspect="equal",
                     cmap="coolwarm", vmin=p_lo, vmax=p_hi, interpolation="bilinear")
    imv = axv.imshow(v_stack[0], origin="lower", extent=extent, aspect="equal",
                     cmap="turbo", vmin=0.0, vmax=v_hi, interpolation="bilinear")
    for ax in (axp, axv):
        _add_cylinder(ax, radius)
        ax.set_xlabel("x"); ax.set_ylabel("y")
    axp.set_title("Pressure  p")
    axv.set_title("Velocity magnitude  |u|")
    fig.colorbar(imp, ax=axp, fraction=0.046, pad=0.02)
    fig.colorbar(imv, ax=axv, fraction=0.046, pad=0.02)
    sup = fig.suptitle(f"Flow over cylinder  Ma={mach}    t = {times[0]:.3f}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(k):
        imp.set_data(p_stack[k]); imv.set_data(v_stack[k])
        sup.set_text(f"Flow over cylinder  Ma={mach}    t = {times[k]:.3f}")
        return imp, imv, sup

    anim = FuncAnimation(fig, update, frames=len(p_stack), interval=1000 / fps, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mach", type=float, default=0.3)
    parser.add_argument("--npml", type=int, default=40)
    parser.add_argument("--no-coupled", action="store_true", help="once-per-step IB forcing (coupled_flag=0)")
    parser.add_argument("--damping", action="store_true",
                        help="interior solid damping (off by default, as in the thesis)")
    parser.add_argument("--no-damping", action="store_true",
                        help="keep the default explicitly: no interior damping")
    parser.add_argument("--impulsive-start", action="store_true", help="uniform-stream impulsive start")
    parser.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--output", default=None, help="output directory (default: output/flow_over_cylinder_mach03)")
    args = parser.parse_args()
    if args.damping and args.no_damping:
        raise SystemExit("--damping and --no-damping are mutually exclusive")
    cfg = flow_over_cylinder_config(
        args.mach, npml=args.npml, coupled=not args.no_coupled, solid_damping=args.damping,
        backend=args.backend, device=args.device, use_cuda_graphs=args.cuda_graphs,
    )
    result = run_case(mach=args.mach, config=cfg, use_potential_start=not args.impulsive_start,
                      output_dir=Path(args.output) if args.output else None)
    print(result)
