"""Viscous N-S flow over a stationary cylinder: Ma = 0.3, Re = 20 (steady).

Uniform mesh with 20 cells per diameter (``dx = 0.05``), physical domain
[-6, 6] x [-4, 4] centred on the body, 24 PML cells, CFL 0.3, t = 35. Default
numerical options: no IB heat source, sub-stage coupled IB forcing, inviscid
PML frame, metric-consistent filter, the isentropic potential-flow start and
no interior solid damping (as in the thesis, the fictitious fluid inside the
body is left to the governing equations). With these defaults the last-10 %
mean C_D at t = 35 is 2.240 (2.246 with ``--damping``, the damping sink
included in the force).

Single-factor switches for ablations: ``--impulsive-start`` (uniform-stream
start), ``--heated-wall`` (isothermal IB wall source at 1.1 T_inf),
``--no-coupled`` (once-per-step IB forcing), ``--damping`` (interior solid
damping), ``--no-visc-pml-mask`` (viscous fluxes also inside the PML) and
``--jq-filter`` (filter J*Q instead of Q/J); ``--no-damping`` states the
default explicitly. ``--dx``, ``--npml``, ``--length-x``, ``--length-y`` and
``--total-time`` set the resolution, PML width, domain and duration;
``--backend``, ``--device``, ``--cuda-graphs``, ``--stage-kernel`` and
``--output`` the execution.

Steady Re = 20 references (incompressible, unbounded): C_D = 2.0-2.05
(Dennis & Chang 1970: 2.045), recirculation length L_w/D = 0.92-0.94
(Coutanceau & Bouard 1977, Dennis & Chang). Blockage (D/H = 1/8) and
Ma = 0.3 compressibility both raise C_D by a few per cent.

Outputs (default ``output/ns_cylinder_re20_ma03/``): the same GIFs / fields /
``diagnostics.npy`` as ``run_flow_over_cylinder_mach03.py`` plus
``metrics.json`` (steady C_D, drift over the last 10 % of the run, wake
bubble length from the centreline u-velocity, c_L), ``history.npz`` (per-step
cl/cd) and ``centreline_u.npy``.

Run:
    python examples/run_ns_cylinder_re20_ma03.py --backend torch --device cuda --cuda-graphs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / ".matplotlib"))

from pycartcaas.core2d import CaseConfig2D, Solver2D  # noqa: E402
from pycartcaas.core2d.initial_fields import potential_flow_start  # noqa: E402
from run_flow_over_cylinder_mach03 import _write_outputs  # noqa: E402

OUTPUT_DIR = ROOT / "output" / "ns_cylinder_re20_ma03"

MACH = 0.3
REYNOLDS = 20.0
DX = 0.05
NPML = 24
CFL = 0.3
TOTAL_TIME = 35.0
LENGTH_X, LENGTH_Y = 12.0, 8.0


def build_config(args: argparse.Namespace) -> CaseConfig2D:
    dx, npml = args.dx, args.npml
    length_x, length_y = args.length_x, args.length_y
    physical_nx = round(length_x / dx)
    physical_ny = round(length_y / dx)
    dt = CFL * dx / (1.0 + MACH)
    total_steps = int(round(args.total_time / dt))
    return CaseConfig2D(
        nx=physical_nx + 2 * npml,
        ny=physical_ny + 2 * npml,
        npml=npml,
        length_x=length_x,
        length_y=length_y,
        mesh_mode="uniform",
        cfl=CFL,
        mach=MACH,
        gamma=1.4,
        ns_flag=1,
        reynolds=REYNOLDS,
        total_steps=total_steps,
        save_every=max(1, total_steps // 100),
        cylinder_radius=0.5,
        cylinder_points=round(2.0 * np.pi * 0.5 / dx),
        source_flag=0,
        perturbation_flag=0,
        body_moving_flag=0,
        coupled_flag=0 if args.no_coupled else 1,
        solid_damping_flag=1 if args.damping else 0,
        ib_heat_flag=1 if args.heated_wall else 0,
        viscous_pml_mask=not args.no_visc_pml_mask,
        filter_metric_consistent=not args.jq_filter,
        stage_kernel=args.stage_kernel,
        filter_enabled=True,
        filter_interval=2,
        filter_stencil_flag=2,
        filter_sigma=0.5,
        filter_start_time=2.0,
        sigma0=20.0,
        total_time=args.total_time,
        gif_fps=15,
        backend=args.backend,
        device=args.device,
        use_cuda_graphs=args.cuda_graphs,
    )


def wake_bubble_length(u_centre: np.ndarray, x: np.ndarray, radius: float) -> float:
    """Length of the reversed-flow region on the centreline behind the body."""

    behind = x > radius
    xs, us = x[behind], u_centre[behind]
    reversed_ = us < 0.0
    if not reversed_.any():
        return 0.0
    last = int(np.where(reversed_)[0].max())
    if last + 1 >= xs.size:
        return float(xs[last] - radius)
    # linear interpolation of the u = 0 crossing
    x0, x1, u0, u1 = xs[last], xs[last + 1], us[last], us[last + 1]
    return float(x0 + (0.0 - u0) * (x1 - x0) / (u1 - u0) - radius)


def run(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(args)
    solver = Solver2D.initialize(config)
    if not args.impulsive_start:
        potential_flow_start(solver)
    b = solver.state.backend
    py, px = config.physical_slice
    mesh_x = b.to_numpy(solver.state.mesh_x)[px]
    mesh_y = b.to_numpy(solver.state.mesh_y)[py]
    pressure_frames, velocity_frames, times, diagnostics = [], [], [], []

    def capture() -> None:
        s = solver.state
        pressure_frames.append(b.to_numpy(s.p)[py, px].copy())
        velocity_frames.append(np.hypot(b.to_numpy(s.u), b.to_numpy(s.v))[py, px].copy())
        times.append(float(solver.time))

    capture()
    print(f"N-S cylinder Re={REYNOLDS:g} Ma={MACH}: grid {config.nx}x{config.ny} "
          f"(physical {config.nx - 2 * config.npml}x{config.ny - 2 * config.npml}), dx={args.dx}, dt={config.dt:.5f}, "
          f"steps={config.total_steps}, coupled={config.coupled_flag}, damping={config.solid_damping_flag}, "
          f"heat={config.ib_heat_flag}, visc_pml_mask={config.viscous_pml_mask}, kernel={config.stage_kernel}", flush=True)
    for step in range(1, config.total_steps + 1):
        solver.step()
        if step % config.save_every == 0 or step == config.total_steps:
            capture()
            diag = solver.diagnostics()
            diagnostics.append(diag)
            if step % (10 * config.save_every) == 0 or step == config.total_steps:
                print(f"  step {step:5d}/{config.total_steps}  t={solver.time:6.3f}  "
                      f"p=[{diag['p_min']:.4f},{diag['p_max']:.4f}]  cd={diag['cd']:+.4f}  "
                      f"cl={diag['cl']:+.2e}  nan={int(diag['has_nan'])}", flush=True)
            if diag["has_nan"]:
                print("  !! NaN detected, stopping early", flush=True)
                break

    hist = solver.force_history()
    cd = np.asarray(hist["cd"]); cl = np.asarray(hist["cl"])
    n = cd.size
    tail = cd[int(0.9 * n):]
    u_centre = b.to_numpy(solver.state.u)[py, px][int(np.argmin(np.abs(mesh_y))), :]
    metrics = {
        "reynolds": REYNOLDS, "mach": MACH, "dx": args.dx, "npml": config.npml, "domain": [args.length_x, args.length_y],
        "steps": int(n), "final_time": float(solver.time),
        "cd_final": float(cd[-1]), "cd_last10pct_mean": float(tail.mean()),
        "cd_last10pct_drift": float(tail.max() - tail.min()),
        "cl_absmax": float(np.abs(cl).max()),
        "wake_bubble_length_D": wake_bubble_length(u_centre, mesh_x, config.cylinder_radius),
        "p_stag": float(diagnostics[-1]["p_max"]), "p_min": float(diagnostics[-1]["p_min"]),
        "settings": {"coupled_flag": config.coupled_flag, "solid_damping_flag": config.solid_damping_flag,
                     "ib_heat_flag": config.ib_heat_flag, "viscous_pml_mask": config.viscous_pml_mask,
                     "filter_metric_consistent": config.filter_metric_consistent,
                     "potential_start": not args.impulsive_start, "stage_kernel": config.stage_kernel},
    }
    _write_outputs(config, mesh_x, mesh_y, pressure_frames, velocity_frames, times, diagnostics, output_dir)
    np.savez(output_dir / "history.npz", t=config.dt * (1.0 + np.arange(n)), cl=cl, cd=cd, dt=config.dt)
    np.save(output_dir / "centreline_u.npy", np.stack([mesh_x, u_centre]))
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--total-time", type=float, default=TOTAL_TIME)
    parser.add_argument("--dx", type=float, default=DX, help="uniform spacing (0.05 = 20 cells/D, report case)")
    parser.add_argument("--npml", type=int, default=NPML)
    parser.add_argument("--length-x", type=float, default=LENGTH_X, help="physical domain length in x (centred on the body)")
    parser.add_argument("--length-y", type=float, default=LENGTH_Y)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    parser.add_argument("--impulsive-start", action="store_true", help="uniform-stream start")
    parser.add_argument("--heated-wall", action="store_true", help="1.1*T_inf isothermal IB wall source (ib_heat_flag=1)")
    parser.add_argument("--no-coupled", action="store_true", help="once-per-step IB forcing (coupled_flag=0)")
    parser.add_argument("--damping", action="store_true",
                        help="interior solid damping (off by default, as in the thesis)")
    parser.add_argument("--no-damping", action="store_true",
                        help="keep the default explicitly: no interior damping")
    parser.add_argument("--no-visc-pml-mask", action="store_true", help="viscous fluxes also inside the PML")
    parser.add_argument("--jq-filter", action="store_true", help="filter J*Q instead of Q/J (filter_metric_consistent=False)")
    parser.add_argument("--stage-kernel", default="auto", choices=["auto", "reference", "triton", "cute_dsl"])
    args = parser.parse_args()
    if args.damping and args.no_damping:
        raise SystemExit("--damping and --no-damping are mutually exclusive")
    run(args)


if __name__ == "__main__":
    main()
