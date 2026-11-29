"""Spurious-sound benchmark: an isentropic vortex convecting through the Re=1000
cylinder mesh (uniform block -> 1.008 geometric stretch -> outflow sponge -> PML).

A compact isentropic (Shu-type) vortex superposed on a uniform stream is an exact
steady solution of the Euler equations in the frame moving with the stream, and
in the viscous case it only diffuses (silently). Every pressure disturbance
recorded away from the vortex path is therefore *numerical*: the DRP7/LDDRK/
filter dissipation of the core as the stretched mesh coarsens it, the outflow
sponge annihilating the vortex, and PML reflections. The run uses exactly the
mesh, time step, filter schedule, viscous model and sponge of
``examples/run_ns_cylinder_re1000_ma03.py`` (imported as a module), with
``CaseConfig2D(ib_flag=0)``: no immersed body at all.

Vortex (code units: rho_inf = 1, c_inf = 1, p_inf = 1/gamma, U_inf = Ma):
    u_theta(r) = eps * (r/rc) * exp((1 - (r/rc)^2) / 2)      (max eps at r = rc)
    c^2(r)     = 1 - (gamma - 1) * eps^2 / 2 * exp(1 - (r/rc)^2)
    rho = (c^2)^(1/(gamma-1)),  p = rho^gamma / gamma         (homentropic)
which satisfies dh/dr = u_theta^2 / r exactly (radial momentum balance).

Outputs (``output/vortex_convection_benchmark/<name>/``):
* ``probes.npz``   p' time series at the probe points (every ``--probe-every`` steps)
* ``core.npz``     vortex core position / pressure deficit vs time
* ``frames/p_*.npy`` p' snapshots (::4 downsampled float32) every ``--frame-dt``
* ``summary.json`` per-probe |p'| maxima in the junction / stretch / sponge windows
* ``summary.png``

Options: ``--vortex shu|lamb`` (zero-circulation isentropic vortex, or a Lamb-Oseen vortex
with net circulation ``--gamma``), ``--eps`` / ``--rc`` / ``--x0`` / ``--y0`` (strength, core
radius, start position), ``--no-sponge`` and ``--sponge-start`` / ``--sponge-strength`` /
``--sponge-power`` (outflow sponge of the Re=1000 script), ``--x-max`` (outflow extent of the
Re=1000 mesh), ``--euler`` (inviscid instead of N-S at Re=1000), ``--mesh small`` (coarse
analogue for smoke tests).

Run (Re=1000 mesh, ~15 min on one B200 GPU):
    python examples/run_vortex_convection_benchmark.py --device cuda --output output/vortex_convection_benchmark/sponge
    python examples/run_vortex_convection_benchmark.py --device cuda --no-sponge --output output/vortex_convection_benchmark/nosponge
Smoke test (CPU, coarse analogue mesh):
    python examples/run_vortex_convection_benchmark.py --mesh small --backend numpy --device cpu --total-time 2 --output /tmp/vortex_smoke
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
import time as walltime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pycartcaas.core2d.solver import Solver2D  # noqa: E402
from pycartcaas.core2d.fluxes import update_conservative_variables  # noqa: E402
from pycartcaas.core2d.mesh import Mesh2D, build_block_stretched_axis, transform_coordinate_2d  # noqa: E402
from pycartcaas.core2d.config import CaseConfig2D  # noqa: E402


def _load_re1000_module():
    spec = importlib.util.spec_from_file_location(
        "run_ns_cylinder_re1000_ma03", ROOT / "examples" / "run_ns_cylinder_re1000_ma03.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


RE1000 = _load_re1000_module()
GAMMA = 1.4
PROBE_POINTS = (
    [(-5.5, 0.0), (-4.0, 0.0)]
    + [(x, 4.0) for x in (-4.0, -2.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5)]
    + [(x, -4.0) for x in (0.0, 4.0, 8.0)]
    + [(x, 6.0) for x in (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 9.5)]
    + [(x, 8.0) for x in (0.0, 4.0, 8.0)]
    + [(9.5, 2.0), (9.9, 4.0)]
)


def build_case(args) -> tuple[CaseConfig2D, Mesh2D, np.ndarray, np.ndarray]:
    """The Re=1000 cylinder mesh/config (ib_flag=0) or a coarse analogue for smoke tests."""

    use_graphs = not args.no_cuda_graphs
    if args.mesh == "re1000":
        config, mesh, x, y = RE1000.build_case(args.backend, args.device, args.total_time, use_graphs,
                                               x_max=args.x_max)
        config = dataclasses.replace(config, ib_flag=0, ns_flag=0 if args.euler else 1,
                                     stage_kernel=args.stage_kernel)
        return config, mesh, x, y
    dx = 0.02
    x, _ = build_block_stretched_axis(-1.0, 2.0, -6.0, 10.0, dx, RE1000.RATIO, RE1000.NPML)
    y, _ = build_block_stretched_axis(-2.0, 2.0, -10.0, 10.0, dx, RE1000.RATIO, RE1000.NPML)
    jac, xi_x, eta_y = transform_coordinate_2d(x, y, dx)
    mesh = Mesh2D(x=x, y=y, delta_x=np.gradient(x), delta_y=np.gradient(y), jacobian=jac, xi_x=xi_x, eta_y=eta_y)
    dt = RE1000.CFL * dx / (1.0 + RE1000.MACH)
    config = CaseConfig2D(
        nx=x.size, ny=y.size, npml=RE1000.NPML, delta_override=dx, mesh_mode="uniform",
        cfl=RE1000.CFL, mach=RE1000.MACH, gamma=GAMMA, ns_flag=0 if args.euler else 1,
        reynolds=RE1000.REYNOLDS, total_steps=int(round(args.total_time / dt)),
        save_every=max(1, int(round(args.frame_dt / dt))), ib_flag=0, source_flag=0,
        perturbation_flag=0, coupled_flag=RE1000.COUPLED_FLAG, viscous_pml_mask=RE1000.VISCOUS_PML_MASK,
        filter_metric_consistent=RE1000.FILTER_METRIC_CONSISTENT, stage_kernel=args.stage_kernel,
        filter_enabled=True, filter_interval=2, filter_stencil_flag=2, filter_sigma=0.5,
        filter_start_time=2.0, sigma0=20.0, total_time=args.total_time, backend=args.backend,
        device=args.device, use_cuda_graphs=use_graphs,
    )
    return config, mesh, x, y


def isentropic_vortex(xx: np.ndarray, yy: np.ndarray, x0: float, y0: float, rc: float, eps: float,
                      mach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx, dy = xx - x0, yy - y0
    r2 = (dx * dx + dy * dy) / (rc * rc)
    g = np.exp(0.5 * (1.0 - r2))
    u = mach - eps * (dy / rc) * g
    v = eps * (dx / rc) * g
    c2 = 1.0 - 0.5 * (GAMMA - 1.0) * eps * eps * np.exp(1.0 - r2)
    rho = c2 ** (1.0 / (GAMMA - 1.0))
    p = rho ** GAMMA / GAMMA
    return u, v, rho, p


def lamb_oseen_vortex(xx: np.ndarray, yy: np.ndarray, x0: float, y0: float, rc: float, gamma_v: float,
                      mach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lamb-Oseen vortex (finite circulation ``gamma_v``) with the homentropic
    pressure/density from dh/dr = u_theta^2/r integrated numerically.

    Representative of the Re=1000 wake vortices, which keep a net circulation
    (|Gamma| ~ 0.8-0.9 within r<0.5 and core deficits p' ~ -0.11 even at x ~ 8)
    whereas the zero-circulation Shu vortex is far gentler on the sponge."""

    dx, dy = xx - x0, yy - y0
    r = np.sqrt(dx * dx + dy * dy)
    r_safe = np.maximum(r, 1e-9)
    ut = gamma_v / (2.0 * np.pi * r_safe) * (1.0 - np.exp(-(r_safe / rc) ** 2))
    u = mach - ut * dy / r_safe
    v = ut * dx / r_safe
    # enthalpy defect: h(r) = h_inf - int_r^inf u_theta^2 / r' dr'  (tail beyond R analytic)
    rg = np.geomspace(1e-5, 60.0, 6000)
    utg = gamma_v / (2.0 * np.pi * rg) * (1.0 - np.exp(-(rg / rc) ** 2))
    integrand = utg * utg / rg
    tail = (gamma_v / (2.0 * np.pi)) ** 2 / (2.0 * rg[-1] ** 2)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(rg))])
    dh = (cum[-1] - cum) + tail                      # int_r^inf
    c2 = 1.0 - (GAMMA - 1.0) * np.interp(r_safe, rg, dh)
    rho = c2 ** (1.0 / (GAMMA - 1.0))
    p = rho ** GAMMA / GAMMA
    return u, v, rho, p


def set_initial_fields(solver: Solver2D, x_host: np.ndarray, y_host: np.ndarray, args) -> None:
    xx, yy = np.meshgrid(x_host, y_host, indexing="xy")
    if args.vortex == "lamb":
        u, v, rho, p = lamb_oseen_vortex(xx, yy, args.x0, args.y0, args.rc, args.gamma, solver.config.mach)
    else:
        u, v, rho, p = isentropic_vortex(xx, yy, args.x0, args.y0, args.rc, args.eps, solver.config.mach)
    b = solver.state.backend
    s = solver.state
    s.u[...] = b.asarray(u)
    s.v[...] = b.asarray(v)
    s.rho[...] = b.asarray(rho)
    s.p[...] = b.asarray(p)
    update_conservative_variables(s)


def run(args: argparse.Namespace) -> dict:
    out = Path(args.output)
    frames = out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    frames.mkdir(exist_ok=True)
    for old in frames.glob("*.npy"):
        old.unlink()

    config, mesh, x_host, y_host = build_case(args)
    solver = Solver2D.initialize(config, mesh=mesh)
    set_initial_fields(solver, x_host, y_host, args)
    b = solver.state.backend
    s = solver.state
    dt = config.dt
    p_inf = config.p_inlet
    total_steps = config.total_steps if args.steps is None else args.steps
    py, px = config.physical_slice

    # probes (nearest nodes of the full grid incl. the PML frame); an extended
    # outflow gets extra probes along |y| = 4 and near its far corner
    extra = []
    if args.mesh == "re1000" and args.x_max > 10.0:
        extra = [(xx, 4.0) for xx in (12.0, 16.0, 20.0, 24.0, 28.0, args.x_max - 0.5)] + [(args.x_max - 0.5, 2.0)]
    pts = np.array(PROBE_POINTS + extra)
    jj = np.array([int(np.argmin(np.abs(y_host - p[1]))) for p in pts])
    ii = np.array([int(np.argmin(np.abs(x_host - p[0]))) for p in pts])
    if config.backend == "torch":
        import torch

        jj_d = torch.as_tensor(jj, device=s.p.device)
        ii_d = torch.as_tensor(ii, device=s.p.device)
    else:
        jj_d, ii_d = jj, ii
    # vortex-core tracking: pressure minimum along the row y = y0 downstream of x0 - 1
    j0 = int(np.argmin(np.abs(y_host - args.y0)))
    i_lo = int(np.argmin(np.abs(x_host - (args.x0 - 1.0))))
    i_hi = int(config.nx - config.npml)

    rec_t, rec_p, core_t, core_x, core_pmin = [], [], [], [], []
    frame_index = 0
    ds = 4

    def capture() -> None:
        nonlocal frame_index
        arr = (b.to_numpy(s.p)[py, px][::ds, ::ds] - p_inf).astype(np.float32)
        np.save(frames / f"p_{frame_index:05d}.npy", arr)
        frame_index += 1

    def record(step: int) -> None:
        rec_t.append(step * dt)
        rec_p.append(b.to_numpy(s.p[jj_d, ii_d]) - p_inf)
        row = b.to_numpy(s.p[j0, i_lo:i_hi])
        k = int(np.argmin(row))
        core_t.append(step * dt); core_x.append(float(x_host[i_lo + k])); core_pmin.append(float(row[k] - p_inf))

    capture(); record(0)
    # optional sponge-profile overrides (module constants of the Re=1000 script)
    if args.sponge_start is not None:
        RE1000.SPONGE_START_X = args.sponge_start
    if args.sponge_strength is not None:
        RE1000.SPONGE_STRENGTH = args.sponge_strength
    if args.sponge_power is not None:
        RE1000.SPONGE_POWER = args.sponge_power
    sponge = None if args.no_sponge else RE1000.build_sponge(solver, x_host)
    sponge_desc = 'off' if args.no_sponge else f'on(start={RE1000.SPONGE_START_X},lambda={RE1000.SPONGE_STRENGTH},power={RE1000.SPONGE_POWER})'
    print(f"vortex benchmark: mesh={args.mesh} grid {config.nx}x{config.ny} dt={dt:.6f} steps={total_steps} "
          f"vortex={args.vortex} eps={args.eps} gamma={args.gamma} rc={args.rc} at ({args.x0},{args.y0}) sponge={sponge_desc} "
          f"ns_flag={config.ns_flag} graphs={config.use_cuda_graphs} ib_flag={config.ib_flag}", flush=True)
    t0 = walltime.time()
    for step in range(1, total_steps + 1):
        solver.step()
        if sponge is not None and step % RE1000.SPONGE_EVERY == 0:
            RE1000.apply_sponge(solver, sponge)
        if step % args.probe_every == 0:
            record(step)
        if step % config.save_every == 0 or step == total_steps:
            capture()
            diag = solver.diagnostics()
            el = walltime.time() - t0; t0 = walltime.time()
            print(f"  step {step:6d}/{total_steps} t={solver.time:7.3f} p=[{diag['p_min']:.4f},{diag['p_max']:.4f}] "
                  f"core x={core_x[-1]:.2f} dp={core_pmin[-1]:+.4f} nan={int(diag['has_nan'])} "
                  f"({el / config.save_every * 1000:.0f} ms/step)", flush=True)
            if diag["has_nan"]:
                print("  !! NaN, stopping", flush=True)
                break

    rec_t = np.array(rec_t); rec_p = np.array(rec_p)          # (nt, nprobe)
    np.savez(out / "probes.npz", t=rec_t, p_prime=rec_p, points=pts, mach=config.mach, dt=dt)
    np.savez(out / "core.npz", t=np.array(core_t), x=np.array(core_x), dp=np.array(core_pmin))
    np.savez(out / "mesh_axes.npz", x=x_host[px], y=y_host[py], x_ds=x_host[px][::ds], y_ds=y_host[py][::ds])

    # windows in vortex-position terms (plus a 5 time-unit acoustic travel allowance)
    U = config.mach
    t_at = lambda xpos: (xpos - args.x0) / U
    windows = {
        "junction_x2": (t_at(1.0), t_at(3.0) + 5.0),
        "stretch_x3_8": (t_at(3.0), t_at(8.0) + 5.0),
        "sponge_x8_10": (t_at(8.0), t_at(10.0) + 6.0),
        "after_exit": (t_at(10.0) + 6.0, rec_t[-1] + 1.0),
        "all": (0.0, rec_t[-1] + 1.0),
    }
    summary = {"args": vars(args), "dt": dt, "grid": [int(config.nx), int(config.ny)],
               "core_dp_initial": float(core_pmin[0]), "core_dp_at_x": {}, "probes": {}}
    for xt in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
        k = int(np.argmin(np.abs(np.array(core_x) - xt)))
        summary["core_dp_at_x"][f"{xt}"] = float(core_pmin[k])
    for n, (xp_, yp_) in enumerate(pts):
        entry = {}
        for name, (a, c) in windows.items():
            m = (rec_t >= a) & (rec_t <= c)
            entry[name] = float(np.max(np.abs(rec_p[m, n]))) if m.any() else None
        summary["probes"][f"({xp_:g},{yp_:g})"] = entry
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(3, 1, figsize=(12, 13))
        sel = [(-4.0, 4.0), (0.0, 4.0), (4.0, 4.0), (6.0, 4.0), (8.0, 4.0), (9.5, 4.0), (0.0, 8.0), (-4.0, 0.0)]
        for q in sel:
            n = [k for k, p in enumerate(pts) if abs(p[0] - q[0]) < 1e-9 and abs(p[1] - q[1]) < 1e-9][0]
            ax[0].plot(rec_t, rec_p[:, n], lw=0.8, label=f"({q[0]:g},{q[1]:g})")
        for xt in (2.0, 8.0, 10.0):
            ax[0].axvline(t_at(xt), color="k", ls=":", lw=0.6)
        ax[0].set_xlabel("t"); ax[0].set_ylabel("p'"); ax[0].legend(ncol=4, fontsize=8)
        ax[0].set_title(f"Vortex convection benchmark: p' at probes (dotted: vortex at x=2, 8, 10); "
                        f"eps={args.eps}, rc={args.rc}, sponge {'off' if args.no_sponge else 'on'}")
        for yline, mk in ((4.0, "o-"), (6.0, "s-"), (8.0, "^-")):
            xs = [p[0] for p in pts if p[1] == yline]
            vals = [np.max(np.abs(rec_p[:, k])) for k, p in enumerate(pts) if p[1] == yline]
            ax[1].semilogy(xs, vals, mk, label=f"|y| = {yline:g}")
        ax[1].axvline(2, color="k", ls=":", lw=0.6); ax[1].axvline(8, color="k", ls="--", lw=0.6)
        ax[1].set_xlabel("probe x"); ax[1].set_ylabel("max |p'| over the run"); ax[1].legend(); ax[1].grid(alpha=0.3)
        ax[1].set_title("Spurious-sound footprint vs probe position (reference: Re=1000 lift-dipole lateral amplitude 2-5e-3)")
        ax[2].plot(core_x, np.array(core_pmin), lw=1.0)
        ax[2].axvline(2, color="k", ls=":", lw=0.6); ax[2].axvline(8, color="k", ls="--", lw=0.6)
        ax[2].set_xlabel("vortex core x"); ax[2].set_ylabel("core p' (deficit)"); ax[2].grid(alpha=0.3)
        ax[2].set_title("Core pressure deficit along the path (dissipation on the coarsening mesh / in the sponge)")
        plt.tight_layout(); plt.savefig(out / "summary.png", dpi=90)
    except Exception as exc:  # pragma: no cover - plotting is best effort
        print(f"plot skipped: {exc}")
    print(f"Done: {frame_index} frames, {rec_t.size} probe records -> {out}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", default="re1000", choices=["re1000", "small"])
    parser.add_argument("--x-max", type=float, default=10.0,
                        help="outflow-side extent of the re1000 mesh (default 10; 30 = extended sponge-free outflow)")
    parser.add_argument("--backend", default="torch", choices=["numpy", "torch"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage-kernel", default="auto", choices=["auto", "reference", "triton", "cute_dsl"])
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--euler", action="store_true", help="ns_flag=0 (default: viscous N-S at Re=1000 as in run_ns_cylinder_re1000_ma03.py)")
    parser.add_argument("--no-sponge", action="store_true", help="disable the outflow sponge of the Re=1000 script")
    parser.add_argument("--sponge-start", type=float, default=None, help="override SPONGE_START_X (default 8.0)")
    parser.add_argument("--sponge-strength", type=float, default=None, help="override SPONGE_STRENGTH (default 2.0)")
    parser.add_argument("--sponge-power", type=float, default=None, help="override SPONGE_POWER (ramp exponent, default 3)")
    parser.add_argument("--x0", type=float, default=0.0)
    parser.add_argument("--y0", type=float, default=0.45, help="vortex row offset (the Re=1000 street half-width is ~0.45)")
    parser.add_argument("--rc", type=float, default=0.15)
    parser.add_argument("--eps", type=float, default=0.2, help="peak tangential velocity / c_inf (0.2 = 0.67 U_inf)")
    parser.add_argument("--vortex", default="shu", choices=["shu", "lamb"],
                        help="shu = compact zero-circulation isentropic vortex; lamb = Lamb-Oseen with net circulation --gamma")
    parser.add_argument("--gamma", type=float, default=0.9,
                        help="Lamb-Oseen circulation (Re=1000 wake vortices: |Gamma| ~ 0.8-0.9 within r<0.5 at x~8)")
    parser.add_argument("--total-time", type=float, default=40.0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--frame-dt", type=float, default=0.5)
    parser.add_argument("--probe-every", type=int, default=5)
    parser.add_argument("--output", default=str(ROOT / "output" / "vortex_convection_benchmark" / "sponge"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
