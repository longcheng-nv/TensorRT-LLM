"""Point-force radiation benchmark: a prescribed harmonic y-force in a uniform stream (no body)
solved with the strict Core2D path and compared with the convected 2D Green's function that
``postprocess_acoustic_sources_re1000.py`` uses for its compact Curle (lift-dipole) prediction.

Why: the Re=150 and Re=1000 cylinder far fields exceed the compact Curle dipole by ~20 % in
the upstream quadrant. This run separates "Green's function / sign / Doppler convention of the
post-processor" from "physics the compact-dipole model lacks" (mean-flow refraction, quadrupoles,
non-compactness): a point force in a uniform stream must radiate exactly  p = -F_y dG/dy.

The force f_y = F0 g(x,y) sin(w t) ramp(t) (g = unit-integral Gaussian, sigma small vs the
wavelength) is applied as a split step on the velocity after every solver step; the pressure
is least-squares fitted to Re(A e^{i w t}) over the last ``--dft-periods`` periods and A is
compared with the prediction A_pred = -F_hat dG/dy, F_hat = -i F0 (sin convention), times the
Gaussian form factor exp(-(k sigma)^2/2). Output: ``field.npz`` (x, y, P, P_dipole, ratio; the key
layout of the ``.npz`` written by ``postprocess_acoustic_sources_re1000.py``), ``summary.json`` with
circle statistics, ``probes.npz`` with time histories. English labels only.

The mesh, time step and numerics are those of ``run_ns_cylinder_re1000_ma03.py`` (``--dx``,
``--x-min``, ``--x-max``, ``--y-max``; N-S at ``--re``, or ``--euler``) with ``ib_flag=0`` (no body);
the default frequency is the Re=150 shedding frequency 0.183*Ma.

    python examples/run_point_force_radiation_benchmark.py --mach 0.2 --output output/point_force_m02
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


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


RE1000 = _load("run_ns_cylinder_re1000_ma03")
AC = _load("postprocess_acoustic_sources_re1000")


def circle_stats(x, y, A, Apred, R, theta_deg):
    from scipy.interpolate import RegularGridInterpolator
    th = np.deg2rad(theta_deg)
    pts = np.stack([R * np.sin(th), R * np.cos(th)], 1)
    fa = RegularGridInterpolator((y, x), np.abs(A), bounds_error=False, fill_value=np.nan)
    fp = RegularGridInterpolator((y, x), np.abs(Apred), bounds_error=False, fill_value=np.nan)
    fph = RegularGridInterpolator((y, x), np.angle(A * np.conj(Apred)), bounds_error=False, fill_value=np.nan)
    a, p, ph = fa(pts), fp(pts), fph(pts)
    lat = np.abs(np.sin(th)) > 0.5
    ok = np.isfinite(a) & np.isfinite(p)
    r = a / p
    return {
        "ratio_lateral_median": float(np.nanmedian(r[lat & ok])),
        "ratio_lateral_min_max": [float(np.nanmin(r[lat & ok])), float(np.nanmax(r[lat & ok]))],
        "ratio_at_60_90_120_240_270_300": [float(r[np.argmin(np.abs(theta_deg - d))]) for d in (60, 90, 120, 240, 270, 300)],
        "dns_at_60_90_120": [float(a[np.argmin(np.abs(theta_deg - d))]) for d in (60, 90, 120)],
        "pred_at_60_90_120": [float(p[np.argmin(np.abs(theta_deg - d))]) for d in (60, 90, 120)],
        "phase_err_deg_lateral_median": float(np.rad2deg(np.nanmedian(ph[lat & ok]))),
        "phase_err_deg_lateral_max": float(np.rad2deg(np.nanmax(np.abs(ph[lat & ok])))),
        "dns_rms_lateral": float(np.sqrt(np.nanmean(a[lat & ok] ** 2))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mach", type=float, default=0.2)
    ap.add_argument("--freq", type=float, default=None, help="force frequency (default 0.183*mach, the Re=150 shedding frequency)")
    ap.add_argument("--force", type=float, default=1e-3, help="force amplitude per unit span (rho_inf c_inf^2 D units)")
    ap.add_argument("--sigma", type=float, default=0.5, help="Gaussian radius of the force distribution")
    ap.add_argument("--dx", type=float, default=0.02)
    ap.add_argument("--x-min", type=float, default=-40.0)
    ap.add_argument("--x-max", type=float, default=60.0)
    ap.add_argument("--y-max", type=float, default=40.0)
    ap.add_argument("--re", type=float, default=150.0)
    ap.add_argument("--euler", action="store_true", help="ns_flag=0 (default: N-S at --re, i.e. the Re=150 numerics)")
    ap.add_argument("--total-time", type=float, default=240.0)
    ap.add_argument("--ramp-periods", type=float, default=2.0)
    ap.add_argument("--dft-periods", type=float, default=4.0)
    ap.add_argument("--frame-dt", type=float, default=0.5)
    ap.add_argument("--radii", type=float, nargs="+", default=[10.0, 20.0, 35.0])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    f0 = args.freq if args.freq is not None else 0.183 * args.mach
    omega = 2 * np.pi * f0; period = 1.0 / f0
    config, mesh, x, y = RE1000.build_case(args.backend, args.device, args.total_time, not args.no_cuda_graphs,
                                           x_max=args.x_max, dx=args.dx, y_max=args.y_max, cfl=RE1000.CFL,
                                           mach=args.mach, reynolds=args.re, x_min=args.x_min)
    dt = RE1000.CFL * args.dx / (1.0 + args.mach)
    config = dataclasses.replace(config, ib_flag=0, ns_flag=0 if args.euler else 1,
                                 save_every=max(1, int(round(args.frame_dt / dt))))
    solver = Solver2D.initialize(config, mesh=mesh)
    s = solver.state; b = s.backend; dt = config.dt
    p_inf = config.p_inlet
    py, px = config.physical_slice
    total_steps = config.total_steps if args.steps is None else args.steps

    # Gaussian force window on the full grid (x, y include the PML frame)
    X, Y = np.meshgrid(x, y)
    g = np.exp(-(X ** 2 + Y ** 2) / (2 * args.sigma ** 2)) / (2 * np.pi * args.sigma ** 2)
    jj, ii = np.where(g > 1e-9 * g.max())
    j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
    g_win = b.asarray(g[j0:j1, i0:i1])
    # discrete integral of g on the (uniform) window as a check of the unit normalisation
    g_int = float(g[j0:j1, i0:i1].sum() * args.dx * args.dx)
    t_ramp = args.ramp_periods * period

    def amp(t: float) -> float:
        r = np.sin(0.5 * np.pi * t / t_ramp) ** 2 if t < t_ramp else 1.0
        return args.force * r * np.sin(omega * t)

    ds = 2
    t_dft0 = args.total_time - args.dft_periods * period
    probe_pts = [(0.0, 10.0), (0.0, 20.0), (0.0, 35.0), (-20.0, 0.0), (20.0, 0.0), (-14.14, 14.14), (14.14, 14.14)]
    pj = [int(np.argmin(np.abs(y - q[1]))) for q in probe_pts]; pi = [int(np.argmin(np.abs(x - q[0]))) for q in probe_pts]
    if config.backend == "torch":
        import torch
        pj_d = torch.as_tensor(pj, device=s.p.device); pi_d = torch.as_tensor(pi, device=s.p.device)
    else:
        pj_d, pi_d = np.array(pj), np.array(pi)
    rec_t, rec_p, fr_t, fr_p = [], [], [], []
    print(f"point-force benchmark: Ma={args.mach} f={f0:.5f} (period {period:.2f}) F0={args.force:g} sigma={args.sigma} "
          f"grid {config.nx}x{config.ny} dt={dt:.6f} steps={total_steps} window=[{j0}:{j1},{i0}:{i1}] int(g)={g_int:.4f} "
          f"ns_flag={config.ns_flag} graphs={config.use_cuda_graphs} DFT from t={t_dft0:.1f}", flush=True)
    t0 = walltime.time()
    for step in range(1, total_steps + 1):
        solver.step()
        t_mid = (step - 0.5) * dt          # midpoint of the step just taken
        a = dt * amp(t_mid)
        if a != 0.0:
            s.v[j0:j1, i0:i1] += a * g_win / s.rho[j0:j1, i0:i1]
        t = step * dt
        if step % 5 == 0:
            rec_t.append(t); rec_p.append(b.to_numpy(s.p[pj_d, pi_d]) - p_inf)
        if step % config.save_every == 0 or step == total_steps:
            if t >= t_dft0 - 1e-9:
                fr_t.append(t); fr_p.append((b.to_numpy(s.p)[py, px][::ds, ::ds] - p_inf).astype(np.float64))
            if step % (config.save_every * 20) == 0 or step == total_steps:
                diag = solver.diagnostics(); el = walltime.time() - t0; t0 = walltime.time()
                print(f"  step {step:6d}/{total_steps} t={t:7.2f} p'=[{diag['p_min'] - p_inf:+.2e},{diag['p_max'] - p_inf:+.2e}] "
                      f"nan={int(diag['has_nan'])} frames_in_window={len(fr_t)} ({el / (config.save_every * 20) * 1000:.1f} ms/step)", flush=True)
                if diag["has_nan"]:
                    print("  !! NaN, stopping", flush=True); break

    xs, ys = x[px][::ds], y[py][::ds]
    np.savez(out / "probes.npz", t=np.array(rec_t), p_prime=np.array(rec_p), points=np.array(probe_pts), mach=args.mach, f=f0)
    if len(fr_t) < 4:
        print("not enough frames for the DFT (short run)"); return
    T = np.array(fr_t); Pf = np.array(fr_p)                                  # (nt, ny, nx)
    cw, sw = np.cos(omega * T), np.sin(omega * T)
    M = np.array([[np.sum(cw * cw), np.sum(cw * sw)], [np.sum(cw * sw), np.sum(sw * sw)]])
    rhs = np.stack([np.tensordot(cw, Pf, axes=(0, 0)), np.tensordot(sw, Pf, axes=(0, 0))])  # (2, ny, nx)
    coef = np.linalg.solve(M, rhs.reshape(2, -1)).reshape(2, *Pf.shape[1:])
    A = coef[0] - 1j * coef[1]                                                # p' = Re(A e^{i w t})
    k = omega
    AC.set_mach(args.mach)
    Xd, Yd = np.meshgrid(xs, ys)
    _, _, dGdY = AC.green(Xd, Yd, k)
    F_hat = -1j * args.force                                                  # sin(wt) = Re(-i e^{iwt})
    form = float(np.exp(-0.5 * (k * args.sigma) ** 2))
    A_pred = -F_hat * dGdY * form
    ratio = np.abs(A) / np.maximum(np.abs(A_pred), 1e-30)
    np.savez(out / "field.npz", x=xs, y=ys, P=A, P_dipole=A_pred, ratio=ratio, P2=np.zeros_like(A), Ix=np.zeros_like(ratio), Iy=np.zeros_like(ratio), rms=np.abs(A) / np.sqrt(2))
    theta = np.arange(0.0, 360.0, 2.0)
    summ = {"mach": args.mach, "f": f0, "k": k, "force": args.force, "sigma": args.sigma, "form_factor": form,
            "window": [float(T[0]), float(T[-1])], "n_frames": int(T.size), "ns_flag": config.ns_flag,
            "grid": [int(config.nx), int(config.ny)], "dt": dt, "int_g": g_int,
            "circles": {f"r={R:g}": circle_stats(xs, ys, A, A_pred, R, theta) for R in args.radii}}
    # 2D decay check between the first two radii
    r0, r1 = args.radii[0], args.radii[1]
    summ["decay_rms_ratio_r0_r1"] = summ["circles"][f"r={r0:g}"]["dns_rms_lateral"] / summ["circles"][f"r={r1:g}"]["dns_rms_lateral"]
    summ["decay_pred_sqrt_r1_r0"] = float(np.sqrt(r1 / r0))
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ["circles"], indent=1))
    print(f"decay rms ratio r={r0:g}/r={r1:g}: {summ['decay_rms_ratio_r0_r1']:.3f} (sqrt: {summ['decay_pred_sqrt_r1_r0']:.3f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
