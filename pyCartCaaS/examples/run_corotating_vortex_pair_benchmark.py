"""Co-rotating vortex pair: direct noise computation vs the analytic rotating quadrupole.

The classic DNC benchmark of Mitchell, Lele & Moin (JFM 285, 1995): two equal vortices
(circulation Gamma, half-separation r0, Gaussian cores of radius a) rotate about their
centroid at Omega = Gamma / (4 pi r0^2) and radiate a rotating quadrupole at 2*Omega. The
low-Mach compact-source solution (Mueller & Obermeier 1967; Howe's vortex-sound equation
with the two point vortices as source) is, with the e^{+i w t} convention used throughout
``postprocess_acoustic_sources_re1000.py``,

    p'(r, theta, t) = Re{ A(r, theta) e^{i w t} },   w = 2 Omega,  k = w / c_inf,
    A = -(i/4) rho_inf Gamma Omega r0^2 k^2 H2^(2)(k r) e^{-2 i (theta - phi0)}

(phi0 = orientation of the pair at t = 0 of the fit), whose far-field amplitude is
rho_inf Gamma^4 / (64 pi^3 r0^4 c_inf^2) * sqrt(2 / (pi k r)): the rotating-quadrupole
pattern co-rotates with the pair and decays as r^-1/2. The benchmark exercises the N-S /
Euler DNC pipeline (DRP7 + LDDRK + filter + PML, ``ib_flag=0``, quiescent ambient) on a
VORTICAL quadrupole source, complementary to the point-force (dipole) benchmark.

Lengths are in units of r0 (set r0 = 1), velocities in c_inf; the rotational Mach number
M_r = Omega r0 / c_inf = Gamma / (4 pi r0 c_inf) selects the circulation. The ambient is
quiescent (``--mach 0`` => Euler); ``--ns --re`` runs the N-S branch with a small
free-stream Mach number (the code's viscosity scale is mach / reynolds), e.g.
``--mach 1e-3 --re 5.97`` gives Gamma/nu = 7500 for M_r = 0.1.

    python examples/run_corotating_vortex_pair_benchmark.py --mr 0.1 --output output/vortex_pair/mr010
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

from pycartcaas.core2d.fluxes import update_conservative_variables  # noqa: E402
from pycartcaas.core2d.mesh import Mesh2D, transform_coordinate_2d  # noqa: E402
from pycartcaas.core2d.solver import Solver2D  # noqa: E402

GAMMA = 1.4


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


RE1000 = _load("run_ns_cylinder_re1000_ma03")


def pair_fields(xx, yy, r0, a, gamma_v, phi0, mach):
    """Two Gaussian-core vortices at r0 (cos phi0, sin phi0) and the antipode; homentropic
    pressure from the superposed single-vortex enthalpy defects (the cross term radiates
    away as an initial transient)."""
    rg = np.geomspace(1e-5, 400.0, 8000)
    utg = gamma_v / (2.0 * np.pi * rg) * (1.0 - np.exp(-(rg / a) ** 2))
    integrand = utg * utg / rg
    tail = (gamma_v / (2.0 * np.pi)) ** 2 / (2.0 * rg[-1] ** 2)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(rg))])
    dh_tab = (cum[-1] - cum) + tail
    u = np.full(xx.shape, mach); v = np.zeros(xx.shape); dh = np.zeros(xx.shape)
    for sgn in (+1.0, -1.0):
        x0, y0 = sgn * r0 * np.cos(phi0), sgn * r0 * np.sin(phi0)
        dx, dy = xx - x0, yy - y0
        r = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-9)
        ut = gamma_v / (2.0 * np.pi * r) * (1.0 - np.exp(-(r / a) ** 2))
        u += -ut * dy / r
        v += ut * dx / r
        dh += np.interp(r, rg, dh_tab)
    c2 = 1.0 - (GAMMA - 1.0) * dh
    rho = c2 ** (1.0 / (GAMMA - 1.0))
    p = rho ** GAMMA / GAMMA
    return u, v, rho, p


def orientation(u, v, xb, yb, dx):
    """Orientation angle (mod pi) and second moments of the positive vorticity in the block."""
    om = np.gradient(v, dx, axis=1) - np.gradient(u, dx, axis=0)
    w = np.maximum(om, 0.0)
    X, Y = np.meshgrid(xb, yb)
    m = w.sum() * dx * dx
    cx, cy = (w * X).sum() * dx * dx / m, (w * Y).sum() * dx * dx / m
    ixx = (w * (X - cx) ** 2).sum() * dx * dx; iyy = (w * (Y - cy) ** 2).sum() * dx * dx; ixy = (w * (X - cx) * (Y - cy)).sum() * dx * dx
    phi = 0.5 * np.arctan2(2.0 * ixy, ixx - iyy)
    return float(phi), float(m), float(ixx + iyy), float(cx), float(cy)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mr", type=float, default=0.1, help="rotational Mach number Omega r0 / c (sets Gamma = 4 pi r0 c M_r)")
    ap.add_argument("--r0", type=float, default=1.0, help="half separation (length unit)")
    ap.add_argument("--core", type=float, default=0.3, help="Gaussian core radius a (merger needs a/(2 r0) > ~0.24)")
    ap.add_argument("--dx", type=float, default=0.02, help="uniform-block spacing")
    ap.add_argument("--block", type=float, default=3.0, help="half width of the uniform block")
    ap.add_argument("--radius", type=float, default=100.0, help="half width of the physical domain (PML beyond)")
    ap.add_argument("--mach", type=float, default=0.0, help="free-stream Mach number (0 = quiescent Euler)")
    ap.add_argument("--ns", action="store_true", help="N-S branch (viscosity scale mach/re; needs --mach > 0)")
    ap.add_argument("--re", type=float, default=150.0, help="code Reynolds parameter for --ns (nu = mach / re)")
    ap.add_argument("--total-time", type=float, default=300.0)
    ap.add_argument("--dft-periods", type=float, default=4.0, help="acoustic periods (2 pi / (2 Omega)) fitted at the end")
    ap.add_argument("--frame-dt", type=float, default=0.5)
    ap.add_argument("--radii", type=float, nargs="+", default=[20.0, 30.0, 50.0, 70.0])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    r0, a, dx = args.r0, args.core, args.dx
    gamma_v = 4.0 * np.pi * r0 * args.mr                     # c_inf = 1
    omega_th = gamma_v / (4.0 * np.pi * r0 ** 2)             # point-vortex rotation rate
    w_ac = 2.0 * omega_th; period_ac = 2.0 * np.pi / w_ac
    # symmetric mesh: uniform block [-B, B]^2, 1.008 stretch to +-radius, PML frame
    ax = RE1000.build_axis(-args.block, args.block, -args.radius, args.radius, dx, RE1000.RATIO, RE1000.NPML)
    x = y = ax
    jac, xi_x, eta_y = transform_coordinate_2d(x, y, dx)
    mesh = Mesh2D(x=x, y=y, delta_x=np.gradient(x), delta_y=np.gradient(y), jacobian=jac, xi_x=xi_x, eta_y=eta_y)
    # build_case validates the N-S branch (needs mach > 0): get the Re=1000 script's default
    # numerical options with a dummy positive Mach number, then replace mach / ns_flag / mesh size.
    base, _, _, _ = RE1000.build_case(args.backend, args.device, args.total_time, not args.no_cuda_graphs,
                                      x_max=10.0, dx=dx, y_max=10.0, cfl=RE1000.CFL, mach=max(args.mach, 0.1),
                                      reynolds=args.re, x_min=-6.0)
    dt = RE1000.CFL * dx / (1.0 + args.mach)
    total_steps = int(round(args.total_time / dt)) if args.steps is None else args.steps
    config = dataclasses.replace(base, nx=x.size, ny=y.size, ib_flag=0, ns_flag=1 if args.ns else 0, mach=args.mach,
                                 total_steps=total_steps, save_every=max(1, int(round(args.frame_dt / dt))))
    solver = Solver2D.initialize(config, mesh=mesh)
    s = solver.state; b = s.backend; dt = config.dt
    p_inf = config.p_inlet
    py, px = config.physical_slice

    xx, yy = np.meshgrid(x, y)
    u0, v0, rho0, p0 = pair_fields(xx, yy, r0, a, gamma_v, 0.0, args.mach)
    s.u[...] = b.asarray(u0); s.v[...] = b.asarray(v0); s.rho[...] = b.asarray(rho0); s.p[...] = b.asarray(p0)
    update_conservative_variables(s)
    u_max = float(np.max(np.hypot(u0 - args.mach, v0)))

    # uniform inner block for the vorticity moments
    ib = np.where(np.abs(x) <= args.block - 2 * dx)[0]; jb = np.where(np.abs(y) <= args.block - 2 * dx)[0]
    i0b, i1b, j0b, j1b = ib[0], ib[-1] + 1, jb[0], jb[-1] + 1
    xb, yb = x[i0b:i1b], y[j0b:j1b]

    ds = 2
    t_dft0 = args.total_time - args.dft_periods * period_ac
    probe_pts = [(0.0, 20.0), (0.0, 30.0), (0.0, 50.0), (0.0, 70.0), (50.0, 0.0), (35.36, 35.36), (-50.0, 0.0)]
    pj = [int(np.argmin(np.abs(y - q[1]))) for q in probe_pts]; pi = [int(np.argmin(np.abs(x - q[0]))) for q in probe_pts]
    if config.backend == "torch":
        import torch
        pj_d = torch.as_tensor(pj, device=s.p.device); pi_d = torch.as_tensor(pi, device=s.p.device)
    else:
        pj_d, pi_d = np.array(pj), np.array(pi)
    rec_t, rec_p, fr_t, fr_p, or_t, or_phi, or_m, or_i2 = [], [], [], [], [], [], [], []
    print(f"vortex pair: M_r={args.mr} Gamma={gamma_v:.5f} r0={r0} a={a} Omega_th={omega_th:.5f} (T_rot {2*np.pi/omega_th:.1f}, "
          f"T_ac {period_ac:.1f}, k={w_ac:.4f}, lambda={2*np.pi/w_ac:.1f}) u_max={u_max:.3f} grid {config.nx}x{config.ny} "
          f"(edge spacing {np.diff(x)[RE1000.NPML]:.3f}) dt={dt:.5f} steps={total_steps} ns_flag={config.ns_flag} mach={args.mach} "
          f"re={args.re} graphs={config.use_cuda_graphs} DFT from t={t_dft0:.1f}", flush=True)
    t0 = walltime.time()
    for step in range(1, total_steps + 1):
        solver.step()
        t = step * dt
        if step % 5 == 0:
            rec_t.append(t); rec_p.append(b.to_numpy(s.p[pj_d, pi_d]) - p_inf)
        if step % config.save_every == 0 or step == total_steps:
            ub = b.to_numpy(s.u[j0b:j1b, i0b:i1b]) - args.mach; vb = b.to_numpy(s.v[j0b:j1b, i0b:i1b])
            phi, m, i2, cx, cy = orientation(ub, vb, xb, yb, dx)
            or_t.append(t); or_phi.append(phi); or_m.append(m); or_i2.append(i2)
            if t >= t_dft0 - 1e-9:
                fr_t.append(t); fr_p.append((b.to_numpy(s.p)[py, px][::ds, ::ds] - p_inf).astype(np.float64))
            if step % (config.save_every * 20) == 0 or step == total_steps:
                diag = solver.diagnostics(); el = walltime.time() - t0; t0 = walltime.time()
                print(f"  step {step:6d}/{total_steps} t={t:7.2f} p'=[{diag['p_min'] - p_inf:+.2e},{diag['p_max'] - p_inf:+.2e}] "
                      f"phi={np.degrees(phi):7.2f} deg Gamma_blk={m:.4f} centroid=({cx:+.3f},{cy:+.3f}) nan={int(diag['has_nan'])} "
                      f"frames={len(fr_t)} ({el / (config.save_every * 20) * 1000:.1f} ms/step)", flush=True)
                if diag["has_nan"]:
                    print("  !! NaN, stopping", flush=True); break

    xs, ys = x[px][::ds], y[py][::ds]
    T_or = np.array(or_t); PHI = np.unwrap(2.0 * np.array(or_phi)) / 2.0
    np.savez(out / "probes.npz", t=np.array(rec_t), p_prime=np.array(rec_p), points=np.array(probe_pts),
             t_orient=T_or, phi=PHI, gamma_block=np.array(or_m), i2=np.array(or_i2))
    if len(fr_t) < 4:
        print("not enough frames for the DFT (short run)"); return
    T = np.array(fr_t); Pf = np.array(fr_p)
    # measured rotation rate over the DFT window
    sel = T_or >= t_dft0 - 1e-9
    slope, phi_off = np.polyfit(T_or[sel], PHI[sel], 1)
    omega_m = float(slope); w_fit = 2.0 * omega_m
    phi0 = float(np.polyval([slope, phi_off], T[0]))          # orientation at the fit's time origin
    tau = T - T[0]
    cw, sw = np.cos(w_fit * tau), np.sin(w_fit * tau)
    M = np.array([[np.sum(cw * cw), np.sum(cw * sw)], [np.sum(cw * sw), np.sum(sw * sw)]])
    rhs = np.stack([np.tensordot(cw, Pf, axes=(0, 0)), np.tensordot(sw, Pf, axes=(0, 0))])
    coef = np.linalg.solve(M, rhs.reshape(2, -1)).reshape(2, *Pf.shape[1:])
    A = coef[0] - 1j * coef[1]                                 # p' = Re(A e^{i w tau})
    from scipy.special import hankel2
    Xd, Yd = np.meshgrid(xs, ys); R = np.hypot(Xd, Yd); TH = np.arctan2(Yd, Xd)
    k = w_fit
    with np.errstate(all="ignore"):
        A_th = -0.25j * gamma_v * omega_m * r0 ** 2 * k ** 2 * hankel2(2, k * np.maximum(R, 1e-9)) * np.exp(-2j * (TH - phi0))
        k_th = 2.0 * omega_th
        A_th0 = -0.25j * gamma_v * omega_th * r0 ** 2 * k_th ** 2 * hankel2(2, k_th * np.maximum(R, 1e-9)) * np.exp(-2j * (TH - phi0))
    ratio = np.abs(A) / np.maximum(np.abs(A_th), 1e-30)
    np.savez(out / "field.npz", x=xs, y=ys, P=A, P_dipole=A_th, P_theory_nominal=A_th0, ratio=ratio, P2=np.zeros_like(A),
             Ix=np.zeros_like(ratio), Iy=np.zeros_like(ratio), rms=np.abs(A) / np.sqrt(2), omega_measured=omega_m, omega_theory=omega_th, phi0=phi0)
    from scipy.interpolate import RegularGridInterpolator
    fa = RegularGridInterpolator((ys, xs), np.abs(A), bounds_error=False, fill_value=np.nan)
    ft = RegularGridInterpolator((ys, xs), np.abs(A_th), bounds_error=False, fill_value=np.nan)
    fph = RegularGridInterpolator((ys, xs), np.angle(A * np.conj(A_th)), bounds_error=False, fill_value=np.nan)
    theta = np.arange(0.0, 360.0, 2.0); th = np.deg2rad(theta)
    circles = {}
    for Rr in args.radii:
        pts = np.stack([Rr * np.sin(th), Rr * np.cos(th)], 1)
        aa, tt, ph = fa(pts), ft(pts), fph(pts)
        rr = aa / tt
        far = np.sqrt(2.0 / (np.pi * k * Rr)) * gamma_v ** 4 / (64 * np.pi ** 3 * r0 ** 4)
        circles[f"r={Rr:g}"] = {"kr": float(k * Rr), "ratio_median": float(np.nanmedian(rr)), "ratio_min_max": [float(np.nanmin(rr)), float(np.nanmax(rr))],
                                "dns_rms_over_theta": float(np.sqrt(np.nanmean(aa ** 2))), "theory_rms_over_theta": float(np.sqrt(np.nanmean(tt ** 2))),
                                "dns_mean_amp": float(np.nanmean(aa)), "theory_mean_amp": float(np.nanmean(tt)), "farfield_asymptote_amp": float(far),
                                "quadrupole_modulation_dns": float((np.nanmax(aa) - np.nanmin(aa)) / np.nanmean(aa)),
                                "phase_err_deg_median": float(np.rad2deg(np.nanmedian(ph))), "phase_err_deg_max": float(np.rad2deg(np.nanmax(np.abs(ph))))}
    r_line = np.arange(5.0, 0.85 * args.radius, 1.0)
    line = fa(np.stack([np.zeros_like(r_line), r_line], 1)); line_th = ft(np.stack([np.zeros_like(r_line), r_line], 1))
    summ = {"mr": args.mr, "gamma": gamma_v, "r0": r0, "core": a, "dx": dx, "mach": args.mach, "ns_flag": config.ns_flag, "re": args.re,
            "grid": [int(config.nx), int(config.ny)], "dt": dt, "u_max_initial": u_max,
            "omega_theory": omega_th, "omega_measured": omega_m, "omega_ratio": omega_m / omega_th,
            "gamma_block_first_last": [float(or_m[0]), float(or_m[-1])], "i2_first_last": [float(or_i2[0]), float(or_i2[-1])],
            "window": [float(T[0]), float(T[-1])], "n_frames": int(T.size), "k": k, "wavelength": 2 * np.pi / k,
            "circles": circles, "decay_x_axis": {"r": r_line.tolist(), "dns": line.tolist(), "theory": line_th.tolist()}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(f"Omega measured/theory = {omega_m:.5f}/{omega_th:.5f} = {omega_m/omega_th:.4f}")
    print(json.dumps(circles, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    ext = 0.8 * args.radius
    sel = (np.abs(xs) <= ext); selj = (np.abs(ys) <= ext)
    im = ax[0, 0].pcolormesh(xs[sel], ys[selj], np.real(A[np.ix_(selj, sel)]), cmap="RdBu_r", shading="auto",
                             vmin=-3 * circles[f"r={args.radii[0]:g}"]["dns_mean_amp"], vmax=3 * circles[f"r={args.radii[0]:g}"]["dns_mean_amp"])
    ax[0, 0].set_aspect("equal"); ax[0, 0].set_title(f"Re(A): p' at f = 2 Omega (DNS), M_r = {args.mr}"); plt.colorbar(im, ax=ax[0, 0])
    im = ax[0, 1].pcolormesh(xs[sel], ys[selj], ratio[np.ix_(selj, sel)], cmap="coolwarm", vmin=0.7, vmax=1.3, shading="auto")
    ax[0, 1].set_aspect("equal"); ax[0, 1].set_title("|A_DNS| / |A_theory| (rotating quadrupole, full Hankel)"); plt.colorbar(im, ax=ax[0, 1])
    for Rr in args.radii[:3]:
        pts = np.stack([Rr * np.sin(th), Rr * np.cos(th)], 1)
        ax[1, 0].plot(theta, fa(pts) / circles[f"r={Rr:g}"]["theory_mean_amp"], label=f"DNS r={Rr:g}")
        ax[1, 0].plot(theta, ft(pts) / circles[f"r={Rr:g}"]["theory_mean_amp"], "k--", lw=0.8)
    ax[1, 0].set_xlabel("theta [deg]"); ax[1, 0].set_ylabel("|A| / mean theory"); ax[1, 0].set_title("Directivity (dashed: theory)"); ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3)
    ax[1, 1].loglog(r_line, line, label="DNS, +y axis"); ax[1, 1].loglog(r_line, line_th, "k--", label="theory (H2)")
    ax[1, 1].loglog(r_line, line_th[-1] * np.sqrt(r_line[-1] / r_line), ":", color="gray", label="r^-1/2")
    ax[1, 1].set_xlabel("r"); ax[1, 1].set_ylabel("|A|"); ax[1, 1].set_title(f"Radial decay; Omega_meas/Omega_th = {omega_m/omega_th:.4f}"); ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=0.3, which="both")
    plt.tight_layout(); plt.savefig(out / "vortex_pair_benchmark.png", dpi=90)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
