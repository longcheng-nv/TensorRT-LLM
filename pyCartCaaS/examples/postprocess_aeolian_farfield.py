"""Aeolian-tone far field of a cylinder run vs the compact convected Curle dipoles and literature.

For a ``run_ns_cylinder_re1000_ma03.py`` output (any Re / Ma) this script
* measures St, mean C_D, the C_L amplitude and the complex force amplitudes at f_St (lift)
  and 2 f_St (drag) over the window [t0, t1] from ``history.npz``;
* builds the Hann-windowed DFT maps of p' at f_St and 2 f_St from the saved frames (same
  weights for the forces, so phases are comparable), using the helpers of
  ``postprocess_acoustic_sources_re1000.py``;
* evaluates the compact convected Curle prediction p = Q C_L dG/dy (lift, f_St) + Q C_D dG/dx
  (drag, 2 f_St) with the 2D convected Green's function (force on the fluid = minus the
  force on the body);
* extracts directivities |p'(theta)| on circles (theta from the downstream +x axis,
  counter-clockwise), lobe tilt, upstream/downstream ratios, radial decay exponents and
  DNS/Curle ratios, and overlays literature values given in ``--ref-json``:
      {"points": [{"label": "...", "r": 75, "theta": 90, "amp": 1.2e-4, "kind": "amp"}],
       "curves": [{"label": "...", "r": 75, "theta": [...], "amp": [...]}]}
  (pressure in rho_inf c_inf^2 units, amplitude of the fluctuation; kind "rms" is converted
  with sqrt(2)).

    python examples/postprocess_aeolian_farfield.py --case-dir output/ns_cylinder_re150_ma02_farfield \
        --mach 0.2 --t0 400 --t1 900 --radii 25 50 75 100 --json out.json --png out.png
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


AC = _load("postprocess_acoustic_sources_re1000")


def history_window(case: Path, t0: float, t1: float):
    h = np.load(case / "history.npz")
    keys = set(h.files)
    if "t" in keys:
        t = h["t"]
    else:
        n = h["cl"].size; t = (np.arange(n) + 1) * float(h["dt"])
    cl, cd = h["cl"], h["cd"]
    sel = (t >= t0) & (t <= t1)
    return t[sel], cl[sel], cd[sel]


def st_fft(t, cl, mach):
    dt = float(np.median(np.diff(t)))
    x = (cl - cl.mean()) * np.hanning(cl.size)
    n = int(2 ** np.ceil(np.log2(cl.size * 16)))
    sp = np.abs(np.fft.rfft(x, n)); fr = np.fft.rfftfreq(n, dt)
    k = np.argmax(sp[1:]) + 1
    return float(fr[k]), float(fr[k] / mach)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--mach", type=float, required=True)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--t1", type=float, required=True)
    ap.add_argument("--radii", type=float, nargs="+", default=[25.0, 50.0, 75.0, 100.0])
    ap.add_argument("--decay-rays", type=float, nargs="+", default=[90.0, 120.0, 60.0, 270.0])
    ap.add_argument("--ref-json", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--json", required=True)
    ap.add_argument("--png", required=True)
    args = ap.parse_args()

    case = Path(args.case_dir); label = args.label or case.name
    MA = args.mach; Q = 0.5 * MA * MA
    AC.set_mach(MA); AC.FRAME_DT = AC.derive_frame_dt(case)
    t, cl, cd = history_window(case, args.t0, args.t1)
    f_st, st = st_fft(t, cl, MA)
    ks = AC.frames_in(case, args.t0, args.t1)
    # physical frame times from the frame record (sidecar / diagnostics), identical to the stamps
    # used inside AC.single_frequency_maps; k*FRAME_DT is only exact for on-grid frames
    tk = AC.frame_times(case)[np.asarray(ks, dtype=int)]
    print(f"[{label}] Ma={MA} window=[{args.t0},{args.t1}] frames={len(ks)} (dt_frame={AC.FRAME_DT:.4f}) f_St={f_st:.5f} St={st:.4f} "
          f"C_D={cd.mean():.4f} C_L_amp={np.sqrt(2)*cl.std():.4f}", flush=True)
    P, U, V, P2, rms = AC.single_frequency_maps(case, ks, f_st)
    m = np.load(case / "mesh_axes.npz"); xs, ys = m["x_ds"], m["y_ds"]
    assert P.shape == (ys.size, xs.size), (P.shape, ys.size, xs.size)
    # force amplitudes with the SAME Hann/DFT weights as the field maps (phase-consistent)
    w = np.hanning(len(ks)); wn = 2.0 / w.sum()
    cl_k = np.interp(tk, t, cl); cd_k = np.interp(tk, t, cd)
    CLh = np.sum(cl_k * np.exp(-2j * np.pi * f_st * tk) * w) * wn
    CDh = np.sum((cd_k - cd_k.mean()) * np.exp(-2j * np.pi * 2 * f_st * tk) * w) * wn
    k1 = 2 * np.pi * f_st; k2 = 2 * k1
    X, Y = np.meshgrid(xs, ys)
    _, _, dGdY1 = AC.green(X, Y, k1)
    _, dGdX2, _ = AC.green(X, Y, k2)
    P_lift = Q * CLh * dGdY1          # force on the fluid = -lift on the body
    P_drag = Q * CDh * dGdX2
    R = np.hypot(X, Y)
    from scipy.interpolate import RegularGridInterpolator as RGI
    def interp(F):
        return RGI((ys, xs), F, bounds_error=False, fill_value=np.nan)
    fP, fPl, fP2, fPd, frms = interp(np.abs(P)), interp(np.abs(P_lift)), interp(np.abs(P2)), interp(np.abs(P_drag)), interp(rms)
    fph = interp(np.angle(P * np.conj(P_lift)))
    theta = np.arange(0.0, 360.0, 1.0); th = np.deg2rad(theta)
    circles = {}
    for Rr in args.radii:
        pts = np.stack([Rr * np.sin(th), Rr * np.cos(th)], 1)
        a, al, a2, ad, ar, ph = fP(pts), fPl(pts), fP2(pts), fPd(pts), frms(pts), fph(pts)
        ok = np.isfinite(a)
        if ok.sum() < 10:
            continue
        # lobe maxima searched away from the wake / axis sectors (the circle crosses the
        # near wake at theta ~ 0 where hydrodynamic f_St fluctuations dominate)
        up = (theta >= 30) & (theta <= 150); lo = (theta >= 210) & (theta <= 330)
        def at(d):
            return float(a[np.argmin(np.abs(theta - d))])
        i_up = np.nanargmax(np.where(up & ok, a, -1)); i_lo = np.nanargmax(np.where(lo & ok, a, -1))
        lat = np.abs(np.sin(th)) > 0.5
        circles[f"r={Rr:g}"] = {
            "kr": float(k1 * Rr), "coverage": float(ok.mean()),
            "theta_deg": theta.tolist(), "amp_fst": a.tolist(), "amp_curle_lift": al.tolist(), "amp_2fst": a2.tolist(),
            "amp_curle_drag_2f": ad.tolist(), "rms_broadband": ar.tolist(),
            "amp_at_60_90_120": [at(60), at(90), at(120)], "amp_at_240_270_300": [at(240), at(270), at(300)],
            "amp_fst_at_90": at(90), "amp_total_at_90": float(np.sqrt(at(90) ** 2 + a2[np.argmin(np.abs(theta - 90))] ** 2)),
            "rms_broadband_at_90_times_sqrt2": float(np.sqrt(2) * ar[np.argmin(np.abs(theta - 90))]),
            "theta_max_upper": float(theta[i_up]), "theta_max_lower": float(theta[i_lo]),
            "lobe_tilt_upstream_deg": float(0.5 * ((theta[i_up] - 90.0) + (270.0 - theta[i_lo]))),
            "ratio_120_over_60": at(120) / max(at(60), 1e-30), "ratio_135_over_45": at(135) / max(at(45), 1e-30),
            "ratio_150_over_30": at(150) / max(at(30), 1e-30),
            "dns_over_curle_lateral_median": float(np.nanmedian((a / al)[lat & ok])),
            "dns_over_curle_lateral_min_max": [float(np.nanmin((a / al)[lat & ok])), float(np.nanmax((a / al)[lat & ok]))],
            "dns_over_curle_at_60_90_120": [float((a / al)[np.argmin(np.abs(theta - d))]) for d in (60, 90, 120)],
            "phase_err_deg_lateral_median": float(np.rad2deg(np.nanmedian(ph[lat & ok]))),
            "drag_2f_axis_dns_over_curle_0_180": [float((a2 / ad)[np.argmin(np.abs(theta - d))]) for d in (0, 180)],
            "amp_2f_at_0_180": [float(a2[np.argmin(np.abs(theta - d))]) for d in (0, 180)],
            "rms_over_theta_fst": float(np.sqrt(np.nanmean(a[ok] ** 2))),
        }
        print(f"  r={Rr:g}: |p'|(90)={at(90):.3e} (lift Curle {al[90]:.3e}, ratio {at(90)/al[90]:.3f}); max at {theta[i_up]:.0f}/{theta[i_lo]:.0f} deg "
              f"(tilt {circles[f'r={Rr:g}']['lobe_tilt_upstream_deg']:+.1f}); 120/60={at(120)/at(60):.3f}; 2f axis 0/180: {a2[0]:.2e}/{a2[180]:.2e} "
              f"(Curle {ad[0]:.2e}/{ad[180]:.2e}); DNS/Curle lateral {circles[f'r={Rr:g}']['dns_over_curle_lateral_min_max']}", flush=True)
    rays = {}
    r_line = np.arange(5.0, float(min(np.abs(xs).max(), np.abs(ys).max())), 1.0)
    for d in args.decay_rays:
        pts = np.stack([r_line * np.sin(np.deg2rad(d)), r_line * np.cos(np.deg2rad(d))], 1)
        # fit range: r >= 20 and inside 80 % of the physical extent (the outer band touches the PML interface)
        a = fP(pts); al = fPl(pts); ok = np.isfinite(a) & (r_line >= 20) & (r_line <= 0.8 * r_line.max())
        n_fit = float(np.polyfit(np.log(r_line[ok]), np.log(a[ok]), 1)[0]) if ok.sum() > 5 else float("nan")
        rays[f"theta={d:g}"] = {"r": r_line.tolist(), "amp_fst": a.tolist(), "amp_curle_lift": al.tolist(), "decay_exponent_r_ge_20": n_fit,
                                "fit_range": [20.0, float(0.8 * r_line.max())]}
        print(f"  ray theta={d:g}: |p'| ~ r^{n_fit:.3f} for 20<=r<={0.8 * r_line.max():.0f} (cylindrical -0.5)")
    refs = json.loads(Path(args.ref_json).read_text()) if args.ref_json else {"points": [], "curves": []}
    ref_cmp = []
    for pt in refs.get("points", []):
        amp = pt["amp"] * (np.sqrt(2) if pt.get("kind") == "rms" else 1.0)
        ours = float(fP(np.array([[pt["r"] * np.sin(np.deg2rad(pt["theta"])), pt["r"] * np.cos(np.deg2rad(pt["theta"]))]]))[0])
        ref_cmp.append({"label": pt["label"], "r": pt["r"], "theta": pt["theta"], "ref_amp": amp, "dns_amp_fst": ours, "dns_over_ref": ours / amp if amp else None})
    out = {"case": str(case), "label": label, "mach": MA, "window": [args.t0, args.t1], "n_frames": len(ks), "frame_dt": AC.FRAME_DT,
           "f_st": f_st, "st": st, "cd_mean": float(cd.mean()), "cl_amp_sqrt2rms": float(np.sqrt(2) * cl.std()),
           "cl_hat_fst_abs": float(abs(CLh)), "cd_hat_2fst_abs": float(abs(CDh)), "q_dyn": Q, "k": k1, "wavelength": 2 * np.pi / k1,
           "circles": circles, "rays": rays, "reference_comparison": ref_cmp}
    Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 12))
    ax0 = fig.add_subplot(2, 2, 1)
    ext = float(max(args.radii)) * 1.15
    si = np.abs(xs) <= ext; sj = np.abs(ys) <= ext
    vmax = 3 * circles[f"r={args.radii[0]:g}"]["rms_over_theta_fst"] if circles else np.nanmax(np.abs(P))
    im = ax0.pcolormesh(xs[si], ys[sj], np.real(P[np.ix_(sj, si)]), cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
    for Rr in args.radii:
        ax0.add_patch(plt.Circle((0, 0), Rr, fill=False, ls="--", lw=0.6, color="k"))
    ax0.set_aspect("equal"); ax0.set_title(f"{label}: Re(p' at f_St) — St {st:.4f}, Ma {MA}"); plt.colorbar(im, ax=ax0)
    ax1 = fig.add_subplot(2, 2, 2, projection="polar")
    r_ref = args.radii[-1] if len(args.radii) else 75.0
    wake = (np.cos(th) > 0) & (np.abs(np.sin(th)) < np.sin(np.deg2rad(25.0)))   # near-wake sector |theta| < 25 deg
    r_lim = 0.0
    for Rr in args.radii:
        c = circles.get(f"r={Rr:g}")
        if not c:
            continue
        a = np.array(c["amp_fst"]) * np.sqrt(Rr / r_ref)
        a = np.where(wake, np.nan, a); r_lim = max(r_lim, float(np.nanmax(a)))
        ax1.plot(th, a, lw=1.2, label=f"DNS r={Rr:g} (x sqrt(r/{r_ref:g}); wake sector masked)")
    c = circles.get(f"r={r_ref:g}") or next(iter(circles.values()))
    ax1.plot(th, np.array(c["amp_curle_lift"]), "k--", lw=1.0, label=f"compact Curle lift dipole r={r_ref:g}")
    ax1.plot(th, np.sqrt(np.array(c["amp_curle_lift"]) ** 2 + np.array(c["amp_curle_drag_2f"]) ** 2), "k:", lw=1.0, label="Curle lift+drag (rss)")
    for cv in refs.get("curves", []):
        amp = np.array(cv["amp"]) * (np.sqrt(2) if cv.get("kind") == "rms" else 1.0) * np.sqrt(cv["r"] / r_ref)
        ax1.plot(np.deg2rad(cv["theta"]), amp, "o", ms=4, label=f"{cv['label']} r={cv['r']:g}")
    for pt in refs.get("points", []):
        amp = pt["amp"] * (np.sqrt(2) if pt.get("kind") == "rms" else 1.0) * np.sqrt(pt["r"] / r_ref)
        ax1.plot([np.deg2rad(pt["theta"])], [amp], "s", ms=6, label=f"{pt['label']} r={pt['r']:g}")
    ax1.set_rmax(1.25 * r_lim); ax1.set_theta_zero_location("E"); ax1.set_title(f"|p'| at f_St scaled to r={r_ref:g} (theta from downstream axis)"); ax1.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.35, -0.15))
    ax2 = fig.add_subplot(2, 2, 3)
    for d in args.decay_rays:
        rr = rays[f"theta={d:g}"]
        ax2.loglog(rr["r"], rr["amp_fst"], label=f"DNS theta={d:g} (slope {rr['decay_exponent_r_ge_20']:.2f})")
        ax2.loglog(rr["r"], rr["amp_curle_lift"], "--", lw=0.7, color="gray")
    rl = np.array(rays[f"theta={args.decay_rays[0]:g}"]["r"]); a0 = np.array(rays[f"theta={args.decay_rays[0]:g}"]["amp_fst"])
    j = np.argmin(np.abs(rl - 30)); ax2.loglog(rl, a0[j] * np.sqrt(30 / rl), "k:", label="r^-1/2")
    ax2.set_xlabel("r"); ax2.set_ylabel("|p'| at f_St"); ax2.set_title("Radial decay (dashed grey: Curle lift dipole)"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3, which="both")
    ax3 = fig.add_subplot(2, 2, 4)
    for Rr in args.radii:
        c = circles.get(f"r={Rr:g}")
        if not c:
            continue
        ratio = np.array(c["amp_fst"]) / np.maximum(np.array(c["amp_curle_lift"]), 1e-30)
        mask = np.abs(np.sin(th)) > 0.15
        ax3.plot(theta[mask], ratio[mask], lw=1.0, label=f"r={Rr:g}")
    ax3.axhline(1, color="k", lw=0.6); ax3.set_ylim(0.5, 1.6); ax3.set_xlabel("theta [deg]"); ax3.set_ylabel("DNS / compact convected Curle (lift)")
    ax3.set_title("Ratio vs angle (masked near the axis)"); ax3.legend(fontsize=8); ax3.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(args.png, dpi=90)
    print(f"-> {args.json}, {args.png}")


if __name__ == "__main__":
    main()
