"""Acoustic source analysis of a Re=1000 cylinder run at the shedding frequency.

From the ``fields/{p,u,v}_step_*.npy`` frames of ``run_ns_cylinder_re1000_ma03.py``
(0.5 time units apart, ::2 downsampled) over a statistics window this script
computes

1. Hann-windowed complex amplitudes of p', u', v' at f_St (and p' at 2 f_St);
2. the Morfey acoustic intensity for a uniform mean flow (rho0 = 1, c0 = 1,
   U0 = (Ma, 0)): I_x = <(p' + Ma u')(u' + Ma p')>, I_y = <(p' + Ma u') v'>,
   its lateral outward profiles at |y| = 4, 6, 8 and where the lateral power
   is fed from (x < 2 / 2 < x < 8 / x > 8);
3. the compact convected Curle prediction of the lift dipole (and the 2 f_St
   drag dipole) from the force history with the 2D convected Green's function
   G = -(i/4beta) exp(i M k X/beta^2) H0^(2)(k r_beta/beta^2) (e^{+i omega t}
   convention), the DNS/dipole amplitude ratio at observers and a 1D scan that
   fits a second y-dipole on the axis to the residual (secondary-source
   localisation);
4. optionally the same maps for a comparison run (e.g. a restart without the
   outflow sponge) over a shorter shared window, broadband (time-averaged);
   the two runs' frames are paired by physical time.

The statistics go to ``--json``, the maps (x, y, P, P2, Ix, Iy, P_dipole, ratio,
rms) to the ``.npz`` of the same name and a six-panel figure to ``--png``;
``--mach`` gives the free-stream Mach number of the run (default 0.3).

Frame times: every frame is stamped from the run's own record
(``frame_times.frames_in_window``: sidecar ``fields/frame_times.npz`` or the
per-frame diagnostics), not as ``k * FRAME_DT``, so the frames that follow an
off-grid capture (the final ``step == total_steps`` frame of a launch that was
later resumed) carry their true times. Stamps one frame interval late would
bias ``dipole_vs_dns/*/dphase_deg`` (by -12.4 deg at the Re=1000 f_St) and the
complex-residual misfits (``dipole_only_misfit_frac``), while amplitude ratios,
intensities and spatial phase gradients would be unaffected. Window bounds are
inclusive within 1e-6, so a frame exactly at a window bound (e.g. an off-grid
final frame at t = 420.000 for the window [180, 420]) is always selected.

Example: the statistics of a sponge-on Re=1000 run over [180, 420], plus a
broadband comparison over [440, 463] between a sponge-free restart and the
sponge-on continuation, both resumed from that run's t = 420 checkpoint (both
continuations carry the off-grid t = 420 frame of the first launch and the
``(k-1)*save_every*dt`` frames after it; the comparison pairs the frames by
their recorded times):

    python examples/postprocess_acoustic_sources_re1000.py \
        --case-dir RUN_DIR --t0 180 --t1 420 \
        --compare-dir NOSPONGE_RESTART_DIR --compare-ref SPONGE_CONTINUATION_DIR \
        --compare-t0 440 --compare-t1 463 \
        --json re1000_acoustic_sources.json --png re1000_acoustic_sources.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if str(ROOT / "examples") not in sys.path:
    sys.path.insert(1, str(ROOT / "examples"))
from frame_times import frame_spacing, frame_time_source, frame_times, frames_in_window  # noqa: E402

MA = 0.3                                # overwritten by --mach in main()
P_INF = 1.0 / 1.4
GAMMA = 1.4
FRAME_DT = 433 * 0.5 * 0.003 / 1.3      # default (dx=0.003, CFL 0.5, Ma 0.3); main() derives it from the run
BETA2 = 1.0 - MA * MA
BETA = np.sqrt(BETA2)
Q_DYN = 0.5 * MA * MA                   # 0.5 rho U^2 (rho = 1), D = 1


def set_mach(mach: float) -> None:
    global MA, BETA2, BETA, Q_DYN
    MA = mach
    BETA2 = 1.0 - MA * MA
    BETA = np.sqrt(BETA2)
    Q_DYN = 0.5 * MA * MA


def derive_frame_dt(case: Path) -> float:
    """save_every * dt of the run (median frame spacing of its frame record); the default without one."""
    try:
        fd = frame_spacing(case)
        return fd if np.isfinite(fd) else FRAME_DT
    except Exception:
        return FRAME_DT


def frames_in(case: Path, t0: float, t1: float) -> list[int]:
    """Frames (p, u, v on disk) whose recorded time lies in [t0, t1] (inclusive within 1e-6)."""
    return frames_in_window(case, t0, t1, require=("p", "u", "v"))[0]


def load(case: Path, name: str, k: int) -> np.ndarray:
    return np.load(case / "fields" / f"{name}_step_{k:05d}.npy").astype(np.float64)


def single_frequency_maps(case: Path, ks: list[int], f_st: float, tk: np.ndarray | None = None):
    """Hann-windowed DFT maps at f_St (p', u', v'), 2 f_St (p') and the rms of p' over the frames ``ks``.

    ``tk`` are the frames' physical times; by default they are read from the run's frame record
    (never ``k * FRAME_DT``, see the module docstring).
    """
    tk = frame_times(case)[np.asarray(ks, dtype=int)] if tk is None else np.asarray(tk, dtype=float)
    w = np.hanning(len(ks))
    wn = 2.0 / w.sum()
    ph1 = np.exp(-2j * np.pi * f_st * tk) * w * wn
    ph2 = np.exp(-2j * np.pi * 2 * f_st * tk) * w * wn
    P = U = V = P2 = None
    rms = None
    for j, k in enumerate(ks):
        p = load(case, "p", k) - P_INF
        u = load(case, "u", k) - MA
        v = load(case, "v", k)
        if P is None:
            P = np.zeros(p.shape, complex); U = np.zeros(p.shape, complex); V = np.zeros(p.shape, complex)
            P2 = np.zeros(p.shape, complex); rms = np.zeros(p.shape)
        P += p * ph1[j]; U += u * ph1[j]; V += v * ph1[j]; P2 += p * ph2[j]
        rms += p * p
    return P, U, V, P2, np.sqrt(rms / len(ks))


def broadband_maps(case: Path, ks: list[int]):
    acc_p = acc_iy = None
    for k in ks:
        p = load(case, "p", k) - P_INF; u = load(case, "u", k) - MA; v = load(case, "v", k)
        iy = (p + MA * u) * v
        acc_p = p * p if acc_p is None else acc_p + p * p
        acc_iy = iy if acc_iy is None else acc_iy + iy
    return np.sqrt(acc_p / len(ks)), acc_iy / len(ks)


def green(X, Y, k):
    """2D convected Green's function and its gradient (e^{+i w t}; outgoing H0^(2))."""
    from scipy.special import hankel2
    rb = np.sqrt(X * X + BETA2 * Y * Y)
    arg = k * rb / BETA2
    ph = np.exp(1j * MA * k * X / BETA2)
    G = (-1j / (4 * BETA)) * ph * hankel2(0, arg)
    dG_dY = (1j * k / (4 * BETA)) * ph * hankel2(1, arg) * Y / rb
    dG_dX = (-1j / (4 * BETA)) * ph * ((1j * MA * k / BETA2) * hankel2(0, arg) - hankel2(1, arg) * k * X / (BETA2 * rb))
    return G, dG_dX, dG_dY


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", default=str(ROOT / "output" / "ns_cylinder_re1000_ma03"))
    ap.add_argument("--t0", type=float, default=180.0)
    ap.add_argument("--t1", type=float, default=420.0)
    ap.add_argument("--compare-dir", default=None, help="second run (e.g. sponge off) for a broadband comparison")
    ap.add_argument("--compare-ref", default=None, help="reference run for the comparison window (default: --case-dir)")
    ap.add_argument("--compare-t0", type=float, default=440.0)
    ap.add_argument("--compare-t1", type=float, default=463.0)
    ap.add_argument("--mach", type=float, default=0.3, help="free-stream Mach number of the run (default 0.3)")
    ap.add_argument("--json", default=str(ROOT / "output" / "analysis" / "re1000_acoustic_sources.json"))
    ap.add_argument("--png", default=str(ROOT / "output" / "analysis" / "re1000_acoustic_sources.png"))
    args = ap.parse_args()

    case = Path(args.case_dir)
    set_mach(args.mach)
    global FRAME_DT
    FRAME_DT = derive_frame_dt(case)
    mesh = np.load(case / "mesh_axes.npz"); x, y = mesh["x_ds"], mesh["y_ds"]
    row = lambda yy: int(np.argmin(np.abs(y - yy)))
    col = lambda xx: int(np.argmin(np.abs(x - xx)))
    hist = np.load(case / "history.npz"); t, cl, cd = hist["t"], hist["cl"], hist["cd"]
    ks, tk = frames_in_window(case, args.t0, args.t1, require=("p", "u", "v"))
    if not ks:
        raise SystemExit(f"{case}: no frames in [{args.t0}, {args.t1}]")
    tk0, tk1 = float(tk[0]), float(tk[-1])
    # shedding frequency from the lift spectrum over the same window
    m = (t >= tk0) & (t <= tk1)
    c = cl[m] - cl[m].mean(); w = np.hanning(c.size); n = c.size * 16
    sp = np.abs(np.fft.rfft(c * w, n)); f = np.fft.rfftfreq(n, float(np.median(np.diff(t[m]))))
    f_st = float(f[np.argmax(sp[1:]) + 1]); k_ac = 2 * np.pi * f_st
    res = {"case": str(case), "window": [tk0, tk1], "n_frames": len(ks), "f_St": f_st, "St": f_st / MA, "lambda0": 1.0 / f_st,
           "mach": MA, "frame_dt": FRAME_DT, "frames": [int(ks[0]), int(ks[-1])], "frame_time_source": frame_time_source(case)}
    print(f"frames {ks[0]}..{ks[-1]} ({len(ks)}) t in [{tk0:.3f}, {tk1:.3f}] ({res['frame_time_source']}), "
          f"f_St={f_st:.5f} St={f_st / MA:.4f}", flush=True)

    P, U, V, P2, rms = single_frequency_maps(case, ks, f_st, tk=tk)
    Qm = P + MA * U
    Ix = 0.5 * np.real(Qm * np.conj(U + MA * P)); Iy = 0.5 * np.real(Qm * np.conj(V))
    xs_report = [-5.5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9.8]
    for yy in (4, 6, 8):
        out = 0.5 * (Iy[row(yy), :] - Iy[row(-yy), :])
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (out[1:] + out[:-1]) * np.diff(x))])
        res[f"Iy_out_y{yy}"] = {f"{xx}": float(out[col(xx)]) for xx in xs_report}
        tot = cum[-1]
        res[f"lateral_power_split_y{yy}"] = {"x<2": float(cum[col(2)] / tot), "2<x<8": float((cum[col(8)] - cum[col(2)]) / tot), "x>8": float((tot - cum[col(8)]) / tot)}
    res["ampP_x0"] = {f"{yy}": float(abs(P[row(yy), col(0)])) for yy in (3, 4, 5, 6, 7, 8, 9, 9.9)}
    res["phase_gradient_x0_ky"] = {f"{yy}": float(np.median(np.imag(np.gradient(P, y, axis=0) / P)[row(yy) - 5: row(yy) + 6, col(0) - 5: col(0) + 6])) for yy in (4, 6, 8, 9.5)}

    # ---- compact Curle lift dipole / drag dipole from the force history
    tt = t[m]; wn = 2.0 / w.sum()
    CL = np.sum((cl[m] - cl[m].mean()) * w * np.exp(-2j * np.pi * f_st * tt)) * wn
    CD2 = np.sum((cd[m] - cd[m].mean()) * w * np.exp(-2j * np.pi * 2 * f_st * tt)) * wn
    res["CL_amp_fSt"] = float(abs(CL)); res["CD_amp_2fSt"] = float(abs(CD2))

    def p_lift(xo, yo, xs=0.0):
        _, _, gy = green(xo - xs, yo, k_ac); F2 = -CL * Q_DYN   # force on the fluid
        return -F2 * gy

    def p_drag2(xo, yo):
        _, gx, _ = green(xo, yo, 2 * k_ac); F1 = -CD2 * Q_DYN
        return -F1 * gx

    obs = [(-5, 4), (-4, 6), (-3, 8), (-2, 9.5), (0, 4), (0, 6), (0, 8), (0, 9.5), (2, 8), (4, 8), (5, 9.5), (8, 8), (-4, 3)]
    res["dipole_vs_dns"] = {}
    for xo, yo in obs:
        pd = P[row(yo), col(xo)]; pp = p_lift(xo, yo)
        res["dipole_vs_dns"][f"({xo},{yo})"] = {"P_dns": float(abs(pd)), "P_dipole": float(abs(pp)), "ratio": float(abs(pd) / abs(pp)), "dphase_deg": float(np.degrees(np.angle(pd / pp)))}
    res["drag_dipole_2fSt_axis"] = {}
    for xo in (-5.5, -4, -3, -2):
        pd = P2[row(0), col(xo)]; pp = p_drag2(xo, 0.0)
        res["drag_dipole_2fSt_axis"][f"({xo},0)"] = {"P_dns": float(abs(pd)), "P_dipole": float(abs(pp)), "ratio": float(abs(pd) / abs(pp))}
    # secondary y-dipole scan over clean-region observers
    obs_pts = [(xo, yo) for xo in np.arange(-5.5, 8.01, 0.5) for yo in (4, 5, 6, 7, 8, 9, -4, -5, -6, -7, -8, -9)]
    Pobs = np.array([P[row(yo), col(xo)] for xo, yo in obs_pts]); Pdip = np.array([p_lift(xo, yo) for xo, yo in obs_pts])
    R = Pobs - Pdip
    res["dipole_only_misfit_frac"] = float(np.linalg.norm(R) / np.linalg.norm(Pobs))
    scan = []
    for xs in np.arange(-1.0, 10.01, 0.25):
        b = -np.array([green(xo - xs, yo, k_ac)[2] for xo, yo in obs_pts])
        F = np.vdot(b, R) / np.vdot(b, b)
        scan.append((float(xs), float(abs(F) / abs(CL * Q_DYN)), float(np.linalg.norm(R - F * b) / np.linalg.norm(R))))
    scan = np.array(scan); ib = int(np.argmin(scan[:, 2]))
    res["secondary_dipole_scan"] = {"xs": scan[:, 0].tolist(), "F_rel_to_lift_dipole": scan[:, 1].tolist(), "resid_frac": scan[:, 2].tolist(),
                                    "best_xs": float(scan[ib, 0]), "best_F_rel": float(scan[ib, 1]), "best_resid_frac": float(scan[ib, 2])}
    Pd_map = p_lift(*np.meshgrid(x, y))
    ratio_map = np.abs(P) / np.abs(Pd_map)
    print(f"dipole-only misfit {res['dipole_only_misfit_frac']:.3f}; secondary dipole best at x={scan[ib, 0]:.2f}, F/F_lift={scan[ib, 1]:.2f}, residual {scan[ib, 2]:.3f}", flush=True)

    # ---- optional comparison run (broadband, shared window)
    comp = None
    if args.compare_dir:
        cmp_case = Path(args.compare_dir); ref_case = Path(args.compare_ref) if args.compare_ref else case
        ks_c, tk_c = frames_in_window(cmp_case, args.compare_t0, args.compare_t1, require=("p", "u", "v"))
        ks_r, tk_r = frames_in_window(ref_case, args.compare_t0, args.compare_t1, require=("p", "u", "v"))
        # pair the frames of the two runs by physical time (identical indices only when both runs share the frame grid)
        by_time_r = {round(float(tt), 5): k for k, tt in zip(ks_r, tk_r)}
        pairs = [(k, by_time_r[round(float(tt), 5)]) for k, tt in zip(ks_c, tk_c) if round(float(tt), 5) in by_time_r]
        if not pairs:
            raise SystemExit(f"no frames at common times in [{args.compare_t0}, {args.compare_t1}] for {cmp_case} vs {ref_case}")
        common_c = [k for k, _ in pairs]; common_r = [k for _, k in pairs]
        t_common = [float(tk_c[ks_c.index(k)]) for k in common_c]
        rms_c, iy_c = broadband_maps(cmp_case, common_c); rms_r, iy_r = broadband_maps(ref_case, common_r)
        comp = {"compare": str(cmp_case), "reference": str(ref_case), "window": [t_common[0], t_common[-1]], "n_frames": len(pairs),
                "frames_compare": [int(common_c[0]), int(common_c[-1])], "frames_reference": [int(common_r[0]), int(common_r[-1])],
                "frame_time_source_compare": frame_time_source(cmp_case), "frame_time_source_reference": frame_time_source(ref_case)}
        for yy in (4, 6, 8):
            comp[f"Iy_out_y{yy}_ref"] = {f"{xx}": float(0.5 * (iy_r[row(yy), col(xx)] - iy_r[row(-yy), col(xx)])) for xx in xs_report}
            comp[f"Iy_out_y{yy}_cmp"] = {f"{xx}": float(0.5 * (iy_c[row(yy), col(xx)] - iy_c[row(-yy), col(xx)])) for xx in xs_report}
        comp["rms_x0_ref"] = {f"{yy}": float(rms_r[row(yy), col(0)]) for yy in (3, 4, 5, 6, 7, 8, 9, 9.9)}
        comp["rms_x0_cmp"] = {f"{yy}": float(rms_c[row(yy), col(0)]) for yy in (3, 4, 5, 6, 7, 8, 9, 9.9)}
        comp["rms_y6_ref"] = {f"{xx}": float(rms_r[row(6), col(xx)]) for xx in xs_report}
        comp["rms_y6_cmp"] = {f"{xx}": float(rms_c[row(6), col(xx)]) for xx in xs_report}
        res["comparison"] = comp

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez(Path(args.json).with_suffix(".npz"), x=x, y=y, P=P, P2=P2, Ix=Ix, Iy=Iy, P_dipole=Pd_map, ratio=ratio_map, rms=rms)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(20, 11))
    a = ax[0, 0]
    im = a.pcolormesh(x, y, np.log10(np.abs(P) + 1e-9), shading="auto", vmin=-3.6, vmax=-2.2, cmap="viridis")
    plt.colorbar(im, ax=a, label="log10 |p'| at f_St"); a.set_aspect("equal"); a.set_title(f"DNS: |p'(f_St)|, t in [{tk0:.0f},{tk1:.0f}]")
    a.axvline(8, color="w", ls="--", lw=0.6)
    a = ax[0, 1]
    im = a.pcolormesh(x, y, np.clip(ratio_map, 0, 4), shading="auto", vmin=0, vmax=4, cmap="coolwarm")
    plt.colorbar(im, ax=a, label="|p'_DNS| / |p'_lift dipole|"); a.set_aspect("equal"); a.set_title("DNS / compact Curle lift dipole (1 = pure dipole)")
    a.axvline(8, color="k", ls="--", lw=0.6)
    a = ax[0, 2]
    mag = np.hypot(Ix, Iy)
    im = a.pcolormesh(x, y, np.log10(mag + 1e-12), shading="auto", vmin=-7.5, vmax=-5, cmap="magma")
    plt.colorbar(im, ax=a, label="log10 |I| at f_St"); a.set_aspect("equal"); a.set_title("Acoustic intensity at f_St (arrows: energy flux direction)")
    for xx in np.arange(-5.5, 10, 0.9):
        for yy in np.arange(-9.5, 10, 0.9):
            if abs(yy) < 2.6: continue
            r_, c_ = row(yy), col(xx); nn = np.hypot(Ix[r_, c_], Iy[r_, c_])
            if nn > 0: a.arrow(xx, yy, 0.55 * Ix[r_, c_] / nn, 0.55 * Iy[r_, c_] / nn, head_width=0.18, color="c", length_includes_head=True)
    a.axvline(8, color="w", ls="--", lw=0.6)
    a = ax[1, 0]
    for yy in (4, 6, 8):
        out = 0.5 * (Iy[row(yy), :] - Iy[row(-yy), :]); a.plot(x, out, label=f"|y| = {yy}")
    a.axvline(2, color="k", ls=":", lw=0.6); a.axvline(8, color="k", ls="--", lw=0.6); a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("x"); a.set_ylabel("outward I_y at f_St"); a.set_title("Lateral outward energy flux vs x (dashed: sponge start)"); a.legend(); a.grid(alpha=0.3)
    a = ax[1, 1]
    a.plot(scan[:, 0], scan[:, 2], "o-", ms=3); a.set_xlabel("x_s of a second y-dipole on the axis"); a.set_ylabel("residual / |DNS - lift dipole|")
    a.set_title(f"Secondary-source scan: best x_s = {scan[ib, 0]:.1f}, |F_s|/|F_lift| = {scan[ib, 1]:.2f}"); a.axvline(8, color="k", ls="--", lw=0.6); a.grid(alpha=0.3)
    a = ax[1, 2]
    if comp is not None:
        for yy, mk in ((4, "o"), (6, "s"), (8, "^")):
            ref = [comp[f"Iy_out_y{yy}_ref"][f"{xx}"] for xx in xs_report]; cmpv = [comp[f"Iy_out_y{yy}_cmp"][f"{xx}"] for xx in xs_report]
            a.plot(xs_report, ref, mk + "-", label=f"sponge on, |y|={yy}"); a.plot(xs_report, cmpv, mk + "--", label=f"sponge off, |y|={yy}")
        a.axvline(8, color="k", ls="--", lw=0.6); a.axhline(0, color="k", lw=0.5); a.set_xlabel("x"); a.set_ylabel("outward <(p'+Ma u')v'> (broadband)")
        a.set_title(f"Restart comparison t in [{comp['window'][0]:.0f},{comp['window'][1]:.0f}]"); a.legend(fontsize=7, ncol=2); a.grid(alpha=0.3)
    else:
        a.axis("off")
    plt.tight_layout(); plt.savefig(args.png, dpi=90)
    print(f"json -> {args.json}\nfigure -> {args.png}")


if __name__ == "__main__":
    main()
