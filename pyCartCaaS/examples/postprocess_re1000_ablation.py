"""Force-statistics table for the Re=1000 single-factor ablation runs.

Each case directory is a ``run_ns_cylinder_re1000_ma03.py`` output
(``history.npz`` with per-step t/cl/cd, optional ``diagnostics.npy``,
``mesh_axes.npz`` and ``fields/p_step_*.npy``). For every case the script
computes, over the statistics window (default t in [180, 420]):

* St from a Hann-windowed, 16x zero-padded FFT of C_L (raw-bin peak, St = f/Ma)
  and from interpolated up-crossings of C_L;
* mean/std C_D, mean C_L, C_L amplitude sqrt(2)*std and the half-cycle |C_L|
  peak range, the relative 3*St harmonic of the lift spectrum, the drag
  spectrum peak;
* start-up markers: centred one-period sliding rms reaching 90 % of the final
  amplitude, first half-cycle peak >= 90 %;
* integer 4-cycle blocks (mean C_D, amplitude, zero-crossing St) and
  cycle-by-cycle Kendall tau / linear slopes (slow drift);
* nan status and the final time;
* when ``fields/`` holds the frames of the last 45 time units: the y = +-2
  spurious-line test (rms(p') row profile over the frames in [375, 420],
  selected by recorded time with inclusive bounds - e.g. 91 frames for a
  dx=0.003 run that ends with an off-grid frame at t=420.000 - in the quiet
  upstream band x in [-5.8, -1.2] relative to an 81-row running median).

Percent changes are reported against the first case (the baseline). The case
directories are given as ``name=path`` pairs; ``--t0`` / ``--t1`` set the
statistics window, ``--mach`` the free-stream Mach number of all listed runs
(St = f / Ma) and ``--no-line-check`` skips the y = +-2 test. The table goes to
``--json``, the comparison figure to ``--png``.

    python examples/postprocess_re1000_ablation.py \
        baseline=output/ns_cylinder_re1000_ma03 \
        heated_wall=output/ablation_re1000/heated_wall ... \
        --json re1000_ablation.json --png re1000_ablation.png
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
from frame_times import frame_time_source, frames_in_window  # noqa: E402

MA = 0.3
P_INF = 1.0 / 1.4


def spectrum(t: np.ndarray, sig: np.ndarray, pad: int = 16):
    c = sig - sig.mean()
    dt = float(np.median(np.diff(t)))
    w = np.hanning(c.size)
    n = c.size * pad
    sp = np.abs(np.fft.rfft(c * w, n))
    f = np.fft.rfftfreq(n, dt)
    return f, sp


def _debounce_idx(idx: np.ndarray, frac: float = 0.25) -> np.ndarray:
    """Drop crossings closer than ``frac`` x the median spacing to the previous kept one.

    The IB force carries a step-to-step (Nyquist) alternation of 0.03-0.1 % of the
    lift amplitude (growing towards low Mach); near a zero crossing it produces
    clusters of three sign changes within a few steps, which without debouncing
    can triple the zero-crossing frequency (e.g. at Re=150, Ma=0.1).
    """
    if idx.size < 3:
        return idx
    # the genuine gaps (half or full periods) dominate the upper percentiles;
    # the jitter gaps are a few steps long
    ref = float(np.percentile(np.diff(idx), 90))
    keep = [int(idx[0])]
    for k in idx[1:]:
        if k - keep[-1] >= frac * ref:
            keep.append(int(k))
    return np.array(keep)


def up_crossings(t: np.ndarray, sig: np.ndarray) -> np.ndarray:
    c = sig - sig.mean()
    s = np.sign(c)
    # debounce ALL sign changes first (a jitter cluster around a down-crossing
    # contains a spurious up-crossing half a period away from the real ones),
    # then keep the clusters that start with an up-crossing
    idx_all = _debounce_idx(np.where(s[:-1] * s[1:] < 0)[0])
    idx = idx_all[s[idx_all] < 0]
    return t[idx] - c[idx] * (t[idx + 1] - t[idx]) / (c[idx + 1] - c[idx])


def half_cycle_peaks(t: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """max |C_L| between consecutive zero crossings of the RAW signal (not the mean-removed one)."""
    c = sig
    s = np.sign(c)
    zc = _debounce_idx(np.where(s[:-1] * s[1:] < 0)[0])
    peaks = [float(np.max(np.abs(c[zc[i] + 1: zc[i + 1] + 1]))) for i in range(len(zc) - 1)]
    return np.array(peaks)


def kendall_tau(x: np.ndarray) -> float:
    n = x.size
    if n < 3:
        return float("nan")
    conc = 0
    for i in range(n - 1):
        d = np.sign(x[i + 1:] - x[i])
        conc += int(d.sum())
    return float(conc / (n * (n - 1) / 2))


def case_stats(case: Path, t0: float, t1: float) -> dict:
    h = np.load(case / "history.npz")
    t, cl, cd = h["t"], h["cl"], h["cd"]
    out = {"case_dir": str(case), "t_end": float(t[-1]), "n_steps": int(t.size)}
    diag_path = case / "diagnostics.npy"
    if diag_path.exists():
        d = np.load(diag_path, allow_pickle=True)
        out["any_nan"] = bool(any(float(r["has_nan"]) for r in d))
        inwin = [r for r in d if t0 <= float(r["time"]) <= t1]
        if inwin:
            out["p_min_window"] = float(min(float(r["p_min"]) for r in inwin))
            out["p_max_window"] = float(max(float(r["p_max"]) for r in inwin))
    m = (t >= t0) & (t <= t1)
    if m.sum() < 1000 or t[m][-1] < t1 - 1.0:
        out["window_incomplete"] = True
        if m.sum() < 1000:
            return out
    tt, c, dd = t[m], cl[m], cd[m]
    f, sp = spectrum(tt, c)
    k = int(np.argmax(sp[1:]) + 1)
    f_peak = float(f[k])
    out["st_fft"] = f_peak / MA
    tz = up_crossings(tt, c)
    out["n_cycles"] = int(len(tz) - 1)
    out["st_zero_crossing"] = float((len(tz) - 1) / (tz[-1] - tz[0]) / MA) if len(tz) > 2 else None
    out["cd_mean"] = float(dd.mean()); out["cd_std"] = float(dd.std())
    out["cl_mean"] = float(c.mean()); out["cl_amp_sqrt2rms"] = float(np.sqrt(2) * c.std())
    if "cd_damp" in h.files:
        # force accounting: cl/cd = IB force + interior-damping momentum sink (zero without damping)
        out["force_includes_damping"] = True
        out["cd_damp_mean"] = float(h["cd_damp"][m].mean()); out["cd_ib_mean"] = float(h["cd_ib"][m].mean())
        out["cl_damp_amp_sqrt2rms"] = float(np.sqrt(2) * h["cl_damp"][m].std()); out["cl_ib_amp_sqrt2rms"] = float(np.sqrt(2) * h["cl_ib"][m].std())
    pk = half_cycle_peaks(tt, c)
    out["halfcycle_peak_min_max"] = [float(pk.min()), float(pk.max())] if pk.size else None
    band = (f > 2.7 * f_peak) & (f < 3.3 * f_peak)
    out["harmonic_3st_rel"] = float(sp[band].max() / sp[k]) if band.any() else None
    band2 = (f > 1.8 * f_peak) & (f < 2.2 * f_peak)
    out["harmonic_2st_rel_in_cl"] = float(sp[band2].max() / sp[k]) if band2.any() else None
    fd, spd = spectrum(tt, dd)
    kd = int(np.argmax(spd[1:]) + 1)
    out["cd_spectrum_peak_st"] = float(fd[kd] / MA)
    # start-up markers on the full history
    amp_final = out["cl_amp_sqrt2rms"]
    period = 1.0 / f_peak
    dt = float(np.median(np.diff(t)))
    win = max(2, int(round(period / dt)))
    c_all = cl - 0.0
    csum = np.cumsum(np.insert(c_all * c_all, 0, 0.0))
    rms = np.sqrt((csum[win:] - csum[:-win]) / win)          # trailing windows ending at index i+win
    t_mid = t[win // 2: win // 2 + rms.size]                  # centred
    above = np.where(np.sqrt(2) * rms >= 0.9 * amp_final)[0]
    out["t_90pct_amp_centred_sliding_rms"] = float(t_mid[above[0]]) if above.size else None
    pk_all_t = []
    s = np.sign(cl); zc = np.where(s[:-1] * s[1:] < 0)[0]
    for i in range(len(zc) - 1):
        seg = np.abs(cl[zc[i] + 1: zc[i + 1] + 1])
        j = int(np.argmax(seg))
        pk_all_t.append((float(t[zc[i] + 1 + j]), float(seg[j])))
    first = [tp for tp, v in pk_all_t if v >= 0.9 * amp_final]
    out["t_first_halfcycle_peak_ge_90pct"] = first[0] if first else None
    # integer 4-cycle blocks and per-cycle trends
    blocks = []
    nb = 4
    for b in range((len(tz) - 1) // nb):
        a, e = tz[b * nb], tz[(b + 1) * nb]
        mm = (t >= a) & (t < e)
        blocks.append({"t0": float(a), "t1": float(e), "cd_mean": float(cd[mm].mean()),
                       "cl_amp": float(np.sqrt(2) * cl[mm].std()), "st_zc": float(nb / (e - a) / MA)})
    out["blocks_4cycles"] = blocks
    if len(tz) > 4:
        cyc = [(tz[i], tz[i + 1]) for i in range(len(tz) - 1)]
        cdc = np.array([cd[(t >= a) & (t < e)].mean() for a, e in cyc])
        amc = np.array([np.sqrt(2) * cl[(t >= a) & (t < e)].std() for a, e in cyc])
        per = np.diff(tz)
        tm = np.array([(a + e) / 2 for a, e in cyc])
        out["trend"] = {
            "kendall_tau": {"cd": kendall_tau(cdc), "cl_amp": kendall_tau(amc), "period": kendall_tau(per)},
            "slope_per_100": {"cd": float(np.polyfit(tm, cdc, 1)[0] * 100), "cl_amp": float(np.polyfit(tm, amc, 1)[0] * 100),
                              "period": float(np.polyfit(tm, per, 1)[0] * 100)},
            "first_last_cycle": {"cd": [float(cdc[0]), float(cdc[-1])], "cl_amp": [float(amc[0]), float(amc[-1])],
                                 "st": [float(1 / per[0] / MA), float(1 / per[-1] / MA)]},
        }
    return out


def line_check(case: Path, t0: float = 375.0, t1: float = 420.0) -> dict | None:
    axes = case / "mesh_axes.npz"
    fields = case / "fields"
    if not axes.exists() or not fields.exists():
        return None
    m = np.load(axes)
    x, y = m["x_ds"], m["y_ds"]
    # exact frame times (sidecar / per-frame records, not k * save_every * dt); inclusive bounds: an
    # off-grid final frame at t=420.000 lies inside [375, 420]
    ks, _ = frames_in_window(case, t0, t1)
    files = [fields / f"p_step_{k:05d}.npy" for k in ks]
    if len(files) < 20:
        return None
    acc = None
    for f in files:
        p = np.load(f).astype(np.float64) - P_INF
        acc = p * p if acc is None else acc + p * p
    rms = np.sqrt(acc / len(files))
    ix = (x >= -5.8) & (x <= -1.2)
    prof = rms[:, ix].mean(axis=1)
    half = 40
    run = np.array([np.median(prof[max(0, i - half): i + half + 1]) for i in range(prof.size)])
    ratio = prof / run
    res = {"n_frames": len(files), "band_x": [-5.8, -1.2], "frames": [int(ks[0]), int(ks[-1])],
           "frame_time_source": frame_time_source(case)}
    for yy in (2.0, -2.0):
        cand = np.where(np.abs(y - yy) < 0.01)[0]
        if cand.size == 0:
            cand = np.array([int(np.argmin(np.abs(y - yy)))])
        res[f"max_ratio_rows_near_y{yy:+g}"] = float(np.max(ratio[cand]))
        res[f"rows_near_y{yy:+g}"] = [float(v) for v in y[cand]]
    # The 81-row running median is only local where the row spacing is (nearly)
    # uniform: restrict the "anywhere else" statistic to |y| in [0.5, 3] (the
    # block junction y=+-2.001 with margins; beyond ~3 the stretched rows make
    # the window span several length units).
    mask = (np.abs(y) < 3.0) & (np.abs(y) > 0.5)
    i = int(np.argmax(np.abs(ratio[mask] - 1)))
    res["max_abs_dev_abs_y_in_0.5_3"] = float(np.abs(ratio[mask] - 1).max())
    res["location_of_max_dev"] = float(y[mask][i])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+", help="name=path pairs; the first is the baseline")
    ap.add_argument("--t0", type=float, default=180.0)
    ap.add_argument("--t1", type=float, default=420.0)
    ap.add_argument("--json", default=str(ROOT / "output" / "analysis" / "re1000_ablation.json"))
    ap.add_argument("--png", default=str(ROOT / "output" / "analysis" / "re1000_ablation.png"))
    ap.add_argument("--no-line-check", action="store_true")
    ap.add_argument("--mach", type=float, default=0.3, help="free-stream Mach number of ALL listed runs (St = f / Ma); run Mach variants separately")
    args = ap.parse_args()
    global MA
    MA = float(args.mach)

    results = {}
    order = []
    for item in args.cases:
        name, path = item.split("=", 1)
        case = Path(path)
        print(f"[{name}] {case}", flush=True)
        st = case_stats(case, args.t0, args.t1)
        if not args.no_line_check:
            lc = line_check(case)
            if lc is not None:
                st["y2_line_check"] = lc
        results[name] = st
        order.append(name)
    base = results[order[0]]
    for name in order[1:]:
        r = results[name]
        if "cd_mean" in r and "cd_mean" in base:
            r["delta_vs_baseline_pct"] = {
                "st_fft": 100 * (r["st_fft"] / base["st_fft"] - 1),
                "st_zero_crossing": 100 * (r["st_zero_crossing"] / base["st_zero_crossing"] - 1),
                "cd_mean": 100 * (r["cd_mean"] / base["cd_mean"] - 1),
                "cl_amp_sqrt2rms": 100 * (r["cl_amp_sqrt2rms"] / base["cl_amp_sqrt2rms"] - 1),
            }
    payload = {"window": [args.t0, args.t1], "baseline": order[0], "order": order, "cases": results}
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\n{'case':16s} {'St_fft':>7s} {'St_zc':>7s} {'C_D':>7s} {'C_L amp':>8s} {'peaks':>13s} {'3St%':>5s} {'t90':>6s} {'nan':>4s}")
    for name in order:
        r = results[name]
        if "cd_mean" not in r:
            print(f"{name:16s}  (window incomplete: t_end={r['t_end']:.1f})")
            continue
        pk = r["halfcycle_peak_min_max"]
        print(f"{name:16s} {r['st_fft']:7.4f} {r['st_zero_crossing']:7.4f} {r['cd_mean']:7.3f} {r['cl_amp_sqrt2rms']:8.3f} "
              f"{pk[0]:6.3f}-{pk[1]:6.3f} {100 * r['harmonic_3st_rel']:5.1f} {r['t_90pct_amp_centred_sliding_rms'] or float('nan'):6.1f} "
              f"{str(r.get('any_nan', '?')):>4s}")
        if "y2_line_check" in r:
            lc = r["y2_line_check"]
            print(f"{'':16s} y=+-2 line: max ratio {lc['max_ratio_rows_near_y+2']:.3f} / {lc['max_ratio_rows_near_y-2']:.3f}, "
                  f"max |dev| elsewhere {lc['max_abs_dev_abs_y_in_0.5_3']:.3f} at y={lc['location_of_max_dev']:+.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 2, figsize=(15, 10))
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        for i, name in enumerate(order):
            case = Path(results[name]["case_dir"])
            h = np.load(case / "history.npz")
            t, cl, cd = h["t"], h["cl"], h["cd"]
            lw = 1.6 if i == 0 else 0.9
            ax[0, 0].plot(t[::20], cd[::20], lw=lw, color=colors[i % 10], label=name)
            m = (t >= args.t1 - 45) & (t <= args.t1)
            ax[0, 1].plot(t[m], cl[m], lw=lw, color=colors[i % 10], label=name)
            mw = (t >= args.t0) & (t <= args.t1)
            if mw.sum() > 1000:
                f, sp = spectrum(t[mw], cl[mw])
                ax[1, 0].semilogy(f / MA, sp / sp.max(), lw=lw, color=colors[i % 10], label=name)
        ax[0, 0].set_xlabel("t"); ax[0, 0].set_ylabel("C_D"); ax[0, 0].set_title("Drag history"); ax[0, 0].legend(fontsize=8)
        ax[0, 0].set_ylim(0.5, 2.3)
        ax[0, 1].set_xlabel("t"); ax[0, 1].set_ylabel("C_L"); ax[0, 1].set_title(f"Lift, last 45 time units"); ax[0, 1].legend(fontsize=8, ncol=2)
        ax[1, 0].set_xlim(0, 1.0); ax[1, 0].set_ylim(1e-4, 1.5); ax[1, 0].axvspan(0.23, 0.24, color="g", alpha=0.15)
        ax[1, 0].set_xlabel("St"); ax[1, 0].set_ylabel("|FFT(C_L)| / peak"); ax[1, 0].set_title(f"Lift spectra, t in [{args.t0:g},{args.t1:g}]"); ax[1, 0].legend(fontsize=8)
        names = [n for n in order[1:] if "delta_vs_baseline_pct" in results[n]]
        if names:
            xs = np.arange(len(names)); wdt = 0.27
            for j, (key, lab) in enumerate((("cd_mean", "mean C_D"), ("cl_amp_sqrt2rms", "C_L amplitude"), ("st_zero_crossing", "St (zero-crossing)"))):
                vals = [results[n]["delta_vs_baseline_pct"][key] for n in names]
                ax[1, 1].bar(xs + (j - 1) * wdt, vals, wdt, label=lab)
            ax[1, 1].axhline(0, color="k", lw=0.6); ax[1, 1].set_xticks(xs); ax[1, 1].set_xticklabels(names, rotation=20, fontsize=8)
            ax[1, 1].set_ylabel(f"change vs {order[0]} [%]"); ax[1, 1].set_title("Single-factor changes vs the baseline"); ax[1, 1].legend(fontsize=8); ax[1, 1].grid(axis="y", alpha=0.3)
        plt.tight_layout(); plt.savefig(args.png, dpi=90)
        print(f"figure -> {args.png}")
    except Exception as exc:  # pragma: no cover
        print(f"plot skipped: {exc}")


if __name__ == "__main__":
    main()
