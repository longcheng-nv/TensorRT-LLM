"""Post-processing of one ``run_thesis_cylinder.py`` case: thesis Table 10/11 statistics, Fig. 37-42 and Fig. 50 quantities.

    python examples/thesis_ch3/postprocess_thesis_cylinder.py --case-dir output/thesis_ch3/<case> --t0 300 --t1 2000

Inputs (all written by the driver): ``params.json``, ``history.npz`` (per-step forces, wall error, body
motion), ``probes.npz``, ``mean_fields.npz``, ``ib_force_mean.npz``, ``last_fields.npz``, ``mesh_axes.npz``.
Statistics are taken over the window ``[t0, t1]`` (defaults: ``stats_start`` of the run and its final
time). Every force number is quoted with that window. The window is applied by STEP INDEX
(``run_thesis_cylinder.window_mask``: steps ``ceil(t0/dt) .. floor(t1/dt)`` with a 1e-9-step
round-off tolerance), the same rule the driver's running means / per-point force sums follow, so a
window starting at the run's ``stats_start`` holds exactly the accumulator's samples (selecting on
the stored ``t >= t0`` differs by one sample when the float-accumulated solver time and ``k*dt``
straddle an on-grid ``t0``).

Conventions
-----------
* St from the Hann-windowed, 16x zero-padded FFT of C_L (raw-bin peak, St = f/Ma) and from the
  debounced up-crossings of C_L about its mean (helpers of ``examples/postprocess_re1000_ablation.py``);
* ``cl_rms`` = thesis (3.25) ``sqrt(sum (C_L - mean)^2 / N_t)`` (a TRUE rms about the mean);
  ``cl_amp`` = ``sqrt(2) cl_rms``; ``cl_rms_about_zero`` = ``sqrt(mean C_L^2)``;
* ``cl/cd`` are the solver's columns (the Lagrangian IB force when the thesis's damping-free
  set-up runs; IB + interior-damping sink with ``--damping``); for an oscillating body they include
  the inertial term of the displaced interior fluid (``history.inertial_y``), and
  ``cl_rms_alt_inertia`` re-evaluates the rms with the OTHER area convention (0.25 pi <-> geometric);
* probes: ``p_rms`` about the probe mean over the window; ``p_rms_probe`` at (``--probe-r``, ``--probe-theta``),
  default r 75 (Table 10) when recorded, theta 90 deg = (0, r) (thesis Fig. 37); the directivity is
  ``p_rms(theta)`` on that circle, theta from the DOWNSTREAM +x axis counter-clockwise;
* mean Cp(theta) = (p_mean - p_inf)/(0.5 rho_inf U^2) with p_inf = 1/gamma, rho_inf = 1, U = Ma,
  bilinearly interpolated from ``mean_fields.npz`` on r = 0.5 (the Lagrangian surface) and on
  r = 0.5 + 2.5 dx (outside the smeared IB band: the delta kernel transmits the wall data over
  ~2.5 cells each side, so the r = 0.5 curve reads the IB band itself); theta as above, so the thesis
  Fig. 38(a) axis 180..360 has the front stagnation point Cp = 1 at 180 deg. For a moving body the
  surface is taken at the rest position (documented in ``cp.note``);
* body-force distribution (thesis Fig. 39): the mean per-point Lagrangian force on the fluid
  ``F_k`` (``fx_step/fy_step`` = time average of the per-step force summed over every forcing call of
  the step) scaled to a body-force coefficient per unit arc length ``f_k = -F_k (2/Ma^2) / ds_k`` so
  that ``sum_k f_k ds_k = C_D`` (IB part),
  plus, for a stationary body, the mean spread-force field on the frame grid inside [-1, 1]^2
  reconstructed with the run's delta kernel. The identity is checked over the accumulator's OWN
  samples (``cd_ib_mean_same_window``, ``identity_residual_x``; lift: ``sum f_y ds = mean (C_L,IB -
  inertial_y)``, ``identity_residual_y``). For ``body_force_model = penalization`` (thesis BF3, a
  grid-based volume force) no Lagrangian point force exists: the block is empty with
  ``lagrangian_force_defined = False`` and a ``note`` instead of a spurious ``sum f ds = 0``;
* wall-boundary-condition error (thesis (3.23)-(3.24), Fig. 50): L2 / Linf statistics over the window
  and the full series plot;
* interior Mach number (thesis Fig. 42): max / mean of the LAB-FRAME ``|u|/c`` over the cells inside
  the body polygon of ``last_fields.npz`` (the thesis colour map; bounds 0.038 cylinder, 0.005
  square) AND of the BODY-RELATIVE ``|u - U_w|/c`` with ``U_w`` the prescribed wall velocity at the
  final step (``last_fields.body_velocity``, fallback ``history.v_body[-1]``). For a moving body the
  lab-frame value follows the rigidly co-moving interior fluid and depends on the phase at the last
  step (the thesis's cylinder bound 0.038 equals the peak body velocity Y_m 2 pi f_e = 0.0377); the
  relative value measures the no-slip quality and is the one to judge moving bodies by;
* ``shedding_started`` = ``cl_rms > 1e-3``; ``n_cycles`` = cycles in the window from the FFT peak frequency,
  ``round((t1 - t0) f_st)`` (``n_cycles_up_crossings`` keeps the raw up-crossing count, which the step-to-step
  IB-force jitter inflates for moving bodies).

summary.json schema (FIXED; every key present, ``null`` where not computable)::

    {
      "case": str,                         # "cylinder" | "square"
      "case_dir": str,
      "params": {shape, re, mach, dx, cfl, kernel, ds_ratio, n_ib_points, dx_over_ds_actual, domain,
                 block_half, mesh, metrics, q0, npml, filter_sigma, filter_interval, filter_form,
                 coupled, coupled_filter, damping, heated_wall, motion {amplitude, frequency, start},
                 inertial_area_used, body_area, dt, total_time, final_time, path, ms_per_step, nx, ny,
                 ib_operator, backend, device, body_force_model, dc_filter},
      "window": [t0, t1], "n_samples": int, "window_complete": bool,
      "f_st": float|null, "st_fft": float|null, "st_zero_crossing": float|null,
      "cd_mean": float, "cd_std": float, "cd_ib_mean": float, "cd_damp_mean": float,
      "cl_mean": float, "cl_rms": float, "cl_rms_about_zero": float, "cl_amp": float,
      "cl_amp_halfcycle_peak_mean": float|null, "cl_ib_rms": float,
      "cl_rms_alt_inertia": float|null, "alt_inertial_area": float|null,
      "p_rms_probe": {"r": float|null, "theta_deg": float|null, "value": float|null, "value_x1e5": float|null,
                      "p_mean": float|null},
      "directivity": {"r": float|null, "theta_deg": [...], "p_rms": [...]},
      "directivity_all": {"r=<r>": {"theta_deg": [...], "p_rms": [...]}, ...},
      "cp": {"theta_deg": [...], "cp_r05": [...], "cp_r05_plus": [...], "r_plus": float, "note": str,
             "cp_stagnation_r05": float|null, "cp_stagnation_r05_plus": float|null,
             "cp_base_r05": float|null, "cp_base_r05_plus": float|null},
      "wall_error": {"l2_mean": float, "l2_max": float, "l2_min": float, "l2_final": float,
                     "linf_mean": float, "linf_max": float, "series_png": str|null},
      "interior_mach_max": float|null, "interior_mach_mean": float|null, "interior_cells": int,
      "interior_mach_relative_max": float|null, "interior_mach_relative_mean": float|null,
      "interior_body_velocity_final": [u_w, v_w], "interior_mach_note": str,
      "body_force": {"theta_deg": [...], "s": [...], "fx": [...], "fy": [...], "sum_fx_ds": float|null,
                     "sum_fy_ds": float|null, "window": [t_start, t_end], "n_samples": int,
                     "field_npz": str|null, "lagrangian_force_defined": bool,
                     "cd_ib_mean_same_window": float|null, "cl_ib_mean_same_window": float|null,
                     "identity_residual_x": float|null, "identity_residual_y": float|null, "note": str},
      "n_cycles": int, "shedding_started": bool,
      "figures": {"forces": str, "cp": str, "directivity": str|null, "probe": str|null,
                  "body_force": str, "wall_error": str}
    }
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=RuntimeWarning)

from pycartcaas.core2d.ib import distribution_1d  # noqa: E402
from examples.thesis_ch3.run_thesis_cylinder import window_mask  # noqa: E402  (the driver's window rule)

P_INF_GAMMA = 1.4


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ABL = _load_module("postprocess_re1000_ablation")  # spectrum / up_crossings / half_cycle_peaks


def _f(x) -> float | None:
    """JSON-safe float (None for NaN / inf / None)."""

    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _bilinear(xs: np.ndarray, ys: np.ndarray, field: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of ``field[j, i]`` (axes ``ys``, ``xs``) at (px, py); NaN outside."""

    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    out = np.full(px.shape, np.nan)
    ok = (px >= xs[0]) & (px <= xs[-1]) & (py >= ys[0]) & (py <= ys[-1])
    if not ok.any():
        return out
    i = np.clip(np.searchsorted(xs, px[ok], side="right") - 1, 0, xs.size - 2)
    j = np.clip(np.searchsorted(ys, py[ok], side="right") - 1, 0, ys.size - 2)
    tx = (px[ok] - xs[i]) / (xs[i + 1] - xs[i])
    ty = (py[ok] - ys[j]) / (ys[j + 1] - ys[j])
    out[ok] = ((1 - tx) * (1 - ty) * field[j, i] + tx * (1 - ty) * field[j, i + 1]
               + (1 - tx) * ty * field[j + 1, i] + tx * ty * field[j + 1, i + 1])
    return out


def _inside_polygon(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd inside test for the closed polygon ``poly`` (L, 2)."""

    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    inside = np.zeros(px.shape, dtype=bool)
    for a, b, c, d in zip(x0, y0, x1, y1):
        cond = (b > py) != (d > py)
        xint = a + (py - b) * (c - a) / np.where(d == b, 1e-300, d - b)
        inside ^= cond & (px < xint)
    return inside


def _param_summary(params: dict) -> dict:
    cfg = params.get("config", {})
    args = params.get("args", {})
    return {
        "shape": params.get("case"), "re": cfg.get("reynolds"), "mach": cfg.get("mach"), "dx": args.get("dx"),
        "cfl": cfg.get("cfl"), "kernel": cfg.get("distri_flag"), "kernel_name": params.get("kernel"),
        "ds_ratio": args.get("ds_ratio"), "n_ib_points": params.get("n_ib_points"),
        "dx_over_ds_actual": params.get("dx_over_ds_actual"), "domain": args.get("domain"),
        "block_half": params.get("mesh", {}).get("block_half"), "mesh": args.get("mesh"), "metrics": args.get("metrics"),
        "k2_mode": params.get("mesh", {}).get("k2_mode"), "q0": args.get("q0"), "npml": cfg.get("npml"),
        "filter_sigma": cfg.get("filter_sigma"), "filter_interval": cfg.get("filter_interval"),
        "filter_form": args.get("filter_form"), "coupled": cfg.get("coupled_flag"),
        "coupled_filter": cfg.get("coupled_filter_enabled"), "damping": cfg.get("solid_damping_flag"),
        "heated_wall": cfg.get("ib_heat_flag"),
        "motion": {"amplitude": cfg.get("aratio"), "frequency": cfg.get("f0"), "start": cfg.get("body_start_time"),
                   "flag": cfg.get("body_moving_flag")},
        "inertial_area_used": params.get("inertial_area_used"), "body_area": params.get("body_area"),
        "dt": params.get("dt"), "total_time": cfg.get("total_time"), "final_time": params.get("final_time"),
        "path": params.get("path"), "ms_per_step": params.get("ms_per_step"), "nx": cfg.get("nx"), "ny": cfg.get("ny"),
        "ib_operator": params.get("ib_operator"), "backend": cfg.get("backend"), "device": cfg.get("device"),
        "body_force_model": cfg.get("body_force_model"), "dc_filter": cfg.get("dc_filter_flag"),
        "stats_start": params.get("stats_start"),
    }


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------


def force_statistics(h, t0: float, t1: float, mach: float, params: dict) -> dict:
    t = h["t"]
    sel = window_mask(t.size, float(h["dt"]), t0, t1)
    n = int(sel.sum())
    out: dict = {"n_samples": n, "window_complete": bool(n > 0 and t[sel][-1] >= t1 - 2.0 * float(h["dt"]))}
    keys = ["f_st", "st_fft", "st_zero_crossing", "cd_mean", "cd_std", "cd_ib_mean", "cd_damp_mean", "cl_mean", "cl_rms",
            "cl_rms_about_zero", "cl_amp", "cl_amp_halfcycle_peak_mean", "cl_ib_rms", "cl_rms_alt_inertia",
            "alt_inertial_area"]
    for k in keys:
        out[k] = None
    out["n_cycles"] = 0
    out["shedding_started"] = False
    if n == 0:
        return out
    tt, cl, cd = t[sel], h["cl"][sel], h["cd"][sel]
    cl_ib, cd_ib, cd_damp = h["cl_ib"][sel], h["cd_ib"][sel], h["cd_damp"][sel]
    out["cd_mean"] = _f(cd.mean()); out["cd_std"] = _f(cd.std())
    out["cd_ib_mean"] = _f(cd_ib.mean()); out["cd_damp_mean"] = _f(cd_damp.mean())
    out["cl_mean"] = _f(cl.mean())
    cl_rms = float(np.sqrt(np.mean((cl - cl.mean()) ** 2)))
    out["cl_rms"] = _f(cl_rms)
    out["cl_rms_about_zero"] = _f(np.sqrt(np.mean(cl ** 2)))
    out["cl_amp"] = _f(math.sqrt(2.0) * cl_rms)
    out["cl_ib_rms"] = _f(np.sqrt(np.mean((cl_ib - cl_ib.mean()) ** 2)))
    out["shedding_started"] = bool(cl_rms > 1.0e-3)
    # alternative inertial-area convention for a moving body
    if "inertial_y" in h.files and np.any(np.abs(h["inertial_y"][sel]) > 0.0):
        area_used = float(h["inertial_area_used"])
        geometric = float(h["body_area"]) if "body_area" in h.files else 0.25 * math.pi
        alt = 0.25 * math.pi if abs(area_used - 0.25 * math.pi) > 1e-12 else geometric
        if alt > 0.0 and abs(alt - area_used) > 1e-12:
            cl_alt = cl - h["inertial_y"][sel] * (1.0 - alt / area_used)
            out["cl_rms_alt_inertia"] = _f(np.sqrt(np.mean((cl_alt - cl_alt.mean()) ** 2)))
            out["alt_inertial_area"] = _f(alt)
    if n >= 16 and out["shedding_started"]:
        f, sp = ABL.spectrum(tt, cl)
        k = int(np.argmax(sp[1:]) + 1)
        out["f_st"] = _f(f[k]); out["st_fft"] = _f(f[k] / mach) if mach > 0 else None
        tz = ABL.up_crossings(tt, cl)
        # cycles in the window from the FFT frequency (the raw up-crossing count is defeated by the
        # step-to-step IB-force jitter of the moving-body / body-force-model runs: 313 'cycles' for 27)
        out["n_cycles_up_crossings"] = int(max(len(tz) - 1, 0))
        out["n_cycles"] = int(round((tt[-1] - tt[0]) * f[k])) if f[k] > 0 else out["n_cycles_up_crossings"]
        if len(tz) > 2 and mach > 0:
            out["st_zero_crossing"] = _f((len(tz) - 1) / (tz[-1] - tz[0]) / mach)
        pk = ABL.half_cycle_peaks(tt, cl - cl.mean())
        out["cl_amp_halfcycle_peak_mean"] = _f(pk.mean()) if pk.size else None
    return out


def probe_statistics(case: Path, t0: float, t1: float, r_want: float | None, theta_want: float) -> dict:
    out: dict = {"p_rms_probe": {"r": None, "theta_deg": None, "value": None, "value_x1e5": None, "p_mean": None},
                 "directivity": {"r": None, "theta_deg": [], "p_rms": []}, "directivity_all": {}, "_probe_series": None}
    path = case / "probes.npz"
    if not path.exists():
        return out
    with np.load(path) as d:
        t, theta, r, p = d["t"], d["theta_deg"], d["r"], d["p"]
        dt = float(d["dt"]) if "dt" in d.files else (float(t[0]) if t.size else 1.0)
    if p.size == 0 or r.size == 0:
        return out
    sel = window_mask(t.size, dt, t0, t1)
    if sel.sum() < 2:
        return out
    pw = p[:, sel]
    rms = np.sqrt(np.mean((pw - pw.mean(axis=1, keepdims=True)) ** 2, axis=1))
    radii = sorted(set(np.round(r, 6).tolist()))
    for rr in radii:
        m = np.isclose(r, rr)
        order = np.argsort(theta[m])
        out["directivity_all"][f"r={rr:g}"] = {"theta_deg": theta[m][order].tolist(), "p_rms": rms[m][order].tolist()}
    if r_want is None or not any(np.isclose(radii, r_want)):
        r_sel = 75.0 if any(np.isclose(radii, 75.0)) else radii[0]
    else:
        r_sel = r_want
    m = np.isclose(r, r_sel)
    order = np.argsort(theta[m])
    out["directivity"] = {"r": _f(r_sel), "theta_deg": theta[m][order].tolist(), "p_rms": rms[m][order].tolist()}
    k = np.flatnonzero(m & np.isclose(theta, theta_want))
    if k.size:
        k = int(k[0])
        out["p_rms_probe"] = {"r": _f(r_sel), "theta_deg": _f(theta_want), "value": _f(rms[k]),
                              "value_x1e5": _f(1e5 * rms[k]), "p_mean": _f(pw[k].mean())}
        out["_probe_series"] = (t[sel], pw[k])
    return out


def cp_distribution(case: Path, mach: float, dx: float, moving: bool) -> dict:
    out: dict = {"theta_deg": [], "cp_r05": [], "cp_r05_plus": [], "r_plus": _f(0.5 + 2.5 * dx),
                 "note": "", "cp_stagnation_r05": None, "cp_stagnation_r05_plus": None, "cp_base_r05": None,
                 "cp_base_r05_plus": None}
    path = case / "mean_fields.npz"
    if not path.exists():
        out["note"] = "mean_fields.npz missing"
        return out
    with np.load(path) as d:
        if int(d["n_samples"]) == 0:
            out["note"] = "no mean-field samples (stats_start beyond the run)"
            return out
        p_mean, xs, ys = d["p_mean"], d["x"], d["y"]
        t_start, t_end = float(d["t_start"]), float(d["t_end"])
    theta = np.arange(0.0, 360.0, 1.0)
    th = np.deg2rad(theta)
    q = 0.5 * mach * mach if mach > 0 else 1.0
    p_inf = 1.0 / P_INF_GAMMA
    cps = []
    for r in (0.5, 0.5 + 2.5 * dx):
        cp = (_bilinear(xs, ys, p_mean, r * np.cos(th), r * np.sin(th)) - p_inf) / q
        cps.append(cp)
    out["theta_deg"] = theta.tolist()
    out["cp_r05"] = [_f(v) for v in cps[0]]
    out["cp_r05_plus"] = [_f(v) for v in cps[1]]
    out["cp_stagnation_r05"] = _f(cps[0][180]); out["cp_stagnation_r05_plus"] = _f(cps[1][180])
    out["cp_base_r05"] = _f(cps[0][0]); out["cp_base_r05_plus"] = _f(cps[1][0])
    out["note"] = (f"mean over [{t_start:.3f}, {t_end:.3f}] (the run's running mean, not the --t0/--t1 window); "
                   "theta from the downstream +x axis CCW (stagnation at 180 deg); r = 0.5 reads inside the smeared IB band "
                   f"(2.5 dx = {2.5 * dx:.4f}), r = 0.5 + 2.5 dx just outside it"
                   + ("; MOVING body: surface taken at the rest position, the mean field mixes body positions" if moving else ""))
    return out


def body_force_distribution(case: Path, mach: float, stationary: bool, params: dict | None = None, h=None) -> dict:
    """Thesis Fig. 39 block (module docstring). Empty, with ``lagrangian_force_defined = False`` and a
    ``note``, when the run's body-force model has no Lagrangian point force (``penalization``, BF3).
    With the history ``h`` the identity ``sum_k f_x,k ds_k = mean C_D,IB`` (and the lift counterpart
    against ``C_L,IB - inertial_y``) is evaluated over the accumulator's OWN samples, steps
    ``first_step .. last_step`` of the history."""

    out: dict = {"theta_deg": [], "s": [], "fx": [], "fy": [], "sum_fx_ds": None, "sum_fy_ds": None,
                 "window": [None, None], "n_samples": 0, "field_npz": None, "_field": None,
                 "lagrangian_force_defined": True, "cd_ib_mean_same_window": None, "cl_ib_mean_same_window": None,
                 "identity_residual_x": None, "identity_residual_y": None, "note": ""}
    path = case / "ib_force_mean.npz"
    if not path.exists():
        out["note"] = "ib_force_mean.npz missing"
        return out
    model = str((((params or {}).get("config") or {}).get("body_force_model")) or "imm")
    with np.load(path) as d:
        n = int(d["n_samples"])
        if "body_force_model" in d.files:
            model = str(d["body_force_model"])
        defined = bool(d["lagrangian_force_defined"]) if "lagrangian_force_defined" in d.files else model != "penalization"
        if not defined or model == "penalization":
            out["n_samples"] = n
            out["lagrangian_force_defined"] = False
            out["note"] = (f"body_force_model {model!r} applies a grid-based volume force: no Lagrangian point force "
                           "exists, the Fig. 39 distribution is undefined (sum f ds would read 0 against a non-zero C_D)")
            return out
        if n == 0:
            out["note"] = "no samples (stats_start beyond the run)"
            return out
        pts, cell_s = d["points_rest"], d["cell_s"]
        fx, fy = d["fx_step"], d["fy_step"]
        scale = float(d["scale"]); delta = float(d["delta"]); flag = int(d["distri_flag"])
        out["window"] = [_f(d["t_start"]), _f(d["t_end"])]
        first = int(d["first_step"]) if "first_step" in d.files else -1
        last = int(d["last_step"]) if "last_step" in d.files else -1
    out["n_samples"] = n
    theta = np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0])) % 360.0
    s = np.concatenate([[0.0], np.cumsum(cell_s)[:-1]])
    f_x = -fx * scale / cell_s
    f_y = -fy * scale / cell_s
    out.update(theta_deg=theta.tolist(), s=s.tolist(), fx=f_x.tolist(), fy=f_y.tolist(),
               sum_fx_ds=_f(np.sum(f_x * cell_s)), sum_fy_ds=_f(np.sum(f_y * cell_s)))
    # identity against the history over the accumulator's own (contiguous) samples
    if h is not None and first >= 1 and (last < 0 or last - first + 1 == n) and first - 1 + n <= h["cd_ib"].size:
        rows = slice(first - 1, first - 1 + n)
        cd_same = float(np.mean(h["cd_ib"][rows]))
        out["cd_ib_mean_same_window"] = _f(cd_same)
        out["identity_residual_x"] = _f(float(np.sum(f_x * cell_s)) - cd_same)
        if "cl_ib" in h.files:
            cl_same = np.asarray(h["cl_ib"][rows], dtype=float)
            if "inertial_y" in h.files and h["inertial_y"].size >= first - 1 + n:
                cl_same = cl_same - np.asarray(h["inertial_y"][rows], dtype=float)
            out["cl_ib_mean_same_window"] = _f(np.mean(cl_same))
            out["identity_residual_y"] = _f(float(np.sum(f_y * cell_s)) - float(np.mean(cl_same)))
    elif h is not None:
        out["note"] = "identity check skipped (no contiguous first_step/last_step record in ib_force_mean.npz)"
    if stationary and (case / "mesh_axes.npz").exists():
        with np.load(case / "mesh_axes.npz") as m:
            xs, ys = m["x"], m["y"]
        si = np.abs(xs) <= 1.0
        sj = np.abs(ys) <= 1.0
        xg, yg = xs[si], ys[sj]
        field_x = np.zeros((yg.size, xg.size)); field_y = np.zeros_like(field_x)
        for k in range(pts.shape[0]):
            wx = distribution_1d(np.abs(xg - pts[k, 0]) / delta, flag)
            wy = distribution_1d(np.abs(yg - pts[k, 1]) / delta, flag)
            kern = np.outer(wy, wx) / (delta * delta)
            field_x += -fx[k] * scale * kern
            field_y += -fy[k] * scale * kern
        np.savez(case / "body_force_field.npz", x=xg, y=yg, fx=field_x, fy=field_y, scale=scale, delta=delta, distri_flag=flag)
        out["field_npz"] = str(case / "body_force_field.npz")
        out["_field"] = (xg, yg, field_x, field_y)
    return out


def wall_error_statistics(h, t0: float, t1: float) -> dict:
    out = {"l2_mean": None, "l2_max": None, "l2_min": None, "l2_final": None, "linf_mean": None, "linf_max": None, "series_png": None}
    if "wall_l2" not in h.files:
        return out
    t, l2, linf = h["t"], h["wall_l2"], h["wall_linf"]
    sel = window_mask(t.size, float(h["dt"]), t0, t1) & np.isfinite(l2)
    if not sel.any():
        return out
    out.update(l2_mean=_f(l2[sel].mean()), l2_max=_f(l2[sel].max()), l2_min=_f(l2[sel].min()), l2_final=_f(l2[sel][-1]),
               linf_mean=_f(linf[sel].mean()), linf_max=_f(linf[sel].max()))
    return out


def interior_mach(case: Path, h=None) -> dict:
    """Thesis Fig. 42 quantity on the final field (module docstring): lab-frame ``|u|/c`` and
    body-relative ``|u - U_w|/c`` over the cells inside the body polygon. ``U_w`` = the prescribed
    wall velocity saved by the driver (``last_fields.body_velocity``; fallback ``(0, v_body[-1])``
    of the history, else 0). ``body_speed`` = |U_w| in c_inf units (the body's Mach number)."""

    out: dict = {"max": None, "mean": None, "cells": 0, "relative_max": None, "relative_mean": None,
                 "body_velocity": [0.0, 0.0], "body_speed": None, "note": ""}
    path = case / "last_fields.npz"
    if not path.exists():
        out["note"] = "last_fields.npz missing"
        return out
    with np.load(path) as d:
        u, v, p, rho, xs, ys = d["u"], d["v"], d["p"], d["rho"], d["x"], d["y"]
        pts = d["ib_points"][:, :2]
        gamma = float(d["gamma"])
        if "body_velocity" in d.files:
            ub, vb = (float(x) for x in np.asarray(d["body_velocity"], dtype=float)[:2])
            source = "last_fields.body_velocity (prescribed wall velocity at the final step)"
        elif h is not None and "v_body" in h.files and h["v_body"].size and np.isfinite(h["v_body"][-1]):
            ub, vb = 0.0, float(h["v_body"][-1])
            source = "history.v_body[-1]"
        else:
            ub, vb, source = 0.0, 0.0, "none (stationary)"
    out["body_velocity"] = [ub, vb]
    out["body_speed"] = _f(math.hypot(ub, vb))
    xx, yy = np.meshgrid(xs, ys)
    box = (xx >= pts[:, 0].min()) & (xx <= pts[:, 0].max()) & (yy >= pts[:, 1].min()) & (yy <= pts[:, 1].max())
    inside = np.zeros_like(box)
    inside[box] = _inside_polygon(xx[box], yy[box], pts)
    if not inside.any():
        out["note"] = "no mesh node inside the body polygon"
        return out
    c = np.sqrt(np.abs(gamma * p[inside] / rho[inside]))
    ma = np.sqrt(u[inside] ** 2 + v[inside] ** 2) / c
    ma_rel = np.sqrt((u[inside] - ub) ** 2 + (v[inside] - vb) ** 2) / c
    out.update(max=_f(np.nanmax(ma)), mean=_f(np.nanmean(ma)), cells=int(inside.sum()),
               relative_max=_f(np.nanmax(ma_rel)), relative_mean=_f(np.nanmean(ma_rel)))
    moving = math.hypot(ub, vb) > 0.0
    out["note"] = ("lab-frame |u|/c (thesis Fig. 42 colour map) and body-relative |u - U_w|/c on the final field; U_w from "
                   + source
                   + ("; MOVING body: the lab-frame value follows the co-moving interior fluid and depends on the phase at "
                      "the last step (the thesis bound 0.038 for the cylinder equals the peak body speed Y_m 2 pi f_e), "
                      "judge the no-slip quality by the relative value" if moving else ""))
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def make_figures(case: Path, h, stats: dict, probes: dict, cp: dict, bf: dict, t0: float, t1: float, label: str) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs: dict = {}
    t = h["t"]
    moving = bool(np.any(h["y_body"] != 0.0)) if "y_body" in h.files else False

    fig, axes = plt.subplots(3 if moving else 2, 1, figsize=(10, 7.5 if moving else 5.5), sharex=True)
    axes[0].plot(t, h["cl"], lw=0.7, color="#2a78d6", label="C_L")
    axes[0].set_ylabel("C_L")
    axes[1].plot(t, h["cd"], lw=0.7, color="#eb6834", label="C_D")
    axes[1].set_ylabel("C_D")
    for ax in axes[:2]:
        ax.axvspan(t0, t1, color="#e6e4df", alpha=0.6, lw=0)
        ax.grid(alpha=0.3)
    if moving:
        axes[2].plot(t, h["y_body"], lw=0.7, color="#1baf7a")
        axes[2].set_ylabel("y_body")
        axes[2].grid(alpha=0.3)
    axes[-1].set_xlabel("t")
    title = f"{label}: window [{t0:g}, {t1:g}]"
    if stats.get("st_fft") is not None:
        title += f"  St {stats['st_fft']:.4f}  C_D {stats['cd_mean']:.4f}  C_L rms {stats['cl_rms']:.4f}"
    axes[0].set_title(title)
    fig.tight_layout()
    figs["forces"] = str(case / "forces.png"); fig.savefig(figs["forces"], dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if cp["theta_deg"]:
        th = np.asarray(cp["theta_deg"])
        ax.plot(th, [np.nan if v is None else v for v in cp["cp_r05"]], color="#2a78d6", lw=1.2, label="r = 0.5 (IB surface, inside the smeared band)")
        ax.plot(th, [np.nan if v is None else v for v in cp["cp_r05_plus"]], color="#eb6834", lw=1.2, label=f"r = 0.5 + 2.5 dx = {cp['r_plus']:.3f}")
        ax.axvline(180.0, color="#52514e", lw=0.6, ls="--")
    ax.set_xlabel("theta [deg] (from the downstream +x axis, CCW; stagnation at 180)")
    ax.set_ylabel("mean Cp")
    ax.set_xlim(0, 360)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"{label}: mean surface pressure coefficient (thesis Fig. 38a plots 180..360)")
    fig.tight_layout()
    figs["cp"] = str(case / "cp.png"); fig.savefig(figs["cp"], dpi=110); plt.close(fig)

    figs["directivity"] = None
    if probes["directivity_all"]:
        fig = plt.figure(figsize=(6.5, 6.5))
        ax = fig.add_subplot(111, projection="polar")
        for key, d in probes["directivity_all"].items():
            th = np.deg2rad(np.asarray(d["theta_deg"] + d["theta_deg"][:1]))
            pr = np.asarray(d["p_rms"] + d["p_rms"][:1])
            ax.plot(th, pr, lw=1.2, marker="o", ms=2.5, label=key)
        ax.set_theta_zero_location("E")
        ax.set_title(f"{label}: p_rms directivity, window [{t0:g}, {t1:g}]", pad=18)
        ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(-0.1, -0.1))
        figs["directivity"] = str(case / "directivity.png"); fig.savefig(figs["directivity"], dpi=110); plt.close(fig)

    figs["probe"] = None
    if probes.get("_probe_series") is not None:
        tp, pp = probes["_probe_series"]
        sel = tp >= tp[-1] - 100.0
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(tp[sel], pp[sel], lw=0.8, color="#2a78d6")
        ax.axhline(1.0 / P_INF_GAMMA, color="#52514e", lw=0.6, ls="--", label="p_inf = 1/gamma")
        pr = probes["p_rms_probe"]
        ax.set_title(f"{label}: p at (r {pr['r']:g}, theta {pr['theta_deg']:g} deg), last 100 time units; p_rms {pr['value']:.3e}")
        ax.set_xlabel("t"); ax.set_ylabel("p"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        figs["probe"] = str(case / "probe_pressure.png"); fig.savefig(figs["probe"], dpi=110); plt.close(fig)

    has_field = bf.get("_field") is not None
    fig, axes = plt.subplots(1, 2 if has_field else 1, figsize=(13 if has_field else 8, 4.8))
    ax0 = axes[0] if has_field else axes
    if bf["theta_deg"]:
        idx = np.arange(len(bf["theta_deg"]))
        ax0.plot(idx, bf["fx"], color="#2a78d6", lw=1.2, label="f_x (sum f_x ds = C_D)")
        ax0.plot(idx, bf["fy"], color="#eb6834", lw=1.2, label="f_y")
        ax0.set_xlabel("Lagrangian point index (CCW from the downstream +x axis)")
        ax0.set_ylabel("mean body-force coefficient per unit length")
        ax0.set_title(f"{label}: mean Lagrangian force along the FSI (thesis Fig. 39a)")
        ax0.grid(alpha=0.3); ax0.legend(fontsize=8)
    if has_field:
        xg, yg, fxf, fyf = bf["_field"]
        mag = np.hypot(fxf, fyf)
        im = axes[1].pcolormesh(xg, yg, mag, shading="auto", cmap="Blues")
        axes[1].set_aspect("equal"); axes[1].set_title("mean spread-force magnitude in [-1, 1]^2 (Fig. 39b)")
        axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
        fig.colorbar(im, ax=axes[1])
    fig.tight_layout()
    figs["body_force"] = str(case / "body_force.png"); fig.savefig(figs["body_force"], dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    if "wall_l2" in h.files:
        ok = np.isfinite(h["wall_l2"]) & (h["wall_l2"] > 0)
        ax.semilogy(t[ok], h["wall_l2"][ok], lw=0.8, color="#2a78d6", label="L2 (thesis (3.23))")
        ok2 = np.isfinite(h["wall_linf"]) & (h["wall_linf"] > 0)
        ax.semilogy(t[ok2], h["wall_linf"][ok2], lw=0.6, color="#eb6834", alpha=0.8, label="Linf (3.24)")
        ax.axvspan(t0, t1, color="#e6e4df", alpha=0.6, lw=0)
    ax.set_xlabel("t"); ax.set_ylabel("wall-BC velocity error")
    ax.set_title(f"{label}: wall boundary-condition error (thesis Fig. 50 quantity)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout()
    figs["wall_error"] = str(case / "wall_error.png"); fig.savefig(figs["wall_error"], dpi=110); plt.close(fig)
    return figs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def postprocess(case_dir: str | Path, t0: float | None = None, t1: float | None = None, probe_theta: float = 90.0,
                probe_r: float | None = None, figures: bool = True, label: str | None = None) -> dict:
    case = Path(case_dir)
    params = json.loads((case / "params.json").read_text(encoding="utf-8"))
    h = np.load(case / "history.npz")
    cfg = params["config"]
    mach = float(cfg["mach"])
    dx = float(params["args"]["dx"])
    t = h["t"]
    if t0 is None:
        t0 = float(params.get("stats_start", 0.0))
        if t0 > t[-1]:
            t0 = 0.0
    if t1 is None:
        t1 = float(t[-1])
    label = label or case.name
    moving = int(cfg.get("body_moving_flag", 0)) != 0 and float(cfg.get("aratio", 0.0)) > 0.0

    stats = force_statistics(h, t0, t1, mach, params)
    probes = probe_statistics(case, t0, t1, probe_r, probe_theta)
    cp = cp_distribution(case, mach, dx, moving)
    bf = body_force_distribution(case, mach, stationary=not moving, params=params, h=h)
    wall = wall_error_statistics(h, t0, t1)
    im = interior_mach(case, h)
    ma_max, ma_mean, n_inside = im["max"], im["mean"], im["cells"]
    figs = make_figures(case, h, stats, probes, cp, bf, t0, t1, label) if figures else {}
    wall["series_png"] = figs.get("wall_error")

    summary = {
        "case": params.get("case"), "case_dir": str(case), "params": _param_summary(params),
        "window": [float(t0), float(t1)], "n_samples": stats.pop("n_samples"), "window_complete": stats.pop("window_complete"),
        **{k: stats[k] for k in ("f_st", "st_fft", "st_zero_crossing", "cd_mean", "cd_std", "cd_ib_mean", "cd_damp_mean",
                                 "cl_mean", "cl_rms", "cl_rms_about_zero", "cl_amp", "cl_amp_halfcycle_peak_mean",
                                 "cl_ib_rms", "cl_rms_alt_inertia", "alt_inertial_area")},
        "p_rms_probe": probes["p_rms_probe"], "directivity": probes["directivity"], "directivity_all": probes["directivity_all"],
        "cp": cp, "wall_error": wall,
        "interior_mach_max": ma_max, "interior_mach_mean": ma_mean, "interior_cells": n_inside,
        "interior_mach_relative_max": im["relative_max"], "interior_mach_relative_mean": im["relative_mean"],
        "interior_body_velocity_final": im["body_velocity"], "interior_mach_note": im["note"],
        "body_force": {k: v for k, v in bf.items() if not k.startswith("_")},
        "n_cycles": stats["n_cycles"], "shedding_started": stats["shedding_started"],
        "figures": figs,
    }
    (case / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default), encoding="utf-8")
    pr = summary["p_rms_probe"]
    print(f"[{label}] window [{t0:g}, {t1:g}] n={summary['n_samples']} shedding={summary['shedding_started']} "
          f"St_fft={summary['st_fft']} St_zc={summary['st_zero_crossing']} C_D={summary['cd_mean']} "
          f"C_L rms={summary['cl_rms']} amp={summary['cl_amp']} p_rms(r={pr['r']},{pr['theta_deg']})={pr['value']} "
          f"wall L2 mean={wall['l2_mean']} interior Ma max={ma_max} (body-relative {im['relative_max']}, |U_w| {im['body_speed']})"
          + (f" Fig.39 identity residual {summary['body_force']['identity_residual_x']}" if summary["body_force"]["identity_residual_x"] is not None else "")
          + (f" NOTE {summary['body_force']['note']}" if summary["body_force"]["note"] else ""), flush=True)
    print(f"-> {case / 'summary.json'}", flush=True)
    return summary


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--t0", type=float, default=None, help="statistics window start (default: the run's stats_start)")
    ap.add_argument("--t1", type=float, default=None, help="statistics window end (default: final time)")
    ap.add_argument("--probe-theta", type=float, default=90.0, help="probe angle for p_rms_probe (deg from the downstream axis)")
    ap.add_argument("--probe-r", type=float, default=None, help="probe radius for p_rms_probe / directivity (default 75 if recorded)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    return postprocess(args.case_dir, args.t0, args.t1, args.probe_theta, args.probe_r, not args.no_figures, args.label)


if __name__ == "__main__":
    main()
