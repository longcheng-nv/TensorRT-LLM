"""Compare completed 3D runs without turning a resolution pair into validation.

Means and fluctuation RMS use the same *physical-time* interval in every run.
Native piecewise-linear histories are integrated with time weights; spectra
are recomputed on one common uniform grid at the coarsest saved sampling
interval.  Pressure is total nondimensional pressure, including hydrodynamic
fluctuations.  Dimensional values require an explicit pressure scale in Pa.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import detrend, periodogram

from .config import CaseConfig3D


def _json(path):
    return json.loads(Path(path).read_text())


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
    return a == b


def _geometry_identity(geometry, run_directory):
    if isinstance(geometry, str):
        path = Path(geometry)
        if not path.is_absolute():
            # run_case writes the supplied path verbatim; config-file CLI
            # resolves it. Support a portable copied input beside case.json.
            path = path if path.exists() else run_directory / path
        if not path.is_file():
            return {"type": "unavailable_source", "path": str(path)}
        if path.suffix.lower() == ".json":
            content = _json(path)
            if isinstance(content, dict) and "vertices" not in content:
                return _geometry_identity(content, path.parent)
        return {"type": "file", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if not isinstance(geometry, dict):
        raise ValueError("case geometry must be a dictionary or input file path")
    kind = str(geometry.get("type", geometry.get("kind", ""))).lower()
    g = geometry
    center = g.get("center", g.get("centre", [0., 0., 0.]))
    if kind == "sphere":
        return {"type": "sphere", "radius": g.get("radius", .5), "center": center}
    if kind in ("car", "simplified_car"):
        return {"type": "car", "length": g.get("length", 2.8), "width": g.get("width", 1.2),
                "height": g.get("height", 1.), "center": center}
    if kind == "rotor":
        axis = np.array(g.get("axis", [0., 0., 1.]), dtype=float, copy=True)
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
            raise ValueError("Invalid rotor axis in comparison input")
        axis /= np.linalg.norm(axis)
        return {"type": "rotor", "blades": g.get("blades", g.get("n_blades", g.get("B", 3))),
                "radius": g.get("radius", g.get("tip_radius", 1.)), "root_radius": g.get("root_radius", .22),
                "chord": g.get("chord", .25), "tip_chord": g.get("tip_chord", g.get("chord", .25)),
                "pitch_degrees": g.get("pitch_degrees", 15.),
                "tip_pitch_degrees": g.get("tip_pitch_degrees", g.get("pitch_degrees", 15.)),
                "camber": g.get("camber", 0.), "camber_position": g.get("camber_position", .4),
                "azimuth_degrees": g.get("azimuth_degrees", 0.), "axis": axis.tolist(), "center": center}
    # Unknown explicit geometry is retained in full; numerical mesh sizing
    # alone does not change the physical shape description.
    return {k: v for k, v in g.items() if k not in ("target_edge", "metadata")}


def _history_window(time, values, start, end):
    if start < time[0] - 1e-10 or end > time[-1] + 1e-10 or end <= start:
        raise ValueError("Requested common window is outside a saved history")
    middle = (time > start) & (time < end)
    t = np.r_[start, time[middle], end]
    v = np.vstack(([np.interp(start, time, values[:, j]) for j in range(values.shape[1])],
                   values[middle],
                   [np.interp(end, time, values[:, j]) for j in range(values.shape[1])]))
    return t, v


def _time_metrics(time, values):
    """Exact moments of a piecewise-linear sampled history (stable near DC)."""
    dt = np.diff(time)[:, None]
    duration = time[-1] - time[0]
    mean = np.sum(dt * (values[:-1] + values[1:]) / 2, axis=0) / duration
    centered = values - mean
    variance = np.sum(dt * (centered[:-1] ** 2 + centered[:-1] * centered[1:]
                           + centered[1:] ** 2) / 3, axis=0) / duration
    return mean, np.sqrt(np.maximum(variance, 0.))


def _spectrum(time, values, uniform_time, absolute_floor):
    if len(uniform_time) < 8:
        return {"status": "insufficient_samples", "samples": len(uniform_time),
                "peak_frequency": [None] * values.shape[1]}
    sampled = np.column_stack([np.interp(uniform_time, time, values[:, j]) for j in range(values.shape[1])])
    fluctuation = detrend(sampled, type="linear", axis=0)
    frequency, psd = periodogram(fluctuation, fs=1 / (uniform_time[1] - uniform_time[0]),
                                 window="hann", detrend=False, scaling="density", axis=0)
    peak_indices = np.argmax(psd[1:], axis=0) + 1
    rms = np.sqrt(np.mean(fluctuation ** 2, axis=0))
    peak = [float(frequency[k]) if rms[j] > absolute_floor else None for j, k in enumerate(peak_indices)]
    return {"status": "computed", "samples": len(uniform_time),
            "frequency": frequency.tolist(), "psd": psd.tolist(),
            "peak_frequency": peak, "linearly_detrended_rms": rms.tolist(),
            "frequency_resolution": float(frequency[1] - frequency[0]),
            "nyquist_frequency": float(.5 / (uniform_time[1] - uniform_time[0])),
            "note": "Peak is one finite-window Hann-bin estimate; DC and linear trend removed. A null peak denotes a signal below the absolute floor."}


def _change(reference, candidate, absolute_tolerance):
    ref = np.asarray(reference, float)
    value = np.asarray(candidate, float)
    if ref.shape != value.shape:
        raise ValueError("Compared metric shapes differ")
    difference = value - ref
    small = np.abs(ref) <= absolute_tolerance
    relative = [None if is_small else float(delta / abs(r))
                for r, delta, is_small in zip(ref.ravel(), difference.ravel(), small.ravel())]
    return {"reference": ref.tolist(), "candidate": value.tolist(),
            "absolute_change": difference.tolist(),
            "relative_change": relative, "reference_near_zero": small.tolist(),
            "within_absolute_tolerance": (np.abs(difference) <= absolute_tolerance).tolist(),
            "absolute_tolerance": absolute_tolerance,
            "relative_definition": "(candidate-reference)/abs(reference); null if abs(reference)<=absolute_tolerance"}


def _frequency_change(reference, candidate):
    return [{"reference": a, "candidate": b,
             "absolute_change": None if a is None or b is None else b - a,
             "relative_change": None if a is None or b is None or a == 0 else (b - a) / abs(a)}
            for a, b in zip(reference, candidate)]


def _read_run(directory, label):
    directory = Path(directory).resolve()
    spec, report = _json(directory / "case.json"), _json(directory / "report.json")
    if report.get("status") != "passed" or not report.get("requested_end_reached", False):
        raise ValueError(f"{directory}: comparison requires a completed run with status=passed")
    cfgdict = dict(spec["config"])
    for key in ("origin", "periodic_axes", "freestream_velocity"):
        if cfgdict.get(key) is not None:
            cfgdict[key] = tuple(cfgdict[key])
    cfg = CaseConfig3D.from_dict(cfgdict)
    history = np.atleast_1d(np.genfromtxt(directory / "history.csv", delimiter=",", names=True))
    required = ("time", "dt", "fx_body", "fy_body", "fz_body")
    if not history.dtype.names or any(key not in history.dtype.names for key in required):
        raise ValueError(f"{directory}: force history must contain {required}")
    time = np.asarray(history["time"], dtype=float)
    force = np.column_stack([history[k] for k in required[2:]])
    with np.load(directory / "probes.npz", allow_pickle=False) as data:
        pressure_time = np.asarray(data["time"], float)
        pressure = np.asarray(data["pressure"], float)
        points = np.asarray(data["points"], float)
        declared_unit = str(data["pressure_units"].item()) if "pressure_units" in data else "nondimensional"
    # All core3d probe files use absolute nondimensional static pressure. An
    # explicit contradictory unit is an error, never an implicit Pa conversion.
    if declared_unit not in ("nondimensional", "rho_inf*c_inf^2", "rho_inf_c_inf_squared"):
        raise ValueError(f"{directory}: unsupported probe pressure units {declared_unit!r}; core3d comparison expects nondimensional static pressure")
    if pressure.ndim == 1:
        pressure = pressure[:, None]
    if pressure.shape != (len(pressure_time), len(points)) or points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{directory}: pressure must have shape (time,probe), points must have shape (probe,3)")
    for t, v, name in ((time, force, "force"), (pressure_time, pressure, "pressure")):
        if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all() or not np.isfinite(v).all():
            raise ValueError(f"{directory}: {name} history needs finite, increasing timestamps and >=2 samples")
    if not np.isfinite(points).all():
        raise ValueError(f"{directory}: nonfinite pressure probe locations")
    scale = spec.get("pressure_scale_pa")
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError(f"{directory}: pressure_scale_pa must be positive and finite")
    with np.load(directory / "flow.npz", allow_pickle=False) as data:
        axes = [np.asarray(data[a], float) for a in ("x", "y", "z")]
        flow_time = float(data["time"]) if "time" in data else float(report["time"])
    spacing, bounds = [], []
    for axis in axes:
        delta = np.diff(axis)
        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                or delta[0] <= 0 or not np.allclose(delta, delta[0], rtol=1e-9, atol=1e-12)):
            raise ValueError(f"{directory}: saved axes must be finite uniform increasing Cartesian coordinates")
        spacing.append(float(delta.mean()))
        bounds.append([float(axis[0] - delta.mean() / 2), float(axis[-1] + delta.mean() / 2)])
    dt = np.asarray(history["dt"], float)
    if not np.isfinite(dt).all() or np.any(dt < 0):
        raise ValueError(f"{directory}: saved time steps must be finite and nonnegative")
    positive_dt = dt[dt > 0]
    physics = {"geometry": _geometry_identity(spec["geometry"], directory),
               "omega": spec.get("omega", [0., 0., 0.]),
               "rotation_center": spec.get("rotation_center", [0., 0., 0.]),
               "gamma": cfg.gamma, "ns_flag": cfg.ns_flag, "reynolds": cfg.reynolds,
               "mach": cfg.mach, "freestream_velocity": list(cfg.velocity),
               "reference_velocity": cfg.viscosity_velocity, "reference_length": cfg.reference_length,
               "kinematic_reference_viscosity": cfg.viscosity,
               "prandtl": cfg.prandtl, "viscosity_law": cfg.viscosity_law,
               "temperature_ref": cfg.temperature_ref, "sutherland_temperature": cfg.sutherland_temperature,
               "periodic_axes": list(cfg.periodic_axes), "seed_wake": spec.get("seed_wake", False),
               "pressure_scale_pa": scale}
    numerics = {"actual_spacing_xyz": spacing, "actual_shape_xyz": [len(a) for a in axes],
                "cells_per_reference_length_xyz": (cfg.reference_length / np.asarray(spacing)).tolist(),
                "domain_bounds_xyz": bounds, "cfl": cfg.cfl, "dt_max": cfg.dt_max,
                "filter_sigma": cfg.filter_sigma, "sponge_cells": cfg.sponge_cells,
                "boundary_condition":cfg.boundary_condition,
                "absorbing_cells":cfg.absorbing_cells,
                "absorbing_physical_thickness_xyz":(np.asarray(spacing)*cfg.absorbing_cells).tolist(),
                "pml_sigma_max":cfg.pml_sigma_max,"pml_exponent":cfg.pml_exponent,
                "pml_formulation":cfg.pml_formulation,
                "sponge_physical_thickness_xyz": (np.asarray(spacing) * cfg.sponge_cells).tolist(),
                "sponge_strength": cfg.sponge_strength, "backend": cfg.backend, "device": cfg.device,
                "requested_surface_edge": spec.get("surface_edge"),
                "saved_positive_dt_min": float(positive_dt.min()) if len(positive_dt) else None,
                "saved_positive_dt_mean": float(positive_dt.mean()) if len(positive_dt) else None,
                "saved_positive_dt_max": float(positive_dt.max()) if len(positive_dt) else None,
                "force_sample_interval_median": float(np.median(np.diff(time))),
                "pressure_sample_interval_median": float(np.median(np.diff(pressure_time))),
                "dt_note": "These are saved dt entries; an adaptively stepped run may not save every time step."}
    numerics.update(viscous_scheme=getattr(cfg,'viscous_scheme','composed'),
                    filter_reference_dt=spec.get('filter_reference_dt'),
                    ib_distribution_flag=spec.get('ib_distribution_flag',105),
                    ib_density_mode=spec.get('ib_density_mode','momentum'),
                    ib_linear_solver=spec.get('ib_linear_solver','direct'),
                    geometry_mesher=spec['geometry'].get('mesher','default') if isinstance(spec['geometry'],dict) else 'input_file',
                    initial_condition=spec.get('initial_condition','uniform'),
                    seed_relative_amplitude=spec.get('seed_relative_amplitude',.002) if spec.get('seed_wake',False) else 0.)
    stored_spectrum = _json(directory / "spectrum.json") if (directory / "spectrum.json").is_file() else None
    provenance = _json(directory / "provenance.json") if (directory / "provenance.json").is_file() else {}
    manifest = provenance.get("source_sha256")
    numerics["source_manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() if manifest else None
    inputs = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
              for name in ("case.json", "report.json", "history.csv", "probes.npz")}
    return {"directory": str(directory), "label": label, "case": spec.get("case"),
            "physics": physics, "numerics": numerics, "requested_end_time": float(spec["end_time"]),
            "reported_end_time": float(report["time"]), "flow_end_time": flow_time,
            "force_time_range": [float(time[0]), float(time[-1])],
            "pressure_time_range": [float(pressure_time[0]), float(pressure_time[-1])],
            "points": points, "time": time, "force": force,
            "pressure_time": pressure_time, "pressure": pressure, "input_sha256": inputs,
            "config_spacing": list(cfg.spacing), "config_shape_xyz": [cfg.nx, cfg.ny, cfg.nz],
            "stored_spectrum": {"present": stored_spectrum is not None,
                                "status": stored_spectrum.get("status") if stored_spectrum else None,
                                "window_start": stored_spectrum.get("window_start") if stored_spectrum else None,
                                "window_end": stored_spectrum.get("window_end") if stored_spectrum else None,
                                "used_for_common_window_metrics": False}}


def compare_runs(directories, output, *, labels=None, discard_fraction=.5,
                 window_start=None, window_end=None, window_reason=None, force_absolute_tolerance=1e-10,
                 pressure_absolute_tolerance=1e-12, make_plot=True):
    """Write comparison.json and comparison.png for two or more complete runs.

    The first run is the reference for signed metric changes. Physics or
    probe mismatches are reported as comparability errors; metrics remain
    available per run. Grid, domain and time-step differences are allowed
    and listed explicitly. This function never establishes convergence.
    """
    directories = list(directories)
    if len(directories) < 2:
        raise ValueError("Compare at least two completed output directories")
    if not 0 <= discard_fraction < 1:
        raise ValueError("discard_fraction must lie in [0,1)")
    if any(not math.isfinite(t) or t <= 0 for t in (force_absolute_tolerance, pressure_absolute_tolerance)):
        raise ValueError("Absolute metric tolerances must be positive and finite")
    labels = list(labels) if labels is not None else [Path(p).name for p in directories]
    if len(labels) != len(directories) or len(set(labels)) != len(labels):
        raise ValueError("Provide one unique label per run")
    runs = [_read_run(path, label) for path, label in zip(directories, labels)]
    issues = []
    def issue(severity, run, field, reference, candidate, message):
        issues.append({"severity": severity, "run": run, "field": field,
                       "reference": reference, "candidate": candidate, "message": message})
    reference = runs[0]
    for run in runs:
        if (not _same(run["numerics"]["actual_spacing_xyz"], run["config_spacing"])
                or run["numerics"]["actual_shape_xyz"] != run["config_shape_xyz"]):
            issue("error", run["label"], "saved_grid_vs_config", run["config_spacing"],
                  run["numerics"]["actual_spacing_xyz"], "Saved flow axes disagree with the case configuration; actual axes are used")
        for key in ("reported_end_time", "flow_end_time"):
            if not _same(run[key], run["requested_end_time"]):
                issue("error", run["label"], key, run["requested_end_time"], run[key], "Completed output times do not match requested end_time")
        for key in ("force_time_range", "pressure_time_range"):
            if not _same(run[key][-1], run["reported_end_time"]):
                issue("error", run["label"], key, run["reported_end_time"], run[key][-1], "Saved history does not reach the reported final time")
        if run["physics"]["geometry"].get("type") == "unavailable_source":
            issue("error", run["label"], "geometry", None, run["physics"]["geometry"], "Original geometry source is unavailable; identical geometry cannot be verified")
    for run in runs[1:]:
        for key, value in reference["physics"].items():
            if not _same(value, run["physics"][key]):
                issue("error", run["label"], f"physics.{key}", value, run["physics"][key], "Physical inputs differ")
        if not _same(reference["requested_end_time"], run["requested_end_time"]):
            issue("error", run["label"], "requested_end_time", reference["requested_end_time"], run["requested_end_time"], "Run durations differ; only the common time window is compared")
        for key, value in reference["numerics"].items():
            if key != "dt_note" and not _same(value, run["numerics"][key]):
                issue("information", run["label"], f"numerics.{key}", value, run["numerics"][key], "Allowed numerical/computational difference; report when interpreting metric changes")
        # Reordered probes are matched geometrically, so column order alone
        # never becomes an apparent change in pressure.
        ref_points, points = reference["points"], run["points"]
        mapping = None
        if ref_points.shape == points.shape:
            distance = np.linalg.norm(ref_points[:, None, :] - points[None, :, :], axis=2)
            order = distance.argmin(axis=1)
            if len(set(order.tolist())) == len(order) and np.all(distance[np.arange(len(order)), order] <= 1e-10):
                mapping = order
        run["probes_match_reference"] = mapping is not None
        if mapping is None:
            issue("error", run["label"], "probe_points", ref_points.tolist(), points.tolist(), "Probe locations differ; elementwise pressure changes are omitted")
        else:
            run["pressure"] = run["pressure"][:, mapping]
            run["points"] = points[mapping]
    reference["probes_match_reference"] = True
    ranges = [(max(r["time"][0], r["pressure_time"][0]), min(r["time"][-1], r["pressure_time"][-1])) for r in runs]
    common_lo, common_hi = max(a for a, b in ranges), min(b for a, b in ranges)
    start = max(a + discard_fraction * (b - a) for a, b in ranges) if window_start is None else float(window_start)
    end = common_hi if window_end is None else float(window_end)
    if (not np.isfinite([start, end]).all() or start < common_lo - 1e-10
            or end > common_hi + 1e-10 or end <= start):
        raise ValueError("Runs have no valid common late physical-time window; supply an overlapping window_start/window_end")
    native_windows = []
    intervals = []
    for run in runs:
        ft, force = _history_window(run["time"], run["force"], start, end)
        pt, pressure = _history_window(run["pressure_time"], run["pressure"], start, end)
        native_windows.append((ft, force, pt, pressure))
        # Exclude interpolated endpoint gaps when selecting the common cadence.
        for t in (run["time"], run["pressure_time"]):
            d = np.diff(t)
            select = (t[:-1] < end) & (t[1:] > start)
            intervals.append(float(np.median(d[select])))
    common_interval = max(intervals)
    samples = max(2, int(np.floor((end - start) / common_interval + 1e-9)) + 1)
    if samples > 1_000_000:
        raise ValueError("Common spectrum would exceed one million samples; choose a shorter explicit window")
    uniform_time = np.linspace(start, end, samples)
    for run, (ft, force, pt, pressure) in zip(runs, native_windows):
        mean_force, rms_force = _time_metrics(ft, force)
        mean_pressure, rms_pressure = _time_metrics(pt, pressure)
        run["metrics"] = {"mean_force_on_body": mean_force.tolist(), "rms_force_about_mean": rms_force.tolist(),
                          "mean_static_pressure": mean_pressure.tolist(),
                          "mean_total_pressure": mean_pressure.tolist(), "pressure_rms_about_mean": rms_pressure.tolist(),
                          "force_native_window_samples": len(ft), "pressure_native_window_samples": len(pt)}
        scale = run["physics"]["pressure_scale_pa"]
        if scale is not None:
            run["metrics"]["pressure_rms_pa"] = (rms_pressure * scale).tolist()
        run["force_spectrum"] = _spectrum(ft, force, uniform_time, force_absolute_tolerance)
        run["pressure_spectrum"] = _spectrum(pt, pressure, uniform_time, pressure_absolute_tolerance)
    changes = []
    for run in runs[1:]:
        change = {"reference": reference["label"], "candidate": run["label"],
                  "physics_compatible": not any(i["severity"] == "error" and i["run"] in (reference["label"], run["label"]) for i in issues)}
        for key in ("mean_force_on_body", "rms_force_about_mean"):
            change[key] = _change(reference["metrics"][key], run["metrics"][key], force_absolute_tolerance)
        change["dominant_force_frequency"] = _frequency_change(reference["force_spectrum"]["peak_frequency"], run["force_spectrum"]["peak_frequency"])
        if run["probes_match_reference"]:
            for key in ("mean_total_pressure", "pressure_rms_about_mean"):
                change[key] = _change(reference["metrics"][key], run["metrics"][key], pressure_absolute_tolerance)
            change["dominant_pressure_frequency"] = _frequency_change(reference["pressure_spectrum"]["peak_frequency"], run["pressure_spectrum"]["peak_frequency"])
            if _same(reference["physics"]["pressure_scale_pa"], run["physics"]["pressure_scale_pa"]) and "pressure_rms_pa" in reference["metrics"]:
                change["pressure_rms_pa"] = _change(reference["metrics"]["pressure_rms_pa"], run["metrics"]["pressure_rms_pa"], pressure_absolute_tolerance * reference["physics"]["pressure_scale_pa"])
        else:
            change["pressure_comparison"] = "omitted: probes differ"
        changes.append(change)
    public_runs = []
    for run in runs:
        keys = ("directory", "label", "case", "physics", "numerics", "requested_end_time", "reported_end_time", "flow_end_time",
                "force_time_range", "pressure_time_range", "stored_spectrum", "input_sha256", "metrics", "force_spectrum", "pressure_spectrum")
        item = {key: run[key] for key in keys}
        item["probe_points_xyz"] = run["points"].tolist()
        public_runs.append(item)
    result = {"schema": "pycartcaas.core3d.comparison.v1", "status": "comparison_complete",
              "comparable": not any(i["severity"] == "error" for i in issues),
              "convergence": "not_established",
              "interpretation": "Finite-window numerical differences only. One resolution pair does not establish asymptotic grid/time/domain convergence or acoustic purity.",
              "pressure_units": "nondimensional pressure / (rho_inf*c_inf^2); Pa RMS appears only when an explicit pressure_scale_pa is present",
              "force_units": "nondimensional body force; component order x,y,z",
              "frequency_units": "inverse nondimensional time",
              "window": {"start": start, "end": end, "duration": end - start,
                         "policy": "common physical-time interval; each run's late fraction determines the default start",
                         "discard_fraction": discard_fraction,
                         "selection": "explicit" if window_start is not None or window_end is not None else "default_late_fraction",
                         "selection_reason": window_reason,
                         "excluded_intervals": [{"run": run["label"],
                             "before": [float(ranges[i][0]), start] if start > ranges[i][0] else None,
                             "after": [end, float(ranges[i][1])] if end < ranges[i][1] else None}
                             for i, run in enumerate(runs)],
                         "moment_method": "exact time integrals of native piecewise-linear samples; RMS is about the time-weighted mean",
                         "spectral_method": "linear detrend and Hann periodogram on a common uniform interpolation grid",
                         "common_spectrum_samples": samples, "common_spectrum_interval": float(uniform_time[1] - uniform_time[0]),
                         "sampling_note": "Interpolation does not recover frequencies absent from the original samples; compare below the shared Nyquist limit."},
              "issues": issues, "runs": public_runs, "changes": changes}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "comparison.json", result)
    if make_plot:
        _plot(result, native_windows, output / "comparison.png")
    return result


def _plot(result, native_windows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(13, 12), constrained_layout=True)
    runs = result["runs"]
    width = .8 / len(runs)
    for i, (run, native) in enumerate(zip(runs, native_windows)):
        label, m = run["label"], run["metrics"]
        offset = (i - (len(runs) - 1) / 2) * width
        axs[0, 0].bar(np.arange(3) + offset, m["mean_force_on_body"], width, label=label)
        axs[0, 1].bar(np.arange(3) + offset, m["rms_force_about_mean"], width, label=label)
        axs[1, 0].plot(np.arange(len(m["pressure_rms_about_mean"])), m["pressure_rms_about_mean"], "o-", label=label)
        ft, force, pt, pressure = native
        axs[2, 0].plot(ft, force[:, 1], label=label, linewidth=1)
        for ax, spectrum, component in ((axs[1, 1], run["pressure_spectrum"], 0),
                                        (axs[2, 1], run["force_spectrum"], 1)):
            if spectrum["status"] == "computed":
                frequency, psd = np.asarray(spectrum["frequency"]), np.asarray(spectrum["psd"])
                ax.loglog(frequency[1:], np.maximum(psd[1:, component], 1e-40), label=label)
    for ax in axs[0]:
        ax.set_xticks([0, 1, 2], ["x", "y", "z"])
        ax.legend(fontsize=8)
        ax.set_ylabel("Nondimensional body force")
    axs[0, 0].set_title("Time-weighted mean force")
    axs[0, 1].set_title("Force RMS about mean")
    axs[1, 0].set(xlabel="Probe index (see coordinates in comparison.json)", ylabel="Nondimensional pressure RMS", title="Total pressure RMS about mean")
    axs[1, 1].set(xlabel="Nondimensional frequency", ylabel="Nondimensional pressure PSD", title="Probe 0: common-window spectrum")
    axs[2, 0].set(xlabel="Nondimensional time", ylabel="Nondimensional y force", title="Common physical-time window")
    axs[2, 1].set(xlabel="Nondimensional frequency", ylabel="Nondimensional force PSD", title="y force: common-window spectrum")
    for ax in axs.ravel()[2:]:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    window = result["window"]
    qualifier = "matching physical inputs" if result["comparable"] else "COMPARABILITY ISSUES: inspect comparison.json"
    fig.suptitle(f"t = [{window['start']:g}, {window['end']:g}] | {qualifier}\nFinite-window comparison; convergence not established", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Completed core3d output directories; first is reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--discard-fraction", type=float, default=.5)
    parser.add_argument("--window-start", type=float)
    parser.add_argument("--window-end", type=float)
    parser.add_argument("--window-reason", help="Record why an explicit window excludes startup or terminal data")
    parser.add_argument("--force-absolute-tolerance", type=float, default=1e-10)
    parser.add_argument("--pressure-absolute-tolerance", type=float, default=1e-12)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    result = compare_runs(args.runs, args.output, labels=args.labels, discard_fraction=args.discard_fraction,
                          window_start=args.window_start, window_end=args.window_end,
                          window_reason=args.window_reason,
                          force_absolute_tolerance=args.force_absolute_tolerance,
                          pressure_absolute_tolerance=args.pressure_absolute_tolerance, make_plot=not args.no_plot)
    print(json.dumps({key: result[key] for key in ("status", "comparable", "convergence", "window")}, indent=2))
    return 0 if result["comparable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
