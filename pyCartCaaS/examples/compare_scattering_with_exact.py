"""Compare the strict scattering demo's probe histories with the exact solution.

Reads ``probe_pressure_history.csv`` written by ``run_core2d_strict_scattering.py``
(2nd CAA Workshop Category 1 Problem 2: Gaussian pulse at (4, 0), B = 25 ln 2,
rigid cylinder of radius 0.5, probes A/B/C at r = 5 and 90/135/180 degrees) and
evaluates the exact Weber-transform series of ``exact_cylinder_scattering.py``
at the same times. Prints, per probe, the maximum error over the arrival
window t in [6, 10] relative to the exact peak, the relative L2 error, and the
pre-arrival rms (t in [1, 5], a measure of non-causal numerical noise).

Reference values: the demo's default configuration (coupled_flag=1,
metric-consistent filter, 50 PML cells, no interior damping) gives 0.75 / 0.33 /
0.97 % max error of the peak at A / B / C, rel. L2 0.69 / 0.38 / 1.08 %, and a
pre-arrival rms of 1.2e-8 of the source amplitude; with the demo's ``--damping``
option (interior solid damping) the errors are 0.75 / 0.32 / 0.88 % and rel. L2
0.69 / 0.38 / 0.96 %.

Run (after the demo has produced its output directory):
    python examples/compare_scattering_with_exact.py [--case-dir DIR] [--plot]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / ".matplotlib"))

from exact_cylinder_scattering import exact_probe_history  # noqa: E402
from run_core2d_strict_scattering import paper_initial_pulse_config, probe_coordinates  # noqa: E402


def load_probe_csv(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open() as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    data = np.array(rows[1:], dtype=float)
    times = data[:, 0]
    series = {}
    for j, name in enumerate(header[1:], start=1):
        series[name.split("_")[0]] = data[:, j]
    return times, series


def compare(case_dir: Path, *, plot: bool = False) -> dict[str, dict[str, float]]:
    cfg = paper_initial_pulse_config()
    amplitude = cfg.source_amplitude
    times, series = load_probe_csv(case_dir / "probe_pressure_history.csv")
    probes = probe_coordinates()
    exact = exact_probe_history(
        times,
        probes=tuple((xp, yp) for _, xp, yp in probes),
        A=1.0,
        B=25.0 * math.log(2.0),
        a=cfg.cylinder_radius,
    )
    window = (times >= 6.0) & (times <= 10.0)
    pre = (times >= 1.0) & (times <= 5.0)
    results: dict[str, dict[str, float]] = {}
    print(f"case: {case_dir}")
    print(f"{'probe':>6} {'max|err|/peak':>14} {'rel L2':>9} {'pre-arrival rms':>16}")
    for j, (name, xp, yp) in enumerate(probes):
        sim = series[name] / amplitude
        err = sim - exact[:, j]
        peak = float(np.abs(exact[window, j]).max())
        max_rel = float(np.abs(err[window]).max() / peak)
        rel_l2 = float(math.sqrt(np.sum(err[window] ** 2) / np.sum(exact[window, j] ** 2)))
        pre_rms = float(math.sqrt(np.mean(sim[pre] ** 2)))
        results[name] = {"max_err_over_peak": max_rel, "rel_l2": rel_l2, "pre_arrival_rms": pre_rms,
                         "x": xp, "y": yp}
        print(f"{name:>6} {100 * max_rel:13.2f}% {100 * rel_l2:8.2f}% {pre_rms:16.1e}")
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=120)
        for j, (name, _, _) in enumerate(probes):
            axes[0].plot(times, exact[:, j], "k-", lw=1.8, label="exact" if j == 0 else None)
            axes[0].plot(times, series[name] / amplitude, "--", lw=1.2, label=f"pyCartCaaS probe {name}")
            axes[1].plot(times, series[name] / amplitude - exact[:, j], lw=1.2, label=f"probe {name}")
        axes[0].set_xlim(5, 10); axes[0].set_xlabel("t"); axes[0].set_ylabel("p' / A"); axes[0].grid(alpha=0.3)
        axes[0].set_title("probe histories: exact (black) vs simulation"); axes[0].legend(fontsize=8)
        axes[1].set_xlim(5, 10); axes[1].set_xlabel("t"); axes[1].set_ylabel("(simulation - exact) / A"); axes[1].grid(alpha=0.3)
        axes[1].set_title("error"); axes[1].legend(fontsize=8)
        fig.tight_layout()
        out = case_dir / "probe_vs_exact.png"
        fig.savefig(out)
        print(f"wrote {out}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-dir", default=str(ROOT / "output" / "core2d_strict_scattering"))
    parser.add_argument("--plot", action="store_true", help="also write probe_vs_exact.png into the case directory")
    args = parser.parse_args()
    compare(Path(args.case_dir), plot=args.plot)


if __name__ == "__main__":
    main()
