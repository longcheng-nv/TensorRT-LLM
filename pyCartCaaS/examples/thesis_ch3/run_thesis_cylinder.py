"""Thesis chapter-3 viscous direct-noise-computation driver: cylinder / square cylinder (cases D1-D3, F).

Cheng Long, BUAA PhD thesis "高阶CFD/CAA并行数值平台", section 3.4.1 (Table 9-11, Fig. 37-42,
thesis p. 75-80 = PDF p. 105-110) and section 3.4.3 (Fig. 50 wall-BC error, p. 85-86). The run
reproduces the thesis set-up on the strict Core2D path (``pycartcaas/core2d``):

* N-S (``ns_flag=1``), Ma 0.2, Re 150 (cylinder) / 100 (square), physical domain
  ``[-domain, domain]^2`` (thesis 100) with a uniform block ``[-block_half, block_half]^2`` at ``dx``
  around the body and the thesis 3.2.2 analytic quartic stretch (``mesh.build_analytic_stretched_axis``,
  average stretch factor ``q0`` 1.008) outside it, 24 PML nodes per side, analytic metrics
  (``--metrics analytic``; the DRP7-differentiated metrics of the same nodes with ``--metrics drp7``);
* Peskin's 4-point kernel ``phi`` (``distri_flag=5``, thesis Fig. 20; ``--kernel 105`` = smoothed
  ``phi_s``, ``2`` = linear hat ``phi_0``), Lagrangian spacing ``ds = dx/0.95``
  (``cylinder_points = round(2 pi R 0.95/dx)``; square: ``n_per_side = round(0.95/dx)``),
  fully coupled in-stage forcing (``coupled_flag=1``; ``--no-coupled`` = once per step);
* Bogey-Bailly 9-point background filter with a CONSTANT ``sigma_sf`` (``--filter-sigma`` 0.2) applied
  after EVERY step (``filter_interval`` 1; ``--coupled-filter`` also inside the LDDRK stages) in the
  thesis ``J*Q`` form (``filter_metric_consistent=False``; ``--filter-form metric`` = the
  metric-consistent ``Q/J`` form);
* CFL 0.8 (thesis (3.20): ``dt = CFL dx/(1 + Ma)``), LDDRK 5/6 alternation;
* NO interior solid damping (thesis; ``cl/cd`` are then the Lagrangian IB force) unless ``--damping``,
  no IB heat source (``ib_heat_flag=0``), uniform impulsive start (``--potential-start`` optional);
* prescribed transverse oscillation ``Y(t) = Y_m sin(2 pi f_e (t - t0))`` for ``t >= t0``
  (``body_moving_flag=1``, ``aratio=Y_m``, ``fratio=1``, ``f0=f_e``, ``body_start_time=t0``), the body
  held still before ``t0`` (thesis: t0 = 10); the inertial term of the displaced interior fluid uses
  the geometric body area by default (``--inertial-area geometric``: pi/4 for the cylinder, 1.0 for
  the unit square; ``legacy`` = the hard-wired constant 0.25 pi, applied to EVERY body shape). The
  thesis Table 11 rows were produced with that 0.25 pi term, so the SQUARE's C_L rms must be
  compared in the 0.25 pi convention: the post-processor reports both (``cl_rms`` in the run's
  convention, ``cl_rms_alt_inertia`` in the other); for the cylinder (area pi/4) the two coincide.
  The conventions differ by (1 - pi/4) omega^2 Y_m 2/Ma^2 = 0.066 in C_L amplitude (0.047 rms) for
  the square at f_e 0.028, Y_m 0.2, Ma 0.2;
* thesis "dx 0.017" rows: M = 180 Lagrangian points at dx/ds 0.95 and Fig. 28's delta_xi 0.0166
  are both consistent with dx = 1/60 = 0.016667 (180 uniform cells over the block half width 1.5),
  not with a literal 0.017 (the rule gives M = 176, dx/ds 0.952; 180 points at 0.017 would be
  dx/ds 0.974). Run those rows with ``--dx 1/60 --n-points 180`` (``--dx`` accepts fractions);
  0.017 stays selectable and the driver prints a note at either spacing.

Per step the driver records, without any host synchronisation, into device buffers flushed at
frame saves: the wall-boundary-condition error of thesis (3.23)-(3.24) AFTER the step
(``ib.wall_velocity_error``: both velocity components, N-S no-slip), the pressure at the far-field
probes (bilinear interpolation on precomputed indices/weights; radii ``--probe-radius`` 75 and 80 =
Table 10 / Table 11, angles every 5 deg from the DOWNSTREAM +x axis counter-clockwise, 90 deg =
(0, r) = thesis Fig. 37), and from ``--stats-start`` on the running sums of p, p^2, u, v over the
physical region at full resolution and of the per-point Lagrangian force (``ib.step_force_x/y`` =
the force accumulated over every forcing call of the step, the thesis Fig. 39 quantity;
``ib.last_force_x/y`` = the post-step call only, kept for reference).
The running sums sample by STEP INDEX, ``step >= step_index_at_or_after(stats_start, dt)``, the
same rule ``postprocess_thesis_cylinder.py`` windows the per-step histories with (``window_mask``),
so the accumulator window equals the history window for any on-grid ``--stats-start`` (the
float-accumulated solver time and ``k*dt`` straddle an on-grid value by round-off). With
``--body-force-model penalization`` no Lagrangian point force exists: the sums stay zero and
``ib_force_mean.npz`` carries ``lagrangian_force_defined = False`` (Fig. 39 undefined).

Outputs (``--output``, default ``output/thesis_ch3/<auto name>``):
* ``history.npz``        per step: t = k*dt (row k-1 = step k), cl, cd, cl_ib, cd_ib, cl_damp, cd_damp
                         (solver force history; cl/cd = IB force when the damping is off), wall_l2,
                         wall_linf, y_body, v_body, inertial_y (+ dt, stats_start, stats_start_step,
                         inertial_area_used, body_area)
* ``probes.npz``         t, theta_deg, r, x, y, p (n_probes, n_steps)
* ``mean_fields.npz``    p_mean, p2_mean, u_mean, v_mean (physical region, full resolution), x, y,
                         n_samples, t_start, t_end, stats_start_step, first_step, last_step (the
                         sampled steps; written at every checkpoint and at the end)
* ``ib_force_mean.npz``  points, normals, cell_s, mean step-force (fx, fy, force ON THE FLUID per
                         point, before the -2/Ma^2 scaling), mean last-call force, n_samples, scale,
                         first_step, last_step, lagrangian_force_defined, body_force_model
* ``last_fields.npz``    final u, v, p, rho (physical region, full resolution), x, y, ib_points, time,
                         body_velocity (the prescribed wall velocity U_w = mean ib.surf_uvw, c_inf
                         units, for the body-relative interior Mach number), body_position
* ``fields/p_step_*.npy`` p frames (float32, ::2) + ``fields/frame_times.npz`` sidecar
* ``mesh_axes.npz``, ``params.json``, ``diagnostics.npy``, ``checkpoint.npz`` (``--resume``)
* ``square_shape.dat``   the Lagrangian points of the square (``--shape square``)

Log line format (every ``--save-every`` time units): ``step k/N t= p=[..] cd= cl= wall_l2= nan=``
with the wall-clock ms/step of the interval; the first log line names the path that runs
(``cuda-graph`` for a stationary body on torch+CUDA with graphs enabled, else ``eager``).

Body-force models other than the influence-matrix IMM (``--body-force-model feedback|direct|
penalization``, thesis 3.4.3 BF1-1 / BF1-2 / BF3) are accepted only when the core implements them
(``pycartcaas.core2d.ib`` lists the model in ``BODY_FORCE_MODELS`` and exposes the dispatch
``forcing_solver_model``; a capability check, not a source scan); otherwise the driver refuses to
run so that a run can never be mislabelled. ``feedback`` and ``direct`` run eagerly (the feedback
integral is not graph-exact, and the frozen cadence of both Lagrangian models - the
``IBData.bf_cadence`` default ``"frozen"``: the force is evaluated once per step from the pre-step
state and re-applied by every forcing call - opens its per-step force snapshot through the eager
per-step hook, which the CUDA-graph stepper bypasses, so the core refuses a graphed run); the
feedback integral is not checkpointed; ``penalization`` applies a grid-based volume force (no
Lagrangian point force, Fig. 39 undefined, see above) and is graph-exact. NOTE: frozen cadence +
coupled in-stage forcing + the Peskin kernel at gamma_BF = 1 is linearly unstable for ``direct``
(NaN within ~0.3 time units) - run BF1-2 with ``--no-coupled`` (``coupled_flag=0``) or
``--kernel 105``.

Examples (from the project root)::

    # D1 stationary cylinder, thesis mesh dx 0.017, to t = 2000 (statistics from t = 300)
    python examples/thesis_ch3/run_thesis_cylinder.py --shape cylinder --dx 0.017 --total-time 2000
    # the same row with the spacing the thesis's M = 180 implies (dx = 1/60, see above)
    python examples/thesis_ch3/run_thesis_cylinder.py --shape cylinder --dx 1/60 --n-points 180 --total-time 2000
    # D2 oscillating cylinder (Y_m 0.2, f_e 0.03 = 0.15 Ma, motion from t = 10)
    python examples/thesis_ch3/run_thesis_cylinder.py --shape cylinder --dx 0.017 \
        --motion-amplitude 0.2 --motion-frequency 0.03 --motion-start 10 --total-time 1200
    # D3 oscillating square cylinder (Re 100, f_e 0.028 = 0.14 Ma)
    python examples/thesis_ch3/run_thesis_cylinder.py --shape square --re 100 --dx 0.017 \
        --motion-amplitude 0.2 --motion-frequency 0.028 --motion-start 10 --total-time 620
    # smoke (numpy)
    python examples/thesis_ch3/run_thesis_cylinder.py --backend numpy --device cpu --dx 0.1 \
        --domain 4 --steps 20 --probe-radius 3 --output /tmp/smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time as walltime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / ".matplotlib"))

from pycartcaas.core2d import CaseConfig2D, Solver2D  # noqa: E402
from pycartcaas.core2d import ib as ibmod  # noqa: E402
from pycartcaas.core2d.ib import wall_velocity_error  # noqa: E402
from pycartcaas.core2d.initial_fields import potential_flow_start, seed_wake_blob  # noqa: E402
from pycartcaas.core2d.mesh import (  # noqa: E402
    Mesh2D,
    analytic_mesh_2d,
    block_stretched_mesh_2d,
    build_analytic_stretched_axis,
    build_block_stretched_axis,
)
from examples.run_ns_cylinder_re1000_ma03 import (  # noqa: E402
    load_diagnostics,
    load_frame_times,
    write_diagnostics,
    write_frame_times,
)
from examples.thesis_ch3.shapes import lagrangian_count, write_square_shape  # noqa: E402

OUTPUT_ROOT = ROOT / "output" / "thesis_ch3"
DOWNSAMPLE = 2
# Device-side per-step series chunk (flushed to host at every frame save anyway).
SERIES_CHUNK = 4096
# Wake seeding (OFF by default: the thesis does not seed): the Re=1000 script's blob at the
# expected shedding period of the Re=150 cylinder (St ~ 0.18).
SEED_CENTER = (0.8, 0.0)
SEED_WIDTH = 0.3
SEED_AMPLITUDE = 0.02
SEED_T0 = 30.0
SEED_ST = 0.18

KERNEL_NAMES = {5: "phi (Peskin 4-point)", 105: "phi_s (Yang smoothed 4-point)", 2: "phi_0 (linear hat)"}


# ---------------------------------------------------------------------------
# Small generic helpers (numpy / torch)
# ---------------------------------------------------------------------------


def index_array(backend, arr):
    """Integer index array on the backend (torch needs int64 on the device)."""

    arr = np.asarray(arr, dtype=np.int64)
    if backend.is_torch:
        return backend.xp.as_tensor(arr, dtype=backend.xp.int64, device=backend.device)
    return arr


def fraction_float(text: str) -> float:
    """argparse type: a float or a fraction ``p/q`` (``--dx 1/60`` = the spacing of the thesis's
    "dx 0.017" rows: M = 180 points at dx/ds 0.95 and Fig. 28's delta_xi = 0.0166 both give 1/60)."""

    text = str(text).strip()
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            value = float(num) / float(den)
        else:
            value = float(text)
    except (ValueError, ZeroDivisionError) as err:
        raise argparse.ArgumentTypeError(f"not a number or fraction: {text!r}") from err
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"not a finite number: {text!r}")
    return value


# Round-off tolerance (in steps) of the time -> step-index conversion: an on-grid time k*dt
# evaluated in floating point may fall one ulp on either side of k.
STEP_TOL = 1.0e-9


def step_index_at_or_after(time: float, dt: float) -> int:
    """Smallest step index k >= 0 with k*dt >= ``time`` (within ``STEP_TOL`` steps)."""

    return max(0, int(math.ceil(time / dt - STEP_TOL)))


def step_index_at_or_before(time: float, dt: float) -> int:
    """Largest step index k with k*dt <= ``time`` (within ``STEP_TOL`` steps)."""

    return int(math.floor(time / dt + STEP_TOL))


def window_mask(n_rows: int, dt: float, t0: float, t1: float) -> np.ndarray:
    """Mask of per-step rows (row k = step k+1, t = (k+1)*dt) whose step lies in
    [step_index_at_or_after(t0, dt), step_index_at_or_before(t1, dt)].

    The SAME rule the driver's running means / per-point force sums use (``step >=
    stats_start_step``), so a post-processing window that starts at the run's ``stats_start``
    holds exactly the accumulator's samples. Selecting on the stored ``t >= t0`` instead differs
    by one sample whenever the float-accumulated solver time and ``k*dt`` straddle an on-grid
    ``t0`` (observed: 326 history rows vs 325 accumulator samples at stats_start = 2.0).
    """

    steps = 1 + np.arange(int(n_rows))
    return (steps >= step_index_at_or_after(t0, dt)) & (steps <= step_index_at_or_before(t1, dt))


class DeviceSeries:
    """Per-step rows written in place into a (rows, chunk) backend buffer; flushed to host chunks.

    ``append(values)`` writes column ``count`` (``values``: a sequence of 0-d scalars, one per row,
    or a 1-D backend array of length ``rows``) without a host sync; ``flush()`` moves the filled
    columns to host (one sync); ``concatenate()`` returns the (rows, n) host array.
    """

    def __init__(self, backend, rows: int, chunk: int = SERIES_CHUNK) -> None:
        self.backend = backend
        self.rows = rows
        self.chunk = chunk
        self.buf = backend.zeros((rows, chunk)) if rows > 0 else None
        self.count = 0
        self.chunks: list[np.ndarray] = []

    def append(self, values) -> None:
        if self.rows == 0:
            return
        k = self.count
        if isinstance(values, (list, tuple)):
            for r, v in enumerate(values):
                self.buf[r, k] = v
        else:
            self.buf[:, k] = values
        self.count = k + 1
        if self.count == self.chunk:
            self.flush()

    def flush(self) -> None:
        if self.rows == 0 or self.count == 0:
            return
        self.chunks.append(np.array(self.backend.to_numpy(self.buf[:, : self.count])))
        self.count = 0

    def concatenate(self) -> np.ndarray:
        self.flush()
        if self.chunks:
            return np.concatenate(self.chunks, axis=1)
        return np.zeros((self.rows, 0))

    def load(self, host: np.ndarray) -> None:
        host = np.asarray(host, dtype=float)
        if host.ndim != 2 or host.shape[0] != self.rows:
            raise ValueError(f"series shape {host.shape} does not match {self.rows} rows")
        self.chunks = [host.copy()] if host.shape[1] else []
        self.count = 0


def bilinear_gather_weights(xs: np.ndarray, ys: np.ndarray, px: np.ndarray, py: np.ndarray):
    """Flat indices (4, n) and weights (4, n) of bilinear interpolation on the node axes ``xs``/``ys``."""

    nx = xs.size
    i = np.clip(np.searchsorted(xs, px, side="right") - 1, 0, nx - 2)
    j = np.clip(np.searchsorted(ys, py, side="right") - 1, 0, ys.size - 2)
    tx = (px - xs[i]) / (xs[i + 1] - xs[i])
    ty = (py - ys[j]) / (ys[j + 1] - ys[j])
    idx = np.stack([j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1])
    w = np.stack([(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty])
    return idx, w


def body_force_model_implemented(model: str) -> bool:
    """True when the core implements ``model``: ``imm`` always; the alternatives when
    ``pycartcaas.core2d.ib`` lists the name in ``BODY_FORCE_MODELS`` and exposes the dispatch
    ``forcing_solver_model`` (a capability check on the imported module, not a source scan)."""

    if model == "imm":
        return True
    return model in getattr(ibmod, "BODY_FORCE_MODELS", ()) and callable(getattr(ibmod, "forcing_solver_model", None))


# ---------------------------------------------------------------------------
# Mesh and configuration
# ---------------------------------------------------------------------------


def build_thesis_axes(args: argparse.Namespace) -> tuple[Mesh2D, np.ndarray, np.ndarray, dict]:
    """Square physical domain ``[-domain, domain]^2`` with a symmetric uniform block of
    ``2*round(block_half/dx)`` cells (so x = y = 0 is a node) and the selected stretch/metrics."""

    dx = args.dx
    n_half = int(round(args.block_half / dx))
    if n_half < 1:
        raise ValueError("--block-half must be at least one cell")
    uni = n_half * dx
    if uni >= args.domain:
        raise ValueError(f"the uniform block half width {uni:g} must be smaller than --domain {args.domain:g}")
    info: dict = {"mesh": args.mesh, "metrics": args.metrics, "block_half_requested": args.block_half,
                  "block_half": uni, "n_uniform_cells": 2 * n_half, "domain": args.domain, "q0": args.q0,
                  "npml": args.npml, "dx": dx}
    if args.mesh == "geometric":
        x, gx = build_block_stretched_axis(-uni, uni, -args.domain, args.domain, dx, args.q0, args.npml)
        info.update(n_stretch_per_side=int(gx.n_stretch_hi), max_spacing_ratio=float(gx.max_spacing_ratio),
                    pml_spacing=float(gx.pml_spacing_hi), k2_mode=None)
        y = x.copy()
        mesh = block_stretched_mesh_2d(x, y, dx)
    else:
        k2_mode = "revised" if args.mesh == "analytic-revised" else args.k2_mode
        x, dxdxi, ax = build_analytic_stretched_axis(
            -uni, uni, -args.domain, args.domain, dx, args.q0, args.npml,
            k2_mode=k2_mode, pml_spacing=args.pml_spacing, min_metric=args.min_metric,
        )
        y, dydeta = x.copy(), dxdxi.copy()
        info.update(k2_mode=k2_mode, pml_spacing_mode=ax.pml_spacing_mode, n_stretch_per_side=int(ax.n_stretch_hi),
                    k2=float(ax.k2_hi), k2_geometric=float(ax.k2_geometric_hi), k2_revised=float(ax.k2_revised_hi),
                    a1=float(ax.a1_hi), a2=float(ax.a2_hi), metric_min=float(ax.metric_min),
                    metric_max=float(ax.metric_max), max_spacing_ratio=float(ax.max_spacing_ratio),
                    pml_spacing=float(ax.pml_spacing_hi))
        if args.metrics == "analytic":
            mesh = analytic_mesh_2d(x, dxdxi, y, dydeta)
        else:
            mesh = block_stretched_mesh_2d(x, y, dx)
    info["nx"] = int(x.size)
    info["ny"] = int(y.size)
    info["physical_extent"] = [float(x[args.npml]), float(x[x.size - args.npml - 1])]
    return mesh, x, y, info


def build_config(args: argparse.Namespace, nx: int, ny: int, shape_file: str | None, n_points: int) -> CaseConfig2D:
    dt = args.cfl * args.dx / (1.0 + args.mach)
    moving = args.motion_amplitude > 0.0
    fields = dict(
        nx=nx, ny=ny, npml=args.npml, delta_override=args.dx, mesh_mode="uniform",
        cfl=args.cfl, mach=args.mach, gamma=1.4, ns_flag=1, reynolds=args.re,
        total_steps=max(1, int(round(args.total_time / dt))),
        save_every=max(1, int(round(args.save_every / dt))),
        cylinder_radius=0.5, cylinder_points=n_points,
        shape_file=shape_file, shape_closed=True, centre=(0.0, 0.0, 0.0), aoa_degrees=0.0,
        distri_flag=args.kernel,
        source_flag=0, perturbation_flag=0,
        body_moving_flag=1 if moving else 0,
        aratio=args.motion_amplitude if moving else 0.0,
        fratio=1.0 if moving else 0.0,
        f0=args.motion_frequency if moving else 0.0,
        body_start_time=args.motion_start if moving else 0.0,
        coupled_flag=0 if args.no_coupled else 1,
        solid_damping_flag=1 if args.damping else 0,
        ib_heat_flag=1 if args.heated_wall else 0,
        viscous_pml_mask=True,
        filter_enabled=True,
        coupled_filter_enabled=bool(args.coupled_filter),
        filter_interval=args.filter_interval,
        filter_stencil_flag=2,
        filter_sigma=args.filter_sigma,
        filter_sigma_floor=args.filter_sigma,
        filter_schedule="step",
        filter_start_time=1.0e30,
        filter_metric_consistent=(args.filter_form == "metric"),
        dc_filter_flag=1 if args.dc_filter else 0,
        dc_threshold=args.dc_threshold,
        dc_stencil_flag=2,
        body_force_model=args.body_force_model,
        bf_alpha=args.bf_alpha, bf_beta=args.bf_beta, bf_gamma=args.bf_gamma, bf_mu=args.bf_mu,
        sigma0=20.0, pml_alpha=4.0,
        total_time=args.total_time,
        backend=args.backend, device=args.device,
        use_cuda_graphs=not args.no_cuda_graphs,
        stage_kernel=args.stage_kernel,
        gif_fps=15,
    )
    return CaseConfig2D(**fields)


def auto_name(args: argparse.Namespace) -> str:
    parts = [args.shape, f"re{args.re:g}", f"ma{args.mach:g}", f"dx{args.dx:g}", f"cfl{args.cfl:g}", f"k{args.kernel}"]
    if args.motion_amplitude > 0.0:
        parts.append(f"osc_a{args.motion_amplitude:g}_f{args.motion_frequency:g}")
    else:
        parts.append("stat")
    if args.mesh != "analytic":
        parts.append(args.mesh)
    if args.metrics != ("analytic" if args.mesh != "geometric" else "drp7"):
        parts.append(f"m-{args.metrics}")
    if args.body_force_model != "imm":
        parts.append(f"bf-{args.body_force_model}")
    if args.damping:
        parts.append("damp")
    if args.dc_filter:
        parts.append("dc")
    if args.no_coupled:
        parts.append("uncoupled")
    if args.filter_form != "thesis":
        parts.append("mfilter")
    if args.ds_ratio != 0.95:
        parts.append(f"ds{args.ds_ratio:g}")
    return "_".join(parts)


def inertial_term(solver: Solver2D, time: float) -> float:
    """Host mirror of the ``body_moving.apply_body_moving`` inertial term at ``time`` (0 when still)."""

    cfg = solver.config
    if cfg.body_moving_flag != 1 or time < cfg.body_start_time or cfg.mach == 0.0 or solver.ib is None:
        return 0.0
    omega = 2.0 * np.pi * cfg.fratio * cfg.f0
    area = 0.25 * np.pi if solver.ib.inertial_area is None else float(solver.ib.inertial_area)
    return float(-area * omega * omega * cfg.aratio * np.sin(omega * (time - cfg.body_start_time)) * 2.0 / cfg.mach**2)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict:
    if not body_force_model_implemented(args.body_force_model):
        raise SystemExit(
            f"--body-force-model {args.body_force_model}: the core (pycartcaas/core2d) only implements the "
            "influence-matrix model 'imm' (BF2-1) in this tree - the knob exists on CaseConfig2D but no solver "
            "module consumes it yet, so the run would silently be an IMM run. Refusing to mislabel it."
        )
    if args.kernel not in KERNEL_NAMES:
        raise SystemExit(f"--kernel must be one of {sorted(KERNEL_NAMES)}")
    if args.motion_amplitude > 0.0 and args.motion_frequency <= 0.0:
        raise SystemExit("--motion-frequency must be positive for an oscillating body")
    if args.motion_amplitude > 0.0 and args.block_half < 0.5 + args.motion_amplitude:
        raise SystemExit("--block-half must contain the body plus the motion amplitude")
    if args.body_force_model in ("feedback", "direct") and not args.no_cuda_graphs:
        # ib.forcing_feedback: the graph stepper's warm-up passes advance the feedback integral
        # without restoring it, so graphed runs are not identical to the eager path.
        # ib.forcing_direct / forcing_feedback with the frozen cadence (the IBData default): the
        # per-step force snapshot is opened by the eager per-step hook
        # (begin_step_force via apply_body_moving), which the graph stepper's warm-up / replays
        # bypass, so ib._open_forcing_call refuses the graphed run with a RuntimeError at step 2.
        reason = ("the capture warm-up would advance ib.feedback_integral" if args.body_force_model == "feedback"
                  else "the frozen-cadence per-step force snapshot needs the eager per-step hook")
        print(f"  note: body_force_model={args.body_force_model} runs eagerly (CUDA graphs disabled: {reason})",
              flush=True)
        args.no_cuda_graphs = True
    if args.body_force_model == "feedback" and args.resume:
        print("  warning: ib.feedback_integral is not part of the checkpoint; a resumed feedback-model run "
              "restarts the integral from zero", flush=True)

    output_dir = Path(args.output) if args.output else OUTPUT_ROOT / auto_name(args)
    frames_dir = output_dir / "fields"
    checkpoint_path = output_dir / "checkpoint.npz"
    resume = args.resume and checkpoint_path.exists()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(exist_ok=True)
    if not resume:
        for old in frames_dir.glob("*.npy"):
            old.unlink()

    # --- geometry -----------------------------------------------------------------------------
    mesh, x_host, y_host, mesh_info = build_thesis_axes(args)
    if args.shape == "cylinder":
        shape_file = None
        n_points = args.n_points or lagrangian_count(math.pi, args.dx, args.ds_ratio)
    else:
        n_per_side = args.n_points // 4 if args.n_points else max(1, int(round(args.ds_ratio / args.dx)))
        shape_path = write_square_shape(output_dir / "square_shape.dat", side=1.0, n_per_side=n_per_side)
        shape_file = str(shape_path)
        n_points = 4 * n_per_side
    if abs(args.dx - 1.0 / 60.0) <= 0.03 * args.dx and args.n_points is None:
        print(f"  note: the thesis's 'dx 0.017' rows quote M = 180 points at dx/ds 0.95, i.e. dx = 1/60 = {1.0 / 60.0:.6f}; "
              f"this run uses dx = {args.dx:.6f} with M = {n_points} - pass --dx 1/60 --n-points 180 to match both", flush=True)
    config = build_config(args, x_host.size, y_host.size, shape_file, n_points)

    # IB operator assembly: the thesis meshes have 1-2 M cells, the dense (L, ny*nx) matrix would
    # take GBs and a moving body rebuilds it every step -> the windowed sparse assembly (results
    # differ from the dense legacy path by floating-point re-association only, <= ~7e-16).
    # CaseConfig2D carries no ib_operator field, so the module default is the only hook before
    # Solver2D.initialize builds the operators; restore the PREVIOUS value even when the
    # initialisation raises (the test module runs several drivers in one process).
    previous_operator = ibmod.DEFAULT_IB_OPERATOR
    ibmod.DEFAULT_IB_OPERATOR = args.ib_operator
    try:
        solver = Solver2D.initialize(config, mesh=mesh)
    finally:
        ibmod.DEFAULT_IB_OPERATOR = previous_operator
    ib = solver.ib
    if args.inertial_area == "geometric":
        ib.inertial_area = float(ib.body_area)
    else:
        ib.inertial_area = None
    py, px = config.physical_slice
    b = solver.state.backend
    state = solver.state
    dt = config.dt
    total_steps = config.total_steps if args.steps is None else args.steps
    save_every = config.save_every
    ds = DOWNSAMPLE
    np.savez(output_dir / "mesh_axes.npz", x=x_host[px], y=y_host[py], x_ds=x_host[px][::ds], y_ds=y_host[py][::ds],
             x_full=x_host, y_full=y_host, npml=args.npml, dx=args.dx)
    np.savez(output_dir / "ib_points.npz", points=ib.points, normals=ib.normals, cell_s=ib.cell_s,
             points_per_body=ib.points_per_body, body_area=ib.body_area)

    # --- probes -------------------------------------------------------------------------------
    if args.probe_angles:
        angles = sorted(set(float(a) for a in args.probe_angles) | {90.0})
    else:
        angles = sorted(set(np.arange(0.0, 360.0, args.probe_angle_step).tolist()) | {90.0})
    x_lo, x_hi = x_host[px][0], x_host[px][-1]
    y_lo, y_hi = y_host[py][0], y_host[py][-1]
    probe_r, probe_theta, probe_x, probe_y = [], [], [], []
    dropped = 0
    for r in args.probe_radius:
        for th in angles:
            xp_ = r * math.cos(math.radians(th))
            yp_ = r * math.sin(math.radians(th))
            if x_lo <= xp_ <= x_hi and y_lo <= yp_ <= y_hi:
                probe_r.append(r); probe_theta.append(th); probe_x.append(xp_); probe_y.append(yp_)
            else:
                dropped += 1
    probe_r = np.asarray(probe_r); probe_theta = np.asarray(probe_theta)
    probe_x = np.asarray(probe_x); probe_y = np.asarray(probe_y)
    n_probes = probe_r.size
    if n_probes:
        pidx_h, pw_h = bilinear_gather_weights(x_host, y_host, probe_x, probe_y)
        pidx = index_array(b, pidx_h)
        pw = b.asarray(pw_h)
    if dropped:
        print(f"  note: {dropped} probe(s) outside the physical region [{x_lo:.2f},{x_hi:.2f}] dropped", flush=True)

    # --- per-step series and running sums -----------------------------------------------------
    wall_series = DeviceSeries(b, 2)
    probe_series = DeviceSeries(b, n_probes)
    y_body: list[float] = []
    v_body: list[float] = []
    inertial: list[float] = []
    sum_p = b.zeros(state.p[py, px].shape)
    sum_p2 = b.zeros(state.p[py, px].shape)
    sum_u = b.zeros(state.p[py, px].shape)
    sum_v = b.zeros(state.p[py, px].shape)
    n_points_ib = ib.points.shape[0]
    sum_fx_step = b.zeros((n_points_ib,)); sum_fy_step = b.zeros((n_points_ib,))
    sum_fx_last = b.zeros((n_points_ib,)); sum_fy_last = b.zeros((n_points_ib,))
    stats = {"n": 0, "t_start": None, "t_end": None, "first_step": None, "last_step": None}
    # sampling by STEP INDEX (see window_mask): the first sampled step is the first k with k*dt >= stats_start
    stats_start_step = step_index_at_or_after(args.stats_start, dt)
    lagrangian_force_defined = config.body_force_model != "penalization"
    scale = 2.0 / (config.mach * config.mach) if config.mach > 0.0 else 1.0

    diagnostics: list[dict] = []
    frame_index = 0
    frame_times: dict[str, list] = {"frame_index": [], "iteration": [], "time": []}

    def write_history() -> None:
        hist = solver.force_history()
        n = hist["cl"].size
        wall = wall_series.concatenate()
        extra = {"wall_l2": wall[0], "wall_linf": wall[1], "y_body": np.asarray(y_body, dtype=float),
                 "v_body": np.asarray(v_body, dtype=float), "inertial_y": np.asarray(inertial, dtype=float)}
        for key, arr in extra.items():
            if arr.size != n:
                # a launch killed between the checkpoint and this write leaves the extras short:
                # pad with NaN so the columns stay aligned with the solver's rows
                padded = np.full(n, np.nan)
                m = min(n, arr.size)
                padded[:m] = arr[:m]
                extra[key] = padded
        tmp = output_dir / "history.tmp.npz"
        np.savez(tmp, t=dt * (1.0 + np.arange(n)), dt=dt, cl=hist["cl"], cd=hist["cd"], cl_ib=hist["cl_ib"],
                 cd_ib=hist["cd_ib"], cl_damp=hist["cl_damp"], cd_damp=hist["cd_damp"],
                 stats_start=args.stats_start, stats_start_step=stats_start_step,
                 inertial_area_used=(0.25 * np.pi if ib.inertial_area is None else ib.inertial_area),
                 body_area=ib.body_area, force_includes_damping=bool(config.force_includes_damping),
                 solid_damping_flag=config.solid_damping_flag, **extra)
        tmp.replace(output_dir / "history.npz")
        probes = probe_series.concatenate()
        tmp = output_dir / "probes.tmp.npz"
        np.savez(tmp, t=dt * (1.0 + np.arange(probes.shape[1])), theta_deg=probe_theta, r=probe_r, x=probe_x, y=probe_y,
                 p=probes, dt=dt)
        tmp.replace(output_dir / "probes.npz")

    def write_means() -> None:
        n = max(stats["n"], 1)
        tmp = output_dir / "mean_fields.tmp.npz"
        np.savez(tmp, p_mean=b.to_numpy(sum_p) / n, p2_mean=b.to_numpy(sum_p2) / n, u_mean=b.to_numpy(sum_u) / n,
                 v_mean=b.to_numpy(sum_v) / n, x=x_host[px], y=y_host[py], n_samples=stats["n"],
                 t_start=(np.nan if stats["t_start"] is None else stats["t_start"]),
                 t_end=(np.nan if stats["t_end"] is None else stats["t_end"]), stats_start=args.stats_start,
                 stats_start_step=stats_start_step,
                 first_step=(-1 if stats["first_step"] is None else stats["first_step"]),
                 last_step=(-1 if stats["last_step"] is None else stats["last_step"]),
                 sum_p=b.to_numpy(sum_p), sum_p2=b.to_numpy(sum_p2), sum_u=b.to_numpy(sum_u), sum_v=b.to_numpy(sum_v))
        tmp.replace(output_dir / "mean_fields.npz")
        tmp = output_dir / "ib_force_mean.tmp.npz"
        np.savez(tmp, points=ib.points, points_rest=solver.body_motion.initial_points, normals=ib.normals, cell_s=ib.cell_s,
                 fx_step=b.to_numpy(sum_fx_step) / n, fy_step=b.to_numpy(sum_fy_step) / n,
                 fx_last=b.to_numpy(sum_fx_last) / n, fy_last=b.to_numpy(sum_fy_last) / n,
                 sum_fx_step=b.to_numpy(sum_fx_step), sum_fy_step=b.to_numpy(sum_fy_step),
                 sum_fx_last=b.to_numpy(sum_fx_last), sum_fy_last=b.to_numpy(sum_fy_last),
                 n_samples=stats["n"], scale=scale, mach=config.mach, delta=config.delta, distri_flag=config.distri_flag,
                 t_start=(np.nan if stats["t_start"] is None else stats["t_start"]),
                 t_end=(np.nan if stats["t_end"] is None else stats["t_end"]),
                 stats_start_step=stats_start_step,
                 first_step=(-1 if stats["first_step"] is None else stats["first_step"]),
                 last_step=(-1 if stats["last_step"] is None else stats["last_step"]),
                 lagrangian_force_defined=lagrangian_force_defined, body_force_model=config.body_force_model)
        tmp.replace(output_dir / "ib_force_mean.npz")

    def write_last_fields() -> None:
        # prescribed wall velocity U_w (ib.surf_uvw is host-side, c_inf units; equal at every point of a
        # rigidly translating body) for the body-relative interior Mach number of the post-processor
        surf = np.asarray(ib.surf_uvw, dtype=float)
        body_velocity = surf[:, :2].mean(axis=0) if surf.ndim == 2 and surf.shape[0] else np.zeros(2)
        np.savez(output_dir / "last_fields.npz", u=b.to_numpy(state.u[py, px]), v=b.to_numpy(state.v[py, px]),
                 p=b.to_numpy(state.p[py, px]), rho=b.to_numpy(state.rho[py, px]), x=x_host[px], y=y_host[py],
                 ib_points=ib.points, time=solver.time, iteration=solver.iteration, gamma=config.gamma, mach=config.mach,
                 body_velocity=body_velocity, body_position=np.asarray(solver.body_motion.position[:2], dtype=float))

    def capture() -> None:
        nonlocal frame_index
        arr = b.to_numpy(state.p)[py, px][::ds, ::ds].astype(np.float32)
        np.save(frames_dir / f"p_step_{frame_index:05d}.npy", arr)
        frame_times["frame_index"].append(frame_index)
        frame_times["iteration"].append(int(solver.iteration))
        frame_times["time"].append(float(solver.time))
        write_frame_times(frames_dir, frame_times, dt)
        frame_index += 1
        wall_series.flush()
        probe_series.flush()

    def restore_series(path: Path, keys: list[str], n: int) -> list[np.ndarray]:
        if not path.exists():
            return [np.full(n, np.nan) for _ in keys]
        with np.load(path) as d:
            out = []
            for key in keys:
                arr = np.asarray(d[key], dtype=float) if key in d.files else np.full(n, np.nan)
                if arr.size >= n:
                    out.append(arr[..., :n] if arr.ndim == 1 else arr[:, :n])
                else:
                    padded = np.full(n, np.nan)
                    padded[: arr.size] = arr
                    out.append(padded)
            return out

    if resume:
        extras = solver.load_state(checkpoint_path)
        frame_index = int(extras["frame_index"])
        n_rows = solver.iteration
        diagnostics = load_diagnostics(output_dir, solver.iteration)
        frame_times = load_frame_times(frames_dir, frame_index)
        wl2, wli, yb, vb, iy = restore_series(output_dir / "history.npz", ["wall_l2", "wall_linf", "y_body", "v_body", "inertial_y"], n_rows)
        wall_series.load(np.stack([wl2, wli]))
        y_body, v_body, inertial = list(yb), list(vb), list(iy)
        if n_probes and (output_dir / "probes.npz").exists():
            with np.load(output_dir / "probes.npz") as d:
                pr = np.asarray(d["p"], dtype=float)
                if pr.shape[0] == n_probes:
                    cols = min(pr.shape[1], n_rows)
                    loaded = np.full((n_probes, n_rows), np.nan)
                    loaded[:, :cols] = pr[:, :cols]
                    probe_series.load(loaded)
                else:
                    print("  warning: probes.npz has a different probe set; probe history restarts", flush=True)
        if (output_dir / "mean_fields.npz").exists():
            with np.load(output_dir / "mean_fields.npz") as d:
                if int(d["n_samples"]) > 0 and d["sum_p"].shape == tuple(sum_p.shape):
                    sum_p[...] = b.asarray(d["sum_p"]); sum_p2[...] = b.asarray(d["sum_p2"])
                    sum_u[...] = b.asarray(d["sum_u"]); sum_v[...] = b.asarray(d["sum_v"])
                    stats["n"] = int(d["n_samples"])
                    stats["t_start"] = float(d["t_start"]); stats["t_end"] = float(d["t_end"])
                    for key in ("first_step", "last_step"):
                        stats[key] = int(d[key]) if key in d.files and int(d[key]) >= 0 else None
        if (output_dir / "ib_force_mean.npz").exists():
            with np.load(output_dir / "ib_force_mean.npz") as d:
                if int(d["n_samples"]) == stats["n"] and d["sum_fx_step"].shape == tuple(sum_fx_step.shape):
                    sum_fx_step[...] = b.asarray(d["sum_fx_step"]); sum_fy_step[...] = b.asarray(d["sum_fy_step"])
                    sum_fx_last[...] = b.asarray(d["sum_fx_last"]); sum_fy_last[...] = b.asarray(d["sum_fy_last"])
        print(f"Resumed from checkpoint: step {solver.iteration}, t={solver.time:.3f} "
              f"({len(diagnostics)} diagnostics records, {len(frame_times['frame_index'])} frame rows, "
              f"{stats['n']} mean-field samples)", flush=True)
    else:
        if args.potential_start:
            potential_flow_start(solver)

    seed_steps: dict[int, float] = {}
    if args.seed:
        period = 1.0 / (SEED_ST * config.mach)
        for t_seed, sign in ((SEED_T0, +1.0), (SEED_T0 + 0.5 * period, -1.0), (SEED_T0 + period, +1.0)):
            seed_steps[int(round(t_seed / dt))] = sign

    params = {
        "case": args.shape, "config": dataclasses.asdict(config), "args": vars(args), "mesh": mesh_info,
        "n_ib_points": int(n_points_ib), "ds_over_dx_target": 1.0 / args.ds_ratio,
        "ds_actual": float(np.mean(ib.cell_s)), "dx_over_ds_actual": float(args.dx / np.mean(ib.cell_s)),
        "body_area": float(ib.body_area), "inertial_area_used": (0.25 * np.pi if ib.inertial_area is None else float(ib.inertial_area)),
        "kernel": KERNEL_NAMES[args.kernel], "dt": dt, "total_steps": int(total_steps), "save_every_steps": int(save_every),
        "ib_operator": ib.operator_mode, "probes": {"r": probe_r.tolist(), "theta_deg": probe_theta.tolist(), "dropped": dropped},
        "output_dir": str(output_dir), "stats_start": args.stats_start, "stats_start_step": int(stats_start_step),
        "lagrangian_force_defined": bool(lagrangian_force_defined), "force_convention": (
            "cl/cd = Lagrangian IB force (+ inertial term of the displaced interior fluid for a moving body)"
            if config.solid_damping_flag == 0 else "cl/cd = IB force + interior-damping momentum sink"),
    }

    if not resume:
        capture()

    print(
        f"Thesis ch.3 {args.shape} Re={config.reynolds:g} Ma={config.mach:g}: grid {config.nx}x{config.ny} "
        f"(physical {config.nx - 2 * args.npml}x{config.ny - 2 * args.npml}, {config.nx * config.ny / 1e6:.2f} M cells), "
        f"dx={args.dx:g}, dt={dt:.6f}, CFL={config.cfl:g}, steps={total_steps}, save_every={save_every}, "
        f"mesh={args.mesh}/{args.metrics}, kernel={KERNEL_NAMES[args.kernel]}, IB points={n_points_ib} "
        f"(dx/ds={params['dx_over_ds_actual']:.3f}), coupled={config.coupled_flag}, damping={config.solid_damping_flag}, "
        f"filter sigma={config.filter_sigma:g} every {config.filter_interval} step(s) ({args.filter_form} form), "
        f"motion={'Y_m %g f_e %g from t=%g' % (args.motion_amplitude, args.motion_frequency, args.motion_start) if config.body_moving_flag else 'stationary'}, "
        f"backend={config.backend}/{config.device}, ib_operator={ib.operator_mode}",
        flush=True,
    )

    interval_t0 = walltime.time()
    run_t0 = walltime.time()
    start_step = solver.iteration
    path_name = None
    stopped_nan = False
    for step in range(start_step + 1, total_steps + 1):
        if step in seed_steps:
            seed_wake_blob(solver, centre=SEED_CENTER, width=SEED_WIDTH, amplitude=SEED_AMPLITUDE, sign=seed_steps[step])
            print(f"  seeded wake (sign {seed_steps[step]:+.0f}) at step {step}, t={solver.time:.3f}", flush=True)
        solver.step()
        if path_name is None:
            path_name = "cuda-graph" if solver.graph_stepper else "eager"
            params["path"] = path_name
            print(f"  solver path: {path_name}" + ("" if config.body_moving_flag == 0 else
                                                  " (moving body: CUDA graphs are stationary-only, eager per-step operator rebuild)"), flush=True)
        # --- per-step diagnostics (no host sync) ---
        l2, linf = wall_velocity_error(ib, state)
        wall_series.append((l2, linf))
        if n_probes:
            probe_series.append((state.p.reshape(-1)[pidx] * pw).sum(0))
        y_body.append(float(solver.body_motion.position[1]))
        v_body.append(float(solver.body_motion.velocity[1]))
        inertial.append(inertial_term(solver, solver.time))
        if step >= stats_start_step:
            pp = state.p[py, px]
            sum_p += pp
            sum_p2 += pp * pp
            sum_u += state.u[py, px]
            sum_v += state.v[py, px]
            if ib.step_force_x is not None:
                sum_fx_step += ib.step_force_x
                sum_fy_step += ib.step_force_y
                sum_fx_last += ib.last_force_x
                sum_fy_last += ib.last_force_y
            stats["n"] += 1
            if stats["first_step"] is None:
                stats["first_step"] = int(step)
                stats["t_start"] = step * dt  # same formula as history t
            stats["last_step"] = int(step)
            stats["t_end"] = step * dt
        if step % save_every == 0 or step == total_steps:
            capture()
            diag = solver.diagnostics()
            diag["wall_l2"] = float(l2)
            diag["wall_linf"] = float(linf)
            diag["y_body"] = y_body[-1]
            diagnostics.append(diag)
            elapsed = walltime.time() - interval_t0
            interval_t0 = walltime.time()
            print(
                f"  step {step:7d}/{total_steps}  t={solver.time:9.3f}  p=[{diag['p_min']:.4f},{diag['p_max']:.4f}]  "
                f"cd={diag['cd']:+.4f}  cl={diag['cl']:+.5f}  wall_l2={diag['wall_l2']:.2e}  nan={int(diag['has_nan'])}  "
                f"({elapsed / save_every * 1000.0:.1f} ms/step)",
                flush=True,
            )
            if diag["has_nan"]:
                print("  !! NaN detected, stopping early", flush=True)
                stopped_nan = True
                break
        if step % args.checkpoint_every == 0 or step == total_steps:
            solver.save_state(checkpoint_path, extra={"frame_index": frame_index})
            write_history()
            write_means()
            write_diagnostics(output_dir, diagnostics)

    wall_total = walltime.time() - run_t0
    steps_done = solver.iteration - start_step
    params["ms_per_step"] = 1000.0 * wall_total / max(steps_done, 1)
    params["steps_run_this_launch"] = int(steps_done)
    params["final_time"] = float(solver.time)
    params["stopped_on_nan"] = stopped_nan
    params["frames"] = int(frame_index)
    write_history()
    write_means()
    write_diagnostics(output_dir, diagnostics)
    write_last_fields()
    (output_dir / "params.json").write_text(json.dumps(params, indent=1, default=str), encoding="utf-8")
    print(f"Done: {frame_index} frames, final t={solver.time:.3f}, {params['ms_per_step']:.1f} ms/step ({path_name}) -> {output_dir}", flush=True)
    return {"frames": frame_index, "final_time": float(solver.time), "output_dir": str(output_dir),
            "ms_per_step": params["ms_per_step"], "path": path_name, "nx": config.nx, "ny": config.ny,
            "n_ib_points": int(n_points_ib), "stopped_on_nan": stopped_nan}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape", choices=["cylinder", "square"], default="cylinder")
    parser.add_argument("--re", type=float, default=150.0, help="Reynolds number (thesis: 150 cylinder, 100 square, 40 BF case)")
    parser.add_argument("--mach", type=float, default=0.2)
    parser.add_argument("--dx", type=fraction_float, default=0.017,
                        help="uniform-block spacing (thesis: 0.040 / 0.020 / 0.017 / 0.010); accepts fractions: the thesis's "
                             "'0.017' rows (M = 180 at dx/ds 0.95) correspond to --dx 1/60 --n-points 180")
    parser.add_argument("--cfl", type=float, default=0.8, help="CFL = (1 + Ma) dt/dx (thesis DNC runs: 0.8; 0.5 / 1.2 in Fig. 38)")
    parser.add_argument("--kernel", type=int, default=5, help="delta kernel distri_flag: 5 = Peskin phi (thesis default), 105 = phi_s, 2 = hat phi_0")
    parser.add_argument("--ds-ratio", type=float, default=0.95, help="grid-scale ratio dx/ds (thesis 0.95; 0.8 / 1.0 / 1.2 in Fig. 39)")
    parser.add_argument("--n-points", type=int, default=None, help="override the Lagrangian point count (thesis quotes M = 180 at 'dx 0.017' = 1/60; square: multiple of 4)")
    parser.add_argument("--q0", type=float, default=1.008, help="average geometric stretch factor (thesis Table 9: 1.008)")
    parser.add_argument("--domain", type=float, default=100.0, help="physical half width: domain [-domain, domain]^2 (thesis 100)")
    parser.add_argument("--block-half", type=float, default=1.5, help="uniform block half width (must contain body + motion amplitude)")
    parser.add_argument("--mesh", choices=["analytic", "geometric", "analytic-revised"], default="analytic",
                        help="analytic = thesis 3.2.2 quartic stretch (end slope per --k2-mode), geometric = plain geometric "
                             "stretch with DRP7 metrics, analytic-revised = the quartic with the revised end slope forced")
    parser.add_argument("--k2-mode", choices=["revised", "geometric"], default="revised",
                        help="end slope of the analytic stretch: 'revised' (a2 = 0; what the thesis "
                             "figure shows and the only choice that keeps dx/dxi >= 1 on the DNC meshes) or 'geometric' (thesis text, q0^N)")
    parser.add_argument("--pml-spacing", choices=["polynomial", "tangent", "chord"], default=None,
                        help="PML continuation of the analytic axis (default: polynomial for the revised k2, tangent for the thesis-text k2)")
    parser.add_argument("--min-metric", type=float, default=1.0, help="reject analytic meshes whose dx/dxi drops below this (None-like: pass 0)")
    parser.add_argument("--metrics", choices=["analytic", "drp7"], default=None,
                        help="metric terms: analytic (default for the analytic meshes) or DRP7-differentiated nodes (default/only for geometric)")
    parser.add_argument("--npml", type=int, default=24)
    parser.add_argument("--filter-sigma", type=float, default=0.2, help="constant background filter strength sigma_sf")
    parser.add_argument("--filter-interval", type=int, default=1, help="steps between background filter applications (thesis: every step)")
    parser.add_argument("--filter-form", choices=["thesis", "metric"], default="thesis",
                        help="thesis = J*Q form (filter_metric_consistent=False), metric = filter Q/J (metric-consistent form)")
    parser.add_argument("--coupled-filter", action="store_true", help="also filter inside every LDDRK stage")
    parser.add_argument("--coupled", dest="no_coupled", action="store_false", default=False, help="in-stage coupled IB forcing (default)")
    parser.add_argument("--no-coupled", dest="no_coupled", action="store_true", help="once-per-step IB forcing")
    parser.add_argument("--damping", action="store_true", help="interior solid damping (NOT in the thesis; cl/cd then include the damping sink)")
    parser.add_argument("--heated-wall", action="store_true", help="IB Dirichlet wall temperature source (ib_heat_flag=1); thesis: off")
    parser.add_argument("--motion-amplitude", type=float, default=0.0, help="Y_m of Y(t) = Y_m sin(2 pi f_e (t - t0)); 0 = stationary")
    parser.add_argument("--motion-frequency", type=float, default=0.03, help="f_e (thesis: 0.03 = 0.15 Ma cylinder, 0.028 = 0.14 Ma square)")
    parser.add_argument("--motion-start", type=float, default=10.0, help="t0: the body is still before it (thesis 10)")
    parser.add_argument("--inertial-area", choices=["geometric", "legacy"], default="geometric",
                        help="area of the displaced interior fluid in the inertial term of the force: geometric (pi/4 cylinder, 1.0 square) "
                             "or the legacy constant 0.25 pi")
    parser.add_argument("--total-time", type=float, default=2000.0, help="simulated time (thesis D1 ran to 2000)")
    parser.add_argument("--stats-start", type=float, default=300.0, help="start of the running means / force statistics window")
    parser.add_argument("--probe-radius", type=float, nargs="+", default=[75.0, 80.0], help="probe circle radii (Table 10: 75, Table 11: 80)")
    parser.add_argument("--probe-angle-step", type=float, default=5.0, help="probe angle step in degrees (90 deg always included)")
    parser.add_argument("--probe-angles", type=float, nargs="*", default=None, help="explicit probe angles in degrees (override the step)")
    parser.add_argument("--save-every", type=float, default=0.5, help="frame / log interval in time units")
    parser.add_argument("--checkpoint-every", type=int, default=10000, help="steps between checkpoints")
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint.npz in the output directory if present")
    parser.add_argument("--backend", default="torch", choices=["numpy", "torch"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-cuda-graphs", action="store_true", help="disable whole-step CUDA graph capture (stationary bodies)")
    parser.add_argument("--stage-kernel", default="auto", choices=["auto", "reference", "triton", "cute_dsl"])
    parser.add_argument("--ib-operator", choices=["sparse", "dense"], default="sparse",
                        help="IB operator assembly (sparse windowed CSR default; dense = legacy (L, ny*nx) matrix, GBs on the thesis meshes)")
    parser.add_argument("--body-force-model", choices=["imm", "feedback", "direct", "penalization"], default="imm",
                        help="thesis 3.4.3 body-force model: imm = BF2-1 influence matrix (default), feedback = BF1-1, direct = BF1-2, "
                             "penalization = BF3 (refused when the imported core does not implement the model)")
    parser.add_argument("--bf-alpha", type=float, default=-10.0)
    parser.add_argument("--bf-beta", type=float, default=0.0)
    parser.add_argument("--bf-gamma", type=float, default=1.0)
    parser.add_argument("--bf-mu", type=float, default=0.005)
    parser.add_argument("--dc-filter", action="store_true", help="adaptive discontinuity-capturing filter (thesis 3.2.3); not used by the thesis DNC cases")
    parser.add_argument("--dc-threshold", type=float, default=1.0e-5)
    parser.add_argument("--seed", action="store_true", help="three alternating near-wake v-blob seeds at t = 30 (+T/2, +T); the thesis does not seed")
    parser.add_argument("--potential-start", action="store_true", help="potential-flow start instead of the uniform impulsive start")
    parser.add_argument("--steps", type=int, default=None, help="override the step count (smoke tests)")
    parser.add_argument("--output", default=None, help="output directory (default output/thesis_ch3/<auto name>)")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.metrics is None:
        args.metrics = "drp7" if args.mesh == "geometric" else "analytic"
    if args.mesh == "geometric" and args.metrics == "analytic":
        raise SystemExit("--metrics analytic needs an analytic mesh (the geometric stretch has no analytic metric)")
    if args.mesh == "analytic-revised":
        args.k2_mode = "revised"
    if args.min_metric is not None and args.min_metric <= 0.0:
        args.min_metric = None
    return args


def main(argv: list[str] | None = None) -> dict:
    result = run(parse_args(argv))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    main()
