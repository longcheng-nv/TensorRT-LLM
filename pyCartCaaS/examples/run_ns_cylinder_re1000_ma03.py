"""Viscous N-S flow over a stationary cylinder: Ma = 0.3, Re = 1000.

Strict Core2D path (``ns_flag=1`` viscous branch + no-slip IB) on an
asymmetric stretched Cartesian mesh sized from a near-wall resolution
requirement of y+ ~ 1:

* At Re_D = 1000 the cylinder boundary layer is still laminar (transition to a
  turbulent boundary layer happens near the drag crisis, Re ~ 2e5); what is
  transitional at Re = 1000 is the separated shear layer / wake — an
  intrinsically 3D process, so this 2D run is a 2D-DNS benchmark, not a
  turbulence simulation. Both resolution arguments nevertheless land on the
  same spacing: peak laminar skin friction Cf*sqrt(Re) ~ 6.5 gives
  u_tau ~ 0.32 U and y+ = 1 at y ~ 0.003 D, and resolving the laminar
  boundary layer delta ~ D/sqrt(Re) ~ 0.032 D with ~10 points also gives
  dx = 0.003 D (333 cells across D = 1).
* Domain ``[-6, 10] x [-10, 10]`` (plus 24 PML cells at the edge spacing).
* Uniform block ``[-1, 2] x [-2.001, 2.001]`` at ``dx = 0.003`` (4/0.003 is not
  an integer, so the y block uses 1334 cells to keep y = 0 on a node);
  geometric stretching with ratio 1.008 outside the block. The uniform block
  starts at x = -1, upstream of the cylinder leading edge (x = -0.5), so the
  front stagnation boundary layer and the IB delta-kernel support stay
  inside the uniform region.
* ``CFL = 0.5``, LDDRK 5/6 alternation, filter every 2 steps with sigma
  0.5 -> 0.3 ramp (T0=2).
* Smooth potential-flow start + three alternating-sign near-wake v-blob seeds
  at ``t = 30, 30 + T/2, 30 + T`` (St ~ 0.21 at Re = 1000).
* Default numerical options: sub-stage coupled IB forcing, no IB heat source,
  inviscid PML frame, metric-consistent (Q/J) filter, no interior solid
  damping, outflow sponge from x = 8 (relaxation towards the free stream ahead
  of the outflow PML).

Grid: 1772 x 2161 = 3.83M cells (physical 1724 x 2113 + 24 PML cells per side),
1047 IB surface points, dt = 1.154e-3, 130k steps for the default T = 150
(~7 shedding periods after seeding). With ``--total-time 420`` (364k steps) the
statistics over t in [180, 420] are St 0.234, mean C_D 1.584 and C_L amplitude
1.498. The recommended configuration is ``--total-time 700 --x-max 30
--no-sponge`` (a longer, sponge-free outflow).

Options:
* ``--resume`` continues from ``checkpoint.npz``; the interior-damping setting
  must match the checkpoint (a checkpoint whose setting cannot be determined
  needs an explicit ``--damping`` or ``--no-damping``).
* ``--no-seed`` disables the wake seeds; ``--no-sponge`` the outflow sponge,
  whose profile ``--sponge-start`` / ``--sponge-strength`` / ``--sponge-power``
  adjust.
* single-factor switches: ``--heated-wall`` (Dirichlet wall temperature
  T_w = 1.1 T_inf), ``--no-coupled`` (once-per-step IB forcing), ``--damping``
  (interior solid damping), ``--no-visc-pml-mask`` (viscous fluxes also inside
  the PML), ``--jq-filter`` (filter J*Q instead of Q/J) and ``--old-mesh`` (the
  axis of :func:`build_axis_old`, with a one-cell 1.34/0.76 spacing jump at
  y = +2); ``--no-damping`` states the default explicitly.
* case and resolution: ``--re``, ``--mach``, ``--dx``, ``--cfl``,
  ``--filter-interval``, ``--x-min``, ``--x-max``, ``--y-max``,
  ``--total-time``; Re = 150 with ``--mach 0.2 --dx 0.01`` is the Inoue &
  Hatakeyama (2002) aeolian-tone configuration.
* execution: ``--backend``, ``--device``, ``--stage-kernel``,
  ``--no-cuda-graphs``, ``--steps`` (smoke tests), ``--checkpoint-every``,
  ``--output``.

Outputs (default ``output/ns_cylinder_re1000_ma03/``):
* ``fields/{p,u,v}_step_*.npy``   physical-region fields, ::2 downsampled, f32
* ``fields/frame_times.npz``      (frame_index, iteration, time) of every
                                  captured frame (the final
                                  ``step == total_steps`` frame may be off the
                                  ``save_every`` grid, so k*save_every*dt is
                                  not the frame time after a resume)
* ``mesh_axes.npz``               full + downsampled physical node coordinates
* ``history.npz``                 per-step cl/cd/time (+ IB / damping parts and
                                  the run's numerical switches)
* ``diagnostics.npy``             per-frame diagnostics dicts (rewritten at
                                  every checkpoint and reloaded on --resume)
* ``checkpoint.npz``              latest restart state

Run:
    python examples/run_ns_cylinder_re1000_ma03.py --backend torch --device cuda
"""

from __future__ import annotations

import argparse
import os
import sys
import time as walltime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output" / ".matplotlib"))

from pycartcaas.core2d import CaseConfig2D, Solver2D
from pycartcaas.core2d.mesh import Mesh2D, build_block_stretched_axis, transform_coordinate_2d
from pycartcaas.core2d.initial_fields import potential_flow_start, seed_wake_blob
from pycartcaas.core2d.fluxes import update_conservative_variables

OUTPUT_DIR = ROOT / "output" / "ns_cylinder_re1000_ma03"

DX = 0.003
RATIO = 1.008
NPML = 24
MACH = 0.3
REYNOLDS = 1000.0
CFL = 0.5
TOTAL_TIME = 150.0
FRAME_DT = 0.5
DOWNSAMPLE = 2
# Expected shedding period T = D / (St * U) with St ~ 0.21 at Re=1000, U = Ma.
SHED_PERIOD = 1.0 / (0.21 * MACH)
SEED_TIMES_SIGNS = ((30.0, +1.0), (30.0 + SHED_PERIOD / 2.0, -1.0), (30.0 + SHED_PERIOD, +1.0))
SEED_AMPLITUDE = 0.02
SEED_CENTER = (0.8, 0.0)
SEED_WIDTH = 0.3

# Default numerical options (CLI-switchable): sub-stage coupled IB forcing
# (coupled_flag=1), no IB heat source (ib_heat_flag=0; --heated-wall gives a
# 10%-heated isothermal wall), inviscid PML frame (viscous_pml_mask),
# metric-consistent filter. Interior solid damping is off by default, as in
# the thesis, which leaves the fictitious fluid inside the body to the
# governing equations (the N-S interior velocity stays near zero);
# --damping switches it on.
COUPLED_FLAG = 1
SOLID_DAMPING_FLAG = 0
IB_HEAT_FLAG = 0
VISCOUS_PML_MASK = True
FILTER_METRIC_CONSISTENT = True
STAGE_KERNEL = "auto"
# Outflow sponge: 2D Re=1000 wake vortices reach the outflow PML nearly
# undecayed, and an occasional strong one drives local backflow (u ~ -0.36) at
# the physical/PML interface, where the freestream-referenced Hu/Li PML goes
# unstable. Relax primitives toward freestream over the last ~2D before the PML
# with a cubic ramp. The sponge starts 8 diameters downstream of the cylinder; it
# shifts the mean forces by about 1-2 % (an extended domain without sponge avoids that).
SPONGE_START_X = 8.0
SPONGE_STRENGTH = 2.0  # peak relaxation rate lambda (1/time unit)
SPONGE_POWER = 3.0     # ramp exponent: w ~ ((x - start)/(edge - start))**power
SPONGE_EVERY = 10      # steps between applications


def build_axis(uni_lo: float, uni_hi: float, dom_lo: float, dom_hi: float,
               dx: float, ratio: float, npml: int) -> np.ndarray:
    """Uniform block + geometric stretch + constant-spacing PML extension.

    Delegates to ``mesh.build_block_stretched_axis``, which starts the stretch
    from the last generated node of the block and asserts the continuity of
    consecutive spacing ratios. Restarting the stretch from the nominal block
    edge after rounding the block cell count instead (:func:`build_axis_old`)
    leaves a one-cell 34%/-24% spacing dislocation at y=+2 in the Re=1000 mesh
    (and a dx/3 asymmetry about y=0).
    """

    x, _info = build_block_stretched_axis(uni_lo, uni_hi, dom_lo, dom_hi, dx, ratio, npml)
    return x


def build_axis_old(uni_lo: float, uni_hi: float, dom_lo: float, dom_hi: float,
                   dx: float, ratio: float, npml: int) -> np.ndarray:
    """Dislocated axis used ONLY by the ablation option ``--old-mesh``: the
    block cell count is rounded (4/0.003 -> 1333 cells, last node y=1.999) but
    the geometric stretch restarts from the nominal block edge (y=2.0), which
    leaves a one-cell 1.34/0.76 spacing dislocation at y=+2 and a dx/3
    asymmetry about y=0."""

    uni_n = round((uni_hi - uni_lo) / dx)
    nodes = uni_lo + dx * np.arange(uni_n + 1)
    left = []
    pos, d = uni_lo, dx
    while pos > dom_lo:
        d *= ratio
        pos -= d
        left.append(pos)
    right = []
    pos, d = uni_hi, dx
    while pos < dom_hi:
        d *= ratio
        pos += d
        right.append(pos)
    x = np.concatenate([np.array(left[::-1]), nodes, np.array(right)])
    return np.concatenate([
        x[0] - (x[1] - x[0]) * np.arange(npml, 0, -1),
        x,
        x[-1] + (x[-1] - x[-2]) * np.arange(1, npml + 1),
    ])


def build_case(backend: str, device: str, total_time: float,
               use_cuda_graphs: bool, old_mesh: bool = False,
               x_max: float = 10.0, dx: float = DX, y_max: float = 10.0,
               cfl: float = CFL, mach: float = MACH, reynolds: float = REYNOLDS,
               x_min: float = -6.0, filter_interval: int = 2) -> tuple[CaseConfig2D, Mesh2D, np.ndarray, np.ndarray]:
    if old_mesh:
        # ablation only: the dislocated mesh of build_axis_old on the default domain
        x = build_axis_old(-1.0, 2.0, -6.0, 10.0, DX, RATIO, NPML)
        y = build_axis_old(-2.0, 2.0, -10.0, 10.0, DX, RATIO, NPML)
    else:
        # x_max > 10 extends the outflow side with the same 1.008 geometric
        # stretch (the sponge's vortex-annihilation noise is the dominant
        # secondary shedding-tone source with x_max=10; a longer, sponge-free
        # outflow lets the coarsening mesh + filter dissipate the 2D wake
        # vortices silently before the PML).
        x = build_axis(-1.0, 2.0, x_min, x_max, dx, RATIO, NPML)
        # y block: an EVEN number of cells spanning ~[-2, 2] so that the block is
        # symmetric about y=0 with y=0 on a node (dx=0.003: 1334 cells, i.e.
        # [-2.001, 2.001]; dx=0.004: 1000 cells, [-2, 2]). Rounding 4/0.003 to
        # 1333 cells would put the body centre 1/3 cell off a node.
        n_y = int(round(4.0 / dx))
        if n_y % 2:
            n_y += 1
        half = 0.5 * n_y * dx
        y = build_axis(-half, half, -y_max, y_max, dx, RATIO, NPML)
    jacobian, xi_x, eta_y = transform_coordinate_2d(x, y, dx)
    mesh = Mesh2D(
        x=x, y=y,
        delta_x=np.gradient(x), delta_y=np.gradient(y),
        jacobian=jacobian, xi_x=xi_x, eta_y=eta_y,
    )
    nx, ny = x.size, y.size
    cylinder_points = round(2.0 * np.pi * 0.5 / dx)  # boundary spacing ds ~ dx
    config = CaseConfig2D(
        nx=nx,
        ny=ny,
        npml=NPML,
        delta_override=dx,
        mesh_mode="uniform",
        cfl=cfl,
        mach=mach,
        gamma=1.4,
        ns_flag=1,
        reynolds=reynolds,
        total_steps=int(round(total_time / (cfl * dx / (1.0 + mach)))),
        save_every=max(1, int(round(FRAME_DT / (cfl * dx / (1.0 + mach))))),
        cylinder_radius=0.5,
        cylinder_points=cylinder_points,
        source_flag=0,
        perturbation_flag=0,
        body_moving_flag=0,
        coupled_flag=COUPLED_FLAG,
        solid_damping_flag=SOLID_DAMPING_FLAG,
        ib_heat_flag=IB_HEAT_FLAG,
        viscous_pml_mask=VISCOUS_PML_MASK,
        filter_metric_consistent=FILTER_METRIC_CONSISTENT,
        stage_kernel=STAGE_KERNEL,
        filter_enabled=True,
        filter_interval=filter_interval,
        filter_stencil_flag=2,
        filter_sigma=0.5,
        filter_start_time=2.0,
        sigma0=20.0,
        total_time=total_time,
        backend=backend,
        device=device,
        use_cuda_graphs=use_cuda_graphs,
        gif_fps=15,
    )
    return config, mesh, x, y


def initialize_potential_flow(solver: Solver2D, x_host: np.ndarray, y_host: np.ndarray) -> None:
    """Smooth start (compressible potential-flow formulas) with the isentropic
    pressure p = p_inlet*rho**gamma; see ``core2d.initial_fields``."""

    potential_flow_start(solver)


def seed_wake(solver: Solver2D, x_host: np.ndarray, y_host: np.ndarray, sign: float) -> None:
    """Alternating v-velocity Gaussian blob in the near wake (shedding trigger)."""

    seed_wake_blob(solver, centre=SEED_CENTER, width=SEED_WIDTH, amplitude=SEED_AMPLITUDE, sign=sign)


def build_sponge(solver: Solver2D, x_host: np.ndarray):
    """Per-application relaxation weights over the outflow sponge columns.

    Cubic ramp from SPONGE_START_X to the physical outflow edge, held at full
    strength across the downstream PML band (damping Q toward the freestream
    the PML is linearized about only helps it). Returns (weights, i0) with
    weights shaped (ncols,) for broadcast over rows, or None if disabled.
    """

    cfg = solver.config
    x_edge = x_host[cfg.nx - cfg.npml - 1]
    ramp = np.clip((x_host - SPONGE_START_X) / (x_edge - SPONGE_START_X), 0.0, 1.0) ** SPONGE_POWER
    i0 = int(np.argmax(ramp > 0.0))
    if ramp[i0] == 0.0:
        return None
    w = SPONGE_STRENGTH * ramp[i0:] * SPONGE_EVERY * cfg.dt
    return solver.state.backend.asarray(w), i0


def apply_sponge(solver: Solver2D, sponge) -> None:
    w, i0 = sponge
    state = solver.state
    cfg = solver.config
    state.u[:, i0:] -= w * (state.u[:, i0:] - cfg.mach)
    state.v[:, i0:] -= w * state.v[:, i0:]
    state.rho[:, i0:] -= w * (state.rho[:, i0:] - 1.0)
    state.p[:, i0:] -= w * (state.p[:, i0:] - cfg.p_inlet)
    update_conservative_variables(state)


def check_resume_damping(solver: Solver2D, checkpoint_path: Path, flag: int, *, explicit: bool) -> None:
    """Refuse to continue a checkpoint with the other interior-damping setting.

    ``solver.load_state`` records the setting the checkpoint was written with
    (``loaded_solid_damping_flag``: the stored key, or inferred from the
    damping-sink rows of the force history when the key is absent); continuing
    a damped run undamped (or vice versa) would switch the physics and the
    cl/cd convention at the resume point. Checkpoints with neither the key nor
    sink rows (2-row histories) cannot be verified
    (``loaded_solid_damping_verifiable`` False): they are accepted only when
    the setting is stated explicitly on the command line (``--damping`` or
    ``--no-damping``).
    """

    loaded = getattr(solver, "loaded_solid_damping_flag", None)
    if loaded is not None and loaded != flag:
        raise SystemExit(
            f"{checkpoint_path} was written with solid_damping_flag={loaded} but this run has {flag} "
            "(default 0; a checkpoint written with the interior damping needs --damping): continuing would "
            "switch the physics and the cl/cd convention at the resume point")
    if loaded is None and not getattr(solver, "loaded_solid_damping_verifiable", True) and not explicit:
        raise SystemExit(
            f"{checkpoint_path} has no solid_damping_flag key and no sink rows, so its "
            "interior-damping setting cannot be verified: state it explicitly with --damping or "
            "--no-damping to resume it")


def write_history(output_dir: Path, solver: Solver2D, dt: float) -> None:
    hist = solver.force_history()
    n = hist["cl"].size
    # cl/cd include the interior-damping momentum sink (config.force_includes_damping;
    # zero without damping); the IB-only and sink parts are stored as well.
    np.savez(output_dir / "history.npz",
             t=dt * (1.0 + np.arange(n)), cl=hist["cl"], cd=hist["cd"], dt=dt,
             cl_ib=hist["cl_ib"], cd_ib=hist["cd_ib"], cl_damp=hist["cl_damp"], cd_damp=hist["cd_damp"],
             # the numerical switches the run was made with
             solid_damping_flag=int(solver.config.solid_damping_flag), coupled_flag=int(solver.config.coupled_flag),
             ib_heat_flag=int(solver.config.ib_heat_flag), viscous_pml_mask=int(bool(solver.config.viscous_pml_mask)),
             filter_metric_consistent=int(bool(solver.config.filter_metric_consistent)))


def write_diagnostics(output_dir: Path, diagnostics: list[dict]) -> None:
    """Atomic ``diagnostics.npy`` write (object array of per-frame dicts)."""

    path = output_dir / "diagnostics.npy"
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, np.array(diagnostics, dtype=object))
    tmp.replace(path)


def load_diagnostics(output_dir: Path, iteration: int) -> list[dict]:
    """Per-frame diagnostics of the earlier launch(es) up to the checkpoint step.

    ``diagnostics.npy`` is rewritten at every checkpoint, so a ``--resume``
    reloads the records of the earlier segments and the file stays complete
    across resumes. Records past the checkpoint step belong to the segment that is
    being re-run (an earlier launch may have gone on for up to a checkpoint
    interval) and are dropped, so the file stays strictly increasing in
    ``iteration``.
    """

    path = output_dir / "diagnostics.npy"
    if not path.exists():
        return []
    records = list(np.load(path, allow_pickle=True))
    return [r for r in records if int(round(float(r["iteration"]))) <= iteration]


def load_frame_times(sidecar_dir: Path, frame_index: int) -> dict[str, list]:
    """Rows of the ``frame_times.npz`` sidecar for frames below ``frame_index``.

    A frame is captured on ``step % save_every == 0`` OR
    ``step == total_steps``, so when ``total_steps`` is not a multiple of
    ``save_every`` the final frame is off the frame grid, and after a
    ``--resume`` with a larger ``--total-time`` frame ``k`` no longer sits at
    ``k*save_every*dt`` (dx=0.003, t=420: 364000 % 433 != 0, so every frame
    after a resume at t=420 is shifted by one frame index; a run made in
    one launch to t=700 has only its final frame 1402, at iteration 606667,
    off the grid). The sidecar
    records (frame_index, iteration, time) for every captured frame and is
    rewritten at every frame save; on resume the rows of frames that will be
    re-captured (index >= ``frame_index``) are dropped. A run resumed from a
    launch without a sidecar carries rows from the resume on only. The frame
    numbering itself is not affected.
    """

    path = sidecar_dir / "frame_times.npz"
    rows: dict[str, list] = {"frame_index": [], "iteration": [], "time": []}
    if path.exists():
        with np.load(path) as d:
            keep = d["frame_index"] < frame_index
            for key in rows:
                rows[key] = d[key][keep].tolist()
    return rows


def write_frame_times(sidecar_dir: Path, rows: dict[str, list], dt: float) -> None:
    path = sidecar_dir / "frame_times.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,
             frame_index=np.asarray(rows["frame_index"], dtype=np.int64),
             iteration=np.asarray(rows["iteration"], dtype=np.int64),
             time=np.asarray(rows["time"], dtype=np.float64),
             dt=dt)
    tmp.replace(path)


def run(args: argparse.Namespace) -> dict:
    global SPONGE_START_X, SPONGE_STRENGTH, SPONGE_POWER
    if getattr(args, "sponge_start", None) is not None:
        SPONGE_START_X = args.sponge_start
    if getattr(args, "sponge_strength", None) is not None:
        SPONGE_STRENGTH = args.sponge_strength
    if getattr(args, "sponge_power", None) is not None:
        SPONGE_POWER = args.sponge_power
    output_dir = Path(args.output)
    frames_dir = output_dir / "fields"
    checkpoint_path = output_dir / "checkpoint.npz"
    resume = args.resume and checkpoint_path.exists()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(exist_ok=True)
    if not resume:
        for old in frames_dir.glob("*.npy"):
            old.unlink()

    config, mesh, x_host, y_host = build_case(
        args.backend, args.device, args.total_time, not args.no_cuda_graphs,
        old_mesh=args.old_mesh, x_max=args.x_max, dx=args.dx, y_max=args.y_max, cfl=args.cfl,
        mach=args.mach, reynolds=args.re, x_min=args.x_min, filter_interval=args.filter_interval,
    )
    solver = Solver2D.initialize(config, mesh=mesh)
    py, px = config.physical_slice
    ds = DOWNSAMPLE
    np.savez(output_dir / "mesh_axes.npz",
             x=x_host[px], y=y_host[py],
             x_ds=x_host[px][::ds], y_ds=y_host[py][::ds])

    dt = config.dt
    total_steps = config.total_steps if args.steps is None else args.steps
    save_every = config.save_every
    # seed times follow the expected shedding period of the actual Mach number
    shed_period = 1.0 / (0.21 * config.mach)
    seed_times_signs = ((30.0, +1.0), (30.0 + shed_period / 2.0, -1.0), (30.0 + shed_period, +1.0))
    seed_steps = (
        {} if args.no_seed else {int(round(t / dt)): sign for t, sign in seed_times_signs}
    )

    diagnostics: list[dict] = []
    frame_index = 0
    frame_times: dict[str, list] = {"frame_index": [], "iteration": [], "time": []}

    if resume:
        extras = solver.load_state(checkpoint_path)
        # never continue a checkpoint with the other interior-damping setting
        check_resume_damping(solver, checkpoint_path, SOLID_DAMPING_FLAG,
                             explicit=bool(getattr(args, "damping", False) or getattr(args, "no_damping", False)))
        frame_index = int(extras["frame_index"])
        diagnostics = load_diagnostics(output_dir, solver.iteration)
        frame_times = load_frame_times(frames_dir, frame_index)
        print(f"Resumed from checkpoint: step {solver.iteration}, t={solver.time:.3f}", flush=True)
        print(f"  reloaded {len(diagnostics)} diagnostics records (iteration <= {solver.iteration}) "
              f"and {len(frame_times['frame_index'])} frame_times rows (frame_index < {frame_index})",
              flush=True)
    else:
        initialize_potential_flow(solver, x_host, y_host)

    b = solver.state.backend

    def capture() -> None:
        nonlocal frame_index
        s = solver.state
        for name, field in (("p", s.p), ("u", s.u), ("v", s.v)):
            arr = b.to_numpy(field)[py, px][::ds, ::ds].astype(np.float32)
            np.save(frames_dir / f"{name}_step_{frame_index:05d}.npy", arr)
        frame_times["frame_index"].append(frame_index)
        frame_times["iteration"].append(int(solver.iteration))
        frame_times["time"].append(float(solver.time))
        write_frame_times(frames_dir, frame_times, dt)
        frame_index += 1

    if not resume:
        capture()

    print(
        f"N-S cylinder Re={config.reynolds:g} Ma={config.mach}: grid {config.nx}x{config.ny} "
        f"(physical {config.nx - 2 * NPML}x{config.ny - 2 * NPML}), dx_min={config.delta}, "
        f"dt={dt:.6f}, steps={total_steps}, save_every={save_every}, "
        f"backend={config.backend}/{config.device}, cuda_graphs={config.use_cuda_graphs}, "
        f"stage_kernel={config.stage_kernel}, IB points={config.cylinder_points}, "
        f"coupled={config.coupled_flag}, damping={config.solid_damping_flag}, heat={config.ib_heat_flag}, "
        f"metric_filter={config.filter_metric_consistent}",
        flush=True,
    )

    interval_t0 = walltime.time()
    start_step = solver.iteration
    sponge = None if args.no_sponge else build_sponge(solver, x_host)

    for step in range(start_step + 1, total_steps + 1):
        if step in seed_steps:
            seed_wake(solver, x_host, y_host, seed_steps[step])
            print(f"  seeded wake (sign {seed_steps[step]:+.0f}) at step {step}, t={solver.time:.3f}", flush=True)
        solver.step()
        if sponge is not None and step % SPONGE_EVERY == 0:
            apply_sponge(solver, sponge)
        if step % save_every == 0 or step == total_steps:
            capture()
            diag = solver.diagnostics()
            diagnostics.append(diag)
            elapsed = walltime.time() - interval_t0
            interval_t0 = walltime.time()
            print(
                f"  step {step:6d}/{total_steps}  t={solver.time:8.3f}  "
                f"p=[{diag['p_min']:.4f},{diag['p_max']:.4f}]  cd={diag['cd']:+.4f}  "
                f"cl={diag['cl']:+.5f}  cd_damp={diag['cd_damp']:+.4f}  nan={int(diag['has_nan'])}  "
                f"({elapsed / save_every * 1000.0:.0f} ms/step)",
                flush=True,
            )
            if diag["has_nan"]:
                print("  !! NaN detected, stopping early", flush=True)
                break
        if step % args.checkpoint_every == 0 or step == total_steps:
            solver.save_state(checkpoint_path, extra={"frame_index": frame_index})
            write_history(output_dir, solver, dt)
            # same cadence as the checkpoint, so a kill loses at
            # most one checkpoint interval of per-frame diagnostics.
            write_diagnostics(output_dir, diagnostics)

    write_history(output_dir, solver, dt)
    write_diagnostics(output_dir, diagnostics)
    print(f"Done: {frame_index} frames, final t={solver.time:.3f} -> {output_dir}", flush=True)
    return {"frames": frame_index, "final_time": solver.time, "output_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="torch", choices=["numpy", "torch"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=None, help="override total steps (smoke tests)")
    parser.add_argument("--total-time", type=float, default=TOTAL_TIME)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint.npz if present")
    parser.add_argument("--checkpoint-every", type=int, default=10000)
    parser.add_argument("--no-seed", action="store_true",
                        help="disable the three alternating near-wake v-blob seeds")
    parser.add_argument("--no-sponge", action="store_true",
                        help="disable the outflow sponge (see SPONGE_* constants)")
    parser.add_argument("--sponge-start", type=float, default=None, help="override SPONGE_START_X (default 8.0)")
    parser.add_argument("--sponge-strength", type=float, default=None, help="override SPONGE_STRENGTH (default 2.0)")
    parser.add_argument("--sponge-power", type=float, default=None, help="override SPONGE_POWER (default 3)")
    parser.add_argument("--no-cuda-graphs", action="store_true",
                        help="disable whole-step CUDA graph capture")
    parser.add_argument("--heated-wall", action="store_true",
                        help="IB Dirichlet wall temperature T_w = 1.1 T_inf (ib_heat_flag=1)")
    parser.add_argument("--no-coupled", action="store_true", help="once-per-step IB forcing (coupled_flag=0)")
    parser.add_argument("--damping", action="store_true",
                        help="interior solid damping (sigma 20, ramp from 3 cells inside the surface; off by default, "
                             "as in the thesis)")
    parser.add_argument("--no-damping", action="store_true",
                        help="keep the default explicitly: no interior damping")
    parser.add_argument("--no-visc-pml-mask", action="store_true", help="viscous fluxes also inside the PML")
    parser.add_argument("--jq-filter", action="store_true", help="filter J*Q instead of Q/J (filter_metric_consistent=False)")
    parser.add_argument("--old-mesh", action="store_true",
                        help="ablation only: an axis with a one-cell 1.34/0.76 spacing dislocation at y=+2")
    parser.add_argument("--dx", type=float, default=DX, help="uniform-block spacing (default 0.003 = 333/D; 0.004 / 0.0025 for the resolution study)")
    parser.add_argument("--y-max", type=float, default=10.0, help="lateral domain extent (default 10; 20 for a full-wavelength far field)")
    parser.add_argument("--cfl", type=float, default=CFL, help="CFL number (default 0.5; 0.25 for the time-step check)")
    parser.add_argument("--mach", type=float, default=MACH, help="free-stream Mach number (default 0.3; 0.2 for the Mach-scaling check)")
    parser.add_argument("--re", type=float, default=REYNOLDS,
                        help="Reynolds number (default 1000; 150 with --mach 0.2 --dx 0.01 reproduces the "
                             "Inoue & Hatakeyama (2002) aeolian-tone benchmark configuration)")
    parser.add_argument("--filter-interval", type=int, default=2,
                        help="steps between filter applications (default 2; use 4 with --cfl 0.25 to keep the filtering "
                             "per unit time equal to the default run)")
    parser.add_argument("--x-min", type=float, default=-6.0,
                        help="inflow-side domain extent (default -6; e.g. -40 for a full-circle far field)")
    parser.add_argument("--x-max", type=float, default=10.0,
                        help="outflow-side domain extent (default 10; e.g. 30 for a sponge-free, "
                             "acoustically clean outflow with the same 1.008 stretch)")
    parser.add_argument("--stage-kernel", default="auto", choices=["auto", "reference", "triton", "cute_dsl"])
    args = parser.parse_args()
    global COUPLED_FLAG, SOLID_DAMPING_FLAG, IB_HEAT_FLAG, VISCOUS_PML_MASK, FILTER_METRIC_CONSISTENT, STAGE_KERNEL
    STAGE_KERNEL = args.stage_kernel
    COUPLED_FLAG = 0 if args.no_coupled else 1
    if args.damping and args.no_damping:
        raise SystemExit("--damping and --no-damping are mutually exclusive")
    SOLID_DAMPING_FLAG = 1 if args.damping else 0
    IB_HEAT_FLAG = 1 if args.heated_wall else 0
    VISCOUS_PML_MASK = not args.no_visc_pml_mask
    FILTER_METRIC_CONSISTENT = not args.jq_filter
    print(run(args), flush=True)


if __name__ == "__main__":
    main()
