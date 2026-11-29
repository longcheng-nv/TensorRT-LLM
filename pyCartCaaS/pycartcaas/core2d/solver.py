"""Strict single-rank 2D solver driver (``Solver2D``)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .body_moving import BodyMovingState, apply_body_moving, initialize_body_motion
from .config import CaseConfig2D
from .filter import maybe_filter_after_step
from .ib import IBData, build_cylinder_ib, forcing_solver, refresh_ib_operators
from .lddrk import evaluate_stage_sources, lddrk_step_2d, lddrk_stage_count
from .fluxes import update_conservative_variables, update_primitive_variables
from .solid_damping import ensure_solid_damping, solid_damping_force
from .state import State2D
from .timing import phase
from .viscous import viscosity_stress_term

# Device-side force-history chunk size. Each full chunk is drained to a host
# numpy array (one sync per _HIST_CHUNK steps — negligible); 4 fp64 rows
# (cl, cd, cl_damp, cd_damp).
_HIST_CHUNK = 16384

_CHECKPOINT_VERSION = 1
# Solver-internal checkpoint keys; everything else in the npz is caller extra.
_CHECKPOINT_FIELDS = ("u", "v", "w", "p", "rho")


@dataclass
class Solver2D:
    config: CaseConfig2D
    state: State2D
    ib: IBData | None
    body_motion: BodyMovingState
    time: float = 0.0
    iteration: int = 0
    # After the first step these hold backend scalars (the forcing solver
    # does not read the force sums back per step); convert with
    # float(...) — as diagnostics() does — only at output/diagnostic time.
    cl: float = 0.0
    cd: float = 0.0
    # Force accounting: ``cl``/``cd`` = Lagrangian IB force
    # (``cl_ib``/``cd_ib``) + interior-damping momentum sink
    # (``cl_damp``/``cd_damp``) when ``config.force_includes_damping``; the
    # parts are kept separately (same backend-scalar semantics as cl/cd).
    cl_ib: float = 0.0
    cd_ib: float = 0.0
    cl_damp: float = 0.0
    cd_damp: float = 0.0
    # Lazily built CUDA-graph stepper (torch+cuda + use_cuda_graphs
    # only); ``False`` marks "checked, not eligible" so the eager path pays
    # no per-step probe cost.
    graph_stepper: Any = field(default=None, repr=False)
    # Solver-owned per-step force history. ``_hist_buf`` is a (4, C)
    # backend buffer (rows cl, cd, cl_damp, cd_damp) written in place each
    # step WITHOUT a host readback (the graphed path binds cl/cd to
    # persistent 0-d device buffers, so lazily collecting the handles would
    # record one constant); full chunks are drained to host numpy arrays.
    _hist_buf: Any = field(default=None, repr=False)
    _hist_count: int = field(default=0, repr=False)
    _hist_chunks: list = field(default_factory=list, repr=False)
    # Provenance of the force history restored by ``load_state``.
    # ``loaded_legacy_force_history`` is True when the checkpoint carried a
    # 2-row (cl, cd = IB-only) history that was zero-padded to 4 rows;
    # ``loaded_force_includes_damping`` is the ``config.force_includes_damping``
    # the checkpoint was written with (None when the checkpoint has no such
    # key). ``load_state`` warns when either differs from this solver's convention,
    # because ``force_history()`` (and ``history.npz`` written from it) would
    # otherwise mix IB-only and IB+sink columns at the resume point silently.
    loaded_legacy_force_history: bool = field(default=False, repr=False)
    loaded_force_includes_damping: bool | None = field(default=None, repr=False)
    # The ``solid_damping_flag`` the checkpoint was written with (the stored
    # key; inferred from the sink rows of a 4-row history without the key:
    # non-zero -> 1, exactly zero -> 0) and whether it could be determined at
    # all (False for 2-row / empty histories without the key - state the
    # setting explicitly when resuming those; ``load_state`` warns in both the
    # mismatch and the unverifiable case).
    loaded_solid_damping_flag: int | None = field(default=None, repr=False)
    loaded_solid_damping_verifiable: bool = field(default=True, repr=False)

    @classmethod
    def initialize(
        cls,
        config: CaseConfig2D = CaseConfig2D(),
        *,
        mesh=None,
    ) -> "Solver2D":
        state = State2D.allocate(config, mesh=mesh)
        _apply_initial_pressure_source(state)
        update_conservative_variables(state)
        # ib_flag=0 runs without any immersed body (pure mesh/PML/filter
        # numerics); every IB hook below is skipped in that case.
        ib = build_cylinder_ib(config, state) if config.ib_flag == 1 else None
        body_motion = initialize_body_motion(ib) if ib is not None else None
        # Interior (solid) damping field for closed bodies (opt-in).
        if ib is not None:
            ensure_solid_damping(state, ib)
        return cls(config=config, state=state, ib=ib, body_motion=body_motion)

    def step(self) -> None:
        if self.graph_stepper is None:
            from .cuda_graph import CudaGraphStepper, cuda_graphs_supported

            self.graph_stepper = CudaGraphStepper(self) if cuda_graphs_supported(self) else False
        if self.graph_stepper:
            self.graph_stepper.step()
        else:
            self.step_eager()
        self._record_force()

    def step_eager(self) -> None:
        # The body motion is evaluated at the END of the step being computed
        # (t + dt).
        step_end_time = self.time + self.config.dt
        if self.ib is not None:
            inertial_x, inertial_y = apply_body_moving(
                self.ib,
                self.body_motion,
                self.config,
                time=step_end_time,
                dt=self.config.dt,
                cl=self.cl,
                cd=self.cd,
            )
        else:
            inertial_x, inertial_y = 0.0, 0.0
        if self.config.body_moving_flag != 0 and step_end_time >= self.config.body_start_time:
            # The effect windows and the effect matrix are rebuilt every step:
            # for a moved body they must follow the current points, not the
            # initial geometry.
            refresh_ib_operators(self.ib, self.state)
            ensure_solid_damping(self.state, self.ib)
        _apply_periodic_source(self.state, self.time)
        # Per-step order: Q, F, G from the primitives -> sources (PML source,
        # solid damping, VSAD) -> [ns_flag=1] viscous fluxes. The sources are
        # evaluated from the inviscid fluxes.
        with phase("fluxes"):
            update_conservative_variables(self.state)
        with phase("pml_source"):
            evaluate_stage_sources(self.state)
        with phase("viscous"):
            viscosity_stress_term(self.state)
        with phase("lddrk"):
            cl_acc, cd_acc = lddrk_step_2d(
                self.state,
                self.time,
                stages=lddrk_stage_count(self.config, self.iteration),
                ib=self.ib if self.config.coupled_flag == 1 else None,
            )
        with phase("fluxes"):
            update_primitive_variables(self.state)
        with phase("ib_forcing"):
            if self.ib is not None:
                cl_fluid, cd_fluid = forcing_solver(self.ib, self.state)
            else:
                cl_fluid, cd_fluid = 0.0, 0.0
        # cl/cd accumulate the force of every forcing call of the step
        # (in-stage calls with coupled_flag=1 plus the post-step call) and are
        # normalized as cl = -sum(F_y)*2/Ma^2 + inertial_y (cd likewise with
        # F_x and inertial_x). The force on the body is minus the force spread
        # into the fluid, scaled by the dynamic pressure 0.5*rho_inlet*U^2*D =
        # Ma^2/2 (rho_inlet=1, D=1, U=Ma in sound-speed units). At Ma=0 the
        # coefficient is undefined; keep the sign-flipped raw force so the
        # scattering diagnostics stay finite.
        if self.config.mach > 0.0:
            scale = 2.0 / (self.config.mach * self.config.mach)
        else:
            scale = 1.0
        self.cl_ib = -(cl_acc + cl_fluid) * scale + inertial_y
        self.cd_ib = -(cd_acc + cd_fluid) * scale + inertial_x
        # Momentum handed to the body through the interior damping
        # (zero without a body / with the damping off); see solid_damping_force.
        if self.ib is not None:
            fx_damp, fy_damp = solid_damping_force(self.state)
        else:
            fx_damp, fy_damp = 0.0, 0.0
        self.cl_damp = fy_damp * scale
        self.cd_damp = fx_damp * scale
        if self.config.force_includes_damping:
            self.cl = self.cl_ib + self.cl_damp
            self.cd = self.cd_ib + self.cd_damp
        else:
            self.cl = self.cl_ib
            self.cd = self.cd_ib
        self.time += self.config.dt
        self.iteration += 1
        with phase("filter_step"):
            maybe_filter_after_step(self.state, self.iteration, self.time)

    def run(self, steps: int | None = None) -> dict[str, float]:
        nsteps = self.config.total_steps if steps is None else steps
        for _ in range(nsteps):
            self.step()
        return self.diagnostics()

    def diagnostics(self) -> dict[str, float]:
        xp = self.state.backend.xp
        p = self.state.physical_pressure
        has_nan = (
            bool(xp.isnan(p).any())
            or bool(xp.isnan(self.state.u).any())
            or bool(xp.isnan(self.state.v).any())
            or bool(xp.isnan(self.state.rho).any())
        )
        return {
            "time": float(self.time),
            "iteration": float(self.iteration),
            "p_min": float(xp.min(p)),
            "p_max": float(xp.max(p)),
            "pressure_linf": float(xp.max(xp.abs(p - self.config.p_inlet))),
            "mass": float(xp.sum(self.state.rho[self.config.physical_slice])),
            "cl": float(self.cl),
            "cd": float(self.cd),
            "cl_damp": float(self.cl_damp),
            "cd_damp": float(self.cd_damp),
            "has_nan": float(has_nan),
        }

    # -- force history ---------------------------------------------------------

    def _record_force(self) -> None:
        """Append cl/cd to the device-side history without a host readback."""

        if self._hist_buf is None:
            self._hist_buf = self.state.backend.zeros((4, _HIST_CHUNK))
        i = self._hist_count
        self._hist_buf[0, i] = self.cl
        self._hist_buf[1, i] = self.cd
        self._hist_buf[2, i] = self.cl_damp
        self._hist_buf[3, i] = self.cd_damp
        self._hist_count = i + 1
        if self._hist_count == _HIST_CHUNK:
            self._drain_history()

    def _drain_history(self) -> None:
        if self._hist_count:
            chunk = self._hist_buf[:, : self._hist_count]
            self._hist_chunks.append(np.array(self.state.backend.to_numpy(chunk)))
            self._hist_count = 0

    def force_history(self) -> dict[str, np.ndarray]:
        """Per-step cl/cd history since initialization (or the loaded state).

        Entry ``i`` is the state after solver iteration ``i + 1`` (steps run
        through ``step()``; direct ``step_eager()`` calls, e.g. diagnostic
        loops, are not recorded). One device sync per call.
        """

        self._drain_history()
        if self._hist_chunks:
            data = np.concatenate(self._hist_chunks, axis=1)
        else:
            data = np.zeros((4, 0))
        cl, cd, cl_damp, cd_damp = (data[i].copy() for i in range(4))
        if self.config.force_includes_damping:
            cl_ib, cd_ib = cl - cl_damp, cd - cd_damp
        else:
            cl_ib, cd_ib = cl.copy(), cd.copy()
        return {"cl": cl, "cd": cd, "cl_damp": cl_damp, "cd_damp": cd_damp, "cl_ib": cl_ib, "cd_ib": cd_ib}

    # -- checkpoint / restart -------------------------------------------------

    _CHECKPOINT_KEYS = ("checkpoint_version", "time", "iteration", "cl", "cd",
                        "cl_damp", "cd_damp", "cl_ib", "cd_ib", "force_includes_damping",
                        "solid_damping_flag", "au_stack", "force_hist", *_CHECKPOINT_FIELDS)

    def save_state(self, path, extra: dict[str, Any] | None = None) -> None:
        """Write a complete solver checkpoint at a step boundary (atomic npz).

        Payload: primitives ``u/v/w/p/rho``, the 10 PML auxiliaries,
        ``time``/``iteration``/``cl``/``cd`` (+ the ``cl_ib/cd_ib`` and
        ``cl_damp/cd_damp`` parts, the ``force_includes_damping`` convention
        they were written with and the ``solid_damping_flag``), and the force
        history. ``extra`` entries (npz-compatible arrays/scalars) are stored
        verbatim and handed back by ``load_state``; keys must not collide
        with the solver's own.
        """

        b = self.state.backend
        self._drain_history()
        hist = (np.concatenate(self._hist_chunks, axis=1)
                if self._hist_chunks else np.zeros((4, 0)))
        payload: dict[str, Any] = {
            "checkpoint_version": _CHECKPOINT_VERSION,
            "time": self.time,
            "iteration": self.iteration,
            "cl": float(self.cl),
            "cd": float(self.cd),
            "cl_damp": float(self.cl_damp),
            "cd_damp": float(self.cd_damp),
            "cl_ib": float(self.cl_ib),
            "cd_ib": float(self.cd_ib),
            # The convention of cl/cd and of the history rows (optional on
            # load: a checkpoint without it is accepted).
            "force_includes_damping": bool(self.config.force_includes_damping),
            # The interior-damping setting the run was made with (optional on
            # load), so that a resume with the other setting is detected (see
            # load_state).
            "solid_damping_flag": int(self.config.solid_damping_flag),
            "au_stack": b.to_numpy(self.state.au_stack),
            "force_hist": hist,
        }
        for name in _CHECKPOINT_FIELDS:
            payload[name] = b.to_numpy(getattr(self.state, name))
        if extra:
            for key in extra:
                if key in self._CHECKPOINT_KEYS:
                    raise ValueError(f"extra key {key!r} collides with a solver checkpoint key")
            payload.update(extra)
        path = Path(path)
        # The tmp name must end in ".npz" or np.savez appends one of its own
        # and the atomic replace would miss the actual file.
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **payload)
        tmp.replace(path)

    def load_state(self, path) -> dict[str, Any]:
        """Restore a ``save_state`` checkpoint in place; returns the extras.

        Writes into the existing state buffers (``[:]``), so device pointers —
        including any captured CUDA graphs — stay valid. Q/F/G are NOT rebuilt
        here: every step begins with ``update_conservative_variables`` anyway, and
        ``update_fluxes`` writes the primitives back from Q (a non-idempotent
        1-ulp round trip) — rebuilding at load time would apply that round
        trip once more than an uninterrupted run and break bit-exact resume
        (locked by ``tests/test_core2d_restart.py``).
        """

        b = self.state.backend
        with np.load(Path(path), allow_pickle=False) as data:
            if "checkpoint_version" not in data.files:
                raise ValueError(
                    f"{path} is not a Solver2D checkpoint "
                    "(no checkpoint_version entry)"
                )
            version = int(data["checkpoint_version"])
            if version != _CHECKPOINT_VERSION:
                raise ValueError(f"unsupported checkpoint version {version}")
            for name in _CHECKPOINT_FIELDS:
                arr = data[name]
                target = getattr(self.state, name)
                if arr.shape != tuple(target.shape):
                    raise ValueError(
                        f"checkpoint field {name!r} has shape {arr.shape}, "
                        f"solver expects {tuple(target.shape)}"
                    )
                target[:] = b.asarray(arr)
            self.state.au_stack[:] = b.asarray(data["au_stack"])
            self.time = float(data["time"])
            self.iteration = int(data["iteration"])
            self.cl = float(data["cl"])
            self.cd = float(data["cd"])
            # a checkpoint without damping-sink entries has a zero sink
            self.cl_damp = float(data["cl_damp"]) if "cl_damp" in data.files else 0.0
            self.cd_damp = float(data["cd_damp"]) if "cd_damp" in data.files else 0.0
            if "cl_ib" in data.files:
                self.cl_ib, self.cd_ib = float(data["cl_ib"]), float(data["cd_ib"])
            elif self.config.force_includes_damping:
                self.cl_ib, self.cd_ib = self.cl - self.cl_damp, self.cd - self.cd_damp
            else:
                self.cl_ib, self.cd_ib = self.cl, self.cd
            hist = data["force_hist"]
            legacy_rows = hist.ndim == 2 and hist.shape[0] == 2
            if legacy_rows:
                # 2-row history: rows (cl, cd) = Lagrangian IB force only
                hist = np.vstack([hist, np.zeros((2, hist.shape[1]))])
            self._hist_chunks = [hist] if hist.size else []
            self._hist_count = 0
            # Record the convention the history was written with and warn
            # when it differs from the one this solver appends.
            self.loaded_legacy_force_history = bool(legacy_rows)
            self.loaded_force_includes_damping = (
                bool(data["force_includes_damping"])
                if "force_includes_damping" in data.files else None
            )
            flag = bool(self.config.force_includes_damping)
            if legacy_rows and flag and hist.shape[1]:
                warnings.warn(
                    f"{path}: checkpoint with a 2-row (IB-only) force "
                    "history loaded with force_includes_damping=True: force_history() "
                    f"'cl'/'cd' are IB-only up to iteration {self.iteration} "
                    "(cl_damp/cd_damp zero-padded) and IB + interior-damping sink "
                    "afterwards; 'cl_ib'/'cd_ib' stay consistent. Do not average force "
                    "statistics across the resume point "
                    "(solver.loaded_legacy_force_history).",
                    stacklevel=2,
                )
            if (self.loaded_force_includes_damping is not None
                    and self.loaded_force_includes_damping != flag):
                warnings.warn(
                    f"{path}: checkpoint written with force_includes_damping="
                    f"{self.loaded_force_includes_damping} loaded into a solver with "
                    f"{flag}: the restored force_history() rows (iterations <= "
                    f"{self.iteration}) keep the checkpoint's convention, so the 'cl'/'cd' "
                    "columns change convention at the resume point and the derived "
                    "'cl_ib'/'cd_ib' columns mislabel the restored rows; the scalars "
                    "cl/cd/cl_ib/cd_ib/cl_damp/cd_damp are exact "
                    "(solver.loaded_force_includes_damping).",
                    stacklevel=2,
                )
            # The interior-damping setting the checkpoint was written with: the
            # stored key if present, else read from the sink rows of a 4-row
            # history (an undamped run has them exactly zero); a 2-row (or
            # empty) history cannot tell - warn and let the caller demand an
            # explicit statement. A mismatch also warns:
            # continuing a damped run undamped (or vice versa) changes the physics
            # and the cl/cd convention at the resume point.
            if "solid_damping_flag" in data.files:
                self.loaded_solid_damping_flag = int(data["solid_damping_flag"])
                self.loaded_solid_damping_verifiable = True
            elif not legacy_rows and hist.ndim == 2 and hist.shape[0] >= 4 and hist.shape[1]:
                self.loaded_solid_damping_flag = 1 if np.any(hist[2:4] != 0.0) else 0
                self.loaded_solid_damping_verifiable = True
            else:
                self.loaded_solid_damping_flag = None
                self.loaded_solid_damping_verifiable = False
                warnings.warn(
                    f"{path}: checkpoint without a solid_damping_flag key and "
                    "without sink rows - the interior-damping setting it was written with cannot "
                    "be verified (this solver has solid_damping_flag="
                    f"{int(self.config.solid_damping_flag)}); state the checkpoint's setting "
                    "explicitly when resuming (--damping / --no-damping in the example scripts; "
                    "solver.loaded_solid_damping_verifiable).",
                    stacklevel=2,
                )
            if (self.loaded_solid_damping_flag is not None
                    and self.loaded_solid_damping_flag != int(self.config.solid_damping_flag)):
                warnings.warn(
                    f"{path}: checkpoint written with solid_damping_flag="
                    f"{self.loaded_solid_damping_flag} loaded into a solver with "
                    f"solid_damping_flag={int(self.config.solid_damping_flag)}: the interior "
                    "damping switches at the resume point (cl_damp/cd_damp change between zero "
                    "and non-zero, the interior fluid starts or stops moving), so force "
                    "statistics must not span it; continue the run with the checkpoint's "
                    "setting (e.g. --damping) unless the switch is intended "
                    "(solver.loaded_solid_damping_flag).",
                    stacklevel=2,
                )
            extras = {
                key: data[key] for key in data.files if key not in self._CHECKPOINT_KEYS
            }
        return extras


def _apply_initial_pressure_source(state: State2D) -> None:
    cfg = state.config
    if cfg.source_flag != 1:
        return
    xp = state.backend.xp
    xx, yy = xp.meshgrid(state.mesh_x, state.mesh_y, indexing="xy")
    radius2 = (xx - cfg.source_x) ** 2 + (yy - cfg.source_y) ** 2
    state.p += cfg.source_amplitude * xp.exp(cfg.source_gaussian_b * radius2)


def _apply_periodic_source(state: State2D, time: float) -> None:
    cfg = state.config
    if cfg.perturbation_flag != 1 or cfg.total_time <= 0.0:
        return
    trigger_time = 0.2 * cfg.total_time
    if not (time <= trigger_time <= time + cfg.dt):
        return
    xp = state.backend.xp
    xx, yy = xp.meshgrid(state.mesh_x, state.mesh_y, indexing="xy")
    radius2 = (xx - cfg.source_x) ** 2 + (yy - cfg.source_y) ** 2
    perturbation = cfg.source_amplitude * xp.exp(cfg.source_gaussian_b * radius2)
    state.p += perturbation
    state.rho += perturbation
