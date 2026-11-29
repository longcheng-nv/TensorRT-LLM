"""Whole-step CUDA Graph capture for the strict 2D solver.

The solver step is launch-latency bound (~2k fine-grained kernels per step).
Its shapes are static, the steady path performs no per-step
allocation/sync/H2D transfer, and the LDDRK 5/6-stage alternation gives
exactly two step variants — so the whole device-side step can be recorded
once per variant into a ``torch.cuda.CUDAGraph`` and replayed with a single
launch afterwards.

Correctness contract:

- Every tensor the step reads or writes across step boundaries lives at a
  fixed address (the stacked state tensors, primitives, and the workspace
  buffers); expression temporaries are owned by the graph's private memory
  pool and reused on replay.
- The only per-step *values* entering the device work are the filter sigma
  (time-scheduled, evaluated at the end-of-step time ``t + dt`` exactly like
  the eager path) and the LDDRK variant. Sigma is passed through a 0-d device
  buffer filled before each replay, so the captured kernels read the current
  value by pointer; the variant selects which graph to replay.
- Steps with host-side physics (the one-shot periodic source trigger) fall
  back to the eager step; moving-body configs never build a stepper at all
  (geometry rebuild is host work).
- The forcing coefficients are written into persistent 0-d buffers inside the
  capture; ``solver.cl/.cd`` are bound to those buffers (deferred readback:
  ``float()`` only at output time).

Numerics: replaying records the exact same kernel sequence the eager torch
step launches (sigma arrives as a float64 0-d tensor instead of a Python
float, which changes no bits of the multiply), so graphed and eager torch
runs agree at round-off exactly like two eager runs do.

Lifetime / capture hazard: a ``torch.cuda.CUDAGraph`` destructor issues
``cudaGraphExecDestroy`` and releases its private pool, which is illegal while
*any* global-mode capture is open and silently invalidates that capture
(``cudaErrorStreamCaptureInvalidated`` on the next checked launch). The
stepper therefore holds its solver through a weak reference (no
``solver.graph_stepper <-> stepper.solver`` cycle, so a dropped graphed solver
and its graphs die by refcount, outside any capture), collects remaining
cyclic garbage and synchronizes right before ``capture_begin`` (torch 2.12
does not do this itself), and keeps the automatic cyclic collector disabled
for the duration of the capture.
"""

from __future__ import annotations

import gc
import weakref
from typing import Any

from .filter import apply_filter_xy, filter_sigma_value, revise_conservative_variables
from .ib import forcing_solver
from .lddrk import evaluate_stage_sources, lddrk_step_2d, lddrk_stage_count
from .solid_damping import solid_damping_force
from .fluxes import update_conservative_variables, update_primitive_variables
from .viscous import viscosity_stress_term
from .workspace import ensure_workspace


def cuda_graphs_supported(solver) -> bool:
    """Static eligibility: torch on CUDA with a stationary body."""

    cfg = solver.config
    if not (cfg.use_cuda_graphs and cfg.backend == "torch" and str(cfg.device).startswith("cuda")):
        return False
    if cfg.body_moving_flag != 0:
        return False
    import torch

    return torch.cuda.is_available()


def periodic_source_fires(cfg, time: float) -> bool:
    """Host-side trigger predicate of ``_apply_periodic_source``."""

    if cfg.perturbation_flag != 1 or cfg.total_time <= 0.0:
        return False
    trigger_time = 0.2 * cfg.total_time
    return time <= trigger_time <= time + cfg.dt


class CudaGraphStepper:
    """Owns the captured step graphs of one ``Solver2D``."""

    def __init__(self, solver) -> None:
        import torch

        self.torch = torch
        # Weak: the solver owns the stepper, never the other way round (see
        # the module docstring on why a dead graphed solver must be freed by
        # refcount rather than by a cyclic GC pass).
        self._solver_ref = weakref.ref(solver)
        self.graphs: dict[tuple[int, bool], Any] = {}
        self.pool = torch.cuda.graph_pool_handle()
        device = solver.state.u.device
        self.sigma_buf = torch.zeros((), dtype=torch.float64, device=device)
        self.cl_buf = torch.zeros((), dtype=torch.float64, device=device)
        self.cd_buf = torch.zeros((), dtype=torch.float64, device=device)
        # Force accounting parts (see Solver2D.cl_ib / cl_damp)
        self.cl_ib_buf = torch.zeros((), dtype=torch.float64, device=device)
        self.cd_ib_buf = torch.zeros((), dtype=torch.float64, device=device)
        self.cl_damp_buf = torch.zeros((), dtype=torch.float64, device=device)
        self.cd_damp_buf = torch.zeros((), dtype=torch.float64, device=device)

    @property
    def solver(self):
        solver = self._solver_ref()
        if solver is None:
            raise RuntimeError("CudaGraphStepper outlived its Solver2D")
        return solver

    # -- step body -----------------------------------------------------------

    def _body(self, stages: int, filter_after: bool) -> None:
        """The device-side step: the eager ``_step_eager`` minus host logic."""

        solver = self.solver
        state = solver.state
        cfg = solver.config
        update_conservative_variables(state)
        evaluate_stage_sources(state)
        viscosity_stress_term(state)
        cl_acc, cd_acc = lddrk_step_2d(
            state,
            0.0,
            stages=stages,
            ib=solver.ib if cfg.coupled_flag == 1 else None,
            filter_sigma=self.sigma_buf,
        )
        update_primitive_variables(state)
        if solver.ib is not None:
            cl_fluid, cd_fluid = forcing_solver(solver.ib, state)
        else:
            cl_fluid, cd_fluid = 0.0, 0.0
        scale = 2.0 / (cfg.mach * cfg.mach) if cfg.mach > 0.0 else 1.0
        # Stationary bodies only (graphs are never built for moving ones), so
        # the inertial terms of the force coefficients are zero here. With
        # ib_flag=0 both terms are Python floats (0.0): fill the buffers instead.
        cl_ib = -((cl_acc + cl_fluid) * scale)
        cd_ib = -((cd_acc + cd_fluid) * scale)
        if solver.ib is not None:
            fx_damp, fy_damp = solid_damping_force(state)
        else:
            fx_damp, fy_damp = 0.0, 0.0
        cl_damp = fy_damp * scale
        cd_damp = fx_damp * scale
        if cfg.force_includes_damping:
            cl_val, cd_val = cl_ib + cl_damp, cd_ib + cd_damp
        else:
            cl_val, cd_val = cl_ib, cd_ib
        for buf, val in ((self.cl_buf, cl_val), (self.cd_buf, cd_val), (self.cl_ib_buf, cl_ib),
                         (self.cd_ib_buf, cd_ib), (self.cl_damp_buf, cl_damp), (self.cd_damp_buf, cd_damp)):
            if isinstance(val, float):
                buf.fill_(val)
            else:
                buf.copy_(val)
        if filter_after:
            revise_conservative_variables(state)
            apply_filter_xy(state, 0.0, sigma=self.sigma_buf)

    # -- capture machinery ----------------------------------------------------

    def _state_tensors(self) -> list:
        state = self.solver.state
        return [
            state.q_stack, state.f_stack, state.g_stack,
            state.au_stack, state.s_stack, state.sau_stack,
            state.u, state.v, state.w, state.p, state.rho,
        ]

    def _capture(self, key: tuple[int, bool]):
        torch = self.torch
        stages, filter_after = key
        snapshot = [t.clone() for t in self._state_tensors()]
        # Warm up on a side stream (cuBLAS/cuDNN one-time work must not be
        # recorded), then restore the pre-step state so the capture records
        # the step from exactly the state replay will start from.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._body(stages, filter_after)
        torch.cuda.current_stream().wait_stream(side)
        for dst, src in zip(self._state_tensors(), snapshot, strict=True):
            dst.copy_(src)
        # No CUDAGraph may be finalized while the capture below is open:
        # finalize whatever cyclic garbage exists now and keep the automatic
        # collector off until capture_end (an explicit ``gc.collect()`` by
        # user code during capture is still safe because dropped graphed
        # solvers do not wait for the collector).
        gc.collect()
        torch.cuda.synchronize()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                self._body(stages, filter_after)
        finally:
            if gc_was_enabled:
                gc.enable()
        self.graphs[key] = graph
        return graph

    # -- public step ----------------------------------------------------------

    def step(self) -> None:
        solver = self.solver
        cfg = solver.config
        # First step stays eager: it builds the workspace, IB device caches,
        # and the effect-matrix LU that the captured body then reuses.
        if solver.iteration == 0 or periodic_source_fires(cfg, solver.time):
            solver.step_eager()
            return
        stages = lddrk_stage_count(cfg, solver.iteration)
        next_iteration = solver.iteration + 1
        filter_after = cfg.filter_enabled and next_iteration % cfg.filter_interval == 0
        self.sigma_buf.fill_(filter_sigma_value(cfg, solver.time + cfg.dt))
        key = (stages, filter_after)
        graph = self.graphs.get(key)
        if graph is None:
            graph = self._capture(key)
        graph.replay()
        solver.cl = self.cl_buf
        solver.cd = self.cd_buf
        solver.cl_ib = self.cl_ib_buf
        solver.cd_ib = self.cd_ib_buf
        solver.cl_damp = self.cl_damp_buf
        solver.cd_damp = self.cd_damp_buf
        solver.time += cfg.dt
        solver.iteration = next_iteration
        # Keep the workspace warm reference (mesh changes would require a
        # re-capture; the strict path never changes the mesh mid-run).
        ensure_workspace(solver.state)
