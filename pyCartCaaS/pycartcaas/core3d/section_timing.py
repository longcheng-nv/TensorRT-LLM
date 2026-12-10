"""Per-rank timing of the solver's step sections: fluid, halo exchange and immersed boundary.

``SectionTimer`` records the boundaries between sections of every step. On a CUDA state it records
CUDA events on the current stream (no synchronisation, the GPU timeline is unchanged); on a CPU
state it reads the host clock. The time between two marks is charged to the section that was
active, so per step

* ``fluid``          - flow-field work (RHS, filters, far field, RK updates) of this rank,
* ``halo``           - halo exchanges, including the wait for the neighbouring ranks,
* ``ib_local``       - the IB's local phase (pose, device prebuild and, on a root that owns its
                       support, the root's influence solve),
* ``ib_collective``  - the IB's collective phase (gather, the root solve if it was not done early,
                       broadcast, scatter), including the wait for the root,

add up to the rank's step time. The current section is a stack: a halo exchange inside the IB is
charged to ``halo`` and the IB continues afterwards. Events are resolved lazily (``resolve``) in
batches, normally where the run already synchronises (diagnostic samples).

With ``PCC_NVTX=1`` (``core3d.nvtx``) every step and every section is also an NVTX start/end range
(``step``, ``sec:<section>``; flat, one section range open at a time) for Nsight Systems.
"""
from __future__ import annotations

import time
from collections import defaultdict, namedtuple

from .nvtx import range_end, range_start

SECTIONS = ("fluid", "halo", "ib_local", "ib_collective")


class SectionTimer:
    def __init__(self, device=None, *, resolve_every=32):
        import torch
        self._torch = torch
        self.cuda = device is not None and torch.device(device).type == "cuda"
        self.device = torch.device(device) if self.cuda else None
        self.resolve_every = int(resolve_every)
        self.reset()

    def reset(self):
        """Drop all recorded and accumulated timings (e.g. after warm-up steps)."""
        self.totals = defaultdict(float)
        self.steps = 0
        self._steps_pending = []
        self._marks = None
        self._stack = []
        self._nvtx = (None, None)

    # ----- marks -------------------------------------------------------------------------
    def _now(self):
        if self.cuda:
            event = self._torch.cuda.Event(enable_timing=True)
            event.record(self._torch.cuda.current_stream(self.device))
            return event
        return time.perf_counter()

    @property
    def active(self):
        return self._marks is not None

    def _nvtx_section(self, section):
        step, current = self._nvtx
        range_end(current)
        self._nvtx = (step, range_start(f"sec:{section}") if section is not None else None)

    def _nvtx_close(self):
        step, current = self._nvtx
        range_end(current)
        range_end(step)
        self._nvtx = (None, None)

    def begin_step(self):
        self._nvtx_close()
        self._nvtx = (range_start("step"), None)
        self._nvtx_section("fluid")
        self._stack = ["fluid"]
        self._marks = [("fluid", self._now())]

    def push(self, section):
        if self._marks is not None:
            self._stack.append(section)
            self._nvtx_section(section)
            self._marks.append((section, self._now()))

    def pop(self):
        if self._marks is not None and len(self._stack) > 1:
            self._stack.pop()
            self._nvtx_section(self._stack[-1])
            self._marks.append((self._stack[-1], self._now()))

    def replace(self, section):
        if self._marks is not None:
            self._stack[-1] = section
            self._nvtx_section(section)
            self._marks.append((section, self._now()))

    def end_step(self):
        if self._marks is None:
            return
        self._marks.append((None, self._now()))
        self._nvtx_close()
        self._steps_pending.append(self._marks)
        self._marks, self._stack = None, []
        if len(self._steps_pending) >= self.resolve_every:
            self.resolve()

    def abort_step(self):
        """A failed step is not timed."""
        self._nvtx_close()
        self._marks, self._stack = None, []

    # ----- results -----------------------------------------------------------------------
    def resolve(self):
        """Accumulate the completed steps (waits for their last CUDA event)."""
        if not self._steps_pending:
            return
        if self.cuda:
            self._steps_pending[-1][-1][1].synchronize()
        for marks in self._steps_pending:
            for (section, start), (_, stop) in zip(marks[:-1], marks[1:]):
                elapsed = start.elapsed_time(stop) if self.cuda else 1e3 * (stop - start)
                self.totals[section] += elapsed
            self.steps += 1
        self._steps_pending = []

    def summary(self):
        """Milliseconds per step of every section (plus their sum) over the resolved steps."""
        self.resolve()
        steps = max(self.steps, 1)
        result = {"timed_steps": self.steps, "clock": "cuda_events" if self.cuda else "host"}
        for section in SECTIONS:
            result[f"{section}_ms_per_step"] = self.totals.get(section, 0.) / steps
        result["step_ms_per_step"] = sum(self.totals.values()) / steps
        return result


class RHSOverlapTimer:
    """GPU stream spans for the concurrent RHS exchange and strictly interior work.

    Intersections include idle intervals on those streams. The main-stream join
    includes waiting for host submission and device completion of the halo.
    """

    _Events = namedtuple(
        "RHSEvents", "origin halo_start halo_done interior_start interior_done joined"
    )

    def __init__(self, device):
        import torch

        self.device = torch.device(device)
        self.pending = []
        self.totals = dict(
            halo_stream_ms=0.0,
            interior_stream_ms=0.0,
            overlap_span_ms=0.0,
            exposed_join_ms=0.0,
        )
        self.calls = 0

    def begin(self):
        import torch

        if self.calls and self.calls % 64 == 0:
            self._resolve()
        marks = self._Events(
            *(torch.cuda.Event(enable_timing=True) for _ in self._Events._fields)
        )
        marks.origin.record(torch.cuda.current_stream(self.device))
        return marks

    def finish(self, marks, main_stream, has_interior, *, early_marks=None, phase_marks=()):
        marks.joined.record(main_stream)
        if early_marks is not None:
            phase_marks = ((0, *early_marks),)
        self.pending.append((marks, has_interior, phase_marks))
        self.calls += 1

    def _resolve(self):
        used = 0
        for m, has_interior, phase_marks in self.pending:
            if not m.joined.query():
                break
            h0, h1, i0, i1 = [
                m.origin.elapsed_time(e)
                for e in (m.halo_start, m.halo_done, m.interior_start, m.interior_done)
            ]
            self.totals["halo_stream_ms"] += max(0.0, h1 - h0)
            if has_interior:
                self.totals["interior_stream_ms"] += max(0.0, i1 - i0)
                self.totals["overlap_span_ms"] += max(0.0, min(h1, i1) - max(h0, i0))
            previous = m.interior_done
            for phase, ready, done in phase_marks:
                wait = previous.elapsed_time(ready)
                work = ready.elapsed_time(done)
                prefix = ("local", "after_x", "after_y")[phase]
                self.totals["early_boundary_ms"] = self.totals.get("early_boundary_ms", 0.0) + work
                self.totals[prefix+"_boundary_ms"] = self.totals.get(prefix+"_boundary_ms", 0.0) + work
                self.totals[prefix+"_ready_wait_ms"] = self.totals.get(prefix+"_ready_wait_ms", 0.0) + wait
                self.totals["exposed_join_ms"] += wait
                previous = done
            self.totals["exposed_join_ms"] += previous.elapsed_time(m.joined)
            used += 1
        del self.pending[:used]

    def summary(self):
        if self.pending:
            self.pending[-1][0].joined.synchronize()
            self._resolve()
        return dict(
            clock="CUDA event spans on RHS communication and computation streams",
            exchanges=self.calls,
            total_ms=self.totals.copy(),
        )


def rank_timing_report(per_rank, *, roots=()):
    """Combine the per-rank summaries (each with ``rank`` and ``planes``) into a balance report.

    ``fluid_ms_per_plane`` is a rank's fluid time per owned z plane; ``ib_local_in_fluid_planes`` expresses
    an IB root's local phase (its influence solve) in fluid planes of the median rank, the input the z-slab
    planner needs to balance root slabs against the other ranks."""
    import statistics
    rows = sorted(per_rank, key=lambda row: row["rank"])
    for row in rows:
        row["fluid_ms_per_plane"] = row["fluid_ms_per_step"] / max(row["planes"], 1)
        row["ib_root"] = row["rank"] in roots
    per_plane = statistics.median(row["fluid_ms_per_plane"] for row in rows)
    for row in rows:
        row["ib_local_in_fluid_planes"] = row["ib_local_ms_per_step"] / per_plane if per_plane > 0 else None
        row["work_ms_per_step"] = row["fluid_ms_per_step"] + row["ib_local_ms_per_step"]
    work = [row["work_ms_per_step"] for row in rows]
    return {"schema": "pycartcaas.rank-timing.v1", "ranks": rows, "ib_roots": list(roots),
            "median_fluid_ms_per_plane": per_plane,
            "max_work_rank": rows[work.index(max(work))]["rank"], "max_work_ms_per_step": max(work),
            "mean_work_ms_per_step": sum(work) / len(work),
            "work_imbalance": max(work) / (sum(work) / len(work)) if sum(work) else None,
            "ib_planes_equivalent": sum(row["ib_local_in_fluid_planes"] or 0. for row in rows if row["ib_root"]),
            "meaning": "work = fluid + ib_local (own work); halo and ib_collective include waiting for other ranks"}


__all__ = ["SectionTimer", "RHSOverlapTimer", "SECTIONS", "rank_timing_report"]
