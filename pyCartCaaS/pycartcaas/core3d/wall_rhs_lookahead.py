"""Prepare independent SSPRK deep tiles while the current wall solve is in flight."""

import os

import torch


def independent_tiles(tiles, indices):
    """Check the complete owned input boxes including their six-cell stencil halos."""
    deep = [(i, t[-1][1:]) for i, t in enumerate(tiles) if t[-1] is not None]
    if not deep or not indices[0].numel():
        return tuple(i for i, _ in deep)
    flags = []
    for _, box in deep:
        overlaps = None
        for coords, interval in zip(indices, box):
            within = (coords >= interval.start) & (coords < interval.stop)
            overlaps = within if overlaps is None else overlaps & within
        flags.append(overlaps.any())
    return tuple(i for (i, _), hit in zip(deep, torch.stack(flags).tolist()) if not hit)


class WallRhsLookahead:
    during_validation = False

    def __init__(self, solver, mode="1"):
        self.solver = solver
        self.fused = mode in ("flow","flow-empty","flow-early","after-wall")
        self.during_validation = mode == "after-wall"
        self.validation_tiles = 0
        self.before_pose = mode == "flow-early"
        self.previous_tiles = ()
        self.early_tiles = self.invalidated_tiles = 0
        self.private_flags = None
        self.private_flag_tiles = 0
        self.empty_only = mode == "flow-empty" or os.getenv("PCC_WALL_LOOKAHEAD_IDLE_ONLY")=="1"
        self.planned = self.frozen_base = None
        self.fused_tiles = 0
        self.stream = torch.cuda.Stream(device=solver.state.q.device)
        self.armed = self.pending = None
        self.launched = self.consumed = self.discarded = self.failed = 0
        self.last_error = None
        self.busy = False

    def arm(self, stage, out):
        k, base, target, dt = stage
        self.armed = (k + 1, base, target, dt, out) if k < 3 else None
        self.frozen_base=None
        if self.planned is not None:
            self.frozen_base,destination=self.planned
            self.planned=None
            if k<3:
                self.armed=(k+1,base,target,dt,destination)


    def predict(self,q):
        if self.empty_only and len(self.solver.ib.points):
            self.armed=None
            self.previous_tiles=()
            return
        if self.before_pose and self.frozen_base is not None and self.armed is not None and self.previous_tiles:
            self._launch(q,self.previous_tiles)
            if self.pending is not None:
                self.early_tiles += len(self.pending[-1])

    def begin(self, q, route):
        if self.during_validation:
            return
        if self.armed is None and self.pending is None:
            return
        if self.empty_only and len(self.solver.ib.points):
            self.armed = None
            return
        indices = getattr(route, "independent_deep_tiles", None)
        if indices is None:
            indices = route.independent_deep_tiles = independent_tiles(self.solver._rhs_tiles, route.write_indices)
        self.previous_tiles = indices
        if self.pending is None:
            self._launch(q,indices)
        elif self.before_pose:
            # Geometry preparation never updates Q. Retain a speculative tile
            # only after checking the complete actual support of the current pose.
            item = self.pending
            allowed = set(indices)
            valid = tuple(i for i in item[-1] if i in allowed)
            removed = len(item[-1])-len(valid)
            self.discarded += removed
            self.invalidated_tiles += removed
            self.pending = (*item[:-1], valid)

    def after_projection(self, q):
        # The normal scatter and final flow and auxiliary rims precede the
        # validation reduction. All local stencil supports now see the exact
        # final stage. Private PML/flow results are consumed only on success.
        if self.armed is None or self.frozen_base is None:
            return
        indices = tuple(i for i, tile in enumerate(self.solver._rhs_tiles) if tile[-1] is not None)
        try:
            self._launch(q, indices)
            if self.pending is not None:
                self.validation_tiles += len(self.pending[-1])
        except Exception as exc:
            self.failed += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.clear()

    def _launch(self,q,indices):
        if self.armed is None:
            return
        k, base, target, dt, out = self.armed
        self.armed = None
        solver = self.solver
        if not indices:
            return
        capture_flags = False
        if self.frozen_base is not None:
            from .energy_cute import fast_division_active
            capture_flags = fast_division_active()
            if (out.device!=q.device or not out.is_contiguous()
                    or out.untyped_storage().data_ptr() in (q.untyped_storage().data_ptr(),
                                                            self.frozen_base.untyped_storage().data_ptr())):
                return
        # The current wall operator touches only Q. Establish the standard
        # terminal auxiliary rim before taking the deep tile's private inputs.
        solver._farfield_aux(target)
        main = torch.cuda.current_stream(q.device)
        self.stream.wait_stream(main)
        self.busy = True
        with torch.cuda.stream(self.stream), solver.ib.cp.cuda.ExternalStream(self.stream.cuda_stream):
            from contextlib import nullcontext
            from . import rare_flag_scope
            flags = torch.zeros((len(indices),4),device=q.device,dtype=torch.int32) if capture_flags else None
            for j,i in enumerate(indices):
                tile = solver._rhs_tiles[i]
                with rare_flag_scope.use(flags[j]) if capture_flags else nullcontext():
                    solver._evaluate_rhs_tile(tile, q, tile[-1], solver._rhs_direct_z[i], target, out,
                                              (k, base, target, dt), publish=False,
                                              **({"flow_base":self.frozen_base} if self.frozen_base is not None else {}))
            self.private_flags = (flags,indices) if capture_flags else None
        self.pending = (k, q, base, target, dt, out, indices)
        self.launched += len(indices)
        if self.frozen_base is not None:
            self.fused_tiles += len(indices)

    def join(self):
        # Subsequent scatter and physical-rim writes may touch a shared Q
        # storage even on a rank where every selected tile is independent.
        if self.busy:
            torch.cuda.current_stream(self.solver.state.q.device).wait_stream(self.stream)
            self.busy = False

    def consume(self, q, aux, out, stage):
        self.join()
        item, self.pending = self.pending, None
        private = getattr(self,"private_flags",None)
        self.private_flags = None
        if item is None:
            return ()
        k, prev_q, prev_base, prev_aux, prev_dt, prev_out, indices = item
        if (k != stage[0] or q is not prev_q or aux is not prev_aux or stage[2] is not aux
                or stage[1] is not prev_base or stage[3] is not prev_dt or out is not prev_out
                or getattr(self,"frozen_base",None) is not getattr(self.solver,"_flow_rk_base",None)):
            self.discarded += len(indices)
            return ()
        if private is not None:
            from .energy_cute import fast_division_active, rare_flag
            from .rare_flag_scope import publish
            if not fast_division_active():
                self.discarded += len(indices)
                return ()
            flags, launched = private
            publish(rare_flag(q.device), flags, launched, indices)
            self.private_flag_tiles += len(indices)
        # The wall step and previous stage validation have now succeeded.
        # Publish private PML values only at the normal next RHS entry.
        for i in indices:
            tile = self.solver._rhs_tiles[i]
            for box, source, pbox, local in tile[4]:
                aux.view(box)[source].copy_(tile[1].view(pbox)[local])
        self.consumed += len(indices)
        return indices

    def clear(self):
        self.join()
        if self.pending is not None:
            self.discarded += len(self.pending[-1])
        self.armed = self.pending = self.planned = self.frozen_base = self.private_flags = None
