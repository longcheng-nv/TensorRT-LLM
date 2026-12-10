"""Prepare the next lossless RK face estimate after committing the current exchange."""
from functools import lru_cache

import cupy as cp
import torch

from .halo_exact_native import ExactNativeFace
from .halo_viscous_predictor import ViscousExactFace


@lru_cache(maxsize=16)
def _estimate_stream(device_index):
    return torch.cuda.Stream(device=device_index, priority=0)


class StageAheadViscousFace(ViscousExactFace):
    """Forecast only from committed endpoint histories; the wire restores the original FP64 words."""

    def __init__(self, send, receive, workspace, layout, axis, side, mesh):
        super().__init__(send, receive, workspace, layout, axis, side, mesh)
        self._ahead_stream = _estimate_stream(self.device.index)
        self._ahead_ready = torch.cuda.Event()
        self._capture_dt = torch.empty(1, device=self.device, dtype=torch.float64)
        self._accepted_dt_available = False
        self._pending = None
        self._event_recorded = False
        self._reuse = False
        self.ahead_launched = 0
        self.ahead_used = 0
        self.ahead_discarded = 0

    def begin(self, stage, dt):
        if isinstance(dt, torch.Tensor) and (
            dt.device != self.device or dt.numel() != 1 or dt.dtype != torch.float64
        ):
            raise ValueError("The stage-ahead clock must be a local FP64 scalar")
        super().begin(stage, dt)
        _, _, old, base, work, use = self.context
        self._reuse = False
        if self._pending is not None:
            # This also orders an unconsumed forecast before a CFL call, an RK
            # restart or a direct user of the same three scratch banks.
            torch.cuda.current_stream(self.device).wait_event(self._ahead_ready)
            self._reuse = bool(use and self._pending == (stage, old, base, work, self.accepted))
            self.ahead_used += int(self._reuse)
            self.ahead_discarded += int(not self._reuse)
            self._pending = None

    def measure(self):
        if self._reuse:
            ExactNativeFace.measure(self)
            return
        stage, dt, old, base, work, use = self.context
        if use and self._accepted_dt_available and self.last_stage == stage - 1:
            # An aborted verdict can consume the scratch forecast. Reconstruct
            # it using precisely the clock of the prior accepted face on retry.
            self.context = stage, self._capture_dt, old, base, work, use
            try:
                super().measure()
            finally:
                self.context = stage, dt, old, base, work, use
        else:
            super().measure()

    def commit_unpack(self, size):
        stage, dt, *_ = self.context
        super().commit_unpack(size)
        self._accepted_dt_available = dt is not None and stage in (0, 1)
        if not self._accepted_dt_available:
            return
        current = torch.cuda.current_stream(self.device)
        if isinstance(dt, torch.Tensor):
            self._capture_dt.copy_(dt.reshape(1))
        else:
            self._capture_dt.fill_(float(dt))
        next_stage = stage + 1
        old = self.previous
        base = old if next_stage == 1 else self.base
        work = next(i for i in range(3) if i != old and i != self.base)
        self._ahead_stream.wait_stream(current)
        # An exception after the divergence launch but before its final estimate
        # must still order every issued scratch write ahead of a retry or close.
        self._pending = ("discard",)
        with torch.cuda.stream(self._ahead_stream), cp.cuda.Device(self.device.index), self._stream():
            tx, rx = self.tx_banks, self.rx_banks
            try:
                self.plan.predict(tx[old],rx[old],tx[base],rx[base],tx[work],rx[work],next_stage,self._capture_dt)
            finally:
                self._ahead_ready.record(self._ahead_stream)
                self._event_recorded = True
        self._pending = next_stage, old, base, work, self.accepted
        self.ahead_launched += 1

    def finish_forecasts(self):
        if self._event_recorded:
            self._ahead_ready.synchronize()
            self._pending = None
