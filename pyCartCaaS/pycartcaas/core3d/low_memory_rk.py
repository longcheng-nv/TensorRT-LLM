"""Pointwise SSPRK3 combinations with one output allocation per state.

These are the existing stage equations. The compiled Torch path receives
zero-dimensional FP64 step/scale tensors so changing CFL steps do not create
new scalar-specialized graphs. No input is modified and no precision changes.
"""
from __future__ import annotations


class DeviceScalarScratch:
    """Two reusable FP64 scalars; no per-step pageable-host tensor copy.

    ``fill_`` enqueues scalar fills on the caller's stream. A single reusable
    event orders a later call on another stream after the previous consumers.
    Solver steps are sequential; concurrent calls on one solver are unsupported.
    The optional module argument makes stream ordering testable without CUDA.
    """
    def __init__(self, like, *, torch_module=None):
        if torch_module is None:
            import torch as torch_module
        if like.dtype != torch_module.float64:
            raise ValueError('RK device scratch requires the FP64 state dtype')
        self.torch = torch_module
        self.dt = torch_module.empty((), dtype=torch_module.float64, device=like.device)
        self.scale = torch_module.empty((), dtype=torch_module.float64, device=like.device)
        self._event = None
        self._stream = None

    def compatible(self, like):
        return self.dt.device == like.device and self.dt.dtype == like.dtype

    def fill(self, like, dt, scale):
        if not self.compatible(like):
            raise ValueError('RK scalar scratch device/dtype differs from state')
        if like.is_cuda:
            stream = self.torch.cuda.current_stream(like.device)
            if self._event is not None and stream != self._stream:
                stream.wait_event(self._event)
            self.dt.record_stream(stream)
            self.scale.record_stream(stream)
        self.dt.fill_(dt)
        self.scale.fill_(scale)
        return self.dt, self.scale

    def record_use(self, like):
        """Record after successful or failed stages, without host synchronization."""
        if like.is_cuda:
            stream = self.torch.cuda.current_stream(like.device)
            if self._event is None:
                self._event = self.torch.cuda.Event(enable_timing=False)
            self._event.record(stream)
            self._stream = stream


def first(q, dq, aux, da, dt):
    return q + dt*dq, None if aux is None else aux + dt*da


def second(q0, q, dq, aux0, aux, da, dt):
    return (.75*q0 + .25*(q + dt*dq),
            None if aux0 is None else .75*aux0 + .25*(aux + dt*da))


def third(q0, q, dq, aux0, aux, da, dt):
    return (q0/3 + (2/3)*(q + dt*dq),
            None if aux0 is None else aux0/3 + (2/3)*(aux + dt*da))


def blend(q, filtered, scale):
    return q + scale*(filtered-q)


def make_updates(*, compiled=False):
    functions = (first, second, third, blend)
    if not compiled:
        return functions
    import torch
    return tuple(torch.compile(function, fullgraph=True) for function in functions)


# Persistent-register variants (``persistent_rk_buffers``): the same stage
# expressions, written into caller-owned registers instead of fresh tensors.
# ``first_into`` fills a distinct register; ``second_inplace``/``third_inplace``
# overwrite the current stage register (pointwise: each cell reads its old value
# before writing).  Eager versions evaluate the identical expression first, so
# they are bitwise equal to :func:`first`/:func:`second`/:func:`third`.

def first_into(q, dq, dt, out):
    out.copy_(q + dt*dq)
    return out


def second_inplace(q0, q, dq, dt):
    q.copy_(.75*q0 + .25*(q + dt*dq))
    return q


def third_inplace(q0, q, dq, dt):
    q.copy_(q0/3 + (2/3)*(q + dt*dq))
    return q


def make_register_updates(*, compiled=False):
    functions = (first_into, second_inplace, third_inplace)
    if not compiled:
        return functions
    import torch
    return tuple(torch.compile(function, fullgraph=True) for function in functions)
