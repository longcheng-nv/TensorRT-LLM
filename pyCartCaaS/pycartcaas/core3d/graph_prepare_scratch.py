"""Temporary preparation planes shared by serial replays of one private RHS graph controller."""
from contextlib import contextmanager
from threading import local

_CAPTURE=local()


class PrepareScratch:
    def __init__(self,q):
        shape=tuple(q.shape[1:])
        self.shape,self.device,self.dtype=shape,q.device,q.dtype
        self.arrays=(q.new_empty((5,*shape)),q.new_empty(shape),q.new_empty((6,*shape)),q.new_empty(shape))

    def matches(self,q):
        return self.shape==tuple(q.shape[1:]) and self.device==q.device and self.dtype==q.dtype

    def views(self,q):
        if not self.matches(q):
            return None
        # Per-prepare Python tags are private even though all replays share
        # the same storage. No live output of this internal split leaves RHS.
        return tuple(t.view_as(t) for t in self.arrays)


@contextmanager
def capture_scratch(scratch):
    previous=getattr(_CAPTURE,'work',None)
    _CAPTURE.work=scratch
    try:
        yield
    finally:
        _CAPTURE.work=previous


def private_views(q):
    current=getattr(_CAPTURE,'work',None)
    return current.views(q) if current is not None else None
