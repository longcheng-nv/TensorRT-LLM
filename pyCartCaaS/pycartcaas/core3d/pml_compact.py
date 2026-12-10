"""Layer-compact storage of the nonlinear-PML auxiliary state (``compact_pml_aux``).

The auxiliary a_j of direction j is identically zero outside its own absorbing
layer (sigma_j>0 exactly on the outer ``absorbing_cells`` cells of each
non-periodic face, see :mod:`pml`).  The dense layout stores all three
directions over the whole owned slab, i.e. 15 FP64 scalars per cell, although
the production rotor case has the x-layer on 31% and the y-layer on 42% of
the cells and a z-slab rank meets the z-layer on 0-100% of its cells.

Here a_j is stored only on axis-aligned boxes: slabs along axis j covering the
layer cells [lo, hi) in OWNED array coordinates (x/y: global index; z: owned
local index) and the full owned extent of the two other axes.  All boxes of all
directions share one contiguous FP64 buffer, so pointwise stage arithmetic,
finiteness checks and norms run once on that buffer.  Values are exactly the
dense values restricted to the layer: no stencil, coefficient or precision
changes.  Dense chunks are produced/consumed only for checkpoint I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AuxBox:
    direction: int
    lo: int
    hi: int
    shape: tuple
    offset: int

    @property
    def numel(self):
        return math.prod(self.shape)


def layer_intervals(config, direction, *, owned_start=0, owned_stop=None):
    """Owned-coordinate intervals where sigma_direction>0 (empty if periodic/off)."""
    from .pml import pml_enabled
    name = ('x', 'y', 'z')[direction]
    if not pml_enabled(config) or name in config.periodic_axes:
        return []
    n = (config.nx, config.ny, config.nz)[direction]
    width = config.absorbing_cells
    if owned_stop is None:
        owned_stop = n
    result = []
    for first, last in ((0, width), (n - width, n)):
        lo, hi = max(first, owned_start), min(last, owned_stop)
        if lo < hi:
            result.append((lo - owned_start, hi - owned_start))
    merged = []
    for lo, hi in result:
        if merged and merged[-1][1] >= lo:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def plan_boxes(config, owned_shape, *, z_start=0, starts_xyz=None):
    """Box tuple for each direction for an owned (5, nzl, ny, nx) slab."""
    _, nzl, ny, nx = owned_shape
    boxes, offset = [], 0
    starts = starts_xyz or (0, 0, z_start)
    for direction in range(3):
        start = starts[direction]
        intervals = layer_intervals(config, direction, owned_start=start,
                                    owned_stop=start+(nx,ny,nzl)[direction])
        row = []
        for lo, hi in intervals:
            length = hi - lo
            shape = ((5, nzl, ny, length), (5, nzl, length, nx), (5, length, ny, nx))[direction]
            row.append(AuxBox(direction, lo, hi, shape, offset))
            offset += math.prod(shape)
        boxes.append(tuple(row))
    return tuple(boxes), offset


def box_slices(box):
    """Index tuple selecting the box from an owned (5, nzl, ny, nx) array."""
    axis = (3, 2, 1)[box.direction]
    index = [slice(None)] * 4
    index[axis] = slice(box.lo, box.hi)
    return tuple(index)


class CompactPMLAux:
    """Directional-layer storage with the dense ``(3,5,nzl,ny,nx)`` logical shape."""

    def __init__(self, boxes, data, owned_shape, *, z_start=0, global_shape=None):
        self.boxes = boxes
        self.data = data
        self.owned_shape = tuple(owned_shape)
        self.z_start = z_start
        self.global_shape = global_shape
        expected = sum(box.numel for row in boxes for box in row)
        if data.ndim != 1 or data.numel() != expected:
            raise ValueError('Compact PML storage size differs from its box plan')

    # ----- construction -------------------------------------------------
    @classmethod
    def zeros(cls, config, owned_shape, *, z_start=0, like):
        boxes, size = plan_boxes(config, owned_shape, z_start=z_start)
        data = like.new_zeros((size,))
        return cls(boxes, data, owned_shape, z_start=z_start,
                   global_shape=(config.nz, config.ny, config.nx))

    @classmethod
    def from_dense(cls, dense, config, *, z_start=0):
        """Restrict a dense auxiliary to its layers; nonzeros outside are an error."""
        import torch
        compact = cls.zeros(config, tuple(dense.shape[1:]), z_start=z_start, like=dense)
        outside = dense.clone()
        for row in compact.boxes:
            for box in row:
                index = box_slices(box)
                compact.view(box).copy_(dense[box.direction][index])
                outside[box.direction][index] = 0
        if bool(torch.any(outside != 0)):
            raise ValueError('Dense PML auxiliary is nonzero outside its directional layer')
        return compact

    def empty_like(self):
        return CompactPMLAux(self.boxes, self.data.new_empty(self.data.shape), self.owned_shape,
                             z_start=self.z_start, global_shape=self.global_shape)

    def clone(self):
        return CompactPMLAux(self.boxes, self.data.clone(), self.owned_shape,
                             z_start=self.z_start, global_shape=self.global_shape)

    # ----- tensor-like surface used by solvers and I/O -------------------
    @property
    def shape(self):
        return (3, *self.owned_shape)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def device(self):
        return self.data.device

    @property
    def ndim(self):
        return 5

    def untyped_storage(self):
        return self.data.untyped_storage()

    def data_ptr(self):
        return self.data.data_ptr()

    def view(self, box):
        return self.data[box.offset:box.offset + box.numel].view(box.shape)

    def direction_boxes(self, direction):
        """[(lo, hi, view), ...] for one direction (owned coordinates)."""
        return [(box.lo, box.hi, self.view(box)) for box in self.boxes[direction]]

    def zero_(self):
        self.data.zero_()
        return self

    def copy_(self, other):
        self._check_layout(other)
        self.data.copy_(other.data)
        return self

    def isfinite_all(self):
        import torch
        return torch.isfinite(self.data).all()

    def abs_max(self):
        return self.data.abs().max() if self.data.numel() else self.data.new_zeros(())

    def same_layout(self, other):
        return (isinstance(other, CompactPMLAux) and other.boxes == self.boxes and
                other.owned_shape == self.owned_shape and other.data.dtype == self.data.dtype and
                other.data.device == self.data.device)

    def _check_layout(self, other):
        if not self.same_layout(other):
            raise ValueError('Compact PML auxiliary layouts differ')

    def equal(self, other):
        import torch
        return self.same_layout(other) and torch.equal(self.data, other.data)

    # ----- boundary closure and dense I/O -------------------------------
    def zero_physical_rim(self, periodic_axes=(), *, width=3):
        """Terminal rim closure of :func:`halo.owned_physical_rim` on every box."""
        _, nzl, ny, nx = self.owned_shape
        global_nz = self.global_shape[0] if self.global_shape else nzl
        # Owned-coordinate rim intervals per array axis (x, y, z).
        rims = []
        for name, n in (('x', nx), ('y', ny)):
            rims.append([] if name in periodic_axes else [(0, min(width, n)), (max(n - width, 0), n)])
        z_rims = []
        if 'z' not in periodic_axes:
            for first, last in ((0, width), (global_nz - width, global_nz)):
                lo, hi = max(first, self.z_start), min(last, self.z_start + nzl)
                if lo < hi:
                    z_rims.append((lo - self.z_start, hi - self.z_start))
        rims.append(z_rims)
        for row in self.boxes:
            for box in row:
                view = self.view(box)
                for axis_index, intervals in enumerate(rims):
                    dim = 3 - axis_index  # x->3, y->2, z->1 in (5, z, y, x)
                    base = box.lo if box.direction == axis_index else 0
                    extent = view.shape[dim]
                    for lo, hi in intervals:
                        lo, hi = max(lo - base, 0), min(hi - base, extent)
                        if lo < hi:
                            index = [slice(None)] * 4
                            index[dim] = slice(lo, hi)
                            view[tuple(index)] = 0.
        return self

    def dense_direction(self, direction, first=0, last=None):
        """Dense (5, last-first, ny, nx) owned-z chunk of a_direction (zeros outside)."""
        _, nzl, ny, nx = self.owned_shape
        last = nzl if last is None else last
        out = self.data.new_zeros((5, last - first, ny, nx))
        for box in self.boxes[direction]:
            view = self.view(box)
            if direction == 2:
                lo, hi = max(box.lo, first), min(box.hi, last)
                if lo < hi:
                    out[:, lo - first:hi - first] = view[:, lo - box.lo:hi - box.lo]
            else:
                index = list(box_slices(box))
                index[1] = slice(None)
                out[tuple(index)] = view[:, first:last]
        return out

    def load_dense_direction(self, direction, chunk, first):
        """Write a dense owned-z chunk into the boxes; nonzeros outside are an error."""
        import torch
        last = first + chunk.shape[1]
        remainder = chunk.clone()
        for box in self.boxes[direction]:
            view = self.view(box)
            if direction == 2:
                lo, hi = max(box.lo, first), min(box.hi, last)
                if lo < hi:
                    view[:, lo - box.lo:hi - box.lo] = chunk[:, lo - first:hi - first]
                    remainder[:, lo - first:hi - first] = 0
            else:
                index = list(box_slices(box))
                index[1] = slice(None)
                view[:, first:last] = chunk[tuple(index)]
                remainder[tuple(index)] = 0
        if bool(torch.any(remainder != 0)):
            raise ValueError('PML auxiliary chunk is nonzero outside its directional layer')

    def to_dense(self):
        out = self.data.new_zeros(self.shape)
        for direction in range(3):
            out[direction] = self.dense_direction(direction)
        return out

    @property
    def stored_fraction(self):
        """Stored FP64 values relative to the dense 15-field layout."""
        dense = 15 * math.prod(self.owned_shape[1:])
        return self.data.numel() / dense if dense else 0.


def is_compact(aux):
    return isinstance(aux, CompactPMLAux)


def aux_isfinite_all(aux, finite=None):
    """0-d bool: every stored auxiliary value is finite.

    ``finite`` (e.g. a compiled ``lambda d: d.isfinite().all()``) evaluates the same predicate in
    one pass over the storage; the eager form runs isfinite's eq/abs/ne/mul chain and a reduction
    as five full passes, which on an edge slab's 1.8 GB compact buffer costs ~5 ms per stage."""
    data = aux.data if is_compact(aux) else aux
    if finite is not None and data.numel():
        return finite(data)
    return aux.isfinite_all() if is_compact(aux) else aux.isfinite().all()


def aux_abs_max(aux):
    return aux.abs_max() if is_compact(aux) else aux.abs().max()


def aux_empty_like(aux):
    import torch
    return aux.empty_like() if is_compact(aux) else torch.empty_like(aux)


def aux_direction_chunk(aux, direction, first, last):
    return aux.dense_direction(direction, first, last) if is_compact(aux) else aux[direction][:, first:last]


__all__ = ['AuxBox', 'CompactPMLAux', 'layer_intervals', 'plan_boxes', 'box_slices', 'is_compact',
           'aux_isfinite_all', 'aux_abs_max', 'aux_empty_like', 'aux_direction_chunk']
