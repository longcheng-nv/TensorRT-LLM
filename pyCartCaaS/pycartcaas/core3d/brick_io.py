"""Redistribute Cartesian blocks for the portable slab checkpoint and frame formats."""

from copy import copy
from dataclasses import replace

import torch
import torch.distributed as dist

from .brick_halo import BrickLayout
from .cartesian import _box_extent, _compact, _intersect, _local_slices
from .distributed import DistributedSolver3D
from .halo import SlabLayout
from .pml_compact import layer_intervals
from .solver import _torch_valid


def _regions(config, src, dst, direction):
    region = _intersect(src, dst)
    if any(a >= b for a, b in region):
        return []
    if direction is None:
        return [region]
    j = direction
    a, b = region[j]
    intervals = layer_intervals(config, j, owned_start=a, owned_stop=b)
    return [(*region[:j], (a + lo, a + hi), *region[j + 1 :]) for lo, hi in intervals]


def _view(state, owner, region, j):
    if j is None:
        return state.q[_local_slices(region, owner)]
    for box in state.pml_aux.boxes[j]:
        extent = _box_extent(box, owner)
        if extent[j][0] <= region[j][0] and extent[j][1] >= region[j][1]:
            return state.pml_aux.view(box)[_local_slices(region, extent)]
    raise ValueError("The requested auxiliary region has no owner")


def _transfer(config, src_state, src_layout, dst_state, dst_layout, group, with_aux):
    """Send each nonempty rectangle to its canonical owner. Only layer cells carry PML auxiliaries."""
    world = src_layout.world_size
    src_all = [replace(src_layout, rank=i).bounds for i in range(world)]
    dst_all = [replace(dst_layout, rank=i).bounds for i in range(world)]
    for j in ((None, 0, 1, 2) if with_aux else (None,)):
        outgoing = [
            [
                _view(src_state, src_layout.bounds, r, j)
                for r in _regions(config, src_layout.bounds, b, j)
            ]
            for b in dst_all
        ]
        incoming = [
            [
                _view(dst_state, dst_layout.bounds, r, j)
                for r in _regions(config, b, dst_layout.bounds, j)
            ]
            for b in src_all
        ]
        sends = [sum(v.numel() for v in row) for row in outgoing]
        receives = [sum(v.numel() for v in row) for row in incoming]
        buffers = [v.reshape(-1) for row in outgoing for v in row]
        # Communication and the portable checkpoint use the conservative
        # dtype, including ranks without any local PML elements.
        packed = torch.cat(buffers).to(dtype=src_state.q.dtype) if buffers else src_state.q.new_empty(0)
        if world == 1:
            data = packed
        else:
            data = src_state.q.new_empty(sum(receives))
            dist.all_to_all_single(data, packed, receives, sends, group=group)
        pos = 0
        for row in incoming:
            for v in row:
                v.copy_(data[pos : pos + v.numel()].reshape_as(v))
                pos += v.numel()


def slab_view(solver, *, with_aux, read_into=False):
    """A rank-local I/O view; no full-volume array and no compute workspace on the view."""
    c = solver.global_config
    block = solver.layout
    slab = BrickLayout(block.shape_xyz, (1, 1, block.world_size), block.rank)
    view = object.__new__(DistributedSolver3D)
    view.config = view.global_config = c
    view.rank, view.world_size, view.process_group = (
        solver.rank,
        solver.world_size,
        solver.process_group,
    )
    view.layout = SlabLayout(
        c.nz, c.ny, c.nx, block.rank, block.world_size, device=c.device
    )
    view.state = copy(solver.state)
    view.state.q = solver.state.q.new_empty(slab.owned_shape)
    view.state.x, view.state.y, view.state.z = (
        a[lo:hi] for a, (lo, hi) in zip(solver.global_axes, slab.bounds)
    )
    view.state.pml_aux = _compact(c, slab.bounds, view.state.q) if with_aux else None
    for key in (
        "boundary_signature",
        "last_dt",
        "last_ib",
        "initial_integrals",
        "global_axes",
        "reference",
        "_les_dt_cache",
    ):
        if hasattr(solver, key):
            setattr(view, key, getattr(solver, key))
    view.padded_q = view._halo_workspace = None
    view.pml_coefficients = solver.pml_coefficients
    view._local_valid = lambda q: _torch_valid(q, c.gamma)
    if not read_into:
        _transfer(
            c, solver.state, block, view.state, slab, solver.process_group, with_aux
        )
    return view


def import_slab(solver, view):
    layout = solver.layout
    slab = BrickLayout(layout.shape_xyz, (1, 1, layout.world_size), layout.rank)
    new = copy(solver.state)
    new.q = torch.empty_like(new.q)
    new.pml_aux = new.pml_aux.empty_like()
    _transfer(solver.config, view.state, slab, new, layout, solver.process_group, True)
    new.time, new.iteration = view.state.time, view.state.iteration
    solver._validate_coupled(new.q, new.pml_aux)
    solver.state = new
    solver.last_dt, solver.last_ib, solver.initial_integrals = (
        view.last_dt,
        view.last_ib,
        view.initial_integrals,
    )
    solver._les_dt_cache = getattr(view, "_les_dt_cache", None)
