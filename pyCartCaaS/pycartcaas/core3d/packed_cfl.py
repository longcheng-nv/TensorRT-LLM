"""Reduce independent Cartesian CFL maxima together, preserving the native direction sum."""
import torch
import torch.distributed as dist

from .brick_wall import RotorWallOwners
from .distributed import DistributedSolver3D


def _maximum(solver, private_packet):
    # The ordinary reduction clones its input to protect public fields. This
    # packet was assembled for this invocation and has no other live readers.
    if getattr(solver._reduce, '__func__', None) is DistributedSolver3D._reduce:
        if solver.world_size > 1:
            dist.all_reduce(private_packet, op=dist.ReduceOp.MAX, group=solver.process_group)
        return private_packet
    return solver._reduce(private_packet, dist.ReduceOp.MAX)


def reduced_components(solver):
    cfg = solver.config
    state = solver.state
    cached = getattr(solver, '_les_dt_cache', None)
    due = cfg.les_model != 'none' and (cached is None or abs(state.iteration - cached[0]) >= cfg.les_dt_interval)
    reductions=getattr(solver,"_cfl_reductions",None)
    if due and reductions is not None and reductions.joint_supported(state.q):
        packet,padded=reductions.refresh(state.q)
        rates=packet[:4]
        parts=[packet]
    else:
        rates=solver._local_cfl(state.q)
        parts=[rates]
        if due:
            padded=solver._exchange(solver._volume_halo,state.q)
            parts.append(solver._max_diffusivity(padded).reshape(1))

    wall = solver.ib
    native = (type(wall) is RotorWallOwners
              and getattr(wall.maximum_wall_speed, '__func__', None) is RotorWallOwners.maximum_wall_speed)
    # A public wall callback can inspect the updated global diffusivity cache,
    # mutate physics settings or perform its own collectives. Leave it at its
    # original point. The MAX of the flag puts all ranks on the same path even
    # when only one rank installed such a callback.
    deferred = wall is not None and not native
    local_speed = wall.maximum_wall_speed(state.time) if native else float('-inf')
    parts.append(rates.new_tensor([local_speed, float(deferred)]))
    packet = _maximum(solver, torch.cat(parts))
    # Keep the existing three-element device sum before transferring the FP64
    # scalars. A host sum can round differently from the CUDA reduction.
    words = torch.cat((packet[:3].sum().reshape(1), packet[3:])).tolist()
    wave, diffusivity = words[:2]
    global_speed, needs_callback = words[-2:]
    if due:
        cached = solver._les_dt_cache = (state.iteration, words[2])
        if solver._capture_step_cfl:
            solver._step_cfl_face = padded
    if cfg.les_model != 'none':
        diffusivity = max(diffusivity, cached[1])
    solver._packed_cfl_calls = getattr(solver, '_packed_cfl_calls', 0) + 1
    solver._packed_cfl_refreshes = getattr(solver, '_packed_cfl_refreshes', 0) + int(due)
    if not needs_callback:
        return wave, diffusivity, global_speed if global_speed != float('-inf') else None

    def deferred_speed():
        speed = local_speed
        present = native
        if deferred and hasattr(solver.ib, 'maximum_wall_speed'):
            speed = solver.ib.maximum_wall_speed(solver.state.time)
            present = True
        packet = _maximum(solver, rates.new_tensor([speed, float(present)])).tolist()
        solver._packed_cfl_deferred = getattr(solver, '_packed_cfl_deferred', 0) + 1
        return packet[0] if packet[1] else None

    return wave, diffusivity, deferred_speed
