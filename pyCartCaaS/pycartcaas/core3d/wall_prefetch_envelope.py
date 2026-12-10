"""Verify the current wall support on the geometry worker while the flow advances."""
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class EnvelopePose:
    pose: object = None
    ids: object = None
    positions: object = None
    route: object = None
    invalid: bool = False
    error: object = None
    ready: object = None


def prepare(wall, time, frozen, group, invalid):
    keys, route, lookup = frozen
    result = EnvelopePose()
    error = None
    try:
        result.invalid = invalid()
        result.pose, result.ids = wall._operators(time)
        miss = True
        if keys is not None:
            result.positions, valid = wall._route_envelope._lookup_positions(
                wall, result.pose, result.ids, keys, lookup)
            miss = not bool(valid.item())
        status = [0, int(miss), int(result.invalid)]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = [1, 1, 0]
    control = torch.tensor(status, dtype=torch.int32, device="cpu")
    dist.all_reduce(control, op=dist.ReduceOp.MAX, group=group)
    failure, miss, invalid_support = control.tolist()
    if failure:
        messages = [None] * wall.world
        dist.all_gather_object(messages, error, group=group)
        result.error = RuntimeError("wall pose: " + "; ".join(
            f"rank {i}: {msg}" for i,msg in enumerate(messages) if msg))
    if not miss:
        result.route = route
    result.invalid = bool(invalid_support)
    return result


def finish(wall, prepared):
    if prepared.error is not None:
        raise prepared.error
    if prepared.ready is not None:
        stream = torch.cuda.current_stream(wall.device)
        stream.wait_event(prepared.ready)
        for tensor in (prepared.ids, prepared.positions):
            if tensor is not None and tensor.is_cuda:
                tensor.record_stream(stream)
    if prepared.invalid:
        wall.route_support_certified = False
    env = wall._route_envelope
    if prepared.route is not None:
        env.reuses += 1
        env.prefetched_reuses += 1
        return env._bind(prepared.pose, prepared.positions, direct=env.use_bitmap), prepared.route
    # A preceding RK pose may have built a better route after the worker took
    # its snapshot. Test it collectively before paying for another rebuild.
    return env.select(wall, prepared.pose, prepared.ids)
