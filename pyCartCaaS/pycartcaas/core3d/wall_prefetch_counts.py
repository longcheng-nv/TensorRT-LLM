"""Prefetch host route counts while the ordered device communicator advances the flow."""
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .wall_pose_counts import writable_counts


@dataclass
class PreparedCounts:
    pose: object = None
    ids: torch.Tensor | None = None
    request: tuple | None = None
    invalid: bool = False
    ready: object = None
    error: Exception | None = None


def prepare_counts(wall, time, host_group, invalidate):
    error = None
    try:
        invalid = invalidate() if callable(invalidate) else invalidate
        pose, ids = wall._operators(time)
        request = wall._request_layout(ids, pose)
        _, outgoing, _, writable, _ = request
        writes = writable_counts(writable, outgoing.cumsum(0)) if writable is not None else outgoing
        packet = torch.stack((outgoing, writes, outgoing.new_full(outgoing.shape, int(bool(invalid)))), dim=1).to(device="cpu", dtype=torch.int64)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        packet = torch.zeros((wall.world, 3), device="cpu", dtype=torch.int64)
        packet[:, 2] = 2
    incoming = torch.empty_like(packet)
    dist.all_to_all_single(incoming, packet, group=host_group)
    send, write_send = packet[:, :2].T.tolist()
    receive, write_recv, status = incoming.T.tolist()
    if 2 in status:
        errors = [None] * wall.world
        dist.all_gather_object(errors, error, group=host_group)
        detail = "; ".join(f"rank {i}: {v}" for i, v in enumerate(errors) if v)
        return PreparedCounts(error=RuntimeError(f"wall pose: {detail}"))
    return PreparedCounts(pose, ids, (request, send, receive, write_send, write_recv), 1 in status)


def finish_counts(wall, prepared):
    if prepared.error is not None:
        raise prepared.error
    if prepared.ready is not None:
        stream = torch.cuda.current_stream(wall.device)
        stream.wait_event(prepared.ready)
        for tensor in (prepared.ids, *prepared.request[0]):
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                tensor.record_stream(stream)
    if prepared.invalid:
        wall.route_support_certified = False
    # Payloads still use the original communicator and its normal peer order.
    route = wall._route(prepared.ids, prepared.pose, prepared=prepared.request)
    wall.prefetched_count_routes += 1
    return prepared.pose, route
