"""Exchange pose validity, requested rows, and return sizes in a single all-to-all."""
import torch


def writable_counts(mask, ends):
    origin = ends.new_zeros(1)
    prefix = torch.cat((origin, mask.cumsum(0, dtype=torch.int64)))
    return prefix[torch.cat((origin, ends))].diff()


def prepare(wall, time, invalidate):
    error = None
    try:
        pose, ids = wall._take(time)
        route = wall._request_layout(ids, pose)
        _, outgoing, _, writable, _ = route
        writes = writable_counts(writable, outgoing.cumsum(0)) if writable is not None else outgoing
        packet = torch.stack((outgoing, writes, outgoing.new_full(outgoing.shape, int(invalidate))), dim=1)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        packet = torch.zeros((wall.world, 3), dtype=torch.int64, device=wall.device)
        packet[:, 2] = 2
    from .wall_host_counts import transpose
    received = transpose(wall, packet)
    # Every receiver observes every sender's validity before forwarding any ID.
    # Counts are needed on the host by the variable-size P2P API in any event.
    counts = torch.cat((packet[:, :2].T, received.T), dim=0).tolist()
    send, write_send, receive, write_recv, flags = counts
    if 2 in flags:
        wall._raise_collective_error("wall pose", error)
    if 1 in flags:
        wall.route_support_certified = False
    return pose, ids, (route, send, receive, write_send, write_recv)
