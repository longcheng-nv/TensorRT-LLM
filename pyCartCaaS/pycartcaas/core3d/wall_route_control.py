"""An independent host communicator for geometry-only sparse wall requests."""
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class RoutedPose:
    pose: object = None
    route: object = None
    ready: object = None
    error: Exception | None = None


class HostRouteControl:
    def __init__(self, cells, group):
        self.group = group
        # Nonnegative cell IDs below 2^31 and their bitwise complements both
        # round-trip through signed int32, including the highest writable ID.
        self.dtype = torch.int32 if cells <= 2**31 else torch.int64

    def checked(self, operation, phase, invalidate=False):
        error = None
        result = None
        try:
            result = operation()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        status = torch.tensor(2 if error else int(invalidate), device="cpu", dtype=torch.int32)
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.group)
        code = int(status)
        if code == 2:
            gathered = [None] * dist.get_world_size(self.group)
            dist.all_gather_object(gathered, error, group=self.group)
            details = "; ".join(f"rank {i}: {msg}" for i, msg in enumerate(gathered) if msg)
            raise RuntimeError(f"{phase}: {details}")
        return result, code == 1

    def counts(self, outgoing):
        send = outgoing.cpu()
        receive = torch.empty_like(send)
        dist.all_to_all_single(receive, send, group=self.group)
        return send.tolist(), receive.tolist()

    def query(self, ids, send, receive):
        payload = ids.to(device="cpu", dtype=self.dtype)
        received = payload.new_empty(sum(receive))
        dist.all_to_all_single(received, payload, receive, send, group=self.group)
        return received.to(device=ids.device, dtype=torch.int64)
