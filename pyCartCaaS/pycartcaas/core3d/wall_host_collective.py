"""Exchange small wall diagnostics on the host network after one device transfer."""
import numpy as np
import torch
import torch.distributed as dist


def fold_records(records, loads):
    """Apply the force sum and extrema to the gathered FP64 records."""
    forces = records[:, :loads]
    extrema = records[:, loads:]
    if np.any(~(np.abs(forces) < 1.e300 / len(records))) or np.isnan(extrema).any():
        return None
    maximum = np.max(extrema, axis=0)
    zero = maximum == 0.
    if zero.any():
        lanes = extrema[:, zero]
        positive = ((lanes == 0.) & ~np.signbit(lanes)).any(axis=0)
        negative = ((lanes == 0.) & np.signbit(lanes)).any(axis=0)
        if (positive & negative).any():
            return None
    total = forces[0].copy()
    for row in forces[1:]:
        np.add(total, row, out=total)
    return np.concatenate((total, maximum))


class HostWallCollective:
    def __init__(self, group, host_group):
        self.group = group
        self.host_group = host_group
        self.world = dist.get_world_size(host_group)
        self.buffers = {}
        self.calls = 0

    def result(self, sums, maxima, kickoff=None):
        count = sums.numel() + maxima.numel()
        key = (count, sums.device)
        if key not in self.buffers:
            packet = sums.new_empty(count)
            host = torch.empty(count, dtype=torch.float64, device="cpu", pin_memory=sums.is_cuda)
            peers = torch.empty(self.world * count, dtype=torch.float64, device="cpu")
            self.buffers[key] = packet, host, peers
        packet, host, peers = self.buffers[key]
        torch.cat((sums, maxima), out=packet)
        host.copy_(packet)
        work = dist.all_gather_into_tensor(peers, host, group=self.host_group, async_op=True)
        if kickoff is not None:
            kickoff()
        work.wait()
        self.calls += 1
        values = fold_records(peers.numpy().reshape(self.world, count), sums.numel())
        if values is None:
            from .wall_mixed_collective import native_wall_reductions
            return native_wall_reductions(self.group, sums, maxima)
        return values
