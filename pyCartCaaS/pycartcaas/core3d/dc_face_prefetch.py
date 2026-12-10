"""Send previously requested DC pencils alongside the current pressure certificate."""

from math import prod

import torch
import torch.nn.functional as F

from .brick_halo import exchange_faces


def _indices(flags):
    return torch.nonzero(flags.reshape(-1), as_tuple=True)[0]


class DCColumnPrefetch:
    """Peers derive the same forecast from their last completed summary pair."""

    def __init__(self, radius):
        self.radius = radius
        self.predicted = {}
        self.remote_frames = self.first_flight_hits = self.repair_frames = self.padding_bytes = 0

    def _next(self, active, shape, selected):
        if not self.radius or not selected.numel():
            return selected
        r = self.radius
        nearby = F.max_pool2d(active.reshape(1, 1, *shape).float(), 2*r+1, stride=1, padding=r)
        return _indices(nearby)

    @staticmethod
    def _first(summary, data):
        if data is None:
            return summary
        # The FP64 matrix starts at an eight-byte boundary independently of
        # the last partial eight-column summary group.
        header = (summary.numel()+7) & ~7
        packet = summary.new_empty(header + data.nbytes)
        packet[:summary.numel()].copy_(summary)
        packet[summary.numel():header].zero_()
        packet[header:].copy_(data.view(torch.uint8).reshape(-1))
        return packet

    def ghosts(self, dc, q, axis, quiet_sides):
        dim = 3-axis
        length = q.shape[dim]
        tangents = tuple(n for j,n in enumerate(q.shape[1:], 1) if j != dim)
        columns = prod(tangents)
        first, remote, local = {}, {}, {}
        for side, (peer, cross_node) in dc.peers[axis].items():
            if side in quiet_sides:
                nearest = q.narrow(dim, 0 if side < 0 else length-1, 1)
                size = list(nearest.shape)
                size[dim] = 3
                local[side] = nearest.expand(size)
                continue
            if not cross_node:
                send = q.narrow(dim, 0 if side < 0 else length-3, 3).contiguous()
                received = torch.empty_like(send)
                first[side] = (peer, send, received)
                local[side] = received
                continue
            strip = q.narrow(dim, 0 if side < 0 else length-6, 6).movedim(dim,1).reshape(5,6,columns)
            summary = dc._summary(strip)
            face = strip.narrow(1, 0 if side < 0 else 3, 3)
            predicted = self.predicted.get((axis,side))
            data = dc._payload(face,predicted,side) if predicted is not None and predicted.numel() else None
            packet = self._first(summary, data)
            first[side] = (peer,packet,torch.empty_like(packet))
            remote[side] = (strip,face,summary,predicted)
            self.remote_frames += 1
            if data is not None:
                self.padding_bytes += packet.nbytes-summary.nbytes-data.nbytes
        exchange_faces(first, dc.group)
        repairs, plans, future = {}, {}, {}
        for side, (strip,face,own,predicted) in remote.items():
            peer,send,received = first[side]
            active = dc._active_flags(own, received[:own.numel()], columns).reshape(-1)[:columns]
            selected = _indices(active)
            future[axis,side] = self._next(active,tangents,selected)
            if not selected.numel():
                missing = selected
                loc = missing_slots = None
            elif predicted is None or not predicted.numel():
                missing = selected
                loc = missing_slots = None
            else:
                # Both vectors are sorted, including after dilation. Restore exactly
                # the native selected entries even if we sent extra columns early.
                loc = torch.searchsorted(predicted, selected).clamp_max_(predicted.numel()-1)
                missing_slots = _indices(predicted.index_select(0,loc) != selected)
                missing = selected.index_select(0,missing_slots)
            self.first_flight_hits += selected.numel() - missing.numel()
            if missing.numel():
                msg = dc._payload(face,missing,side)
                repairs[side] = (peer,msg,torch.empty_like(msg))
                self.repair_frames += 1
            dc.wire_bytes += send.nbytes + (repairs[side][1].nbytes if side in repairs else 0)
            dc.raw_network_bytes += 5*3*columns*8
            plans[side] = (selected,loc,missing_slots)
        exchange_faces(repairs, dc.group)
        for side, (strip,face,own,predicted) in remote.items():
            selected,loc,missing_slots = plans[side]
            nearest = strip[:, :1] if side < 0 else strip[:, -1:]
            ghost = nearest.expand(-1,3,-1)
            if selected.numel():
                if loc is None:
                    data = repairs[side][2]
                else:
                    start = (own.numel()+7) & ~7
                    early = first[side][2][start:].view(torch.float64).reshape(11,-1)
                    data = early.index_select(1,loc)
                    if side in repairs:
                        data.index_copy_(1,missing_slots,repairs[side][2])
                ghost = ghost.contiguous()
                dc._restore(ghost,selected,data,side)
            local[side] = ghost.reshape(5,3,*tangents).movedim(1,dim)
        self.predicted.update(future)
        return local
