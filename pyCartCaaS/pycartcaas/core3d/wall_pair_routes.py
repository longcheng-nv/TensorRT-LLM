"""Exchange two known SSPRK wall-query schedules in one count round and one ID round."""
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .wall_pose_counts import writable_counts


@dataclass
class PoseRequests:
    pose: object = None
    ids: object = None
    request: object = None
    bad: bool = False
    error: str | None = None
    invalid: bool = False
    prepared: object = None
    received: object = None

    def route(self, wall):
        if self.bad:
            wall._raise_collective_error("wall pose", self.error)
        if self.invalid:
            wall.route_support_certified = False
        return self.pose, wall._route(
            self.ids, self.pose, prepared=self.prepared, queried=self.received
        )


def exchange(wall, times, invalidate):
    """Preserve each pose's peer order, writable tags and error at consumption."""
    records = []
    packets = []
    for time in times:
        rec = PoseRequests()
        try:
            rec.pose, rec.ids = wall._take(time)
            rec.request = wall._request_layout(rec.ids, rec.pose)
            _, out, _, writable, _ = rec.request
            writes = writable_counts(writable, out.cumsum(0)) if writable is not None else out
            packet = torch.stack((out, writes, torch.full_like(out, int(invalidate))), dim=1)
        except Exception as exc:
            rec.error = f"{type(exc).__name__}: {exc}"
            packet = torch.zeros((wall.world,3), device=wall.device, dtype=torch.int64)
            packet[:,2] = 2
        packets.append(packet)
        records.append(rec)
    use_delta = getattr(wall, "_pair_delta", False)
    use_runs = getattr(wall, "_pair_runs", False)
    encoded = None
    if use_delta:
        lengths = ~packets[1][:,0]
        if all(rec.request is not None and rec.error is None for rec in records):
            if use_runs:
                from .wall_pair_runs import encode
            else:
                from .wall_pair_delta import encode
            lengths, encoded = encode(records[0].request,records[1].request)
        packets = [torch.cat((p, size[:,None]),dim=1)
                   for p,size in zip(packets,(packets[0][:,0],lengths))]
    tx = torch.stack(packets, dim=1)
    from .wall_host_counts import transpose
    rx = transpose(wall, tx)
    # The original variable-size exchange needs peer sizes on the host. Read
    # the complete pair of schedules together, including each sender's status.
    local, remote = torch.stack((tx, rx)).permute(0,2,3,1).tolist()
    send = []
    receive = []
    chunks = []
    dtype = torch.int32 if wall._compact_requests else torch.int64
    for k, rec in enumerate(records):
        outgoing, write_out, _ = local[k][:3]
        incoming, write_in, flags = remote[k][:3]
        rec.bad, rec.invalid = 2 in flags, 1 in flags
        if rec.bad:
            outgoing = incoming = [0]*wall.world
            payload = torch.empty(0, device=wall.device, dtype=dtype)
        else:
            rec.prepared = rec.request, outgoing, incoming, write_out, write_in
            payload = rec.request[2].to(dtype)
            if use_delta and k==1:
                if encoded is not None:
                    payload=encoded
                outgoing=[~n if n<0 else n for n in local[k][3]]
                incoming=[~n if n<0 else n for n in remote[k][3]]
                if use_runs:payload=payload[:sum(outgoing)]
        send.append(outgoing)
        receive.append(incoming)
        chunks.append(torch.split(payload, outgoing))
    if records[0].bad:
        return dict(zip(times, records))
    tx_ids = torch.cat([piece for pair in zip(*chunks) for piece in pair])
    send_both = [a+b for a,b in zip(*send)]
    receive_both = [a+b for a,b in zip(*receive)]
    rx_ids = tx_ids.new_empty(sum(receive_both))
    dist.all_to_all_single(rx_ids, tx_ids, receive_both, send_both, group=wall.group)
    sizes = [n for pair in zip(*receive) for n in pair]
    pieces = torch.split(rx_ids, sizes)
    for k, rec in enumerate(records):
        if not rec.bad:
            words = torch.cat(pieces[k::2])
            if use_delta and k==1:
                if use_runs:
                    from .wall_pair_runs import decode
                    rec.received=decode(records[0].received,receive[0],words,remote[k][3],rec.prepared[2])
                else:
                    from .wall_pair_delta import decode
                    rec.received=decode(records[0].received,receive[0],words,remote[k][3])
                if rec.received.numel()!=sum(rec.prepared[2]):
                    raise RuntimeError("Incorrect reconstructed wall request count")
            else:
                rec.received = words.to(torch.int64)
    if use_delta:
        wall.paired_pose_full_second_words+=sum(records[1].prepared[1]) if not records[1].bad else 0
        wall.paired_pose_wire_second_words+=sum(send[1])
    return dict(zip(times, records))
