"""Exchange only changed geometry keys on the normal wall communicator."""
import torch
import torch.distributed as dist


def symmetric_difference(a, b):
    # The two inputs are individually unique. After sorting, an element occurs
    # once exactly when both adjacent keys differ. No floating point arithmetic.
    if not a.numel():
        return b
    if not b.numel():
        return a
    joined = torch.sort(torch.cat((a, b))).values
    boundary = joined[1:] != joined[:-1]
    keep = torch.ones_like(joined, dtype=torch.bool)
    keep[:-1] &= boundary
    keep[1:] &= boundary
    return joined[keep]


def peer_keys(payload, counts):
    peers = torch.arange(len(counts), dtype=torch.int64, device=payload.device)
    ranks = torch.repeat_interleave(peers, counts, output_size=payload.numel())
    return torch.bitwise_or(ranks << 32, payload.to(torch.int64) & 0xffffffff)


class DeviceRequestHistory:
    """The last ordered sets are transport references independent of RK acceptance."""

    def __init__(self, group):
        self.group = group
        self.sent = self.received = None
        self.full_words = self.changed_words = self.poses = 0

    def exchange(self, signed_ids, outgoing):
        ids = torch.where(signed_ids >= 0, signed_ids, ~signed_ids)
        keys = peer_keys((ids << 1) | (signed_ids >= 0), outgoing)
        changed = keys if self.sent is None else symmetric_difference(self.sent, keys)
        counts = torch.bincount(changed >> 32, minlength=len(outgoing))
        # Absolute packets bound wire cost even when a blade is reassigned or
        # a formerly populated peer becomes empty. A complemented length tags them.
        absolute = counts >= outgoing
        sizes = torch.where(absolute, ~outgoing, counts)
        tx_counts = torch.stack((outgoing, sizes), dim=1)
        rx_counts = torch.empty_like(tx_counts)
        dist.all_to_all_single(rx_counts, tx_counts, group=self.group)
        tx, rx = torch.stack((tx_counts, rx_counts)).transpose(1,2).tolist()
        send, tx_sizes = tx
        receive, rx_sizes = rx
        tx_words = [~i if i<0 else i for i in tx_sizes]
        rx_words = [~i if i<0 else i for i in rx_sizes]
        if self.sent is None or all(t<0 or not n for n,t in zip(send,tx_sizes)):
            wire = keys
        elif any(t<0 for t in tx_sizes):
            kept = changed[~absolute[changed >> 32]]
            full = keys[absolute[keys >> 32]]
            wire = torch.sort(torch.cat((kept,full))).values
        else:
            wire = changed
        words = torch.empty(sum(rx_words), dtype=torch.int32, device=signed_ids.device)
        dist.all_to_all_single(words, wire.to(torch.int32), rx_words, tx_words, group=self.group)
        rx_abs = rx_counts[:,1] < 0
        diff = peer_keys(words, torch.where(rx_abs,~rx_counts[:,1],rx_counts[:,1]))
        if self.received is None or all(t<0 or not n for n,t in zip(receive,rx_sizes)):
            current = diff
        else:
            previous = self.received
            if any(t<0 for t in rx_sizes):
                previous = previous[~rx_abs[previous >> 32]]
            current = symmetric_difference(previous, diff)
        bits = current & 0xffffffff
        cells = bits >> 1
        requested = torch.where((bits & 1) != 0, cells, ~cells)
        self.sent, self.received = keys, current
        self.full_words += len(keys)
        self.changed_words += len(wire)
        self.poses += 1
        return send, receive, requested
