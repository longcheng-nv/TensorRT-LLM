"""Variable-length lossless exchange with a receiver-known first-frame capacity."""

import torch
import torch.distributed as dist


def prefix_capacity(previous, maximum):
    if previous is None:
        return 0
    n = abs(previous)
    # Reserve the last packet's small-frame size and 95% of its excess.
    # Both endpoints learned the same signed byte count at the previous call.
    estimate = n - max(0, n - 32768) // 20
    return min(maximum, ((estimate + 15) // 16) * 16)


class PrefixChannel:
    def __init__(self, codec):
        self.codec = codec
        self.previous_tx = self.previous_rx = None
        self.tx = self.rx = None

    def _frame(self, capacity, sending):
        attr = "tx" if sending else "rx"
        storage = getattr(self, attr)
        needed = capacity + 8
        if storage is None or len(storage) < needed:
            size = min(len(self.codec.send_raw) + 8, 1 << (needed - 1).bit_length())
            storage = self.codec.send_raw.new_empty(size)
            setattr(self, attr, storage)
        return storage[:needed]

    def first(self, actual):
        c = self.codec
        self.tx_capacity = prefix_capacity(self.previous_tx, len(c.send_raw))
        self.rx_capacity = prefix_capacity(self.previous_rx, len(c.recv_raw))
        tx = self._frame(self.tx_capacity, True)
        rx = self._frame(self.rx_capacity, False)
        encoded = c.pack(actual)
        n = min(self.tx_capacity, len(encoded))
        tx[:8].view(torch.int64).copy_(c.count)
        tx[8:8+n].copy_(encoded[:n])
        if n != self.tx_capacity:
            tx[8+n:].zero_()
        return tx, rx, encoded

    def finish(self, rx, actual, peer_size):
        target = self.codec.receive(peer_size)
        n = min(len(target), self.rx_capacity)
        target[:n].copy_(rx[8:8+n])
        self.previous_tx, self.previous_rx = actual, peer_size
        return target[n:]


def exchange_prefix(packets, channels, counts, group, exchange):
    controls = packets.copy()
    directions = list(channels)
    local_sizes = counts[::2].tolist()
    saved = {}
    for side, actual in zip(directions, local_sizes):
        channel = channels[side]
        tx, rx, encoded = channel.first(actual)
        peer = packets[side][0]
        controls[side] = (peer, tx, rx)
        saved[side] = (peer, rx, encoded)
    exchange(controls)
    for side, (_, rx, _) in saved.items():
        channels[side].codec.peer_count.copy_(rx[:8].view(torch.int64))
    peer_sizes = counts[1::2].tolist()
    tails = {}
    raw_bytes = sent_bytes = one_flight = 0
    for side, actual, peer_size in zip(directions, local_sizes, peer_sizes):
        channel = channels[side]
        peer, rx, encoded = saved[side]
        incoming = channel.finish(rx, actual, peer_size)
        outgoing = encoded[channel.tx_capacity:]
        tails[side] = (peer, outgoing, incoming)
        raw_bytes += len(channel.codec.send_raw)
        sent_bytes += 8 + max(channel.tx_capacity, abs(actual))
        one_flight += not incoming.numel() and not outgoing.numel()
    # In the periodic two-rank case both sides have the same physical peer.
    # Pair the positive and negative directions exactly as in exchange_faces.
    ops = []
    for side in (-1, 1):
        if side in tails and tails[side][1].numel():
            peer, data, _ = tails[side]
            ops.append(dist.P2POp(dist.isend, data, peer, group))
        if -side in tails and tails[-side][2].numel():
            peer, _, data = tails[-side]
            ops.append(dist.P2POp(dist.irecv, data, peer, group))
    if ops:
        for request in dist.batch_isend_irecv(ops):
            request.wait()
    for side, size in zip(directions, peer_sizes):
        channels[side].codec.unpack(size)
    return raw_bytes, sent_bytes, one_flight
