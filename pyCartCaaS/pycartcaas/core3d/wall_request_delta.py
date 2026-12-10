"""Lossless peer-to-peer differences of signed, sorted moving-wall cell requests."""
from itertools import accumulate

import numpy as np
import torch
import torch.distributed as dist

from .wall_route_control import HostRouteControl

EMPTY = np.empty(0, dtype=np.uint32)
ABSOLUTE, TOGGLES, RUNS = range(3)


def request_keys(values):
    ids = np.where(values >= 0, values, ~values).astype(np.uint32)
    return (ids << np.uint32(1)) | (values >= 0)


def signed_requests(keys):
    ids = (keys >> np.uint32(1)).astype(np.int32)
    return np.where(keys & 1, ids, ~ids)


def encode_request(keys, previous):
    """A change of write permission toggles both the old key and the new key."""
    if not len(keys):
        return ABSOLUTE, EMPTY
    toggles = np.setxor1d(keys, previous, assume_unique=True) if len(previous) else keys
    if 4*len(toggles) < len(keys):
        return TOGGLES, toggles
    # A run has the same permission and consecutive cell IDs. Compare without
    # overflowing the final uint32 key. Absolute input is in strictly sorted order.
    starts = np.r_[0, np.flatnonzero(np.diff(keys) != 2) + 1]
    if 2*len(starts) < min(len(keys), len(toggles)):
        packet = np.empty(2*len(starts), dtype=np.uint32)
        packet[::2] = keys[starts]
        packet[1::2] = np.diff(np.r_[starts, len(keys)])
        return RUNS, packet
    return (TOGGLES, toggles) if len(toggles) < len(keys) else (ABSOLUTE, keys)


def decode_request(mode, packet, previous, rows):
    if mode == ABSOLUTE:
        keys = packet.copy()
    elif mode == TOGGLES:
        keys = np.setxor1d(previous, packet, assume_unique=True)
    elif mode == RUNS and not len(packet) % 2:
        lengths = packet[1::2].astype(np.int64)
        if not lengths.size or lengths.sum() != rows or not lengths.all():
            raise ValueError("Invalid moving-wall run lengths")
        starts = lengths.cumsum() - lengths
        offsets = np.repeat(packet[::2] - 2*starts.astype(np.uint32), lengths)
        keys = offsets + 2*np.arange(rows, dtype=np.uint32)
    else:
        raise ValueError("Invalid moving-wall request mode")
    if len(keys) != rows or np.any(keys[1:] <= keys[:-1]):
        raise ValueError("Inconsistent moving-wall request set")
    return keys


class DeltaHostRouteControl(HostRouteControl):
    """The independent geometry group owns both copies of each peer's last set."""

    def __init__(self, cells, group):
        super().__init__(cells, group)
        if self.dtype != torch.int32:
            raise ValueError("Differential wall requests require global IDs below 2^31")
        self.sent = {}
        self.received = {}
        self.full_bytes = self.payload_bytes = 0

    def exchange_requests(self, values, outgoing):
        send = outgoing.tolist()

        def encode():
            keys = request_keys(values.to(device='cpu', dtype=torch.int32).numpy())
            index = list(accumulate(send, initial=0))
            new = {}
            packets, metadata = [], []
            for peer, count in enumerate(send):
                current = keys[index[peer]:index[peer+1]]
                if count:
                    new[peer] = current
                mode, words = encode_request(current, self.sent.get(peer, EMPTY))
                packets.append(words)
                metadata.append((count, (len(words) << 2) | mode))
            payload = torch.from_numpy(np.concatenate(packets).view(np.int32))
            return new, torch.tensor(metadata, dtype=torch.int64), payload

        (sent, tx, payload), _ = self.checked(encode, "encode wall requests")
        rx = torch.empty_like(tx)
        dist.all_to_all_single(rx, tx, group=self.group)
        receive = rx[:, 0].tolist()
        tx_words = (tx[:, 1] >> 2).tolist()
        rx_words = (rx[:, 1] >> 2).tolist()
        output = torch.empty(sum(rx_words), dtype=torch.int32)
        dist.all_to_all_single(output, payload, rx_words, tx_words, group=self.group)

        def decode():
            raw = output.numpy().view(np.uint32)
            index = list(accumulate(rx_words, initial=0))
            new = {}
            for peer, count in enumerate(receive):
                words = raw[index[peer]:index[peer+1]]
                if count or len(words):
                    new[peer] = decode_request(int(rx[peer, 1]) & 3, words,
                                               self.received.get(peer, EMPTY), count)
            keys = np.concatenate(list(new.values())) if new else EMPTY
            result = torch.from_numpy(signed_requests(keys)).to(device=values.device, dtype=torch.int64)
            return new, result

        (received, result), _ = self.checked(decode, "decode wall requests")
        self.sent, self.received = sent, received
        self.full_bytes += 4*sum(send)
        self.payload_bytes += 4*sum(tx_words)
        return send, receive, result
