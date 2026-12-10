"""Direction-split ADCF with a conservative pressure bound on each interface tile."""

from .cartesian_hosts import crosses_host
from math import prod, sqrt
from sys import float_info

import torch
import torch.distributed as dist

from .brick_dc import SparseBrickDC
from .brick_halo import exchange_faces


def _pressure_range(strip, gamma, tile):
    # Shape is [conservative variable, normal cell, flattened tangent].
    rho, mx, my, mz, energy = strip
    kinetic = (mx * (mx / rho) + my * (my / rho)) + mz * (mz / rho)
    pressure = (gamma - 1.0) * (energy - 0.5 * kinetic)
    pad = (-pressure.shape[-1]) % tile
    if pad:
        pressure = torch.cat((pressure, pressure[:, -1:].expand(-1, pad)), dim=1)
    pressure = pressure.reshape(pressure.shape[0], -1, tile)
    return torch.stack((pressure.amin(dim=(0, 2)), pressure.amax(dim=(0, 2))))


def quiet_pressure_interval(low, high, safe_ratio):
    # Bound both squared operands in the FP64 detector. Extremely small
    # thresholds or pressures beyond this safe range use the original words.
    if safe_ratio < 64 * float_info.epsilon:
        return torch.zeros_like(low, dtype=torch.bool)
    return (low >= 1e-145) & (high <= 1e145) & ((high - low) < low * safe_ratio)


class PressureGatedDC:
    """Exchange true FP64 halo values on tiles where a DC flux can be nonzero.

    The three-point pressure detector is (-1/4, 1/2, -1/4). If all relevant
    pressures lie in [L,H], both differences of adjacent detectors have
    magnitude at most H-L. For positive L and (H-L)^2/L^2 + 1e-16 below
    the threshold, every corresponding flux is zero. Six true interior
    planes on each side cover all sensors influencing the three boundary
    planes. Repeating the nearest plane keeps synthetic pressures in [L,H].
    """

    tile = 64

    def __init__(self, config, layout, like, group=None):
        if like.device.type != "cuda" or like.dtype != torch.float64:
            raise ValueError("The pressure-gated DC filter requires an FP64 CUDA grid")
        self.config, self.layout, self.group = config, layout, group
        self.raw_network_bytes = self.wire_bytes = 0
        self._active_network_tiles = self.network_tiles = 0
        self.offsets = torch.arange(self.tile, device=like.device)
        # A factor of two in amplitude leaves headroom for FP64 arithmetic in the detector.
        self.safe_ratio = 0.5 * sqrt(max(0.0, config.dc_filter_threshold - 1e-16))
        self.extents = []
        self.peers = []
        self.shapes = []
        for axis in range(3):
            extent = list(layout.bounds)
            extent[axis] = layout.padded_bounds(3)[axis]
            self.extents.append(tuple(extent))
            self.shapes.append((5, *(hi - lo for lo, hi in reversed(extent))))
            peers = {}
            for side in (-1, 1):
                peer = layout.peer(axis, side)
                if peer is not None:
                    global_rank = (
                        dist.get_global_rank(group, peer) if group is not None else peer
                    )
                    peers[side] = (
                        global_rank,
                        crosses_host(layout, peer),
                    )
            self.peers.append(peers)
        self._allocate(config, like)

    @property
    def active_network_tiles(self):
        return int(self._active_network_tiles)

    def _allocate(self, config, like):
        self.workspace = like.new_empty(max(map(prod, self.shapes)))
        self.operators = [None] * 3
        storage = None
        for axis in sorted(range(3), key=lambda j: prod(self.shapes[j]), reverse=True):
            op = SparseBrickDC(
                config, self.extents[axis], self.shapes[axis], like.device, storage
            )
            self.operators[axis] = op
            if storage is None:
                storage = op

    def _summary(self, strip):
        return _pressure_range(strip, self.config.gamma, self.tile)

    def _select(self, own, other, width):
        low = torch.minimum(own[0], other[0])
        high = torch.maximum(own[1], other[1])
        quiet = quiet_pressure_interval(low, high, self.safe_ratio)
        active = torch.nonzero(~quiet, as_tuple=True)[0]
        indices = (active[:, None] * self.tile + self.offsets).reshape(-1)
        if width % self.tile:
            indices = indices[indices < width]
        self.network_tiles += quiet.numel()
        self._active_network_tiles += active.numel()
        return indices

    def _payload(self, face, indices, side):
        return face.index_select(2, indices).contiguous()

    def _restore(self, ghost, indices, message, side):
        ghost.index_copy_(2, indices, message)

    def _ghosts(self, field, axis, quiet_sides=()):
        peers = self.peers[axis]
        dimension = 3 - axis
        length = field.shape[dimension]
        bounds, strips, first_exchange, local_faces = {}, {}, {}, {}
        for side, (peer, cross_node) in peers.items():
            if side in quiet_sides:
                nearest = field.narrow(dimension, 0 if side < 0 else length - 1, 1)
                shape = list(nearest.shape)
                shape[dimension] = 3
                local_faces[side] = nearest.expand(shape)
                continue
            if not cross_node:
                start = 0 if side < 0 else length - 3
                original = field.narrow(dimension, start, 3).contiguous()
                received = torch.empty_like(original)
                first_exchange[side] = (peer, original, received)
                local_faces[side] = received
                continue
            strip = field.narrow(dimension, 0 if side < 0 else length - 6, 6)
            strip = strip.movedim(dimension, 1).reshape(5, 6, -1)
            ranges = self._summary(strip)
            strips[side] = strip
            bounds[side] = (peer, ranges, torch.empty_like(ranges))
            first_exchange[side] = bounds[side]
        certificate=getattr(self,"pair_certificate",None)
        quiet=wire=None
        if certificate is None:
            exchange_faces(first_exchange, self.group)
        else:
            quiet,wire=certificate.exchange(axis,bounds,first_exchange,self.group)
        columns, payloads = {}, {}
        for side, (peer, own, other) in bounds.items():
            width = strips[side].shape[-1]
            if quiet is not None and quiet[side]:
                # Both original eight-column masks consist entirely of set bits.
                # active_columns therefore selects zero, irrespective of its range test.
                indices=certificate.empty
                self.network_tiles+=(width+7)//8
            else:
                indices = self._select(own, other, width)
            columns[side] = indices
            size = indices.numel()
            if size:
                true_face = strips[side].narrow(1, 0 if side < 0 else 3, 3)
                message = self._payload(true_face, indices, side)
                payloads[side] = (peer, message, torch.empty_like(message))
            self.wire_bytes += (own.nbytes if wire is None else wire[side]) + (message.nbytes if size else 0)
            self.raw_network_bytes += 5 * 3 * width * 8
        exchange_faces(payloads, self.group)
        for side, strip in strips.items():
            nearest = strip[:, :1] if side < 0 else strip[:, -1:]
            ghost = nearest.expand(-1, 3, -1)
            if side in payloads:
                ghost = ghost.contiguous()
                self._restore(ghost, columns[side], payloads[side][2], side)
            tangents = [n for j, n in enumerate(field.shape[1:]) if j != dimension - 1]
            local_faces[side] = ghost.reshape(5, 3, *tangents).movedim(1, dimension)
        if certificate is not None:
            certificate.commit(axis,quiet,wire,bounds,columns)
        return local_faces

    def _padded(self, field, axis):
        dimension = 3 - axis
        left = 3 if -1 in self.peers[axis] else 0
        length = field.shape[dimension]
        shape = self.shapes[axis]
        padded = self.workspace[: prod(shape)].view(shape)
        owned = padded.narrow(dimension, left, length)
        owned.copy_(field)
        for side, received in self._ghosts(field, axis).items():
            padded.narrow(dimension, 0 if side < 0 else left + length, 3).copy_(
                received
            )
        return padded, owned

    def apply_axis(self, result, axis):
        op = self.operators[axis]
        if self.peers[axis]:
            padded, owned = self._padded(result, axis)
            op(padded, directions=(axis,))
            result.copy_(owned)
        else:
            op(result, directions=(axis,))

    def __call__(self, values):
        result = values.clone()
        for axis in range(3):
            self.apply_axis(result, axis)
        return result
