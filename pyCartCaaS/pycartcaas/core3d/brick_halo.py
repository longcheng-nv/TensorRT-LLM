"""Cartesian owner map and staged face exchange including edges and corners."""

from .cartesian_hosts import crosses_host
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from functools import cached_property
from math import prod
from numbers import Integral
import os

import numpy as np
import torch
import torch.distributed as dist


PREDICTIVE_CODECS = {
    "predictive-bitcomp": "Bitcomp",
    "predictive-lz4": "LZ4",
    "predictive-zstd": "Zstd",
    "predictive-zstd-temporal": "ZstdTemporal",
}


def _coords(rank, shape):
    return (rank % shape[0], rank // shape[0] % shape[1], rank // (shape[0] * shape[1]))


def _linear(coords, shape):
    return coords[0] + shape[0] * (coords[1] + shape[1] * coords[2])


def normalize_brick_rank_map(values, world_size):
    if values is None:
        return None
    if isinstance(values, (Mapping, Set)):
        raise ValueError(
            "brick_rank_map must be an ordered integer permutation of all ranks"
        )
    try:
        mapping = tuple(values)
    except TypeError as exc:
        raise ValueError(
            "brick_rank_map must be an integer permutation of all ranks"
        ) from exc
    if (
        len(mapping) != world_size
        or any(isinstance(r, bool) or not isinstance(r, Integral) for r in mapping)
        or set(mapping) != set(range(world_size))
    ):
        raise ValueError("brick_rank_map must be an integer permutation of all ranks")
    return tuple(int(r) for r in mapping)


def exchange_faces(packets, group):
    """Ordered positive/negative directions also match a repeated periodic peer."""
    operations = []
    for direction in (-1, 1):
        if direction in packets:
            peer, send, _ = packets[direction]
            operations.append(dist.P2POp(dist.isend, send, peer, group))
        if -direction in packets:
            peer, _, receive = packets[-direction]
            operations.append(dist.P2POp(dist.irecv, receive, peer, group))
    if operations:
        for request in dist.batch_isend_irecv(operations):
            request.wait()


@dataclass(frozen=True)
class _BrickGeometry:
    node_grid: tuple
    coords: tuple
    bounds: tuple
    peers: tuple
    padded: dict
    owned: dict


@dataclass(frozen=True)
class BrickLayout:
    shape_xyz: tuple
    partitions: tuple
    rank: int
    periodic: tuple = ()
    ranks_per_node_xyz: tuple = (1, 1, 1)
    # Entry g assigns the usual x-fast, node-blocked brick g to a process-group rank.
    brick_rank_map: tuple | None = field(default=None, kw_only=True)
    # Physical process-group membership; geometric ownership is independent.
    physical_host_ids: tuple | None = field(default=None, kw_only=True)

    _geometry = None

    def __post_init__(self):
        for shape in (self.shape_xyz, self.partitions, self.ranks_per_node_xyz):
            if len(shape) != 3 or any(type(v) is not int or v < 1 for v in shape):
                raise ValueError("Cartesian dimensions must be three positive integers")
        if any(p % b for p, b in zip(self.partitions, self.ranks_per_node_xyz)):
            raise ValueError(
                "The intra-node Cartesian grid must divide the process grid"
            )
        if not 0 <= self.rank < prod(self.partitions):
            raise ValueError("Rank is outside the Cartesian grid")
        if self.physical_host_ids is not None:
            ids=tuple(self.physical_host_ids)
            if len(ids)!=prod(self.partitions) or any(type(i) is not int or i<0 for i in ids):
                raise ValueError("Physical host membership must give every rank one nonnegative host index")
            object.__setattr__(self,"physical_host_ids",ids)
        if self.brick_rank_map is not None:
            object.__setattr__(
                self,
                "brick_rank_map",
                normalize_brick_rank_map(self.brick_rank_map, self.world_size),
            )

        if type(self) is BrickLayout and os.getenv("PCC_BRICK_GEOMETRY_CACHE") == "1":
            self._prepare_geometry()

    def _prepare_geometry(self):
        if (any(type(values) is not tuple for values in
                (self.shape_xyz, self.partitions, self.ranks_per_node_xyz, self.periodic))
                or type(self.rank) is not int or any(type(axis) is not str for axis in self.periodic)):
            return
        widths = (3, 6, 12)
        data = _BrickGeometry(self.node_grid, self.coords, self.bounds,
                              tuple((self.peer(j, -1), self.peer(j, 1)) for j in range(3)),
                              {n: self.padded_bounds(n) for n in widths},
                              {n: self.owned_slices(n) for n in widths})
        object.__setattr__(self, "_geometry", data)

    @property
    def world_size(self):
        return prod(self.partitions)

    @property
    def node_grid(self):
        if self._geometry is not None:
            return self._geometry.node_grid
        return tuple(p // b for p, b in zip(self.partitions, self.ranks_per_node_xyz))

    @cached_property
    def geometric_rank(self):
        if self.brick_rank_map is None:
            return self.rank
        return self.brick_rank_map.index(self.rank)

    @cached_property
    def _numpy_rank_table(self):
        return np.asarray(self.brick_rank_map, dtype=np.int64)

    @cached_property
    def _torch_rank_tables(self):
        return {}

    @property
    def coords(self):
        if self._geometry is not None:
            return self._geometry.coords
        block = self.ranks_per_node_xyz
        node = _coords(self.geometric_rank // prod(block), self.node_grid)
        local = _coords(self.geometric_rank % prod(block), block)
        return tuple(c * b + i for c, b, i in zip(node, block, local))

    def rank_at(self, coords):
        b = self.ranks_per_node_xyz
        geometric = _linear(
            tuple(i // v for i, v in zip(coords, b)), self.node_grid
        ) * prod(b) + _linear(tuple(i % v for i, v in zip(coords, b)), b)
        if self.brick_rank_map is None:
            return geometric
        if isinstance(geometric, torch.Tensor):
            table = self._torch_rank_tables.get(geometric.device)
            if table is None:
                table = torch.tensor(
                    self.brick_rank_map, device=geometric.device, dtype=torch.int64
                )
                self._torch_rank_tables[geometric.device] = table
            return table[geometric]
        if isinstance(geometric, np.ndarray):
            return self._numpy_rank_table[geometric]
        return self.brick_rank_map[geometric]

    def cuts(self, j):
        n, p = self.shape_xyz[j], self.partitions[j]
        size, extra = divmod(n, p)
        return tuple(i * size + min(i, extra) for i in range(p + 1))

    @property
    def bounds(self):
        if self._geometry is not None:
            return self._geometry.bounds
        return tuple(self.cuts(j)[c : c + 2] for j, c in enumerate(self.coords))

    @property
    def owned_shape(self):
        return (5, *(hi - lo for lo, hi in reversed(self.bounds)))

    def peer(self, j, side):
        if (self._geometry is not None and type(j) is int and 0 <= j < 3
                and type(side) is int and side in (-1, 1)):
            return self._geometry.peers[j][side == 1]
        if self.partitions[j] == 1:
            return None
        coords = list(self.coords)
        c = coords[j] + side
        if not 0 <= c < self.partitions[j] and "xyz"[j] not in self.periodic:
            return None
        coords[j] = c % self.partitions[j]
        return self.rank_at(coords)

    def padded_bounds(self, width):
        if self._geometry is not None and type(width) is int and width in self._geometry.padded:
            return self._geometry.padded[width]
        return tuple(
            (
                lo - width * (self.peer(j, -1) is not None),
                hi + width * (self.peer(j, 1) is not None),
            )
            for j, (lo, hi) in enumerate(self.bounds)
        )

    def owned_slices(self, width):
        if self._geometry is not None and type(width) is int and width in self._geometry.owned:
            return self._geometry.owned[width]
        return tuple(
            slice(lo - a, hi - a)
            for (lo, hi), (a, b) in reversed(
                tuple(zip(self.bounds, self.padded_bounds(width)))
            )
        )

    def owners(self, ids):
        """Rank owning each global, x-fast flattened cell ID, on the input device."""
        nx, ny, _ = self.shape_xyz
        axes = (ids % nx, (ids // nx) % ny, ids // (nx * ny))
        if isinstance(ids, torch.Tensor):
            coords = [
                torch.bucketize(
                    axis.contiguous(), ids.new_tensor(self.cuts(j)[1:-1]), right=True
                )
                for j, axis in enumerate(axes)
            ]
        else:
            coords = [
                np.searchsorted(self.cuts(j)[1:-1], axis, side="right")
                for j, axis in enumerate(axes)
            ]
        return self.rank_at(coords)

    def local_indices(self, ids):
        nx, ny, _ = self.shape_xyz
        (x, _), (y, _), (z, _) = self.bounds
        return ids // (nx * ny) - z, (ids // nx) % ny - y, ids % nx - x


def node_block_from_hosts(
    shape_xyz, partitions, periodic, hosts, width=6, *, layout_factory=BrickLayout, allow_unequal=False
):
    """Choose a host block minimizing the slowest node's outbound staged halo bytes."""
    from itertools import groupby, product

    groups = [(host, len(tuple(ranks))) for host, ranks in groupby(hosts)]
    if len(hosts) != prod(partitions) or not groups:
        raise ValueError("Host placement must cover the Cartesian grid")
    if not allow_unequal and (len({host for host, _ in groups}) != len(groups)
                             or len({n for _, n in groups}) != 1):
        raise ValueError(
            "Automatic block selection requires equal, contiguous ranks per host"
        )
    from math import gcd
    node_size = gcd(*(n for _,n in groups)) if allow_unequal else groups[0][1]
    host_index = {name:i for i,name in enumerate(dict.fromkeys(hosts))}
    factors = [
        [
            n
            for n in range(1, min(p, node_size) + 1)
            if p % n == 0 and node_size % n == 0
        ]
        for p in partitions
    ]
    candidates = [block for block in product(*factors) if prod(block) == node_size]
    if not candidates and allow_unequal:
        candidates=[(1,1,1)]
    if not candidates:
        raise ValueError("No Cartesian node block fits the observed ranks per host")

    def score(block):
        cells = [0] * len(host_index)
        for rank in range(len(hosts)):
            layout = layout_factory(shape_xyz, partitions, rank, periodic, block)
            extent = [hi - lo for lo, hi in layout.bounds]
            for axis in range(3):
                peers = [layout.peer(axis, side) for side in (-1, 1)]
                area = prod(n for j, n in enumerate(extent) if j != axis)
                remote = sum(
                    peer is not None and hosts[rank] != hosts[peer] for peer in peers
                )
                cells[host_index[hosts[rank]]] += remote * width * area
                extent[axis] += width * sum(peer is not None for peer in peers)
        return max(cells), sum(cells), block

    return min(candidates, key=score)


class BrickExchange:
    """Three ordered Cartesian sweeps. Later faces include earlier ghosts."""

    def __init__(
        self,
        layout,
        like,
        width=6,
        group=None,
        *,
        compress_inter_node=False,
        codec_workspace=None,
        filter_transport=None,
    ):
        self.layout, self.group = layout, group
        if compress_inter_node not in (False, True, "byteplane", *PREDICTIVE_CODECS):
            raise ValueError(f"Unknown inter-node halo codec {compress_inter_node!r}")
        if any(
            layout.shape_xyz[j] // p < width
            for j, p in enumerate(layout.partitions)
            if p > 1
        ):
            raise ValueError("Every split block must own at least a halo width")
        self.owned = layout.owned_slices(width)
        ext = layout.padded_bounds(width)
        self.shape = (like.shape[0], *(b - a for a, b in reversed(ext)))
        self.out = like.new_empty(self.shape)
        self.sweeps = []
        self.sent_bytes = 0
        self.codecs = {}
        self.compensated_filter = width==3 and like.is_cuda and filter_transport in ("compensated-fp32","bounded-delta","exact-adaptive")
        self.filter_verdicts = {}
        self.block_pack_faces = 0
        self.filter_stage_anchors = []
        self.count_buffers = {}
        self.prefix_channels = {}
        self.prefix_one_flight = self.prefix_packets = 0
        self.wire_bytes = 0
        self.raw_network_bytes = 0
        self.plain_network_bytes_per_call = 0
        for j in range(3):
            faces = []
            for side in (-1, 1):
                peer = layout.peer(j, side)
                if peer is None:
                    continue
                cross_node = crosses_host(layout, peer)
                if group is not None:
                    peer = dist.get_global_rank(group, peer)
                slices = list(self.owned)
                for k in range(j):
                    slices[2 - k] = slice(None)
                axis = 2 - j
                lo, hi = slices[axis].start, slices[axis].stop
                slices[axis] = (
                    slice(lo, lo + width) if side < 0 else slice(hi - width, hi)
                )
                src = self.out[(slice(None), *slices)]
                slices[axis] = (
                    slice(lo - width, lo) if side < 0 else slice(hi, hi + width)
                )
                dst = self.out[(slice(None), *slices)]
                send, recv = like.new_empty(src.shape), like.new_empty(dst.shape)
                self.sent_bytes += send.numel() * send.element_size()
                faces.append((side, peer, src, dst, send, recv))
                if compress_inter_node and cross_node and send.numel() * 8 >= 65536:
                    if self.compensated_filter:
                        from .halo_compensated import mixed_face

                        self.codecs[j,side]=mixed_face(send.reshape(-1),recv.reshape(-1),filter_transport,background=True,workspace=codec_workspace)
                    elif compress_inter_node in PREDICTIVE_CODECS:
                        from .halo_nvcomp import NvcompWorkspace, PredictiveFace

                        algorithm = PREDICTIVE_CODECS[compress_inter_node]
                        if codec_workspace is None:
                            codec_workspace = NvcompWorkspace()
                        if (width == 3 and algorithm == "Bitcomp"
                                and os.getenv("PCC_FILTER_BLOCK_PACK") in ("1","rk-stage")):
                            from .halo_adaptive import AdaptiveBitpackFace
                            if os.getenv("PCC_FILTER_BLOCK_PACK")=="rk-stage" and not layout.periodic:
                                from .filter_rk_predictor import FilterStageFace, face_anchor_geometry
                                face=FilterStageFace(send,recv,codec_workspace,face_anchor_geometry(layout,j,side),j)
                                self.filter_stage_anchors.append(face)
                            else:
                                face=AdaptiveBitpackFace(send,recv,codec_workspace)
                            self.codecs[j, side]=face
                            self.block_pack_faces += 1
                        else:
                            self.codecs[j, side] = PredictiveFace(
                                send, recv, algorithm, codec_workspace
                            )
                    else:
                        from .halo_codec import LosslessFace

                        self.codecs[j, side] = LosslessFace(send, recv)
                elif cross_node:
                    self.plain_network_bytes_per_call += (
                        send.numel() * send.element_size()
                    )
            self.sweeps.append(faces)
            active = [self.codecs[j, s] for s, *_ in faces if (j, s) in self.codecs]
            if active:
                counts = like.new_empty(2 * len(active), dtype=torch.int64)
                self.count_buffers[j] = counts
                for i, codec in enumerate(active):
                    codec.count = counts[2 * i : 2 * i + 1]
                    codec.peer_count = counts[2 * i + 1 : 2 * i + 2]
                if self.compensated_filter:
                    health=like.new_empty(len(active),dtype=torch.int64)
                    self.filter_verdicts[j]=health
                    for i,codec in enumerate(active):
                        codec.share_verdict(health[i:i+1])
                elif width == 3 and compress_inter_node in PREDICTIVE_CODECS and os.getenv("PCC_FILTER_PREFIX_FRAME") == "1":
                    from .halo_frame import PrefixChannel

                    self.prefix_channels[j] = {side: PrefixChannel(self.codecs[j, side])
                                               for side, *_ in faces if (j, side) in self.codecs}

    def __call__(self, q, *, owned_patches=None):
        self.wire_bytes += self.plain_network_bytes_per_call
        self.raw_network_bytes += self.plain_network_bytes_per_call
        if owned_patches is None:
            self.out[(slice(None), *self.owned)].copy_(q)
        else:
            for source, target in owned_patches:
                self.out[target].copy_(q[source])
        for j, faces in enumerate(self.sweeps):
            if not faces:
                continue
            codecs = {
                side: self.codecs[j, side]
                for side, *_ in faces
                if (j, side) in self.codecs
            }
            packets = {}
            for side, peer, src, dst, send, recv in faces:
                send.copy_(src)
                packets[side] = (peer, send, recv)
            if codecs:
                for codec in codecs.values():
                    codec.measure()
                if j in self.prefix_channels:
                    from .halo_frame import exchange_prefix

                    raw, sent, single = exchange_prefix(packets, self.prefix_channels[j], self.count_buffers[j],
                                                        self.group, self._exchange)
                    self.wire_bytes += sent
                    self.raw_network_bytes += raw
                    self.prefix_one_flight += single
                    self.prefix_packets += len(codecs)
                    for _, _, _, dst, _, recv in faces:
                        dst.copy_(recv)
                    continue
                # NVLink payloads with known lengths travel in the same P2P
                # group as the variable-size cross-node length negotiation.
                controls = packets.copy()
                for side, c in codecs.items():
                    controls[side] = (packets[side][0], c.count, c.peer_count)
                self._exchange(controls)
                sizes = self.count_buffers[j].tolist()
                encoded = {}
                for i, (side, c) in enumerate(codecs.items()):
                    size, peer_size = sizes[2 * i : 2 * i + 2]
                    encoded[side] = (
                        packets[side][0],
                        c.pack(size),
                        c.receive(peer_size),
                    )
                    self.wire_bytes += abs(size) + 8
                    self.raw_network_bytes += len(c.send_raw)
                packets = encoded
            self._exchange(packets)
            if j in self.filter_verdicts:
                for i,c in enumerate(codecs.values()):
                    c.prepare_unpack(sizes[2*i+1])
                if not all(self.filter_verdicts[j].tolist()):
                    raise ValueError("Invalid compensated background filter frame")
                for i,c in enumerate(codecs.values()):
                    c.commit_unpack(sizes[2*i+1])
            else:
                for i, c in enumerate(codecs.values()):
                    c.unpack(sizes[2 * i + 1])
            for _, _, _, dst, _, recv in faces:
                dst.copy_(recv)
        return self.out

    def _exchange(self, packets):
        exchange_faces(packets, self.group)
