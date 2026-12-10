"""Exact six-plane faces and 3-by-3 edge strips for the Cartesian energy RHS.

DRP fluxes require three axial neighbors. D6(D6) and the adjoint B4/B5/B6
differences extend the axial support to six. Mixed gradients can reach three
cells in each of two directions. No term reads a three-axis corner. All five
conservative words at every retained cell are copied, including across periodic
cuts; this exchange is private to the RHS and the owned WALE CFL reduction.
"""

from .cartesian_hosts import crosses_host
from functools import lru_cache
from math import prod
import os

import torch
import torch.distributed as dist

from .brick_halo import PREDICTIVE_CODECS, exchange_faces


def face_regions(layout, axis, side):
    """Disjoint (send slices, receive slices), in packet order."""
    owned = list(layout.owned_slices(6))
    normal = 2 - axis
    lo, hi = owned[normal].start, owned[normal].stop

    def region(near, far, extension=None):
        tx, rx = owned.copy(), owned.copy()
        if side < 0:
            tx[normal], rx[normal] = (
                slice(lo + near, lo + far),
                slice(lo - far, lo - near),
            )
        else:
            tx[normal], rx[normal] = (
                slice(hi - far, hi - near),
                slice(hi + near, hi + far),
            )
        if extension is not None:
            j, section = extension
            tx[j] = rx[j] = section
        return tuple(tx), tuple(rx)

    parts = [region(0, 6)]
    for earlier in range(axis):
        dim = 2 - earlier
        for sign in (-1, 1):
            if layout.peer(earlier, sign) is None:
                continue
            a, b = owned[dim].start, owned[dim].stop
            edge = slice(a - 3, a) if sign < 0 else slice(b, b + 3)
            parts.append(region(0, 3, (dim, edge)))
    return parts


@lru_cache(maxsize=16)
def _copy_kernel(device):
    import cupy as cp

    return cp.RawKernel(
        r"""
    extern "C" __global__ void copy_face(const long long* regions, double* volume, double* wire,
        long long field_stride, long long z_stride, long long y_stride, int unpack) {
        // Each row describes one disjoint interior plane or earlier-axis edge.
        const long long* r = regions;
        int start = 0;
        while (blockIdx.x >= r[0]) { start = r[0]; r += 7; }
        long long cell = (long long)(blockIdx.x-start)*blockDim.x+threadIdx.x;
        long long count=r[1], nx=r[2], ny=r[3];
        if (cell >= count) return;
        long long idx = (unpack ? r[5]:r[4]) + (cell/(nx*ny))*z_stride
                       + (cell/nx%ny)*y_stride + cell%nx;
        double *q=volume+idx, *buf=wire+r[6]+cell;
        #pragma unroll
        for (int c=0;c<5;c++) {
            if (unpack) q[c*field_stride]=buf[c*count]; else buf[c*count]=q[c*field_stride];
        }
    }""",
        "copy_face",
    )


class _CudaFaceCopies:
    def __init__(self, out, send, recv, pieces):
        import cupy as cp
        import numpy as np

        self.cp = cp
        self.device = out.device
        with cp.cuda.Device(self.device.index), self.stream():
            rows = []
            blocks = 0
            for src, dst, tx, _ in pieces:
                _, nz, ny, nx = src.shape
                count = nx * ny * nz
                blocks += (count + 255) // 256
                rows.append(
                    (
                        blocks,
                        count,
                        nx,
                        ny,
                        src.storage_offset(),
                        dst.storage_offset(),
                        tx.storage_offset(),
                    )
                )
            self.regions = cp.asarray(rows, dtype=cp.int64)
            self.kernel = _copy_kernel(self.device.index)
        self.grid = (blocks,)
        self.pointers = (np.uint64(send.data_ptr()), np.uint64(recv.data_ptr()))
        self.volume = np.uint64(out.data_ptr())
        self.strides = tuple(np.int64(s) for s in out.stride()[:3])
        self.flags = (np.int32(0), np.int32(1))

    def stream(self):
        return self.cp.cuda.ExternalStream(
            torch.cuda.current_stream(self.device).cuda_stream
        )

    def __call__(self, unpack):
        with self.cp.cuda.Device(self.device.index), self.stream():
            self.kernel(
                self.grid,
                (256,),
                (
                    self.regions,
                    self.volume,
                    self.pointers[unpack],
                    *self.strides,
                    self.flags[unpack],
                ),
            )


class _Face:
    def __init__(self, layout, axis, side, out, group, mode, workspace, viscous_mesh=None, guard=None):
        peer = layout.peer(axis, side)
        self.remote = crosses_host(layout,peer)
        self.peer = dist.get_global_rank(group, peer) if group is not None else peer
        parts = []
        sizes = []
        for src, dst in face_regions(layout, axis, side):
            source = out[(slice(None), *src)]
            target = out[(slice(None), *dst)]
            sizes.append(source.numel())
            parts.append((source, target))
        self.send = out.new_empty(sum(sizes))
        self.recv = torch.empty_like(self.send)
        self.pieces = [
            (src, dst, s.view_as(src), r.view_as(dst))
            for (src, dst), s, r in zip(
                parts, self.send.split(sizes), self.recv.split(sizes)
            )
        ]
        self.copy_cuda = (
            _CudaFaceCopies(out, self.send, self.recv, self.pieces)
            if out.is_cuda
            else None
        )
        self.codec = None
        if self.remote and self.send.nbytes >= 65536 and mode:
            if guard is not None:
                from .halo_guarded_source import make_guarded_face, protected_mask
                self.codec=make_guarded_face(self.send,self.recv,workspace,protected_mask(layout,axis,side,guard))
            elif viscous_mesh is not None:
                if os.getenv("PCC_RHS_VISC_FRAME")=="phase-prefix":
                    from .halo_viscous_frame import phase_face_type
                    face_type=phase_face_type(os.getenv("PCC_RHS_VISC_AHEAD")=="stage")
                elif os.getenv("PCC_RHS_VISC_AHEAD")=="stage":
                    from .halo_viscous_ahead import StageAheadViscousFace as face_type
                else:
                    from .halo_viscous_predictor import ViscousExactFace as face_type
                self.codec=face_type(self.send,self.recv,workspace,layout,axis,side,viscous_mesh)
            elif self.send.is_cuda and os.getenv("PCC_RHS_TRANSPORT")=="exact-prefix":
                if os.getenv("PCC_RHS_PREFIX_PACK")=="direct":
                    from .halo_contiguous_prefix import ContiguousPrefixFace as face_type
                else:
                    from .halo_exact_prefix import ExactPrefixFace as face_type
                self.codec=face_type(self.send,self.recv,workspace)
            elif self.send.is_cuda and os.getenv("PCC_RHS_TRANSPORT") in ("compensated-fp32","bounded-delta","exact-adaptive"):
                from .halo_compensated import mixed_face

                self.codec = mixed_face(self.send,self.recv,os.environ["PCC_RHS_TRANSPORT"],workspace=workspace)
            elif mode == "predictive-bitcomp" and os.getenv("PCC_RHS_BLOCK_PACK") == "1":
                from .halo_adaptive import AdaptiveBitpackFace

                self.codec = AdaptiveBitpackFace(self.send, self.recv, workspace)
            elif mode in PREDICTIVE_CODECS:
                from .halo_nvcomp import PredictiveFace

                self.codec = PredictiveFace(
                    self.send, self.recv, PREDICTIVE_CODECS[mode], workspace
                )
            else:
                from .halo_codec import LosslessFace

                self.codec = LosslessFace(self.send, self.recv)
            if os.getenv("PCC_RHS_PREFIX_RESERVATION")=="lag3" and hasattr(self.codec,"cadence"):
                from .halo_cadence import set_routed_policy
                set_routed_policy((self.codec,))

    def pack(self):
        if self.copy_cuda is not None:
            self.copy_cuda(False)
            return
        for src, _, send, _ in self.pieces:
            send.copy_(src)

    def unpack(self):
        if self.copy_cuda is not None:
            self.copy_cuda(True)
            return
        for _, dst, _, recv in self.pieces:
            dst.copy_(recv)

    def pack_owned_x(self, q, side):
        # The first sweep has no forwarded edges. Keep the existing wire order
        # (field, z, y, x) while reading the six planes directly from owned q.
        face = q[..., :6] if side < 0 else q[..., -6:]
        self.send.view_as(face).copy_(face)


class _FaceSection:
    """Retain padded and packet views of the owned face or the forwarded edge strips."""

    def __init__(self, face, out, *, edges=False, piece=None):
        if piece is None:
            self.pieces = face.pieces[1:] if edges else face.pieces[:1]
        else:
            self.pieces = [face.pieces[piece]]
        start = self.pieces[0][2].storage_offset()
        span = slice(start, start + sum(p[2].numel() for p in self.pieces))
        self.packet = (face.peer, face.send[span], face.recv[span])
        self.kernel = (
            _CudaFaceCopies(out, face.send, face.recv, self.pieces) if out.is_cuda else None
        )

    def copy(self, unpack):
        if self.kernel is not None:
            self.kernel(unpack)
            return
        for src, dst, send, recv in self.pieces:
            if unpack:
                dst.copy_(recv)
            else:
                send.copy_(src)


def _exchange_axes(packets, group):
    """One NCCL group for several axes, including repeated periodic peers."""
    ops = []
    for axis in packets:
        for side in (-1, 1):
            if side in axis:
                peer, tx, _ = axis[side]
                if tx is not None:
                    ops.append(dist.P2POp(dist.isend, tx, peer, group))
            if -side in axis:
                peer, _, rx = axis[-side]
                if rx is not None:
                    ops.append(dist.P2POp(dist.irecv, rx, peer, group))
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()


class _PipelinedFaces:
    """Exchange independent local Y/Z faces alongside the X data packets."""

    def __init__(self, halo):
        self.owned, self.edges = [], []
        self.edge_sections = []
        self.owned_packets, self.edge_packets = [], []
        for faces, _, _ in halo.sweeps[1:]:
            owned_packets, edge_packets = {}, {}
            by_side = {}
            for side, face in faces.items():
                if face.remote:
                    continue
                owned = _FaceSection(face, halo.out, edges=False)
                self.owned.append(owned)
                owned_packets[side] = owned.packet
                if len(face.pieces) > 1:
                    edges = _FaceSection(face, halo.out, edges=True)
                    self.edges.append(edges)
                    edge_packets[side] = edges.packet
                    by_side[side] = edges
            self.owned_packets.append(owned_packets)
            self.edge_packets.append(edge_packets)
            self.edge_sections.append(by_side)
        layout = halo.layout
        self.all_later_faces_local = layout.brick_rank_map is None and layout.node_grid[1:] == (1, 1)
        self.stream = torch.cuda.Stream(device=halo.out.device) if halo.out.is_cuda else None
        if self.stream is not None:
            halo.out.record_stream(self.stream)
            for faces, _, _ in halo.sweeps[1:]:
                for face in faces.values():
                    if not face.remote:
                        face.send.record_stream(self.stream)
        self.calls = 0

    def _pack_owned(self):
        for part in self.owned:
            part.copy(False)

    @staticmethod
    def _pack_face(h, face):
        face.pack()
        if face.remote:
            h.raw_network_bytes += face.send.nbytes
        if face.codec is not None:
            face.codec.measure()
            return (face.peer, face.codec.count, face.codec.peer_count)
        if face.remote:
            h.wire_bytes += face.send.nbytes
        return (face.peer, face.send, face.recv)

    @staticmethod
    def _encoded_packets(h, encoded, counts):
        lengths = counts.tolist()
        data = {}
        for i, (side, face) in enumerate(encoded):
            size, peer_size = lengths[2*i:2*i+2]
            data[side] = (face.peer, face.codec.pack(size), face.codec.receive(peer_size))
            h.wire_bytes += abs(size) + 8
        return data, lengths[1::2]

    def _finish_axis(self, h, axis):
        # Local owned ghosts are already in place. Remote peers still require
        # the full original packet, including earlier-axis edge strips, to
        # preserve both their byte layout and their predictive codec histories.
        faces, encoded, counts = h.sweeps[axis]
        sections = self.edge_sections[axis-1]
        packets = {}
        for side, face in faces.items():
            if face.remote:
                packets[side] = self._pack_face(h, face)
            elif side in sections:
                part = sections[side]
                part.copy(False)
                packets[side] = part.packet
        exchange_faces(packets, h.group)
        if encoded:
            data, sizes = self._encoded_packets(h, encoded, counts)
            exchange_faces(data, h.group)
            h._restore_encoded(axis, sizes)
        for side, face in faces.items():
            if face.remote:
                face.unpack()
            elif side in sections:
                sections[side].copy(True)

    def __call__(self, h):
        self.calls += 1
        if self.stream is None:
            self._pack_owned()
        else:
            main = torch.cuda.current_stream(h.out.device)
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                self._pack_owned()
        x_faces, encoded, counts = h.sweeps[0]
        x_packets, x_counts = {}, {}
        for side, face in x_faces.items():
            packets = x_counts if face.codec is not None else x_packets
            packets[side] = self._pack_face(h, face)
        if encoded:
            # Both endpoints of each encoded X link participate, even if
            # another X link on the same rank is raw.
            exchange_faces(x_counts, h.group)
            data, sizes = self._encoded_packets(h, encoded, counts)
            x_packets.update(data)
        if self.stream is not None:
            main.wait_stream(self.stream)
        _exchange_axes([x_packets, *self.owned_packets], h.group)
        if encoded:
            h._restore_encoded(0, sizes)
        for face in x_faces.values():
            face.unpack()
        for part in self.owned:
            part.copy(True)
        if not self.all_later_faces_local:
            for axis in (1, 2):
                self._finish_axis(h, axis)
            return h.out
        # Every edge source in Y/Z reads an earlier X or Y *face* ghost.
        # No packet reads an edge received in this second round.
        for part in self.edges:
            part.copy(False)
        _exchange_axes(self.edge_packets, h.group)
        for part in self.edges:
            part.copy(True)
        return h.out


def _pipeline_layout(layout):
    # This predicate is shared by all ranks. Individual links can independently
    # be local, raw remote or predictively encoded remote within the schedule.
    if layout.partitions[0] == 1:
        return False
    labels = getattr(layout, "physical_host_ids", None)
    if labels is None:
        return any(n > 1 for n in layout.ranks_per_node_xyz[1:])
    from itertools import product
    for xyz in product(*(range(n) for n in layout.partitions)):
        source = labels[layout.rank_at(xyz)]
        for axis in (1, 2):
            if layout.partitions[axis] == 1:
                continue
            peer = list(xyz)
            peer[axis] += 1
            if peer[axis] == layout.partitions[axis]:
                if "xyz"[axis] not in layout.periodic:
                    continue
                peer[axis] = 0
            if labels[layout.rank_at(peer)] == source:
                return True
    return False


def _same_node_diagonal(layout, axis, side, prior, sign):
    """Owner across two active cuts, including wrapped periodic grid coordinates."""
    if layout.brick_rank_map is None and getattr(layout,"physical_host_ids",None) is None:
        # Callers have already checked both face neighbors in a rectangular node.
        return True
    coords = list(layout.coords)
    for dim, offset in ((axis, side), (prior, sign)):
        coords[dim] = (coords[dim] + offset) % layout.partitions[dim]
    return not crosses_host(layout, layout.rank_at(coords))


class _NodeLocalFaces:
    """Finish all node-local faces and local-local edges before the remote sweeps."""

    local_first = True

    def __init__(self, halo):
        self.calls = self.ready_calls = 0
        self.base, self.both_local = [], []
        self.base_packets = [{}, {}, {}]
        self.both_packets, self.later_packets = {}, [{}, {}, {}]
        self.later = [[], [], []]
        self.remote = []
        for axis, (faces, _, _) in enumerate(halo.sweeps):
            remote = {}
            for side, face in faces.items():
                if face.remote:
                    remote[side] = face
                    continue
                part = _FaceSection(face, halo.out, piece=0)
                self.base.append(part)
                self.base_packets[axis][side] = part.packet
                index = 1
                for prior in range(axis):
                    for sign in (-1, 1):
                        earlier = halo.sweeps[prior][0].get(sign)
                        if earlier is None:
                            continue
                        part = _FaceSection(face, halo.out, piece=index)
                        index += 1
                        # A local edge needs four bricks: this rank, the peer,
                        # the preceding face owner and the diagonal. Requiring
                        # all four to be local gives reciprocal packet schedules
                        # even when the physical rank map is nonrectangular.
                        if earlier.remote or not _same_node_diagonal(halo.layout, axis, side, prior, sign):
                            self.later[axis].append(part)
                            packets = self.later_packets[axis]
                        else:
                            self.both_local.append(part)
                            packets = self.both_packets
                        packets.setdefault((axis, prior, sign), {})[side] = part.packet
            self.remote.append(remote)
        # Every rank uses the same axis/prior/side order also for periodic twins.
        self.both_packets = [v for _, v in sorted(self.both_packets.items())]
        self.later_packets = [[v for _, v in sorted(p.items())] for p in self.later_packets]
        self.stream = torch.cuda.Stream(device=halo.out.device) if halo.out.is_cuda else None
        if self.stream is not None:
            halo.out.record_stream(self.stream)
            for face in self.remote[0].values():
                face.send.record_stream(self.stream)

    @staticmethod
    def _round(sections, packets, group):
        for part in sections:
            part.copy(False)
        _exchange_axes(packets, group)
        for part in sections:
            part.copy(True)

    def _prepare_remote(self, h, axis):
        return {side: _PipelinedFaces._pack_face(h, face)
                for side, face in self.remote[axis].items()}

    def _remote_sweep(self, h, axis, packets):
        _, encoded, counts = h.sweeps[axis]
        for part in self.later[axis]:
            part.copy(False)
        _exchange_axes([packets, *self.later_packets[axis]], h.group)
        if encoded:
            data, sizes = _PipelinedFaces._encoded_packets(h, encoded, counts)
            exchange_faces(data, h.group)
            h._restore_encoded(axis, sizes)
        for face in self.remote[axis].values():
            face.unpack()
        for part in self.later[axis]:
            part.copy(True)

    def _begin(self, h, local_ready, stage_ready):
        self.calls += 1
        if self.stream is None:
            first = self._prepare_remote(h, 0)
        else:
            main = torch.cuda.current_stream(h.out.device)
            self.stream.wait_stream(main)
            try:
                with torch.cuda.stream(self.stream):
                    first = self._prepare_remote(h, 0)
            except BaseException:
                main.wait_stream(self.stream)
                raise
        try:
            self._round(self.base, self.base_packets, h.group)
            self._round(self.both_local, self.both_packets, h.group)
            if local_ready is not None:
                local_ready()
                self.ready_calls += 1
            if stage_ready is not None:
                stage_ready(0)
                self.ready_calls += 1
        finally:
            if self.stream is not None:
                main.wait_stream(self.stream)
        return first

    def __call__(self, h, local_ready=None, stage_ready=None):
        first = self._begin(h, local_ready, stage_ready)
        self._remote_sweep(h, 0, first)
        if stage_ready is not None:
            stage_ready(1)
        for axis in (1, 2):
            self._remote_sweep(h, axis, self._prepare_remote(h, axis))
            if stage_ready is not None and axis == 1:
                stage_ready(2)
        return h.out



class _RemoteSectionWave:
    """An independent three-axis exchange of primaries or forwarded edges."""

    def __init__(self, halo, remote, workspace, *, edges, predictive):
        self.parts, self.encoded = [], []
        self.control = [{}, {}, {}]
        self.raw_bytes = self.raw_wire = 0
        for axis, faces in enumerate(remote):
            for side, face in faces.items():
                if edges and len(face.pieces) == 1:
                    continue
                part = _FaceSection(face, halo.out, edges=edges)
                self.parts.append(part)
                peer, send, recv = part.packet
                self.raw_bytes += send.nbytes
                # Both directions have the same original geometry. Use its
                # threshold also for small forwarded strips on encoded links.
                if predictive and face.send.nbytes >= 65536:
                    from .halo_adaptive import AdaptiveBitpackFace
                    codec = AdaptiveBitpackFace(send, recv, workspace)
                    self.encoded.append((axis, side, peer, codec))
                else:
                    self.control[axis][side] = part.packet
                    self.raw_wire += send.nbytes
        self.counts = halo.out.new_empty(2 * len(self.encoded), dtype=torch.int64)
        self.health = halo.out.new_empty(len(self.encoded), dtype=torch.int64)
        for i, (axis, side, peer, codec) in enumerate(self.encoded):
            codec.count, codec.peer_count = self.counts[2*i:2*i+1], self.counts[2*i+1:2*i+2]
            codec.share_verdict(self.health[i:i+1])
            self.control[axis][side] = peer, codec.count, codec.peer_count

    def prepare(self):
        for part in self.parts:
            part.copy(False)
        for _, _, _, codec in self.encoded:
            codec.measure()

    def finish(self, h, local_parts=(), local_packets=()):
        # Local strips are disjoint from every remote buffer and can move in
        # the signed count/raw group. Distinct periodic signs keep their
        # established rank-to-rank order in both communication groups.
        for part in local_parts:
            part.copy(False)
        _exchange_axes([*self.control, *local_packets], h.group)
        h.raw_network_bytes += self.raw_bytes
        h.wire_bytes += self.raw_wire
        if self.encoded:
            sizes = self.counts.tolist()
            bodies = [{}, {}, {}]
            for i, (axis, side, peer, codec) in enumerate(self.encoded):
                tx, rx = sizes[2*i:2*i+2]
                bodies[axis][side] = peer, codec.pack(tx), codec.receive(rx)
                h.wire_bytes += 8 + abs(tx)
            _exchange_axes(bodies, h.group)
            for (_, _, _, codec), size in zip(self.encoded, sizes[1::2]):
                codec.prepare_unpack(size)
            if not all(self.health.tolist()):
                raise ValueError("Invalid directory or residual group in an RHS face section")
            for (_, _, _, codec), size in zip(self.encoded, sizes[1::2]):
                codec.commit_unpack(size)
        for part in self.parts:
            part.copy(True)
        for part in local_parts:
            part.copy(True)


class _PrimaryEdgeFaces(_NodeLocalFaces):
    """Transfer six-plane primaries first, then every remaining 3×3 edge."""

    multi_ready = primary_edges = True

    def __init__(self, halo, workspace, predictive):
        super().__init__(halo)
        self.primary, self.edges = (
            _RemoteSectionWave(halo, self.remote, workspace, edges=edges, predictive=predictive)
            for edges in (False, True)
        )
        self.late_parts = [p for axis in self.later for p in axis]
        self.late_packets = [p for axis in self.later_packets for p in axis]
        if self.stream is not None:
            for axis in self.remote[1:]:
                for face in axis.values():
                    face.send.record_stream(self.stream)

    def _prepare_remote(self, h, axis):
        # _begin overlaps reading owned primaries with the two local rounds.
        self.primary.prepare()

    def __call__(self, h, local_ready=None, stage_ready=None):
        self._begin(h, local_ready, stage_ready)
        self.primary.finish(h)
        if stage_ready is not None:
            stage_ready(1)
        # Each outgoing edge reads exactly one earlier-axis primary. There
        # are no three-axis corners or edge-to-edge dependencies in this RHS.
        self.edges.prepare()
        self.edges.finish(h, self.late_parts, self.late_packets)
        if stage_ready is not None:
            stage_ready(2)
        return h.out


class _EarlyRemoteChunks(_NodeLocalFaces):
    """Send guaranteed original Y/Z Bitcomp chunks with the first remote X payload."""

    multi_ready = True
    remote_first_shell = False

    def __init__(self, halo):
        from .rhs_chunk_frame import RhsChunkFrame

        super().__init__(halo)
        self.parts = [{}, {}, {}]
        self.early_frames = self.early_body_bytes = self.original_encoded_bytes = 0
        for axis in (1, 2):
            for side, face in self.remote[axis].items():
                c = face.codec
                if c is None or len(face.pieces) == 1:
                    continue
                owned_words = face.pieces[0][2].numel()
                if 0 < owned_words * 8 // c.chunk < c.chunks:
                    self.parts[axis][side] = (
                        RhsChunkFrame(c, owned_words),
                        _FaceSection(face, halo.out),
                        _FaceSection(face, halo.out, edges=True),
                    )
                    if self.stream is not None:
                        face.send.record_stream(self.stream)
        # X already produces original full signed counts. The other slots are
        # provisional head counts, each exchanged once in the first batch.
        xfaces, xcodecs, _ = halo.sweeps[0]
        n = len(xcodecs)
        count = n + sum(len(d) for d in self.parts)
        self.first_counts = halo.out.new_empty(2 * count, dtype=torch.int64)
        for i, (_, face) in enumerate(xcodecs):
            face.codec.count = self.first_counts[2*i:2*i+1]
            face.codec.peer_count = self.first_counts[2*i+1:2*i+2]
        halo.sweeps[0] = xfaces, xcodecs, self.first_counts[:2*n] if n else None
        self.head_packets = [{}, {}, {}]
        self.head_indexes = [{}, {}, {}]
        for axis in (1, 2):
            for side, (frame, _, _) in self.parts[axis].items():
                frame.head_count = self.first_counts[2*n:2*n+1]
                frame.peer_head_count = self.first_counts[2*n+1:2*n+2]
                self.head_packets[axis][side] = (
                    self.remote[axis][side].peer, frame.head_count, frame.peer_head_count)
                self.head_indexes[axis][side] = 2*n
                n += 1
        self.first_lengths = ()

    def _prepare_remote(self, h, axis):
        if axis == 0:
            packets = super()._prepare_remote(h, 0)
            for parts in self.parts[1:]:
                for frame, owned, _ in parts.values():
                    owned.copy(False)
                    frame.measure_head()
            return packets
        packets = {}
        for side, face in self.remote[axis].items():
            if side in self.parts[axis]:
                frame, _, edges = self.parts[axis][side]
                edges.copy(False)
                frame.measure_tail()
                packets[side] = face.peer, face.codec.count, face.codec.peer_count
                h.raw_network_bytes += face.send.nbytes
            else:
                packets[side] = _PipelinedFaces._pack_face(h, face)
        return packets

    def _first(self, h, packets):
        _exchange_axes([packets, *self.head_packets[1:]], h.group)
        self._first_payloads(h)

    def _first_payloads(self, h):
        self.first_lengths = self.first_counts.tolist()
        _, encoded, _ = h.sweeps[0]
        data = [{}, {}, {}]
        for i, (side, face) in enumerate(encoded):
            tx, rx = self.first_lengths[2*i:2*i+2]
            data[0][side] = face.peer, face.codec.pack(tx), face.codec.receive(rx)
            h.wire_bytes += abs(tx) + 8
            self.original_encoded_bytes += abs(tx) + 8
        for axis in (1, 2):
            for side, (frame, _, _) in self.parts[axis].items():
                i = self.head_indexes[axis][side]
                tx, rx = self.first_lengths[i:i+2]
                data[axis][side] = self.remote[axis][side].peer, frame.send_head(tx), frame.receive_head(rx)
                h.wire_bytes += 8 + max(tx, 0)
                self.early_frames += int(tx > 0)
                self.early_body_bytes += max(tx, 0)
        _exchange_axes(data, h.group)
        if encoded:
            h._restore_encoded(0, self.first_lengths[1:2*len(encoded):2])
        for face in self.remote[0].values():
            face.unpack()

    def _remote_sweep(self, h, axis, packets):
        if axis == 0:
            self._first(h, packets)
            return
        _, encoded, counts = h.sweeps[axis]
        for part in self.later[axis]:
            part.copy(False)
        _exchange_axes([packets, *self.later_packets[axis]], h.group)
        if encoded:
            lengths = counts.tolist()
            patches, bodies = {}, {}
            for i, (side, face) in enumerate(encoded):
                tx, rx = lengths[2*i:2*i+2]
                self.original_encoded_bytes += abs(tx) + 8
                if side in self.parts[axis]:
                    frame = self.parts[axis][side][0]
                    k = self.head_indexes[axis][side]
                    sent, received = self.first_lengths[k:k+2]
                    tx_patch, tx_body = frame.send_tail(tx, sent)
                    rx_patch, rx_body = frame.receive_tail(rx, received)
                    patches[side] = face.peer, tx_patch, rx_patch
                    h.wire_bytes += 8 + tx_body.nbytes + (tx_patch.nbytes if tx_patch is not None else 0)
                else:
                    tx_body, rx_body = face.codec.pack(tx), face.codec.receive(rx)
                    h.wire_bytes += abs(tx) + 8
                bodies[side] = face.peer, tx_body, rx_body
            _exchange_axes([patches, bodies], h.group)
            h._restore_encoded(axis, lengths[1::2])
        for face in self.remote[axis].values():
            face.unpack()
        for part in self.later[axis]:
            part.copy(True)


class _DualNetworkChunks(_EarlyRemoteChunks):
    """Overlap first remote NCCL traffic with a disjoint node-local communicator."""

    def __init__(self, halo):
        super().__init__(halo)
        layout = halo.layout
        ranks = prod(layout.ranks_per_node_xyz)
        self.local_group = self.last_use = None
        self.dual_rounds = 0
        ids=getattr(layout,"physical_host_ids",None)
        if (ids is None and ranks==1) or (ids is not None and len(set(ids))==len(ids)):
            return
        group = halo.group if halo.group is not None else dist.group.WORLD
        # All world ranks enumerate every disjoint group in the same order.
        # Hashed member-only groups can reuse a stale rendezvous key after a
        # solver is closed and recreated. Ordered global construction uses a
        # fresh creation sequence, including for identical member lists.
        if group is not dist.group.WORLD:
            return
        backend = "nccl" if halo.out.is_cuda else "gloo"
        if ids is None:
            groups=[list(range(first,first+ranks)) for first in range(0,dist.get_world_size(group),ranks)]
        else:
            from .rhs_host_groups import RhsHostGroups
            groups=RhsHostGroups.from_labels(ids).members
        for members in groups:
            local = dist.new_group(ranks=members, backend=backend,
                                   group_desc="pyCartCaaS RHS node-local faces")
            if layout.rank in members:
                self.local_group = local
        try:
            dist.barrier(group=self.local_group,
                         device_ids=[halo.out.device.index] if halo.out.is_cuda else None)
            if self.stream is not None:
                self.last_use = torch.cuda.Event()
                for face in self.remote[0].values():
                    face.recv.record_stream(self.stream)
        except BaseException:
            self.close()
            raise

    def __call__(self, h, local_ready=None, stage_ready=None):
        if self.local_group is None:
            return super().__call__(h, local_ready, stage_ready)
        self.calls += 1
        self.dual_rounds += 1
        main = torch.cuda.current_stream(h.out.device) if self.stream is not None else None

        def post_remote_counts():
            first = self._prepare_remote(h, 0)
            _exchange_axes([first, *self.head_packets[1:]], h.group)

        try:
            if self.stream is None:
                post_remote_counts()
            else:
                self.stream.wait_stream(main)
                with torch.cuda.stream(self.stream):
                    post_remote_counts()
            # All ranks issue group A count, then B base/edges, then A body.
            # No operation in either B round consumes the remote X face or
            # its forwarded edges. The local event covers both NVLink rounds.
            self._round(self.base, self.base_packets, self.local_group)
            self._round(self.both_local, self.both_packets, self.local_group)
            if local_ready is not None:
                local_ready()
                self.ready_calls += 1
            if stage_ready is not None:
                stage_ready(0)
                self.ready_calls += 1
            if self.stream is None:
                self._first_payloads(h)
            else:
                with torch.cuda.stream(self.stream):
                    self._first_payloads(h)
        finally:
            if main is not None:
                main.wait_stream(self.stream)
                self.last_use.record(main)
        if stage_ready is not None:
            stage_ready(1)
        for axis in (1, 2):
            self._remote_sweep(h, axis, self._prepare_remote(h, axis))
            if stage_ready is not None and axis == 1:
                stage_ready(2)
        return h.out

    def close(self):
        group, self.local_group = self.local_group, None
        if group is not None:
            try:
                if self.last_use is not None:
                    self.last_use.synchronize()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group(group)


def _covers_x_faces(patches, owned, shape, sides):
    """Prove that every active X face is copied from q at its owned offset."""
    covered = set()
    nz, ny, nx = (s.stop - s.start for s in owned)
    for pair in patches:
        if type(pair) is not tuple or len(pair) != 2:
            return False
        src, dst = pair
        for index in pair:
            if type(index) is not tuple or len(index) != 4:
                return False
            if not all(type(s) is slice for s in index) or index[0] != slice(None):
                return False
            if any(type(v) not in (int, type(None)) for s in index for v in (s.start, s.stop, s.step)):
                return False
        bounds = []
        for s, t, o, n in zip(src[1:], dst[1:], owned, shape[1:]):
            if s.step not in (None, 1) or t.step not in (None, 1):
                return False
            a, b, _ = s.indices(o.stop - o.start)
            if t.indices(n)[:2] != (o.start + a, o.start + b):
                return False
            bounds.append((a, b))
        z, y, (a, b) = bounds
        if z == (0, nz) and y == (0, ny):
            if a == 0 and b >= 6:
                covered.add(-1)
            if a <= nx - 6 and b == nx:
                covered.add(1)
    return covered.issuperset(sides)


class RhsHaloExchange:
    def __init__(
        self,
        layout,
        like,
        group=None,
        *,
        compress_inter_node=False,
        codec_workspace=None,
        flow_config=None,
    ):
        if like.dtype != torch.float64 or like.shape[0] != 5:
            raise ValueError("RHS halo expects five FP64 conservative fields")
        if compress_inter_node not in (False, True, "byteplane", *PREDICTIVE_CODECS):
            raise ValueError(f"Unknown inter-node halo codec {compress_inter_node!r}")
        if any(
            p > 1 and n // p < 6 for n, p in zip(layout.shape_xyz, layout.partitions)
        ):
            raise ValueError(
                "RHS halo requires at least six owned cells along each partitioned axis"
            )
        if compress_inter_node in PREDICTIVE_CODECS and codec_workspace is None:
            from .halo_nvcomp import NvcompWorkspace

            codec_workspace = NvcompWorkspace()
        self.layout, self.group = layout, group
        self.flow_mesh=None
        self.flow_context=None
        self._viscous_faces=[]
        viscous_mesh=None
        guard=None
        guard_mode=os.getenv("PCC_RHS_TRANSPORT")
        if guard_mode in ("guarded-deadband","guarded-routed"):
            mode=os.getenv("PCC_RHS_PIPELINE_FACES")
            native=mode in (None,"","0","off")
            relay=(mode=="local-relay-edges" and os.getenv("PCC_RHS_BLOCK_PACK")=="1"
                   and prod(layout.node_grid)>1 and any(p>1 for p in layout.partitions[1:]))
            routed=guard_mode=="guarded-routed"
            if (not like.is_cuda or flow_config is None or compress_inter_node!="predictive-bitcomp"
                    or not (relay if routed else native)
                    or os.getenv("PCC_RHS_REFERENCE_FACES") not in (None,"","0","off")):
                raise ValueError("Guarded RHS requires configured CUDA predictive faces on the selected topology")
            if routed and os.getenv("PCC_RHS_PREFIX_PACK") in ("direct","batched"):
                raise ValueError("Routed source guarding requires per-peer staging buffers")
            from .halo_guarded_source import guard_geometry
            guard=guard_geometry(flow_config,layout,os.getenv("PCC_RHS_EXACT_REGION"))
            if routed:self.routed_guard=guard
        if like.is_cuda and os.getenv("PCC_RHS_TRANSPORT")=="exact-viscous":
            if flow_config is None or os.getenv("PCC_RHS_PIPELINE_FACES") not in (None,"","0","off"):
                raise ValueError("Exact viscous prediction requires configured native ordered RHS faces")
            from .halo_viscous_predictor import physical_mesh
            self.flow_mesh=viscous_mesh=physical_mesh(flow_config)
        if os.getenv("PCC_RHS_FLOW_PREDICTOR")=="mean-z" and os.getenv("PCC_RHS_PIPELINE_FACES")=="local-relay-edges":
            from .halo_flow_codec import enabled
            if enabled(flow_config,like):
                import numpy as np
                from .mesh import mesh_axes
                axes=mesh_axes(flow_config)
                hz=(np.full(flow_config.nz,flow_config.spacing[2]) if axes is None
                    else flow_config.spacing[2]*axes[2].metric)
                self.flow_mesh=(hz,flow_config.velocity[2])
        self.owned = layout.owned_slices(6)
        self.shape = (5, *(b - a for a, b in reversed(layout.padded_bounds(6))))
        wants_ipc=(os.getenv("PCC_RHS_LOCAL_IPC") in ("1","signals") or os.getenv("PCC_RHS_LOCAL_IPC_VOLUME")=="1")
        if (like.is_cuda and wants_ipc and os.getenv("PCC_RHS_PIPELINE_FACES") in ("direct-edges","local-relay-edges")
                and prod(layout.node_grid)>1 and any(p>1 for p in layout.partitions[1:])):
            from .rhs_ipc_halo import exportable_volume
            self.out,self._ipc_export_memory=exportable_volume(like,self.shape)
        else:
            self.out = like.new_zeros(self.shape)
        self._owned_shape = layout.owned_shape
        self._out_begin = self.out.data_ptr()
        self._out_end = self._out_begin + self.out.nbytes
        self._approved_patches = ()
        # Finite, strictly physical placeholders for unused corners/deep edges.
        self.out[0].fill_(1.0)
        self.out[4].fill_(1.0)
        self.sweeps = []
        self._decode_health = []
        self._exact_prefix_axes=[]
        self.sent_bytes = self.wire_bytes = self.raw_network_bytes = 0
        mode = os.environ.get("PCC_RHS_PIPELINE_FACES")
        section_codec = (not compress_inter_node or (compress_inter_node == "predictive-bitcomp"
                                                    and os.getenv("PCC_RHS_BLOCK_PACK") == "1"))
        multiple_axes = prod(layout.node_grid) > 1 and any(p > 1 for p in layout.partitions[1:])
        if mode in ("direct-edges", "local-relay-edges") and section_codec and multiple_axes:
            self.physical_hosts=None
            if getattr(layout,"physical_host_ids",None) is not None:
                from .rhs_host_groups import RhsHostGroups
                self.physical_hosts=RhsHostGroups.from_labels(layout.physical_host_ids)
            elif os.getenv("PCC_RHS_ACTUAL_HOSTS")=="1":
                from .rhs_host_groups import RhsHostGroups
                self.physical_hosts=RhsHostGroups.discover(self)
            if mode == "direct-edges":
                from .rhs_direct_halo import DirectNeighborExchange as route
            else:
                from .rhs_relay_halo import LocalRelayExchange as route
            self._face_pipeline = route(self, codec_workspace, bool(compress_inter_node))
            if self.physical_hosts is not None:
                from .rhs_host_groups import RoutedTileAvailability
                self.physical_tile_phase=RoutedTileAvailability(self)
            self.sent_bytes = self._face_pipeline.sent_bytes
            self._skin_stream = None
            return
        primary_edges = mode == "primary-edges" and section_codec and multiple_axes
        for axis in range(3):
            faces = {
                s: _Face(
                    layout,
                    axis,
                    s,
                    self.out,
                    group,
                    False if primary_edges else compress_inter_node,
                    codec_workspace,
                    viscous_mesh,
                    guard,
                )
                for s in (-1, 1)
                if layout.peer(axis, s) is not None
            }
            encoded = [(s, f) for s, f in faces.items() if f.codec is not None]
            if viscous_mesh is not None:self._viscous_faces.extend(f.codec for _,f in encoded)
            counts = (
                like.new_empty(2 * len(encoded), dtype=torch.int64) if encoded else None
            )
            for i, (_, face) in enumerate(encoded):
                face.codec.count = counts[2 * i : 2 * i + 1]
                face.codec.peer_count = counts[2 * i + 1 : 2 * i + 2]
            verdicts = None
            if (encoded and os.getenv("PCC_RHS_BLOCK_BATCH") == "1"
                    and all(hasattr(f.codec, "share_verdict") for _, f in encoded)):
                verdicts = like.new_empty(len(encoded), dtype=torch.int64)
                for i, (_, face) in enumerate(encoded):
                    face.codec.share_verdict(verdicts[i:i+1])
            self._decode_health.append(verdicts)
            self._exact_prefix_axes.append(bool(encoded) and all(hasattr(f.codec,"prefix") for _,f in encoded)
                                          and (os.getenv("PCC_RHS_TRANSPORT") in ("exact-prefix","guarded-deadband") or
                                               (viscous_mesh is not None and os.getenv("PCC_RHS_VISC_FRAME")=="phase-prefix")))
            self.sweeps.append((faces, encoded, counts))
            self.sent_bytes += sum(f.send.nbytes for f in faces.values())
        self._face_pipeline = None
        if primary_edges:
            self._face_pipeline = _PrimaryEdgeFaces(self, codec_workspace, bool(compress_inter_node))
        elif (
            mode in ("staged-chunks", "staged-chunks-dual")
            and compress_inter_node == "predictive-bitcomp"
            and prod(layout.node_grid) > 1 and any(p > 1 for p in layout.partitions[1:])
        ):
            self._face_pipeline = (_DualNetworkChunks(self) if mode == "staged-chunks-dual"
                                   else _EarlyRemoteChunks(self))
        elif mode in ("local-tiles", "local-tiles-remote-first", "staged-tiles") and _pipeline_layout(layout):
            self._face_pipeline = _NodeLocalFaces(self)
            self._face_pipeline.remote_first_shell = mode == "local-tiles-remote-first"
            self._face_pipeline.multi_ready = mode == "staged-tiles"
        elif mode == "1" and _pipeline_layout(layout):
            self._face_pipeline = _PipelinedFaces(self)
        self._reference_faces = None
        certificate = os.getenv("PCC_RHS_REFERENCE_FACES")
        if (certificate in ("wan","all") and mode in (None,"","0","off") and layout.world_size>1
                and flow_config is not None and os.getenv("PCC_RHS_TRANSPORT") in
                (None,"","native","exact-adaptive","exact-prefix") and not self._viscous_faces):
            from .rhs_reference_faces import ReferenceFaces
            self._reference_faces = ReferenceFaces(self,like,flow_config,include_local=certificate=="all")
        self._fabric = None
        fabric_map = os.getenv("PCC_CARTESIAN_IB_MAP")
        if fabric_map and layout.world_size > 1 and mode in (None,"","0","off"):
            from .rhs_fabric_groups import RhsFabricGroups
            self._fabric = RhsFabricGroups.open(self,like,fabric_map)
        self._skin_stream = None
        if self._face_pipeline is None and like.is_cuda and self.sweeps[0][0] and os.environ.get("PCC_RHS_OVERLAP_SKIN") == "1":
            self._skin_stream = torch.cuda.Stream(device=like.device)
            self.out.record_stream(self._skin_stream)

    def _restore_encoded(self, axis, sizes):
        encoded = self.sweeps[axis][1]
        verdicts = self._decode_health[axis]
        if verdicts is None:
            for (_, face), size in zip(encoded, sizes):
                face.codec.unpack(size)
            return
        for (_, face), size in zip(encoded, sizes):
            face.codec.prepare_unpack(size)
        if not all(verdicts.tolist()):
            raise ValueError("Invalid directory or residual group in a received RHS face")
        for (_, face), size in zip(encoded, sizes):
            face.codec.commit_unpack(size)

    def _can_pack_owned(self, q, patches):
        if type(patches) not in (list, tuple) or not patches:
            return False
        if q.shape != self._owned_shape or q.device != self.out.device or q.dtype != self.out.dtype:
            return False
        storage = q.untyped_storage()
        start = storage.data_ptr()
        if start < self._out_end and start + storage.nbytes() > self._out_begin:
            return False
        # The solver reuses a list of immutable slice tuples. Comparing element
        # identities detects list edits without repeating the geometric proof.
        cached = self._approved_patches
        if len(cached) == len(patches) and all(a is b for a, b in zip(cached, patches)):
            return True
        if not _covers_x_faces(patches, self.owned, self.shape, self.sweeps[0][0]):
            return False
        self._approved_patches = tuple(patches)
        return True

    def __call__(self, q, *, owned_patches=None, local_ready=None, stage_ready=None, _owned_transverse=None):
        if self._viscous_faces:
            context=self.flow_context
            self.flow_context=None
            for codec in self._viscous_faces:codec.begin(*(context if context is not None else (None,None)))
        lease = getattr(self, '_validated_x_pack', None)
        prepared = lease is not None and lease.take(q)
        finish_axis = getattr(lease, "finish_axis", None) if prepared else None
        prepared_x = prepared and finish_axis is None
        skin_ready = None
        if owned_patches is None:
            if _owned_transverse is None or not _owned_transverse.copy_owned(self,q):
                self.out[(slice(None), *self.owned)].copy_(q)
        elif self._skin_stream is not None and self._can_pack_owned(q, owned_patches):
            # The caller's stream is already ordered after the producer of q
            # and the previous user of the padded field (CFL or RHS).
            self._skin_stream.wait_stream(torch.cuda.current_stream(q.device))
            with torch.cuda.stream(self._skin_stream):
                q.record_stream(self._skin_stream)
                for src, dst in owned_patches:
                    self.out[dst].copy_(q[src])
                skin_ready = self._skin_stream.record_event()
        else:
            for src, dst in owned_patches:
                self.out[dst].copy_(q[src])
        if self._face_pipeline is not None:
            if local_ready is not None or stage_ready is not None:
                return self._face_pipeline(self, local_ready=local_ready, stage_ready=stage_ready)
            return self._face_pipeline(self)
        certificate = getattr(self,"_reference_faces",None)
        omission = certificate.choose(q,self.sweeps) if certificate is not None else None
        for axis, (faces, encoded, counts) in enumerate(self.sweeps):
            restore = None
            if omission is not None and omission[axis]:
                from .rhs_reference_faces import subset
                original_encoded = encoded
                faces,encoded,counts = subset(faces,encoded,counts,omission[axis])
                if encoded and len(encoded)!=len(original_encoded):
                    codec = encoded[0][1].codec
                    def restore(sizes):
                        codec.unpack(sizes[0])
            if not faces:
                if axis == 0 and skin_ready is not None:
                    torch.cuda.current_stream(q.device).wait_event(skin_ready)
                if stage_ready is not None and axis < 2:
                    stage_ready(axis + 1)
                continue
            packets = {}
            prepared_sides = finish_axis(axis) if finish_axis is not None else ()
            for side, face in faces.items():
                face_ready = (axis == 0 and prepared_x) or side in prepared_sides
                if not face_ready:
                    if axis == 0 and skin_ready is not None:
                        face.pack_owned_x(q, side)
                    else:
                        face.pack()
                if face.remote:
                    self.raw_network_bytes += face.send.nbytes
                codec = face.codec
                if codec is None:
                    packets[side] = (face.peer, face.send, face.recv)
                    if face.remote:
                        self.wire_bytes += face.send.nbytes
                else:
                    if not face_ready:
                        codec.measure()
                    packets[side] = (face.peer, codec.count, codec.peer_count)
            framed=bool(encoded) and self._exact_prefix_axes[axis]
            if framed:
                from .halo_exact_prefix import exchange_axis
                exchange_axis(self,axis,packets,encoded,counts,restore=restore)
            else:
                if self._fabric is None:exchange_faces(packets, self.group)
                else:self._fabric.exchange(packets)
            if encoded and not framed:
                packets = {}
                lengths = counts.tolist()
                for i, (side, face) in enumerate(encoded):
                    size, peer_size = lengths[2 * i : 2 * i + 2]
                    codec = face.codec
                    packets[side] = (
                        face.peer,
                        codec.pack(size),
                        codec.receive(peer_size),
                    )
                    self.wire_bytes += abs(size) + 8
                if self._fabric is None:exchange_faces(packets, self.group)
                else:self._fabric.exchange(packets)
                if restore is None:
                    self._restore_encoded(axis,lengths[1::2])
                else:
                    restore(lengths[1::2])
            for face in faces.values():
                face.unpack()
            if axis == 0 and skin_ready is not None:
                # Y and Z pack from the padded owned cells and forward edges
                # from preceding sweeps. RHS boundary tiles also need the skin.
                torch.cuda.current_stream(q.device).wait_event(skin_ready)
            if stage_ready is not None and axis < 2:
                # Every earlier edge forwarded by this sweep has been unpacked
                # on the communication stream before the consumer records its event.
                stage_ready(axis + 1)
        return self.out
