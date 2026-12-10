"""Send RHS face and two-axis edge words directly from their owning brick."""

from itertools import combinations, product
from math import prod
import os

import torch
import torch.distributed as dist

from .rhs_halo import _CudaFaceCopies
from .rhs_packet_verdict import validate_routed_frames


def _neighbor_pieces(layout, out):
    """Group by destination rank, retaining inverse sign order at periodic twins."""
    pieces = {}
    owned = layout.owned_slices(6)
    for dimensions in (1, 2):
        width = 6 if dimensions == 1 else 3
        for axes in combinations(range(3), dimensions):
            for signs in product((-1, 1), repeat=dimensions):
                if any(layout.peer(j, s) is None for j, s in zip(axes, signs)):
                    continue
                coords = list(layout.coords)
                source, target = list(owned), list(owned)
                direction = [0, 0, 0]
                for axis, side in zip(axes, signs):
                    coords[axis] = (coords[axis] + side) % layout.partitions[axis]
                    direction[axis] = side
                    j = 2 - axis
                    a, b = owned[j].start, owned[j].stop
                    if side < 0:
                        source[j], target[j] = slice(a, a+width), slice(a-width, a)
                    else:
                        source[j], target[j] = slice(b-width, b), slice(b, b+width)
                peer = layout.rank_at(coords)
                direction = tuple(direction)
                pieces.setdefault(peer, []).append((direction, out[(slice(None), *source)],
                                                     out[(slice(None), *target)]))
    return pieces


def _make_routed_codec(send,recv,workspace):
    if send.is_cuda and os.getenv("PCC_RHS_TRANSPORT")=="exact-prefix":
        if os.getenv("PCC_RHS_PREFIX_PACK") in ("direct","batched"):
            from .halo_contiguous_prefix import ContiguousPrefixFace
            return ContiguousPrefixFace(send,recv,workspace)
        from .halo_exact_prefix import ExactPrefixFace
        return ExactPrefixFace(send,recv,workspace)
    if send.is_cuda and os.getenv("PCC_RHS_TRANSPORT") in ("compensated-fp32","bounded-delta","exact-adaptive"):
        from .halo_compensated import mixed_face

        return mixed_face(send,recv,os.environ["PCC_RHS_TRANSPORT"],workspace=workspace)
    if os.getenv("PCC_RHS_STAGE_PREDICTOR") == "1":
        from .halo_stage_predictor import StageAdaptiveFace
        return StageAdaptiveFace(send,recv,workspace)
    if os.getenv("PCC_RHS_SAME_STATE") == "1":
        if os.getenv("PCC_RHS_SPARSE_GROUPS") == "1":
            final_wire=os.getenv("PCC_RHS_FINAL_WIRE")
            if final_wire in ("1","after_counts","overlap_counts","commit") and send.is_cuda:
                from .halo_final_wire import FinalWireFace
                return FinalWireFace(send,recv,workspace,private_receive=os.getenv("PCC_RHS_PRIVATE_RX_HISTORY")=="1",
                                     after_counts=final_wire!="1",fuse_commit=final_wire=="commit")
            from .halo_sparse_groups import GroupSparseFace as codec
        else:
            from .halo_identical import IdenticalAdaptiveFace as codec
        if send.is_cuda and os.getenv("PCC_RHS_PRIVATE_RX_HISTORY") == "1":
            return codec(send,recv,workspace,private_receive=True)
        return codec(send,recv,workspace)
    from .halo_adaptive import AdaptiveBitpackFace
    return AdaptiveBitpackFace(send,recv,workspace)


class _NeighborPacket:
    def __init__(self, peer, parts, halo, workspace, predictive):
        self.peer = dist.get_global_rank(halo.group, peer) if halo.group is not None else peer
        # Tags are unnecessary even with two periodic subdomains in a
        # direction. A peer receives our ascending outgoing directions, so its
        # corresponding incoming views are in descending local sign order.
        ordered = sorted(parts, key=lambda p: p[0])
        sources = [p[1] for p in ordered]
        targets = [p[2] for p in reversed(ordered)]
        sizes = [s.numel() for s in sources]
        self.send = halo.out.new_empty(sum(sizes))
        self.recv = torch.empty_like(self.send)
        self.pieces = [(s, d, tx.view_as(s), rx.view_as(d)) for s, d, tx, rx in
                       zip(sources, targets, self.send.split(sizes), self.recv.split(sizes))]
        self.copy_cuda = (_CudaFaceCopies(halo.out, self.send, self.recv, self.pieces)
                          if halo.out.is_cuda else None)
        self.codec = None
        if predictive:
            axes = sum(s != 0 for s in ordered[0][0])
            threshold = 65536 if axes == 1 else 4096
            if self.send.nbytes >= threshold:
                self.codec = _make_routed_codec(self.send,self.recv,workspace)

    def copy(self, unpack):
        if self.copy_cuda is not None:
            self.copy_cuda(unpack)
            return
        for s, d, tx, rx in self.pieces:
            if unpack:
                d.copy_(rx)
            else:
                tx.copy_(s)


def _transfer(packets, group):
    operations = []
    for peer, send, recv in packets:
        if send is not None and send.numel():
            operations.append(dist.P2POp(dist.isend, send, peer, group))
        if recv is not None and recv.numel():
            operations.append(dist.P2POp(dist.irecv, recv, peer, group))
    if operations:
        for work in dist.batch_isend_irecv(operations):
            work.wait()


class DirectNeighborExchange:
    """Complete all nonlocal faces and diagonals in a single count/body round."""

    local_first = multi_ready = direct_edges = True
    rotating_packets = ()
    conditional_rotation = None

    def __init__(self, halo, workspace, predictive):
        self.calls = self.ready_calls = 0
        self.local, self.remote, self.encoded = [], [], []
        self.raw_bytes = self.raw_wire = self.sent_bytes = 0
        block = prod(halo.layout.ranks_per_node_xyz)
        host_groups=getattr(halo,"physical_hosts",None)
        for rank, parts in sorted(_neighbor_pieces(halo.layout, halo.out).items()):
            remote = (host_groups.nodes[halo.layout.rank]!=host_groups.nodes[rank] if host_groups is not None
                      else halo.layout.rank // block != rank // block)
            p = _NeighborPacket(rank, parts, halo, workspace, predictive and remote)
            self.sent_bytes += p.send.nbytes
            if remote:
                self.remote.append(p)
                self.raw_bytes += p.send.nbytes
                if p.codec is None:
                    self.raw_wire += p.send.nbytes
                else:
                    self.encoded.append(p)
            else:
                self.local.append(p)
        self._setup_controls(halo)
        self.local_packets = [(p.peer, p.send, p.recv) for p in self.local]
        self.stream = torch.cuda.Stream(device=halo.out.device) if halo.out.is_cuda else None
        if self.stream is not None:
            halo.out.record_stream(self.stream)
            for p in self.remote:
                p.send.record_stream(self.stream)

    def _setup_controls(self, halo):
        self.routed_prefix=halo.out.is_cuda and os.getenv("PCC_RHS_TRANSPORT") in ("exact-prefix","guarded-routed")
        self.routed_prefix_calls=0
        if self.routed_prefix:
            from .rhs_routed_prefix import check_options
            check_options()
            if os.getenv("PCC_RHS_PREFIX_RESERVATION")=="lag3":
                from .halo_cadence import set_routed_policy
                set_routed_policy(p.codec for p in self.encoded)
        self.counts = halo.out.new_empty(2*len(self.encoded), dtype=torch.int64)
        self.health = halo.out.new_empty(len(self.encoded), dtype=torch.int64)
        for i, p in enumerate(self.encoded):
            c = p.codec
            c.count, c.peer_count = self.counts[2*i:2*i+1], self.counts[2*i+1:2*i+2]
            c.share_verdict(self.health[i:i+1])
        self.prefix_control=None
        control_mode=os.getenv("PCC_RHS_PREFIX_CONTROL")
        if self.routed_prefix and control_mode in ("gather","mapped") and self.encoded:
            from .halo_prefix_control import PrefixHeaderBatch
            self.prefix_control=PrefixHeaderBatch([p.codec for p in self.encoded],self.counts,control_mode)
        grouped_guard=(self.routed_prefix and os.getenv("PCC_RHS_TRANSPORT")=="guarded-routed"
                       and os.getenv("PCC_RHS_GUARD_PACK")=="batched")
        self.prefix_decoder=None
        decode_mode=os.getenv("PCC_RHS_PREFIX_UNPACK")
        if self.routed_prefix and decode_mode in ("batched","preflight") and len(self.encoded)>1:
            if os.getenv("PCC_RHS_COMMIT_GHOST")=="1":
                raise ValueError("Batched prefix reception publishes to each private receive buffer")
            if decode_mode=="preflight":
                from .halo_prefix_preflight import PreflightPrefixReceive as decoder
            else:
                from .halo_prefix_receive_batch import BatchedPrefixReceive as decoder
            self.prefix_decoder=decoder([p.codec for p in self.encoded],guarded=grouped_guard)
        self.prefix_batch=None
        if self.routed_prefix and (grouped_guard or os.getenv("PCC_RHS_PREFIX_PACK")=="batched") and len(self.encoded)>1:
            if grouped_guard:
                from .halo_guarded_batch import BatchedGuardedFaces as batch
            else:
                from .halo_prefix_batch import BatchedPrefixFaces as batch
            self.prefix_batch=batch(
                [p.codec for p in self.encoded],
                [p.codec for p in self.encoded if hasattr(p,"late") and p.late.parts])
        for p in self.remote:
            p.cartesian_source = None
        if halo.out.is_cuda and os.getenv("PCC_RHS_CARTESIAN_SOURCE") == "1":
            from .halo_cartesian_source import CartesianSource
            from .halo_identical import IdenticalAdaptiveFace
            for p in self.encoded:
                if not isinstance(p.codec, IdenticalAdaptiveFace):
                    continue
                if hasattr(p,"early"):
                    if p.late.parts or not p.early.parts:
                        continue
                    parts = p.early.parts
                else:
                    parts = [(view,packed) for view,_,packed,_ in p.pieces]
                p.cartesian_source = CartesianSource(p.codec,p.send,parts)
        self.scatter_remote = self.remote
        self.ghost_commit_packets = self.ghost_published_packets = 0
        if halo.out.is_cuda and os.getenv("PCC_RHS_COMMIT_GHOST") == "1":
            from .halo_ghost_commit import GhostCommit
            from .halo_identical import IdenticalAdaptiveFace
            self.scatter_remote = []
            for p in self.remote:
                if isinstance(p.codec, IdenticalAdaptiveFace):
                    parts = p.targets.parts if hasattr(p, "targets") else [
                        (view, packed) for _, view, _, packed in p.pieces]
                    p.codec.ghost_commit = GhostCommit(p.codec, p.recv, parts)
                    if os.getenv("PCC_RHS_VALIDATED_GHOST_RESTORE") == "1":
                        from .halo_validated_restore import DirectGhostRestore
                        p.codec.direct_ghost_restore = DirectGhostRestore(p.codec,p.recv,parts)
                    self.ghost_commit_packets += 1
                else:
                    self.scatter_remote.append(p)
        self.controls = [(p.peer, p.send, p.recv) if p.codec is None else
                         (p.peer, p.codec.count, p.codec.peer_count) for p in self.remote]
        self.zero_packet_sends = self.zero_packet_receives = 0
        self.implicit_literal_verdict = False
        self.implicit_verdict_calls = 0
        if self.encoded and os.getenv("PCC_RHS_LITERAL_VERDICT") == "1":
            from .halo_identical import IdenticalAdaptiveFace
            self.implicit_literal_verdict = all(isinstance(p.codec, IdenticalAdaptiveFace)
                                                for p in self.encoded)
        self.same_state = os.getenv("PCC_RHS_SAME_STATE") == "1" or os.getenv("PCC_RHS_STAGE_PREDICTOR") == "1"
        self.flow_codecs=tuple(p.codec for p in self.encoded if getattr(p.codec,"flow_active_calls",None) is not None)
        self.flow_monitors=tuple((i,p.codec) for i,p in enumerate(self.encoded)
                                 if getattr(p.codec,'minimum_duplex_bytes',0)>0)
        if self.flow_codecs:self._flow_dt=halo.out.new_zeros(())
        self._packet_graphs = self._codec_graph = None
        if (halo.out.is_cuda and self.encoded and os.getenv("PCC_RHS_PACKET_GRAPHS") == "1"
                and os.getenv("PCC_RHS_STAGE_PREDICTOR") != "1"):
            # GraphCodecBatch binds one absolute history pointer per direction.
            # SSPRK predictors rotate their three buffers at each actual frame.
            from .rhs_cuda_graph import PacketGraphs, GraphCodecBatch
            graphs=PacketGraphs
            if self.flow_codecs:
                from .halo_flow_codec import PhysicalFrameGraphs
                graphs=PhysicalFrameGraphs
            self._packet_graphs = graphs(halo.out.device)
            if not any(getattr(p.codec,"custom_graph_codec",False) for p in self.encoded):
                self._codec_graph = GraphCodecBatch([p.codec for p in self.encoded], self._packet_graphs)
        self.node_bundle = None
        if os.getenv("PCC_RHS_NODE_BUNDLE") == "1":
            from .rhs_node_bundle import NodeBundleExchange
            self.node_bundle = NodeBundleExchange.build(halo, self)
        self.wire_stream=None
        self.overlapped_wire_frames=0
        if (halo.out.is_cuda and self.node_bundle is None and self.encoded
                and os.getenv("PCC_RHS_FINAL_WIRE")=="overlap_counts"):
            from .halo_final_wire import FinalWireFace
            self.external_writers=tuple(p.codec for p in self.encoded if isinstance(p.codec,FinalWireFace))
            if self.external_writers:
                self.wire_stream=torch.cuda.Stream(device=halo.out.device)
                for c in self.external_writers:c.external_wire_stream=True
        self.local_ipc = None
        if halo.out.is_cuda and os.getenv("PCC_RHS_LOCAL_IPC") in ("1","signals"):
            from .rhs_ipc_halo import IpcHaloCopies
            self.local_ipc = IpcHaloCopies.build(halo,(self.local,getattr(self,"post",())))
        self.wan_overlaps_local = (
            os.getenv("PCC_RHS_WAN_OVERLAP_LOCAL") == "1" and bool(self.local) and bool(self.remote)
            and not getattr(self, "_pre_each", 0) and self.node_bundle is None
            and self.local_ipc is not None and self.local_ipc.signals is not None
        )
        self.wan_overlap_calls = 0
        self.rotating_packets = []
        for p in self.remote:
            p.tx_bank = None
        if (halo.out.is_cuda and self.node_bundle is None
                and os.getenv("PCC_RHS_ROTATE_SEND") in ("1","active")):
            from .halo_identical import IdenticalAdaptiveFace
            from .halo_tx_rotation import RotatingSend
            for p in self.encoded:
                if not isinstance(p.codec,IdenticalAdaptiveFace):
                    continue
                if hasattr(p,"early"):
                    if p.late.parts or not p.early.parts:
                        continue
                    parts=p.early.parts
                else:
                    parts=[(v,t) for v,_,t,_ in p.pieces]
                p.tx_bank=RotatingSend(p,halo.out,parts)
                self.rotating_packets.append(p.tx_bank)
            if self.rotating_packets and os.getenv("PCC_RHS_ROTATE_SEND") == "active":
                from .halo_tx_rotation import ConditionalTransmitRotation
                self.conditional_rotation=ConditionalTransmitRotation(
                    (i,p.tx_bank) for i,p in enumerate(self.encoded) if p.tx_bank is not None)

    def _exchange_local(self,h,stage,wave,packets):
        if self.local_ipc is not None:
            self.local_ipc.exchange(stage,getattr(self,'_early_local_reads',None) if stage==0 else None)
            return
        for p in wave:
            p.copy(False)
        _transfer(packets,h.group)
        for p in wave:
            p.copy(True)

    def _prepare_remote(self):
        if self.prefix_batch is not None:
            for p in self.remote:p.copy(False)
            self.prefix_batch.measure()
            return
        for p in self.remote:
            if p.cartesian_source is not None:
                p.codec.measure(p.cartesian_source)
                continue
            if p.tx_bank is None:
                p.copy(False)
            else:
                p.tx_bank.gather()
            if p.codec is not None:
                p.codec.measure()

    def __call__(self, h, local_ready=None, stage_ready=None):
        self.calls += 1
        graph_key = "early-remote"
        if self.conditional_rotation is not None:
            graph_key=self.conditional_rotation.prepare()
        elif self.rotating_packets:
            # A captured gather and its analysis have fixed source/destination
            # addresses. Both parities need an independent capture, including
            # retries of a transfer which failed before its send commit.
            slots=tuple(bank.begin() for bank in self.rotating_packets)
            graph_key=("early-remote",slots)
        main = torch.cuda.current_stream(h.out.device) if self.stream is not None else None
        try:
            if main is None:
                self._prepare_remote()
            else:
                self.stream.wait_stream(main)
                with torch.cuda.stream(self.stream):
                    if self._packet_graphs is None:
                        self._prepare_remote()
                    else:
                        self._packet_graphs.run(graph_key, self._prepare_remote)
            self._exchange_local(h,0,self.local,self.local_packets)
            if local_ready is not None:
                local_ready()
                self.ready_calls += 1
            if stage_ready is not None:
                stage_ready(0)
                self.ready_calls += 1
            if self.wan_overlaps_local:
                # Every source operand of every WAN packet was already prepared
                # on this stream. Local IPC uses its own ghost targets and device
                # doorbells, while all NCCL operations retain the usual order.
                with torch.cuda.stream(self.stream):
                    self._finish_remote(h)
                self.wan_overlap_calls += 1
        finally:
            if main is not None:
                main.wait_stream(self.stream)
        if not self.wan_overlaps_local:
            self._finish_remote(h)
        if stage_ready is not None:
            stage_ready(1)
        return h.out

    def _write_final_payloads(self):
        for c in self.external_writers:c.write_wire()

    def _direct_transport(self, h):
        if self.routed_prefix:
            from .rhs_routed_prefix import exchange
            return exchange(self,h,_transfer)
        writer=self.wire_stream
        current=torch.cuda.current_stream(h.out.device) if writer is not None else None
        try:
            if writer is not None:
                writer.wait_stream(current)
                with torch.cuda.stream(writer):
                    if self._packet_graphs is None:
                        self._write_final_payloads()
                    else:
                        self._packet_graphs.run("final-wire",self._write_final_payloads)
            _transfer(self.controls, h.group)
            h.raw_network_bytes += self.raw_bytes
            h.wire_bytes += self.raw_wire
            if not self.encoded:
                return ()
            sizes = self.counts.tolist()
        finally:
            if writer is not None:current.wait_stream(writer)
        tx_sizes, rx_sizes = sizes[::2], sizes[1::2]
        for i,codec in self.flow_monitors:
            codec.observed_duplex_bytes=abs(tx_sizes[i])+abs(rx_sizes[i])
        if writer is not None:self.overlapped_wire_frames+=sum(n>0 for n in tx_sizes)
        if self.same_state:
            self.zero_packet_sends += tx_sizes.count(0)
            self.zero_packet_receives += rx_sizes.count(0)
        batch = self._codec_graph
        outgoing = (batch.pack(tx_sizes) if batch is not None else
                    [p.codec.pack(s) for p,s in zip(self.encoded,tx_sizes)])
        if self.conditional_rotation is not None:
            self.conditional_rotation.accepted(tx_sizes)
        else:
            for bank in self.rotating_packets:
                bank.commit()
        bodies = [(p.peer, data, p.codec.receive(r)) for p,data,r in zip(self.encoded,outgoing,rx_sizes)]
        h.wire_bytes += sum(8 + abs(s) for s in tx_sizes)
        _transfer(bodies, h.group)
        return rx_sizes

    def _finish_remote(self, h):
        rx_sizes = (self._direct_transport(h) if self.node_bundle is None else
                    self.node_bundle.transport(self, h))
        if self.encoded:
            batch = getattr(self,"prefix_decoder",None) or self._codec_graph
            confirm_first=getattr(batch,"confirm_first",None)
            implicit = False
            if confirm_first is None or not confirm_first():
                implicit = validate_routed_frames(self.encoded, rx_sizes, self.health, batch,
                                                  allow_literals=self.implicit_literal_verdict)
            if implicit:
                self.implicit_verdict_calls += 1
            if batch is None:
                for p, size in zip(self.encoded, rx_sizes):
                    p.codec.commit_unpack(size)
            else:
                batch.commit(rx_sizes)
            if self.prefix_batch is not None:
                self.prefix_batch.accept()
        if self.ghost_commit_packets:
            self.ghost_published_packets += self.ghost_commit_packets
        for p in self.scatter_remote:
            p.copy(True)

    @property
    def packet_graph_replays(self):
        graphs = self._packet_graphs
        return graphs.replays if graphs is not None else 0

    def close(self):
        try:
            if self.prefix_decoder is not None:
                self.prefix_decoder.close()
            elif self.prefix_batch is not None:
                self.prefix_batch.close()
            if self._packet_graphs is not None:
                self._packet_graphs.close()
            if self.local_ipc is not None:
                self.local_ipc.close()
        finally:
            if self.node_bundle is not None:
                self.node_bundle.close()
