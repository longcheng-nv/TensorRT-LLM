"""One WAN round with local relays for Cartesian face and mixed-edge ghosts."""

from itertools import combinations, product
from math import prod
import os

import torch
import torch.distributed as dist

from .rhs_direct_halo import DirectNeighborExchange, _make_routed_codec
from .rhs_halo import _CudaFaceCopies


def _directions():
    for count in (1, 2):
        for axes in combinations(range(3), count):
            for signs in product((-1, 1), repeat=count):
                offset = [0, 0, 0]
                for i, sign in zip(axes, signs):
                    offset[i] = sign
                yield tuple(offset), axes


_DIRECTIONS = tuple(_directions())


def _shift(layout, coords, direction):
    result = []
    for i, delta in enumerate(direction):
        p = layout.partitions[i]
        x = coords[i]+delta
        if delta and (p == 1 or (not 0 <= x < p and 'xyz'[i] not in layout.periodic)):
            return None
        result.append(x % p)
    return tuple(result)


def _route(layout, source, dest, coords, offset, axes, node_of, *, owned_wan=False):
    """Return exchange phase, immediate sender and relay's already received face axis."""
    a, b = node_of[source],node_of[dest]
    if a == b:
        return 0, source, None
    if len(axes) == 1:
        return 1, source, None
    relays = []
    for j in axes:
        middle = list(coords)
        middle[j] = (middle[j]+offset[j]) % layout.partitions[j]
        relays.append((layout.rank_at(middle),j))
    # A relay on the destination node consumes a copy already needed by its
    # own face. This edge requires no additional WAN payload. A relay on the
    # source node can attach its local ghost to its existing remote face packet.
    for node, phase in (((b,2),) if owned_wan else ((b,2),(a,1))):
        choices = [(middle,j) for middle,j in relays if node_of[middle] == node]
        if choices:
            middle,j = choices[0]
            return phase,middle,j
    return 1,source,None


def _view(out, owned, direction, axes, *, receiving=False, relay_axis=None):
    width = 6 if len(axes) == 1 else 3
    slices = list(owned)
    for j in axes:
        k = 2-j
        lo,hi = owned[k].start, owned[k].stop
        side = direction[j]
        if receiving or j == relay_axis:
            # The true source is opposite the global source-to-target direction.
            slices[k] = slice(hi,hi+width) if side < 0 else slice(lo-width,lo)
        else:
            slices[k] = slice(lo,lo+width) if side < 0 else slice(hi-width,hi)
    return out[(slice(None),*slices)]


def relay_pieces(layout, out, node_of=None, *, owned_wan=False):
    """Enumerate only local incident routes, including all periodic twins."""
    here = layout.rank
    block = prod(layout.ranks_per_node_xyz)
    if node_of is None:node_of=tuple(r//block for r in range(layout.world_size))
    owned = layout.owned_slices(6)
    sources = {layout.coords}
    for offset,_ in _DIRECTIONS:
        coords = _shift(layout, layout.coords, offset)
        if coords is not None:
            sources.add(coords)
    waves = [{}, {}, {}]
    for coords in sorted(sources):
        source = layout.rank_at(coords)
        for offset,axes in _DIRECTIONS:
            dst_coords = _shift(layout, coords, offset)
            if dst_coords is None:
                continue
            dest = layout.rank_at(dst_coords)
            phase,sender,j = _route(layout, source, dest, coords, offset, axes, node_of,owned_wan=owned_wan)
            if here != sender and here != dest:
                continue
            peer = dest if sender == here else sender
            tx, rx = waves[phase].setdefault(peer, ([], []))
            # All participants sort the same semantic edge identity. A periodic
            # pair can have several signs for one physical rank neighbor.
            key = (len(axes), coords, dst_coords, offset)
            if sender == here:
                tx.append((key,_view(out,owned,offset,axes,relay_axis=j),j is not None))
            else:
                rx.append((key,_view(out,owned,offset,axes,receiving=True),False))
    return waves


class _ViewCopies:
    def __init__(self, out, buffer, pieces):
        self.parts = pieces
        self.kernel = None
        if out.is_cuda and pieces:
            desc = [(v,v,part,part) for v,part in pieces]
            self.kernel = _CudaFaceCopies(out,buffer,buffer,desc)

    def copy(self, unpack):
        if self.kernel is not None:
            self.kernel(unpack)
            return
        for view, part in self.parts:
            if unpack:
                view.copy_(part)
            else:
                part.copy_(view)


class _RoutedPacket:
    def __init__(self, peer, entries, halo, workspace, remote, predictive,*,allow_empty_leg=False):
        self.peer = dist.get_global_rank(halo.group, peer) if halo.group is not None else peer
        tx, rx = (sorted(v,key=lambda x:x[0]) for v in entries)
        ns, nr = (sum(v.numel() for _,v,_ in r) for r in (tx,rx))
        self.empty_send=not ns
        self.empty_receive=not nr
        # A relay can append a different number of strips in the two directions.
        # The common zero-extended shape preserves the existing codec contract.
        # Only the true directional words are ever copied to the physical ghosts.
        if remote and not (ns and nr) and not allow_empty_leg:
            raise ValueError('Unmatched inter-node face or diagonal route')
        padded=remote and (predictive or bool(ns and nr))
        self.padding_words=max(ns,nr)-ns if padded else 0
        # On one-way owned edges the unused reverse frame is all-zero.
        # Its zero-count codec sends only the signed count. Uncompressed
        # edges submit exactly the real bytes in their active direction.
        self.send=halo.out.new_zeros(max(ns,nr) if padded else ns) if remote or ns else None
        self.recv=halo.out.new_empty(max(ns,nr) if padded else nr) if remote or nr else None
        early, late, target = [], [], []
        for entries,buf,receive in ((tx,self.send,False),(rx,self.recv,True)):
            pos=0
            for _,v,forwarded in entries:
                end=pos+v.numel()
                (target if receive else late if forwarded else early).append((v,buf[pos:end].view_as(v)))
                pos=end
        self.early = _ViewCopies(halo.out,self.send,early)
        self.late = _ViewCopies(halo.out,self.send,late)
        self.targets = _ViewCopies(halo.out,self.recv,target)
        self.codec = None
        if remote and predictive:
            diagonal = all(v[0][0]==2 for v in tx[:1]+rx[:1])
            if self.send.nbytes >= (4096 if diagonal else 65536):
                guard=getattr(halo,"routed_guard",None)
                if guard is not None:
                    from .halo_guarded_source import make_guarded_face, routed_mask
                    mask=routed_mask(halo.layout,tx,self.padding_words,guard)
                    self.codec=make_guarded_face(self.send,self.recv,workspace,mask)
                elif getattr(halo,"flow_mesh",None) is not None:
                    from .halo_flow_codec import build
                    self.codec=build(self.send,self.recv,workspace,halo,tx,rx)
                if self.codec is None:
                    self.codec = _make_routed_codec(self.send,self.recv,workspace)

    def copy(self, unpack):
        if unpack:
            self.targets.copy(True)
        else:
            self.early.copy(False)
            self.late.copy(False)


class LocalRelayExchange(DirectNeighborExchange):
    """Local owners, one variable-length WAN group, then destination-node relays."""

    direct_edges = False
    primary_edges = True

    def __init__(self, halo, workspace, predictive):
        self.calls = self.ready_calls = 0
        host_groups=getattr(halo,"physical_hosts",None)
        self.owned_wan=os.getenv("PCC_RHS_WAN_OWNED_ONLY")=="1"
        waves = relay_pieces(halo.layout,halo.out,host_groups.nodes if host_groups is not None else None,
                             owned_wan=self.owned_wan)
        self.local,self.remote,self.post = (
            [_RoutedPacket(peer,r,halo,workspace,i==1,predictive,allow_empty_leg=self.owned_wan)
             for peer,r in sorted(w.items())]
            for i,w in enumerate(waves)
        )
        self.encoded = [p for p in self.remote if p.codec is not None]
        self.raw_bytes = sum(p.send.nbytes for p in self.remote)
        self.raw_wire = sum(p.send.nbytes for p in self.remote if p.codec is None)
        self.sent_bytes = sum(sum(v.numel() * halo.out.element_size() for _,v,_ in tx)
                              for w in waves for tx,_ in w.values())
        self.pre_wan_strips = self.direct_wan_strips = self.post_local_strips = 0
        self._pre_each = sum(len(p.late.parts) for p in self.remote)
        self._direct_each = sum(1 for tx,_ in waves[1].values() for key,_,forwarded in tx
                                if key[0] == 2 and not forwarded)
        self._post_each = sum(len(tx) for tx,_ in waves[2].values())
        self._setup_controls(halo)
        self.known_empty_counts=(
            self.owned_wan and self.node_bundle is None and self.same_state
            and os.getenv("PCC_RHS_STAGE_PREDICTOR")!="1" and os.getenv("PCC_RHS_STATIC_EMPTY_COUNTS")=="1"
        )
        self.suppressed_send_directions=0
        self.suppressed_count_sends=0
        if self.known_empty_counts:
            controls=[]
            for p,(peer,send,recv) in zip(self.remote,self.controls):
                # The geometry certifies a zero-length, zero-filled synthetic
                # reverse frame for the lifetime of this static route.
                if p.codec is not None:
                    if p.empty_send:
                        send.zero_();send=None;self.suppressed_send_directions+=1
                    if p.empty_receive:
                        recv.zero_();recv=None
                controls.append((peer,send,recv))
            self.controls=controls
        self.local_packets,self.post_packets = (
            [(p.peer,p.send,p.recv) for p in wave] for wave in (self.local,self.post))
        self.stream = torch.cuda.Stream(device=halo.out.device) if halo.out.is_cuda else None
        if self.stream is not None:
            halo.out.record_stream(self.stream)
            for p in self.remote:
                p.send.record_stream(self.stream)
        self._early_local_reads=None
        if (os.getenv('PCC_RHS_IPC_FORWARD_EDGES')=='1' and self.local_ipc is not None
                and self.local_ipc.signals is not None and self.node_bundle is None and self.local
                and self.remote and os.getenv('PCC_RHS_IPC_NARROW')!='push'):
            if self._pre_each:
                from .rhs_ipc_forward import IpcForwardedEdges
                self._early_local_reads=IpcForwardedEdges.build(halo,self)
            self.wan_overlaps_local=not self._pre_each or self._early_local_reads is not None

    def _prepare_remote(self):
        if self.prefix_batch is not None:
            for p in self.remote:p.early.copy(False)
            self.prefix_batch.measure()
            return
        for p in self.remote:
            if p.cartesian_source is not None:
                p.codec.measure(p.cartesian_source)
                continue
            if p.tx_bank is None:
                p.early.copy(False)
            else:
                p.tx_bank.gather()
            if p.codec is not None and not p.late.parts and not (self.known_empty_counts and p.empty_send):
                p.codec.measure()

    def _prepare_late(self):
        if self.prefix_batch is not None:
            if self._early_local_reads is None:
                for p in self.remote:p.late.copy(False)
            self.prefix_batch.measure(deferred=True)
            return
        for p in self.remote:
            if p.late.parts:
                if self._early_local_reads is None:
                    p.late.copy(False)
                if p.codec is not None:
                    p.codec.measure()

    def _finish_remote(self,h):
        if self._pre_each:
            if self._packet_graphs is None:
                self._prepare_late()
            else:
                self._packet_graphs.run("late-remote", self._prepare_late)
        super()._finish_remote(h)
        if self.suppressed_send_directions:
            h.wire_bytes-=8*self.suppressed_send_directions
            self.suppressed_count_sends+=self.suppressed_send_directions
        self.pre_wan_strips += self._pre_each
        self.direct_wan_strips += self._direct_each

    def __call__(self,h,local_ready=None,stage_ready=None):
        codecs=self.flow_codecs
        if codecs:
            ctx=h.flow_context
            h.flow_context=None
            stage,dt=(None,None) if ctx is None else ctx
            if dt is not None:
                if isinstance(dt,torch.Tensor):self._flow_dt.copy_(dt.reshape(()))
                else:self._flow_dt.fill_(float(dt))
            roles=tuple(c.begin(stage,self._flow_dt) for c in codecs)
            if self._packet_graphs is not None:self._packet_graphs.prefix=roles
        super().__call__(h,local_ready,stage_ready)
        for c in codecs:c.accept()
        self._exchange_local(h,1,self.post,self.post_packets)
        self.post_local_strips += self._post_each
        if stage_ready is not None:
            stage_ready(2)
        return h.out
