"""Exchange the three-layer background-filter cube directly with its physical owners."""
from collections import defaultdict
from itertools import product

import torch

from .brick_halo import PREDICTIVE_CODECS
from .cartesian_hosts import crosses_host
from .rhs_direct_halo import _NeighborPacket, _transfer
from .rhs_relay_halo import _shift


def direct_regions(layout,width=3):
    owned=layout.owned_slices(width)
    for offset in product((-1,0,1),repeat=3):
        if not any(offset):continue
        coords=_shift(layout,layout.coords,offset)
        if coords is None:continue
        send,receive=list(owned),list(owned)
        for j,side in enumerate(offset):
            k=2-j
            lo,hi=owned[k].start,owned[k].stop
            if side<0:
                send[k],receive[k]=slice(lo,lo+width),slice(lo-width,lo)
            elif side>0:
                send[k],receive[k]=slice(hi-width,hi),slice(hi,hi+width)
        yield layout.rank_at(coords),offset,tuple(send),tuple(receive)


class DirectFilterExchange:
    def __init__(self,layout,like,group,compression,workspace,mode):
        width=3
        if any(min(b-a for a,b in zip(layout.cuts(j),layout.cuts(j)[1:]))<width
               for j in range(3) if layout.partitions[j]>1):
            raise ValueError('A direct filter neighbor must own at least three layers')
        self.group=group
        self.owned=layout.owned_slices(width)
        self.shape=(like.shape[0],*(hi-lo for lo,hi in reversed(layout.padded_bounds(width))))
        self.out=like.new_empty(self.shape)
        self.encoded=[]
        self.raw=[]
        self.packets=[]
        self.prefix=mode=='direct-prefix'
        self.calls=self.routed_prefix_calls=0
        self.wire_bytes=self.raw_network_bytes=self.sent_bytes=0
        self.raw_wire=self.raw_bytes=0
        parts=defaultdict(list)
        for peer,offset,src,dst in direct_regions(layout,width):
            parts[peer].append((offset,self.out[(slice(None),*src)],self.out[(slice(None),*dst)]))
        for peer,entries in sorted(parts.items()):
            packet=_NeighborPacket(peer,entries,self,None,False)
            self.packets.append(packet)
            size=packet.send.nbytes
            self.sent_bytes+=size
            remote=crosses_host(layout,peer)
            if remote:self.raw_bytes+=size
            if remote and compression and like.is_cuda and 4096<=size<2**31:
                if self.prefix:
                    from .halo_filter_prefix import FilterPrefixFace
                    packet.codec=FilterPrefixFace(packet.send,packet.recv,workspace)
                else:
                    from .halo_nvcomp import PredictiveFace
                    packet.codec=PredictiveFace(packet.send,packet.recv,PREDICTIVE_CODECS[compression],workspace)
                self.encoded.append(packet)
            else:
                self.raw.append((packet.peer,packet.send,packet.recv))
                if remote:self.raw_wire+=size
        self.counts=like.new_empty(2*len(self.encoded),dtype=torch.int64)
        self.health=like.new_empty(len(self.encoded),dtype=torch.int64)
        for i,p in enumerate(self.encoded):
            p.codec.count=self.counts[2*i:2*i+1]
            p.codec.peer_count=self.counts[2*i+1:2*i+2]
            if self.prefix:p.codec.share_verdict(self.health[i:i+1])
        self.controls=self.raw+[(p.peer,p.codec.count,p.codec.peer_count) for p in self.encoded]

    def __call__(self,q):
        self.out[(slice(None),*self.owned)].copy_(q)
        for packet in self.packets:packet.copy(False)
        for p in self.encoded:p.codec.measure()
        self.calls+=1
        self.raw_network_bytes+=self.raw_bytes
        self.wire_bytes+=self.raw_wire
        if self.encoded and self.prefix:
            self._prefix()
        else:
            _transfer(self.controls,self.group)
            if self.encoded:self._counted()
        for packet in self.packets:packet.copy(True)
        return self.out

    def _counted(self):
        sizes=self.counts.tolist()
        payload=[]
        for p,tx,rx in zip(self.encoded,sizes[::2],sizes[1::2]):
            payload.append((p.peer,p.codec.pack(tx),p.codec.receive(rx)))
            self.wire_bytes+=8+abs(tx)
        _transfer(payload,self.group)
        for p,rx in zip(self.encoded,sizes[1::2]):p.codec.unpack(rx)

    def _prefix(self):
        first=list(self.raw)
        for p in self.encoded:first.append((p.peer,*p.codec.prefix()))
        _transfer(first,self.group)
        for p in self.encoded:p.codec.peer_count.copy_(p.codec.frames[1][:8].view(torch.int64))
        sizes=self.counts.tolist()
        tails=[]
        for p,tx,rx in zip(self.encoded,sizes[::2],sizes[1::2]):
            a,b,wire=p.codec.tails(tx,rx)
            tails.append((p.peer,a,b))
            self.wire_bytes+=wire
        _transfer(tails,self.group)
        for p,rx in zip(self.encoded,sizes[1::2]):p.codec.prepare_unpack(rx)
        if not all(self.health.tolist()):raise ValueError('Invalid direct filter frame')
        for p,rx in zip(self.encoded,sizes[1::2]):p.codec.commit_unpack(rx)
        self.routed_prefix_calls+=1
