"""A length directory and a receiver-sized first body in one node-pair exchange."""

from collections import deque
import os

import torch
import torch.distributed as dist

from .rhs_direct_halo import _transfer
from .rhs_node_bundle import NodeBundleExchange


class PrefixNodeBundleExchange(NodeBundleExchange):
    """Both gateways know the previous total. Any unexpected bytes follow exactly."""

    def __init__(self, halo, route, local, topology, edges, per_pair, selected):
        super().__init__(halo,route,local,topology,edges,per_pair,selected)
        self.phase_history = os.getenv('PCC_RHS_NODE_PREFIX') == 'phase'
        self.prefix_history = deque(maxlen=3)
        self.maximum = {leg.peer_node:sum(edges[e][0] for e in leg.outgoing) for leg in self.legs}
        self.direct_controls = [(p.peer,p.send,p.recv) if p.codec is None else
                                (p.peer,p.codec.count,p.codec.peer_count) for p in self.direct]
        self.headers = {leg.peer_node:8*len(leg.outgoing) for leg in self.legs}
        self.capacities = {}
        self.prefix_calls = self.first_only_sends = self.tail_sends = self.padding_wire_bytes = 0

    def _buffer(self,key,n):
        if key[0] != 'net-send':
            return super()._buffer(key,n)
        # Gather directly behind the length directory. Both the initial send
        # and overflow tail are views of this one allocation.
        peer=key[1];header=self.headers[peer]
        size=header+max(n,self.capacities[peer][0])
        return super()._buffer(('prefix-send',peer),size)[header:header+n]

    def _size_history(self):
        if not self.prefix_history:
            return {leg.peer_node:(0,0) for leg in self.legs}
        phase=self.phase_history and len(self.prefix_history)==3
        previous=self.prefix_history[0] if phase else self.prefix_history[-1]
        # The mature physical archive varies slightly between the same two RK
        # phases on consecutive steps. Calm directions keep zero body capacity.
        def capacity(n):
            if phase and n:return (257*n+4095)//4096*16+8192
            return (n+15)//16*16
        return {peer:tuple(min(self.maximum[peer],capacity(n)) for n in sizes)
                for peer,sizes in previous.items()}

    def transport(self,route,h):
        self._local_counts()
        values=torch.cat((route.counts[::2],self.out_counts)).tolist()
        tx_sizes=values[:len(route.encoded)];out=values[len(route.encoded):]
        tx=self._outgoing(route,tx_sizes)
        self.capacities=self._size_history()
        gathered=self._gather(tx,out)
        first=self.direct_controls.copy();incoming_first={}
        for leg in self.legs:
            if self.rank!=leg.gateway:continue
            peer=leg.peer_node;header=self.headers[peer];send_cap,receive_cap=self.capacities[peer]
            sent=super()._buffer(('prefix-send',peer),header+max(len(gathered[peer]),send_cap))
            sent[:header].view(torch.int64).copy_(self.out_counts[leg.out_start:leg.out_start+len(leg.outgoing)])
            n=len(gathered[peer]);sent[header+n:header+send_cap].zero_()
            recv_header=8*len(leg.incoming)
            received=self._buffer(('prefix-recv',peer),recv_header+receive_cap)
            first.append((leg.peer_gateway,sent[:header+send_cap],received))
            incoming_first[peer]=received
            self.padding_wire_bytes+=max(0,send_cap-n)
            h.wire_bytes+=max(0,send_cap-n)
            self.first_only_sends+=int(n<=send_cap);self.tail_sends+=int(n>send_cap)
        _transfer(first,h.group)
        for leg in self.legs:
            if self.rank==leg.gateway:
                n=len(leg.incoming);header=incoming_first[leg.peer_node][:8*n]
                self.in_counts[leg.in_start:leg.in_start+n].copy_(header.view(torch.int64))
        if self.legs:dist.all_reduce(self.in_counts,group=self.local_group)
        values=torch.cat((route.counts[1::2],self.in_counts)).tolist()
        inc=values[len(route.encoded):]
        rx_sizes=[inc[self.in_index[p.peer,self.rank]] if p.peer in self.bundled else values[i]
                  for i,p in enumerate(route.encoded)]
        rx={p.peer:p.recv.view(torch.uint8) for p in route.remote if p.codec is None}
        for p,size in zip(route.encoded,rx_sizes):
            rx[p.peer]=p.codec.receive(size)
            if p.peer in self.bundled:
                i=self.in_index[p.peer,self.rank]
                p.codec.peer_count.copy_(self.in_counts[i:i+1])
        second=[(p.peer,tx[p.peer],rx[p.peer]) for p in self.direct if p.codec is not None]
        incoming={};history={}
        for leg in self.legs:
            peer=leg.peer_node
            ns=sum(abs(n) for n in out[leg.out_start:leg.out_start+len(leg.outgoing)])
            nr=sum(abs(n) for n in inc[leg.in_start:leg.in_start+len(leg.incoming)])
            history[peer]=(ns,nr)
            if self.rank!=leg.gateway:continue
            tc,rc=self.capacities[peer];header=8*len(leg.incoming)
            received=incoming_first[peer]
            initial=received[header:header+min(nr,rc)]
            if nr>rc:
                # The successful overflow becomes the next prefix storage.
                # If this reusable allocation already has enough capacity,
                # the first bytes are in place and the tail lands after them.
                complete=self._buffer(('prefix-recv',peer),header+nr)
                frame=complete[header:]
                if complete.data_ptr()!=received.data_ptr():frame[:rc].copy_(initial)
            else:
                frame=initial
            incoming[peer]=frame
            second.append((leg.peer_gateway,gathered[peer][tc:],frame[rc:]))
            self.wan_bundles+=int(ns>0)
        _transfer(second,h.group)
        self._scatter(rx,inc,incoming)
        self.prefix_history.append(history)
        if route.same_state:
            route.zero_packet_sends+=tx_sizes.count(0);route.zero_packet_receives+=rx_sizes.count(0)
        h.raw_network_bytes+=route.raw_bytes
        h.wire_bytes+=route.raw_wire+sum(8+abs(s) for s in tx_sizes)
        h.wire_bytes+=8*sum(self.packets[p].codec is None for p in self.bundled)
        self.logical_bundled_packets+=len(self.bundled);self.calls+=1;self.prefix_calls+=1
        if self.adaptive_gateway:self._choose_gateways(out,inc)
        if self.last_use is not None:self.last_use.record(torch.cuda.current_stream(self.device))
        return rx_sizes
