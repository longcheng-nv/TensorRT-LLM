"""Aggregate several exact RHS rank packets into one full-duplex packet per node pair."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import groupby
from math import prod
import os
import socket

import torch
import torch.distributed as dist

from .rhs_direct_halo import _transfer


@dataclass(frozen=True)
class _Leg:
    peer_node: int
    gateway: int
    peer_gateway: int
    outgoing: tuple
    incoming: tuple
    out_start: int
    in_start: int


def _join(views, target):
    if len(views)==1:
        target.copy_(views[0])
    else:
        torch.cat(views,out=target)


class NodeBundleExchange:
    """Node-local length reduction, gateway WAN count/body, NVLink gather/scatter."""

    @classmethod
    def build(cls,h,route):
        group=h.group if h.group is not None else dist.group.WORLD
        block=prod(h.layout.ranks_per_node_xyz)
        actual=getattr(h,'physical_hosts',None)
        if group is not dist.group.WORLD or (block==1 and actual is None):
            return None
        rank=dist.get_rank();world=dist.get_world_size()
        if actual is None and (world==block or world%block):
            return None
        from .rhs_host_groups import RhsHostGroups
        topology=actual or RhsHostGroups.from_labels(tuple(r//block for r in range(world)))
        if len(topology.members)<2 or max(map(len,topology.members))==1:
            return None
        links=[(p.peer,p.send.nbytes,p.recv.nbytes,p.codec is not None) for p in route.remote]
        info=[None]*world
        host=os.environ.get("PCC_ALLOCATED_HOST",socket.gethostname())
        dist.all_gather_object(info,(host,links),group=group)
        # Rank blocks must correspond to physical nodes for a CUDA run. Gloo
        # tests exercise the same paths on logical nodes in one host process set.
        if h.out.is_cuda:
            names=[r[0] for r in info]
            if RhsHostGroups.from_labels(names)!=topology:
                return None
        capacities={(s,d):(ns,nr,coded) for s,(_,rows) in enumerate(info) for d,ns,nr,coded in rows}
        if any(capacities.get((d,s))!=(nr,ns,coded) for (s,d),(ns,nr,coded) in capacities.items()):
            raise ValueError('RHS peer byte capacities or codec modes disagree')
        edges={e:(ns,coded) for e,(ns,_,coded) in capacities.items()}
        per_pair=defaultdict(list)
        for s,d in sorted(edges):
            per_pair[topology.nodes[s],topology.nodes[d]].append((s,d))
        threshold=max(2,int(os.getenv('PCC_RHS_NODE_BUNDLE_MIN_LINKS','2')))
        selected={key for key,items in per_pair.items() if len(items)>=threshold}
        if not selected:
            return None
        if os.getenv('PCC_RHS_NODE_PREFIX') in ('previous','phase'):
            from .rhs_prefix_bundle import PrefixNodeBundleExchange
            cls=PrefixNodeBundleExchange
        local=None
        for members in topology.members:
            g=dist.new_group(ranks=list(members),backend='nccl' if h.out.is_cuda else 'gloo',
                             group_desc='pyCartCaaS RHS node packet assembly')
            if rank in members:
                local=g
        try:
            dist.barrier(group=local,device_ids=[h.out.device.index] if h.out.is_cuda else None)
            bundle=cls(h,route,local,topology,edges,per_pair,selected)
            if (os.getenv('PCC_RHS_NODE_IPC')=='1' and h.out.is_cuda and
                    not bundle.adaptive_gateway and os.getenv('PCC_RHS_NODE_PREFIX') not in ('previous','phase')):
                from .rhs_ipc_bundle import IpcBundleArena
                bundle.ipc_arena=IpcBundleArena.build(bundle,h,edges)
            return bundle
        except BaseException:
            if dist.is_initialized():dist.destroy_process_group(local)
            raise

    def __init__(self,h,route,local,topology,edges,per_pair,selected):
        self.local_group=local;self.rank=dist.get_rank();node=topology.nodes[self.rank]
        self.topology=topology;self.block=len(topology.members[node])
        self.adaptive_gateway=os.getenv('PCC_RHS_NODE_GATEWAY')=='previous-bytes'
        self.gateway_changes=0
        self.device=h.out.device;self.store={};self.last_use=None
        self.ipc_arena=None
        self.legs=[];ns=nr=0
        self.out_index={};self.in_index={}
        for a,b in sorted(selected):
            if a!=node:continue
            # Rotate node-pair gateways across the contiguous local GPUs.
            # Canonical order within a gateway packet groups each source rank's
            # bytes, permitting direct receives into its contiguous WAN segment.
            out=tuple(per_pair[a,b]);inc=tuple(per_pair[b,a])
            gateway=topology.members[a][(a+b)%len(topology.members[a])]
            peer_gateway=topology.members[b][(a+b)%len(topology.members[b])]
            self.legs.append(_Leg(b,gateway,peer_gateway,out,inc,ns,nr))
            self.out_index.update({e:ns+i for i,e in enumerate(out)})
            self.in_index.update({e:nr+i for i,e in enumerate(inc)})
            ns+=len(out);nr+=len(inc)
        self.packets={p.peer:p for p in route.remote}
        self.bundled={p.peer for p in route.remote if (node,topology.nodes[p.peer]) in selected}
        self.direct=[p for p in route.remote if p.peer not in self.bundled]
        self.seeds=h.out.new_zeros(ns,dtype=torch.int64)
        self.out_counts=torch.empty_like(self.seeds)
        self.in_counts=h.out.new_empty(nr,dtype=torch.int64)
        positions=[];self.signed=[]
        for peer in sorted(self.bundled):
            p=self.packets[peer];i=self.out_index[self.rank,peer]
            if p.codec is None:self.seeds[i]=-p.send.nbytes
            else:
                positions.append(i);self.signed.append(p.codec.count)
        self.scatter_idx=torch.tensor(positions,dtype=torch.int64,device=h.out.device)
        self.signed_values=torch.empty_like(self.scatter_idx)
        self.calls=self.wan_bundles=self.local_gather_bytes=self.local_scatter_bytes=0
        self.logical_bundled_packets=self.overlap_calls=0
        self.overlap_enabled=(os.getenv('PCC_RHS_NODE_BUNDLE_OVERLAP')=='1' and
                              os.getenv('PCC_RHS_NODE_PREFIX') not in ('previous','phase'))
        self.wan_stream=None
        self._refresh_controls()
        if self.device.type=='cuda':
            self.last_use=torch.cuda.Event()
            if self.overlap_enabled:
                self.wan_stream=torch.cuda.Stream(device=self.device)
                self.out_counts.record_stream(self.wan_stream)
                self.in_counts.record_stream(self.wan_stream)
                for _,send,receive in self.control_packets:
                    send.record_stream(self.wan_stream)
                    receive.record_stream(self.wan_stream)

    def _refresh_controls(self):
        self.control_packets=[(p.peer,p.send,p.recv) if p.codec is None else
                              (p.peer,p.codec.count,p.codec.peer_count) for p in self.direct]
        for leg in self.legs:
            if self.rank==leg.gateway:
                self.control_packets.append((leg.peer_gateway,
                    self.out_counts[leg.out_start:leg.out_start+len(leg.outgoing)],
                    self.in_counts[leg.in_start:leg.in_start+len(leg.incoming)]))

    def _choose_gateways(self,out,inc):
        changed=False
        for index,leg in enumerate(self.legs):
            members=self.topology.members
            home=members[self.topology.nodes[self.rank]];far=members[leg.peer_node];slots=self.topology.slots
            local=[0]*len(home);peer=[0]*len(far)
            for i,(s,d) in enumerate(leg.outgoing):
                n=abs(out[leg.out_start+i]);local[slots[s]]+=n;peer[slots[d]]+=n
            for i,(s,d) in enumerate(leg.incoming):
                n=abs(inc[leg.in_start+i]);local[slots[d]]+=n;peer[slots[s]]+=n
            def select(load,previous,group):
                old=slots[previous];best=max(range(len(group)),key=load.__getitem__)
                # Both endpoints saw the same ordered length ledger. Keep the
                # old owner when the gain is small or the new maximum is tied.
                gain=load[best]-load[old]
                if gain<=max(32768,sum(load)//32):return previous
                return group[best]
            gateway=select(local,leg.gateway,home);peer_gateway=select(peer,leg.peer_gateway,far)
            if gateway!=leg.gateway or peer_gateway!=leg.peer_gateway:
                self.gateway_changes+=int(gateway!=leg.gateway and self.rank==leg.gateway)
                self.legs[index]=replace(leg,gateway=gateway,peer_gateway=peer_gateway)
                changed=True
        if changed:self._refresh_controls()

    def _buffer(self,key,n):
        if self.ipc_arena is not None and key[0]=='net-recv':
            return self.ipc_arena.incoming(key[1],n)
        buf=self.store.get(key)
        if buf is None or len(buf)<n:
            # Allocate from actual payload sizes, rather than reserving the
            # sum of uncompressed faces on every gateway. Reuse on later calls.
            capacity=max(n,((n+65535)//65536)*65536)
            buf=torch.empty(capacity,dtype=torch.uint8,device=self.device)
            self.store[key]=buf
        if self.device.type=='cuda':buf.record_stream(torch.cuda.current_stream(self.device))
        return buf[:n]

    def _local_counts(self):
        self.out_counts.copy_(self.seeds)
        if self.signed:
            torch.cat(self.signed,out=self.signed_values)
            self.out_counts.index_copy_(0,self.scatter_idx,self.signed_values)
        if self.legs:dist.all_reduce(self.out_counts,group=self.local_group)
        self.in_counts.zero_()

    def _counts(self,route,h):
        self._local_counts()
        _transfer(self.control_packets,h.group)
        if self.legs:dist.all_reduce(self.in_counts,group=self.local_group)
        # One host read supplies the packet shapes for all three transport
        # segments and every direct receiver's original signed codec count.
        vals=torch.cat((route.counts,self.out_counts,self.in_counts)).tolist()
        n=len(route.counts);out=vals[n:n+len(self.out_counts)];inc=vals[n+len(out):]
        tx_sizes=[];rx_sizes=[]
        for i,p in enumerate(route.encoded):
            if p.peer in self.bundled:
                tx_sizes.append(out[self.out_index[self.rank,p.peer]])
                rx_sizes.append(inc[self.in_index[p.peer,self.rank]])
            else:
                tx_sizes.append(vals[2*i]);rx_sizes.append(vals[2*i+1])
        return tx_sizes,rx_sizes,out,inc

    def _gather(self,tx,out):
        if self.ipc_arena is not None:
            return self.ipc_arena.gather(self,tx,out)
        packets=[];gateway_frames={}
        for leg in self.legs:
            sizes=[abs(out[leg.out_start+i]) for i in range(len(leg.outgoing))]
            frame=None
            if self.rank==leg.gateway:
                frame=self._buffer(('net-send',leg.peer_node),sum(sizes))
                gateway_frames[leg.peer_node]=frame
            off=0
            for src,group in groupby(zip(leg.outgoing,sizes),key=lambda x:x[0][0]):
                rows=list(group);n=sum(k for _,k in rows)
                if src==self.rank:
                    views=[tx[d] for (_,d),_ in rows]
                    if self.rank==leg.gateway:_join(views,frame[off:off+n])
                    else:
                        if len(views)==1:span=views[0]
                        else:
                            span=self._buffer(('local-send',leg.peer_node),n);_join(views,span)
                        packets.append((leg.gateway,span,None));self.local_gather_bytes+=n
                elif self.rank==leg.gateway:
                    packets.append((src,None,frame[off:off+n]))
                off+=n
        _transfer(packets,self.local_group)
        return gateway_frames

    def _scatter(self,rx,inc,frames):
        if self.ipc_arena is not None:
            self.ipc_arena.scatter(self,rx,inc)
            return
        packets=[];pending=[]
        for leg in self.legs:
            by_rank=defaultdict(list);pos=0
            for i,(src,dst) in enumerate(leg.incoming):
                n=abs(inc[leg.in_start+i]);by_rank[dst].append((src,pos,n));pos+=n
            for receiver,items in sorted(by_rank.items()):
                n=sum(row[2] for row in items)
                if self.rank==leg.gateway:
                    frame=frames[leg.peer_node]
                    if receiver==self.rank:
                        for src,off,k in items:rx[src].copy_(frame[off:off+k])
                    else:
                        # The receiver's fragments need no repack if its slices
                        # form a contiguous range in the source-sorted frame.
                        lo=items[0][1];end=items[-1][1]+items[-1][2]
                        if end-lo==n:span=frame[lo:end]
                        else:
                            span=self._buffer(('local-scatter',leg.peer_node,receiver),n)
                            _join([frame[off:off+k] for _,off,k in items],span)
                        packets.append((receiver,span,None));self.local_scatter_bytes+=n
                elif self.rank==receiver:
                    if len(items)==1:span=rx[items[0][0]]
                    else:
                        span=self._buffer(('local-recv',leg.peer_node),n);pending.append((span,items))
                    packets.append((leg.gateway,None,span))
        _transfer(packets,self.local_group)
        for span,items in pending:
            pos=0
            for src,_,n in items:
                rx[src].copy_(span[pos:pos+n]);pos+=n

    @staticmethod
    def _outgoing(route,tx_sizes):
        batch=route._codec_graph
        encoded=(batch.pack(tx_sizes) if batch is not None else
                 [p.codec.pack(s) for p,s in zip(route.encoded,tx_sizes)])
        tx={p.peer:p.send.view(torch.uint8) for p in route.remote if p.codec is None}
        tx.update({p.peer:body for p,body in zip(route.encoded,encoded)})
        return tx

    def _gather_during_counts(self,route,h):
        self._local_counts()
        main=torch.cuda.current_stream(self.device) if self.wan_stream is not None else None
        try:
            if main is None:
                _transfer(self.control_packets,h.group)
            else:
                self.wan_stream.wait_stream(main)
                with torch.cuda.stream(self.wan_stream):
                    _transfer(self.control_packets,h.group)
            # The source controls and received controls occupy disjoint GPU
            # words. Only source-side sizes are needed to begin this gather.
            n=len(route.encoded)
            values=torch.cat((route.counts[::2],self.out_counts)).tolist()
            tx_sizes,out=values[:n],values[n:]
            tx=self._outgoing(route,tx_sizes)
            gathered=self._gather(tx,out)
        finally:
            if main is not None:main.wait_stream(self.wan_stream)
        if self.legs:dist.all_reduce(self.in_counts,group=self.local_group)
        values=torch.cat((route.counts[1::2],self.in_counts)).tolist()
        inc=values[n:]
        rx_sizes=[inc[self.in_index[p.peer,self.rank]] if p.peer in self.bundled else values[i]
                  for i,p in enumerate(route.encoded)]
        self.overlap_calls+=1
        return tx_sizes,rx_sizes,out,inc,tx,gathered

    def transport(self,route,h):
        if self.overlap_enabled:
            tx_sizes,rx_sizes,out,inc,tx,gathered=self._gather_during_counts(route,h)
        else:
            tx_sizes,rx_sizes,out,inc=self._counts(route,h)
            tx=self._outgoing(route,tx_sizes)
            gathered=self._gather(tx,out)
        if route.same_state:
            route.zero_packet_sends+=tx_sizes.count(0)
            route.zero_packet_receives+=rx_sizes.count(0)
        rx={p.peer:p.recv.view(torch.uint8) for p in route.remote if p.codec is None}
        for p,size in zip(route.encoded,rx_sizes):
            rx[p.peer]=p.codec.receive(size)
            if p.peer in self.bundled:
                index=self.in_index[p.peer,self.rank]
                p.codec.peer_count.copy_(self.in_counts[index:index+1])
        incoming={}
        bodies=[(p.peer,tx[p.peer],rx[p.peer]) for p in self.direct if p.codec is not None]
        for leg in self.legs:
            if self.rank==leg.gateway:
                n=sum(abs(v) for v in inc[leg.in_start:leg.in_start+len(leg.incoming)])
                frame=self._buffer(('net-recv',leg.peer_node),n);incoming[leg.peer_node]=frame
                bodies.append((leg.peer_gateway,gathered[leg.peer_node],frame))
                self.wan_bundles+=int(gathered[leg.peer_node].numel()>0)
        _transfer(bodies,h.group)
        self._scatter(rx,inc,incoming)
        h.raw_network_bytes+=route.raw_bytes
        h.wire_bytes+=route.raw_wire+sum(8+abs(s) for s in tx_sizes)
        h.wire_bytes+=8*sum(self.packets[p].codec is None for p in self.bundled)
        self.logical_bundled_packets+=len(self.bundled);self.calls+=1
        if self.adaptive_gateway:self._choose_gateways(out,inc)
        if self.last_use is not None:self.last_use.record(torch.cuda.current_stream(self.device))
        return rx_sizes

    def close(self):
        group,self.local_group=self.local_group,None
        if group is not None:
            try:
                if self.last_use is not None:self.last_use.synchronize()
                if self.ipc_arena is not None:self.ipc_arena.close()
            finally:
                if dist.is_initialized():dist.destroy_process_group(group)
