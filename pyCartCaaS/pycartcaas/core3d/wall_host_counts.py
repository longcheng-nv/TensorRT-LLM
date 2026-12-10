"""Transpose fixed-width immersed-wall control rows through one delegate per physical host."""
import socket

import torch
import torch.distributed as dist

from .rhs_host_groups import RhsHostGroups


class HostWallCounts:
    def __init__(self, group, hosts):
        self.group = group
        self.rank = dist.get_rank(group)
        mapping = RhsHostGroups.from_labels(hosts)
        self.members = mapping.members
        self.mine = mapping.nodes[self.rank]
        self.local = self.members[self.mine]
        self.world = len(hosts)
        self.slot = mapping.slots[self.rank]
        self.rank_order = [r for members in self.members for r in members]
        self.receive_order = []
        for dest in range(len(self.local)):
            slots = [0]*self.world
            offset = 0
            for members in self.members:
                for j,r in enumerate(members):
                    slots[r] = offset + dest*len(members) + j
                offset += len(self.local)*len(members)
            self.receive_order.extend(slots)
        self.cache = {}
        self.calls = 0
        self.sent_interhost_packets = self.sent_interhost_bytes = 0

    @classmethod
    def discover(cls, group):
        rows = [None]*dist.get_world_size(group)
        dist.all_gather_object(rows, socket.gethostname(), group=group)
        if len(set(rows)) in (1,len(rows)):
            return None
        return cls(group, rows)

    def _op(self, fn, value, rank):
        peer = dist.get_global_rank(self.group,rank) if self.group is not None else rank
        return dist.P2POp(fn, value, peer, self.group)

    @staticmethod
    def _wait(operations):
        if operations:
            for work in dist.batch_isend_irecv(operations):
                work.wait()

    def _buffers(self, packet):
        key = (packet.device,packet.dtype,packet.shape[1])
        cached = self.cache.get(key)
        if cached is None:
            n,width = len(self.local),packet.shape[1]
            received = packet.new_empty((n*self.world,width))
            rows = packet.new_empty((n,self.world,width))
            cached = (rows, received,
                      torch.tensor(self.rank_order,device=packet.device,dtype=torch.int64),
                      torch.tensor(self.receive_order,device=packet.device,dtype=torch.int64))
            self.cache[key] = cached
        return cached

    def transpose(self, tensor):
        if tensor.ndim < 1 or tensor.shape[0] != self.world or not tensor.is_contiguous():
            raise ValueError("Wall control rows must be contiguous and ordered by process-group rank")
        packet = tensor.view(self.world,-1)
        leader = self.local[0]
        self.calls += 1
        if self.rank != leader:
            result = torch.empty_like(packet)
            self._wait([self._op(dist.isend,packet,leader)])
            self._wait([self._op(dist.irecv,result,leader)])
            return result.view_as(tensor)
        rows,received,rank_order,receive_order = self._buffers(packet)
        rows[0].copy_(packet)
        self._wait([self._op(dist.irecv,rows[j],r) for j,r in enumerate(self.local) if j])
        # Destination-host blocks each contain every local sender in rank order.
        tx = rows.transpose(0,1).index_select(0,rank_order).flatten(0,1)
        ops = []
        offset = 0
        for host,members in enumerate(self.members):
            length = len(members)*len(self.local)
            send = tx.narrow(0,offset,length)
            recv = received.narrow(0,offset,length)
            if host == self.mine:
                recv.copy_(send)
            else:
                peer = members[0]
                ops.extend((self._op(dist.isend,send,peer),self._op(dist.irecv,recv,peer)))
                self.sent_interhost_packets += 1
                self.sent_interhost_bytes += send.nbytes
            offset += length
        self._wait(ops)
        merged = received.index_select(0,receive_order).view_as(rows)
        self._wait([self._op(dist.isend,merged[j],r) for j,r in enumerate(self.local) if j])
        return merged[0].view_as(tensor)


def transpose(wall, packet):
    host_counts = getattr(wall,"_host_counts",None)
    if host_counts is not None:
        return host_counts.transpose(packet)
    result = torch.empty_like(packet)
    dist.all_to_all_single(result,packet,group=wall.group)
    return result
