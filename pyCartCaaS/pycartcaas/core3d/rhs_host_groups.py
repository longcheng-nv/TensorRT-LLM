"""Physical host membership, independent of the mathematical Cartesian brick map."""
from dataclasses import dataclass
from math import prod
import os
import socket

import torch.distributed as dist


@dataclass(frozen=True)
class RhsHostGroups:
    nodes: tuple
    members: tuple
    slots: tuple

    @classmethod
    def from_labels(cls,labels):
        ids={};members=[];nodes=[];slots=[]
        for rank,label in enumerate(labels):
            if label not in ids:
                ids[label]=len(members);members.append([])
            node=ids[label];nodes.append(node);slots.append(len(members[node]));members[node].append(rank)
        return cls(tuple(nodes),tuple(tuple(group) for group in members),tuple(slots))

    @classmethod
    def discover(cls,halo):
        group=halo.group if halo.group is not None else dist.group.WORLD
        if group is not dist.group.WORLD:return None
        names=[None]*dist.get_world_size()
        dist.all_gather_object(names,os.environ.get('PCC_ALLOCATED_HOST',socket.gethostname()),group=group)
        groups=cls.from_labels(names)
        block=prod(halo.layout.ranks_per_node_xyz)
        # Before the tile planner adopts these physical rectangles, its old
        # local-ready milestone must remain conservative on every rank.
        if any(len(set(groups.nodes[i:i+block]))!=1 for i in range(0,len(names),block)):
            halo.physical_host_fallback='An existing logical node block spans physical hosts'
            return None
        return groups


class RoutedTileAvailability:
    """Exact stage of the latest intersected destination ghost rectangle."""

    def __init__(self,halo):
        layout=halo.layout;volume=halo.out;route=halo._face_pipeline
        base=tuple(pair[0] for pair in layout.padded_bounds(6))
        if volume.stride(-1)!=1:raise ValueError('Expected a contiguous padded physical volume')
        stages=[]
        for stage,wave in ((2,getattr(route,'post',())),(1,route.remote)):
            boxes=[]
            for packet in wave:
                targets=([p[1] for p in packet.pieces] if hasattr(packet,'pieces') else
                         [view for view,_ in packet.targets.parts])
                for target in targets:
                    # The first word is in conservative component zero. Recover
                    # its actual padded coordinate even on uneven, periodic bricks.
                    offset=target.storage_offset()-volume.storage_offset()
                    if not 0<=offset<volume.stride(0):raise ValueError('Invalid route target offset')
                    z,within=divmod(offset,volume.stride(1));y,x=divmod(within,volume.stride(2))
                    starts=tuple(lo+d for lo,d in zip(base,(x,y,z)))
                    boxes.append(tuple((a,a+n) for a,n in zip(starts,reversed(target.shape[1:]))))
            stages.append((stage,tuple(boxes)))
        self.stages=tuple(stages)

    def __call__(self,extent):
        # Local rectangles are complete at stage 0. A physical boundary or a
        # three-axis corner has no receive and needs no remote event.
        for stage,boxes in self.stages:
            for region in boxes:
                if all(a<d and c<b for (a,b),(c,d) in zip(extent,region)):
                    return stage
        return 0
