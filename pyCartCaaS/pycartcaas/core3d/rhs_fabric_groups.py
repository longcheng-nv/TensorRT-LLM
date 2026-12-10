"""Use an independently verified InfiniBand group for its inter-host Cartesian faces."""
import json
import os
from pathlib import Path
import socket

import torch.distributed as dist


def nccl_options(network):
    options=dist.ProcessGroupNCCL.Options()
    options.config.net_name=network
    return options


def rank_groups(hosts, document):
    if document.get("version") != 1:
        raise ValueError("Expected version 1 of the Cartesian network map")
    used=set()
    groups=[]
    for names in document["ib_host_groups"]:
        if (not isinstance(names,list) or len(names)<2 or len(set(names))!=len(names)
                or any(not isinstance(name,str) or not name or name in used for name in names)):
            raise ValueError("Expected disjoint groups of distinct physical IB hosts")
        used.update(names)
        ranks=[i for i,host in enumerate(hosts) if host in names]
        if len({hosts[i] for i in ranks})>=2:
            groups.append(ranks)
    return groups


class RhsFabricGroups:
    def __init__(self, rank, hosts, world, members, fast_group):
        self.rank,self.hosts,self.world=rank,tuple(hosts),world
        self.members,self.fast=frozenset(members),fast_group
        self.bytes={"world_tx":0,"world_rx":0,"ib_tx":0,"ib_rx":0}

    @classmethod
    def open(cls, halo, like, filename):
        if halo.group is not None and halo.group is not dist.group.WORLD:
            raise ValueError("A Cartesian network map requires the world process group")
        world=dist.group.WORLD
        rank=dist.get_rank(world)
        records=[None]*dist.get_world_size(world)
        supported=(like.is_cuda and dist.get_backend(world)=="nccl" and
                   os.getenv("PCC_RHS_PIPELINE_FACES") in (None,"","0","off") and
                   halo._face_pipeline is None and getattr(halo,"_reference_faces",None) is None)
        host=os.getenv("PCC_ALLOCATED_HOST",socket.gethostname()).split(".")[0]
        dist.all_gather_object(records,(host,supported),group=world)
        if not all(item[1] for item in records):return None
        hosts=[item[0] for item in records]
        settings=[None]
        if rank==0:
            try:settings[0]=(rank_groups(hosts,json.loads(Path(filename).read_text())),None)
            except (OSError,ValueError,KeyError,TypeError) as exc:settings[0]=([],str(exc))
        dist.broadcast_object_list(settings,src=0,group=world)
        groups,error=settings[0]
        if error:raise ValueError(error)
        if not groups:return None
        local=[];active=None
        for members in groups:
            group=dist.new_group(ranks=members,backend="nccl",pg_options=nccl_options("IB"),
                                 device_id=like.device,group_desc="pyCartCaaS IB faces")
            if rank in members:
                local,active=members,group
                # Every member participates before any sparse P2P on a new communicator.
                dist.barrier(group=group,device_ids=[like.device.index])
        return cls(rank,hosts,world,local,active)

    def exchange(self,packets,*,omit_empty=False):
        ops=[[],[]]
        for side in (-1,1):
            for packet_index,sending in ((side,True),(-side,False)):
                if packet_index not in packets:continue
                peer,tx,rx=packets[packet_index]
                tensor=tx if sending else rx
                if tensor is None or (omit_empty and tensor.numel()==0):continue
                fast=peer in self.members and self.hosts[peer]!=self.hosts[self.rank]
                group=self.fast if fast else self.world
                ops[fast].append(dist.P2POp(dist.isend if sending else dist.irecv,tensor,peer,group))
                key=("ib_" if fast else "world_")+("tx" if sending else "rx")
                self.bytes[key]+=tensor.numel()*tensor.element_size()
        # All ranks enqueue ordinary world traffic first. A CUDA stream wait
        # on each work preserves the original buffer lifetime across groups.
        for batch in ops:
            if batch:
                for request in dist.batch_isend_irecv(batch):request.wait()

    def close(self):
        if self.fast is not None:
            dist.destroy_process_group(self.fast)
            self.fast=None
