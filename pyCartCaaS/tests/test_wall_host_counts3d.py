from datetime import timedelta
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.wall_host_counts import HostWallCounts, transpose


def exercise(rank,url):
    torch.set_num_threads(1)
    world=5
    dist.init_process_group('gloo',init_method=url,rank=rank,world_size=world,timeout=timedelta(seconds=45))
    try:
        # Ranks on one host are interspersed, and the last host has only one GPU.
        for labels in [(0,1,0,2,1),(1,2,2,2,0)]:
            router=HostWallCounts(None,labels)
            wall=SimpleNamespace(group=None,_host_counts=router)
            for k,shape in enumerate(((world,), (world,3), (world,2,4), (world,3))):
                packet=torch.arange(torch.tensor(shape).prod().item(),dtype=torch.int64).view(shape)+rank*1000+k
                if k==1:
                    packet[:,2]=int(rank==3)*2
                if k==2:
                    packet[rank,:,3]=~packet[rank,:,3]
                exact=torch.empty_like(packet)
                dist.all_to_all_single(exact,packet)
                answer=transpose(wall,packet)
                assert torch.equal(answer,exact)
                packet.zero_()
                assert torch.equal(answer,exact)
            assert router.calls==4
            assert router.sent_interhost_packets==(8 if rank==labels.index(labels[rank]) else 0)
    finally:
        dist.destroy_process_group()


def test_sparse_wall_counts_over_interleaved_host_delegates(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'init').as_uri(),),nprocs=5,join=True,start_method='fork')
