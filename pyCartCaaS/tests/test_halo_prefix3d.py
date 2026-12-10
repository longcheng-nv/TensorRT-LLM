from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import exchange_faces
from pycartcaas.core3d.halo_frame import PrefixChannel, exchange_prefix, prefix_capacity


class Packet:
    def __init__(self, sizes, index):
        self.send_raw=torch.empty(8192,dtype=torch.uint8)
        self.recv_raw=torch.empty_like(self.send_raw)
        self.count=sizes[index:index+1]
        self.peer_count=sizes[index+1:index+2]

    def pack(self,n): return self.send_raw[:abs(n)]
    def receive(self,n): return self.recv_raw[:abs(n)]
    def unpack(self,n): self.n=abs(n)


def exercise(rank,path):
    dist.init_process_group('gloo',init_method='file://'+str(path),rank=rank,world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        sizes=torch.empty(4,dtype=torch.int64)
        codecs={s:Packet(sizes,2*j) for j,s in enumerate((-1,1))}
        channels={s:PrefixChannel(c) for s,c in codecs.items()}
        sizes_per_side=(11,4300,8,8192,2703,48)
        for t in range(16):
            packets={}
            for j,(s,c) in enumerate(codecs.items()):
                n=sizes_per_side[(t+rank+j)%len(sizes_per_side)]
                c.count.fill_(-n if n==8192 else n)
                c.send_raw.copy_((torch.arange(8192)+rank*47+j*71+t).to(torch.uint8))
                packets[s]=(1-rank,c.send_raw,c.recv_raw)
            raw,wire,fit=exchange_prefix(packets,channels,sizes,None,lambda d: exchange_faces(d,None))
            assert raw==16384 and wire>=sum(abs(int(c.count))+8 for c in codecs.values())
            for j,(s,c) in enumerate(codecs.items()):
                peer_n=sizes_per_side[(t+1-rank+1-j)%len(sizes_per_side)]
                ref=(torch.arange(peer_n)+(1-rank)*47+(1-j)*71+t).to(torch.uint8)
                assert c.n==peer_n and torch.equal(c.recv_raw[:c.n],ref)
    finally:
        dist.destroy_process_group()


def test_asymmetric_sizes_and_repeated_periodic_peer(tmp_path):
    mp.start_processes(exercise,args=(Path(tmp_path)/'init',),nprocs=2,start_method='fork')


def test_prefix_capacity_is_aligned_and_bounded():
    assert prefix_capacity(None,60000)==0
    assert prefix_capacity(-8096,8096)==8096
    assert 32768<prefix_capacity(50000,60000)<50000
    assert prefix_capacity(401,60000)%16==0
