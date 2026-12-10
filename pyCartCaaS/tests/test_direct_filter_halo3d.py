"""Compare physical faces, edge strips and corners with the existing three sweeps."""
from datetime import timedelta
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_cuts import ExplicitBrickLayout
from pycartcaas.core3d.brick_halo import BrickExchange
from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.filter_direct_halo import DirectFilterExchange


def compare(rank,url):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=url,world_size=8,rank=rank,timeout=timedelta(seconds=100))
    try:
        cuts=((0,9,21),(0,10,23),(0,11,24))
        perm=(6,4,5,7,0,2,1,3)
        for periodic in ((),('x','y','z')):
            layout=ExplicitBrickLayout((21,23,24),(2,2,2),rank,periodic,(1,2,1),
                        brick_rank_map=perm,physical_host_ids=(0,0,0,1,2,3,3,3),cuts_xyz=cuts)
            q=torch.empty(layout.owned_shape,dtype=torch.float64)
            q.view(torch.int64).copy_(torch.arange(q.numel()).reshape(q.shape)+rank*10**6)
            q.view(torch.int64)[1,...]=-2**63
            q.view(torch.int64)[3,...]=0x7ff8000000000123
            base=BrickExchange(layout,q,3)
            direct=DirectFilterExchange(layout,q,None,False,None,'direct')
            for offset in (0,129):
                q.view(torch.int64)[0,...]+=offset
                direct.out.fill_(float('nan'))
                expected=base(q).view(torch.int64)
                assert torch.equal(expected,direct(q).view(torch.int64))
            assert direct.calls==2 and direct.raw_network_bytes==2*direct.raw_bytes
            assert direct.wire_bytes==direct.raw_network_bytes

        os.environ['PCC_FILTER_TRANSPORT']='direct-prefix'
        cfg=CaseConfig3D(nx=21,ny=23,nz=24,pml_cells=5,backend='torch',device='cpu',
                         ns_flag=1,viscous_scheme='energy_stable',reference_velocity=.2,
                         persistent_rk_buffers=True,streamed_energy_rhs=True,low_memory_rk=True,
                         compact_pml_aux=True,filter_sigma=.01)
        solver=DistributedSolver3D.initialize(cfg,process_grid=(2,2,2),ranks_per_node_xyz=(2,2,2),brick_rank_map=perm)
        q=solver.state.q
        q[4]+=torch.sin(torch.arange(q[4].numel(),dtype=q.dtype).view_as(q[4]))*(rank+1)*.001
        filtered=solver._filter(q)
        assert solver.halo_workspace_metadata['direct_filter_exchanges']==1
        solver._filter_halo=BrickExchange(solver.layout,q,3)
        assert torch.equal(filtered,solver._filter(q))
        solver.close()
    finally:
        os.environ.pop('PCC_FILTER_TRANSPORT',None)
        dist.destroy_process_group()


def test_direct_filter_complete_cube(tmp_path):
    mp.start_processes(compare,args=((tmp_path/'init').as_uri(),),nprocs=8,join=True,start_method='fork')
