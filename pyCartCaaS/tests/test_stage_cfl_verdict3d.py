"""Verify the native batch's final-state maxima across two physical subdomains."""
from datetime import timedelta
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D


def exercise(rank,url):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=url,world_size=2,rank=rank,timeout=timedelta(seconds=90))
    try:
        cfg=CaseConfig3D(nx=19,ny=19,nz=30,pml_cells=5,backend='torch',device='cpu',
                         ns_flag=1,viscous_scheme='energy_stable',reference_velocity=.2,
                         les_model='wale',les_dt_interval=2,persistent_rk_buffers=True,
                         streamed_energy_rhs=True,low_memory_rk=True,compact_pml_aux=True,
                         filter_sigma=.005,cfl=.08)
        results=[]
        for mode in ('0','1'):
            os.environ['PCC_CFL_STAGE_VERDICT']=mode
            s=DistributedSolver3D.initialize(cfg,process_grid=(1,1,2))
            s.state.q[4,6:10,7:11,8:11]+=.01*(1+rank)
            dt=[]
            for _ in s._consecutive_step_indices(6):
                s.step(diagnostics=False);dt.append(s.last_dt)
            qs=s.state.q.clone();aux=s.state.pml_aux.data.clone()
            # Public state may change between independent calls, including
            # through an untracked alias. The completed batch owns no cache.
            s.state.q.data[4,7:9,7:10,8:11]+=.02*(1+rank)
            dt.append(s.estimate_dt())
            assert getattr(s,'_consecutive_cfl',None) is None
            count=getattr(s,'_consecutive_cfl_reuses',0)
            results.append((dt,qs,aux,count))
            s.close()
        (ad,aq,ap,ac),(bd,bq,bp,bc)=results
        assert ad==bd and torch.equal(aq,bq) and torch.equal(ap,bp)
        assert ac==0 and bc==3
    finally:
        os.environ.pop('PCC_CFL_STAGE_VERDICT',None)
        dist.destroy_process_group()


def test_final_stage_cfl_matches_periodic_wale_refresh(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'init').as_uri(),),nprocs=2,
                       join=True,start_method='fork')
