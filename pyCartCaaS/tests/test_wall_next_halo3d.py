"""Sparse wall multicast repairs all ghost faces, edges and corners of the next stage."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.brick_wall import _PeerExchange,_exchange
from pycartcaas.core3d.wall_next_halo import WallHaloReturn,ghost_destinations


def _grid_ids(bounds,nx,ny,device):
    xyz=[torch.arange(a,b,device=device) for a,b in bounds]
    z,y,x=torch.meshgrid(*reversed(xyz),indexing='ij')
    return x+nx*(y+ny*z)


def _exercise(rank,endpoint):
    dist.init_process_group('gloo',init_method=endpoint,rank=rank,world_size=8,timeout=timedelta(seconds=45))
    try:
        for perm in (None,(7,2,3,1,6,5,0,4)):
            layout=BrickLayout((31,29,27),(2,2,2),rank,(),(2,2,1),brick_rank_map=perm)
            nx,ny,nz=layout.shape_xyz
            all_ids=torch.arange(nx*ny*nz)
            # Several entirely empty material owners and physical rim cells.
            material=all_ids[((all_ids//19+all_ids%31)%11==rank)&(all_ids%3==0)] if rank<5 else all_ids[:0]
            owners=layout.owners(material);order=torch.argsort(owners,stable=True)
            write=order[material[order]%5!=0]
            outgoing=torch.bincount(owners[write],minlength=8);incoming=torch.empty_like(outgoing)
            dist.all_to_all_single(incoming,outgoing)
            sends,receives=torch.stack((outgoing,incoming)).tolist()
            requested=_exchange(material[write],sends,receives,None)
            route=SimpleNamespace(global_cells=material,write_order=write,write_indices=layout.local_indices(requested),
                                  return_peers=_PeerExchange(sends,receives,rank,None))
            wall=SimpleNamespace(layout=layout,rank=rank,world=8,group=None)
            plan=WallHaloReturn(wall,route,6)
            ids=_grid_ids(layout.padded_bounds(6),nx,ny,'cpu')
            padded=torch.stack([ids.double()+j*.5 for j in range(5)])
            initial=padded.clone()
            for iteration in (1,2):
                padded.copy_(initial)
                updates=torch.stack([2.*material.double()+j*.25+iteration for j in range(4)],dim=1)
                owned=plan.project(updates,padded)
                expected=torch.stack([2.*requested.double()+j*.25+iteration for j in range(4)],dim=1)
                assert torch.equal(owned,expected)
                atom=((ids//19+ids%31)%11<5)&(ids%3==0)&(ids%5!=0)
                for axis,size in ((ids%nx,nx),((ids//nx)%ny,ny),(ids//(nx*ny),nz)):
                    atom&=(axis>=3)&(axis<size-3)
                assert torch.equal(padded[0],initial[0])
                for j in range(4):
                    needed=torch.where(atom,2.*ids.double()+j*.25+iteration,initial[j+1])
                    assert torch.equal(padded[j+1],needed),(rank,perm,iteration,j)
    finally:dist.destroy_process_group()


def test_sparse_ghost_multicast_matches_global_reference(tmp_path):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        mp.start_processes(_exercise,args=((tmp_path/'gloo').as_uri(),),nprocs=8,start_method='fork')
    finally:
        torch.set_num_threads(threads)


def test_ghost_plans_cover_uneven_bricks_with_singleton_axes():
    layout=BrickLayout((57,49,31),(3,2,1),0,(),(1,1,1))
    ids=torch.arange(0,np.prod(layout.shape_xyz),127)
    peers,rows=ghost_destinations(layout,ids,6)
    nx,ny,_=layout.shape_xyz
    coords=torch.stack((ids%nx,(ids//nx)%ny,ids//(nx*ny)))
    for rank in range(6):
        l=BrickLayout(layout.shape_xyz,layout.partitions,rank)
        wanted=torch.ones_like(ids,dtype=torch.bool)
        for axis,(lo,hi),size in zip(coords,l.padded_bounds(6),layout.shape_xyz):
            wanted&=(axis>=max(lo,3))&(axis<min(hi,size-3))
        wanted&=layout.owners(ids)!=rank
        assert torch.equal(torch.sort(rows[peers==rank]).values,torch.nonzero(wanted,as_tuple=True)[0])
