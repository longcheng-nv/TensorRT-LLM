"""Check the physical-edge split, including all six real ghost planes and compact rollback addresses."""
from dataclasses import asdict
from itertools import product

import numpy as np
import pytest
import torch

from pycartcaas.backend import get_backend
from pycartcaas.core3d.cartesian import _PatchConfig,_aux_views,_compact,_local_slices
from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.pml import PMLCoefficients,pml_rhs,reference_vector
from pycartcaas.core3d.pml_owned_views import OwnedPMLPlan
from pycartcaas.core3d.reference_edge_tiles import partition,split_edges

SHAPE=(86,80,76)
WHOLE=tuple((0,n) for n in SHAPE)
DEEP=((0,38),(0,34),(0,32))
CUT=(16,16,14)


def extended(block,base):
    return tuple((max(a-6,lo),min(b+6,hi)) for (a,b),(lo,hi) in zip(block,base))


def test_global_geometry_assigns_every_cell_once_and_preserves_existing_phases():
    cuts=(18,16,15)
    regions=(((0,42),(0,40),(0,38)),((42,48),(1,20),(3,13)))
    r=partition(regions,SHAPE,8,'18,16,15')
    assert r[-1]==(1,regions[1]) and all(i==0 for i,_ in r[:-1])
    for grid in product((0,1),repeat=3):
        spans=tuple((0,n//2) if not side else (n//2,n) for side,n in zip(grid,SHAPE))
        cells=np.zeros(tuple(b-a for a,b in spans),np.int8)
        for box in split_edges(spans,SHAPE,8,cuts):
            idx=tuple(slice(x-a,y-a) for (x,y),(a,b) in zip(box,spans))
            cells[idx]+=1
            assert all(a<=x<y<=b for (x,y),(a,b) in zip(box,spans))
        assert np.all(cells==1)
    assert split_edges(regions[0],SHAPE,8,cuts,'xy')==(regions[0],)


def test_subtiles_cover_the_same_pitched_compact_pml_words_without_overlap():
    cfg=CaseConfig3D(nx=86,ny=80,nz=76,pml_cells=8,ns_flag=True,viscous_scheme='energy_stable',les_model='wale')
    lu=torch.empty((),dtype=torch.float64)
    parent=extended(DEEP,WHOLE)
    rank=_compact(cfg,parent,lu)
    rank.data.copy_(torch.arange(rank.data.numel(),dtype=lu.dtype))
    target=rank.empty_like()
    def support(parts):
        tally=rank.empty_like().zero_()
        for block in parts:
            ext=extended(block,parent)
            output=(*ext[:2],block[2])
            tile=_compact(cfg,output,lu)
            pairs=_aux_views(rank,tile,parent,output,block)
            window=tuple(v-a for ab,(a,b) in zip(block[:2],ext[:2]) for v in ab)
            plan=OwnedPMLPlan.build(rank,tile,pairs,window)
            assert plan is not None
            regs=plan.bind(rank,rank,target,1,lu,torch.empty(rank.owned_shape,dtype=lu.dtype))
            assert regs is not None
            for d,(boxes,other,pitches) in enumerate(regs):
                for word,(_,_,storage) in zip(plan.rows[d],boxes):
                    desc=next(v for v in pairs if v[0].direction==d and v[2].lo+v[3][3-d].start==word.lo)
                    actual=rank.view(desc[0])[desc[1]]
                    assert torch.equal(actual,storage.as_strided(actual.shape,(*word.pitches,1)))
                    tally.view(desc[0])[desc[1]]+=1
        return tally.data
    ref=support([DEEP]);new=support(split_edges(DEEP,SHAPE,8,CUT))
    assert torch.equal(ref,new) and torch.max(new)<=1 and torch.sum(new)>0


def test_three_rk_stage_q_and_pml_words_match_full_six_layer_operator():
    cfg=CaseConfig3D(nx=86,ny=80,nz=76,pml_cells=8,ns_flag=True,viscous_scheme='energy_stable',
                     les_model='wale',streamed_energy_rhs=True,freestream_velocity=(0.,0.,.19))
    backend=get_backend('numpy','cpu')
    full=extended(DEEP,WHOLE)
    shape=tuple(b-a for a,b in reversed(full))
    rng=np.random.default_rng(8031)
    qref=reference_vector(cfg)[:,None,None,None]+rng.normal(scale=.001,size=(5,*shape))
    mref=rng.normal(scale=.002,size=(3,5,*shape))
    pieces=split_edges(DEEP,SHAPE,8,CUT);assert len(pieces)==6
    def run(parts):
        q=qref.copy();m=mref.copy();snapshots=[]
        for stage in (1,2,3):
            dq=np.zeros_like(q);da=np.zeros_like(m)
            for part in parts:
                ext=extended(part,full)
                size=tuple(b-a for a,b in ext)
                patch=_PatchConfig(**{**asdict(cfg),'nx':size[0],'ny':size[1],'nz':size[2],
                                   'parent_spacing':cfg.spacing,'mesh_start':tuple(a for a,b in ext)})
                coef=PMLCoefficients.build(cfg,backend,bounds_xyz=ext)
                at=_local_slices(ext,full)
                rr,dd=pml_rhs(q[at].copy(),m[(slice(None),*at)].copy(),patch,coef)
                own=_local_slices(part,full);src=_local_slices(part,ext)
                dq[own]=rr[src];da[(slice(None),*own)]=dd[(slice(None),*src)]
            a,b=((0.,1.),(.75,.25),(1./3.,2./3.))[stage-1]
            q=a*qref+b*(q+1e-5*dq);m=a*mref+b*(m+1e-5*da)
            snapshots.append((dq.copy(),da.copy(),q.copy(),m.copy()))
        return snapshots
    for stage,(old,new) in enumerate(zip(run([DEEP]),run(pieces)),1):
        for name,a,b in zip(('rhs','daux','q','pml'),old,new):
            assert np.array_equal(a.view(np.uint64),b.view(np.uint64)),(stage,name,np.max(abs(a-b)))
