"""Verify selected FP64 pressure and actual executed boundary DC stencils on periodic peer pairs."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.dc_stencil_exchange import StencilDC, _may_be_active
from test_dc_pair_certificate3d import CPUColumns


def ghost_state(op, framing, q, axis, quiet):
    op._far_pressure = {}
    ghosts = framing.ghosts(op,q,axis,quiet) if framing else op._ghosts(q,axis,quiet)
    result = {}
    for side, face in ghosts.items():
        pressure = torch.empty_like(face[0])
        op._pressure(face, pressure)
        if side in op._far_pressure:
            ids, values = op._far_pressure[side]
            plane = pressure.select(2-axis, 0 if side < 0 else 2)
            plane[ids//plane.shape[1], ids%plane.shape[1]] = values
        if framing:
            framing.publish_pressure(axis, side, pressure)
        result[side] = (face, pressure)
    return result


def proposals(op, q, axis, ghosts):
    # Includes the original two flux reads when either factor is nonzero.
    p = torch.empty_like(q[0])
    op._pressure(q, p)
    dim = 3-axis
    extp = torch.cat((ghosts[-1][1],p,ghosts[1][1]), dim-1).movedim(dim-1,0)
    extq = torch.cat((ghosts[-1][0],q,ghosts[1][0]), dim).movedim(dim,0)
    g = (-.25*extp[:-2]+.5*extp[1:-1])-.25*extp[2:]
    a, b = g[1:-1]-g[2:], g[1:-1]-g[:-2]
    ratio = .5*(a*a+b*b)/(extp[2:-2]*extp[2:-2])+1e-16
    s = (1-torch.full_like(ratio,op.config.dc_filter_threshold)/ratio).clamp(0.,1.)
    weights = (.5*(s[:-1]+s[1:])).unsqueeze(1)
    f = (((extq[1:-4]/16-3*extq[2:-3]/16)+3*extq[3:-2]/16)-extq[4:-1]/16)
    lo, hi = weights[:-1], weights[1:]
    center = extq[3:-3]
    mask=(lo!=0)|(hi!=0)
    return mask, torch.where(mask,center-(hi*f[1:]-lo*f[:-1]),center)


def check_ranks(rank, path, predicted):
    dist.init_process_group('gloo',init_method='file://'+path+'/init',world_size=4,rank=rank)
    # Unequal extents and both signs on each repeated physical peer.
    layout = BrickLayout((27,23,9),(2,2,1),rank,('x','y'))
    original,candidate = (CPUColumns(layout,None) for _ in range(2))
    for op in (original,candidate): op.config=SimpleNamespace(dc_filter_threshold=1e-5)
    from pycartcaas.core3d.dc_stencil_prediction import PredictedStencilDC
    cls = PredictedStencilDC if predicted else StencilDC
    sharp = cls(1)
    for it in range(9):
        q=torch.zeros(layout.owned_shape,dtype=torch.float64);q[0]=1.;q[4]=2.5
        if it in (1,2,3,5,8):
            q[4,::3,::3,0:3]=3.+rank
            q[1,::3,::3,-2:]=-.002333333333
        if it in (3,5):
            q[4,1::3,1::2,-1]+=.4
            q[1,0,0,0]=-0.
            if rank % 2: q[1,1,1,-1]=float('nan')
        if it==6: q[4].fill_(10.)
        if it==7: sharp=cls(1)   # both peers recover a new history after accepted restart
        for axis in (0,1):
            quiet={-1,1} if it==4 and axis==1 else ()
            old=ghost_state(original,None,q,axis,quiet)
            new=ghost_state(candidate,sharp,q,axis,quiet)
            for side in (-1,1):
                assert torch.equal(old[side][1].contiguous().view(torch.int64),new[side][1].contiguous().view(torch.int64))
            for a,b in zip(proposals(original,q,axis,old),proposals(candidate,q,axis,new)):
                assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
        if it==6:
            assert sharp.empty_frames and sharp.covered and sharp.repaired
            assert sharp.summaries_B+sharp.first_B+sharp.repair_B==candidate.wire_bytes
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(),reason='Needs periodic Gloo peer pairs')
@pytest.mark.parametrize("predicted",[False,True])
def test_active_stencil_reads_survive_transitions_and_unequal_periodic_sides(predicted):
    with TemporaryDirectory() as path:
        mp.start_processes(check_ranks,args=(path,predicted),nprocs=4,start_method='fork',join=True)


def test_threshold_equality_is_a_conservative_read():
    p=torch.ones((5,9),dtype=torch.float64)
    assert bool(_may_be_active(p,1e-16).all())
    p[2,3]=float('nan')
    mask=_may_be_active(p,1e-5)
    assert mask.sum()==1 and mask[0,3]
