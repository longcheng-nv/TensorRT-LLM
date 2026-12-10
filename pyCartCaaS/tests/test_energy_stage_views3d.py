"""Regression checks for the solver's pitched projection of an owned conservative stage."""
from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d import energy_cute


def test_pitched_rhs_unused_kernel_arguments_are_flattenable():
    nz, ny, nx = 9, 8, 7
    q = torch.empty((5,nz,ny,nx), dtype=torch.float64)
    mu = torch.empty_like(q[0])
    grad = mu.new_empty((6,nz,ny,nx))
    out = torch.empty_like(q)[:,2:-2]
    assert not out.is_contiguous()
    cfg = SimpleNamespace(periodic_axes='xyz', nx=nx, ny=ny, nz=nz, gamma=1.4,
                          prandtl=.72, spacing=(.1,.1,.1))
    args = energy_cute._launch_parameters(q,(q.clone(),mu,mu,grad,mu,mu),cfg,0,
                                          owned_slice=slice(2,-2),out=out,pml=None,check_layout=False)
    for name in ('hm','sig','a0','a1','b0','b1','dt'):
        assert args[name].view(-1).data_ptr() == args[name].data_ptr()


@pytest.mark.parametrize('stage', (1,2,3))
def test_conservative_owned_destination_and_cell_alias(stage):
    q = torch.empty((5,11,9,16), dtype=torch.float64)
    tmp = torch.empty_like(q)[:,2:8]
    destination = tmp[:,:,1:8,2:11]
    base = torch.empty_like(q)[:,2:8,1:8,2:11] if stage > 1 else None
    dt = q.new_tensor(.0125)
    k,b,d,t,f,z,y = energy_cute.conservative_epilogue(q,tmp,(2,11,1,8),(stage,None,None,dt),(base,destination))
    assert (k,f,z,y) == (stage,*destination.stride()[:3])
    assert d.data_ptr() == destination.data_ptr() and (stage == 1 or b.data_ptr()==base.data_ptr())
    assert t.data_ptr() == dt.data_ptr()
    shifted = tmp[:,:,1:8,3:12]
    with pytest.raises(ValueError,match='align every output cell'):
        energy_cute.conservative_epilogue(q,tmp,(2,11,1,8),(stage,None,None,dt),(base,shifted))
    with pytest.raises(ValueError,match='independent of the current state'):
        energy_cute.conservative_epilogue(q,tmp,(2,11,1,8),(stage,None,None,dt),(base,q[:,2:8,1:8,2:11]))
    if stage > 1:
        with pytest.raises(ValueError,match='independent storage'):
            energy_cute.conservative_epilogue(q,tmp,(2,11,1,8),(stage,None,None,dt),(destination,destination))


def test_metric_certificate_tracks_mutation_and_rejects_mixed_axes():
    q = torch.full((9,),.125,dtype=torch.float64)
    assert energy_cute._constant_metric_inverse(q) == 8.
    q[4] = .25
    assert energy_cute._constant_metric_inverse(q) == 0.
    q.fill_(.25)
    assert energy_cute._constant_metric_inverse(q) == 4.
    for val in (0.,-1.,float('nan'),.3):
        q.fill_(val)
        assert energy_cute._constant_metric_inverse(q) == 0.
    with torch.inference_mode():
        unversioned = torch.full((9,), .125, dtype=torch.float64)
        assert energy_cute._constant_metric_inverse(unversioned) == 0.


def test_common_launch_rejects_different_fields_and_pml_alias():
    nz, ny, nx = 7,8,9
    q = torch.empty((5,nz,ny,nx),dtype=torch.float64)
    out = torch.empty_like(q)
    field = torch.empty_like(q[0])
    strain = q.new_empty((6,nz,ny,nx))
    common = (q.clone(),None,field,strain,None,field)
    cfg = SimpleNamespace(periodic_axes='xyz',nx=nx,ny=ny,nz=nz,gamma=1.4,
                          prandtl=.72,spacing=(.1,.1,.1))
    shared = energy_cute._common_launch(q,common,None,out)
    params = dict(owned_slice=None,out=out,pml=None,check_layout=False,shared=shared)
    for d in range(3):
        assert energy_cute._launch_parameters(q,common,cfg,d,**params)['flat_out'].data_ptr()==out.data_ptr()
    with pytest.raises(ValueError,match='another RHS'):
        energy_cute._launch_parameters(q.clone(),common,cfg,0,**params)
    params['pml'] = dict(aux=[(0,nx,out)],sigma=q.new_ones(nx),beta=0)
    with pytest.raises(ValueError,match='auxiliary boxes must not alias'):
        energy_cute._launch_parameters(q,common,cfg,0,**params)
def test_split_prepare_packed_input_preserves_pitches_offsets_and_independence():
    import torch
    from pycartcaas.core3d.prepare_cute import packed_input_view

    backing = torch.arange(1 + 5 * 11 * 13 * 17, dtype=torch.float64)
    rank = backing[1:].view(5, 11, 13, 17)
    view = rank[:, 2:10, 1:9, 2:15]
    q = torch.empty_like(view, memory_format=torch.contiguous_format)
    flat, (nx, ny, field, plane, row) = packed_input_view(view, q)
    nz = view.size(1)
    n = torch.arange(nx * ny * nz)
    source_index = (n // (nx * ny)) * plane + ((n // nx) % ny) * row + n % nx
    for i in range(5):
        assert torch.equal(flat[i * field + source_index], view[i].reshape(-1))
    assert packed_input_view(view, rank.flatten()[:view.numel()].view_as(q)) is None
    assert packed_input_view(q, q.clone()) is None
    assert packed_input_view(view.flip(-1).transpose(1, 2), q) is None
