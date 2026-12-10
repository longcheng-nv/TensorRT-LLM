from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d.wall_route_envelope import WallRouteEnvelope, contained


def test_membership_includes_writable_support_and_an_empty_fluid_owner():
    ids=torch.tensor([1,4,9],dtype=torch.int64)
    keys=(torch.tensor([0,1,4,5,9]),torch.tensor([1,9]))
    pose=SimpleNamespace(normal=torch.tensor([0]),stress=torch.tensor([2]))
    ix,ok=WallRouteEnvelope._positions(None,pose,ids,keys)
    assert bool(ok) and torch.equal(keys[0][ix],ids)
    pose.stress=torch.tensor([1])
    assert not WallRouteEnvelope._positions(None,pose,ids,keys)[1]
    assert contained(ids,ids[:0])[1] and not contained(ids[:0],ids)[1]
    assert not contained(keys[0],torch.tensor([100]))[1]
    for p in (0.,2.,float('nan')):
        with pytest.raises(ValueError):
            WallRouteEnvelope(p)


def test_wall_projection_uses_only_the_original_material_rows_and_preserves_extra_words():
    ids=torch.tensor([0,3,5])
    pose=SimpleNamespace()
    bound=WallRouteEnvelope._bind(pose,ids)
    field=torch.arange(35,dtype=torch.float64).view(7,5)
    field[1,1]=-0.
    field[2,2]=float('nan')
    original=field.clone()
    def project(rows,p,dt,time,weight):
        assert torch.equal(rows,original.index_select(0,ids)) and p is bound
        rows[:,1:] += 0.5
        return rows[:,1:],1,2,3,4
    wall=SimpleNamespace(_project=project)
    value,*diagnostics=WallRouteEnvelope.project(wall,field,bound,1.,2.,1.)
    expected=original.clone()
    expected[ids,1:]+=.5
    assert torch.equal(value.view(torch.int64),expected[:,1:].view(torch.int64))
    assert diagnostics==[1,2,3,4] and not hasattr(pose,'envelope_positions')
