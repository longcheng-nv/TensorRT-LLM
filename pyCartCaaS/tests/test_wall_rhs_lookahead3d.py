from types import SimpleNamespace

import torch

from pycartcaas.core3d.wall_rhs_lookahead import WallRhsLookahead, independent_tiles


def test_complete_tile_read_box_includes_diagonal_and_stencil_fringe():
    box=lambda a,b:(slice(None),slice(a,b),slice(4,12),slice(2,10))
    tiles=[(box(0,9),),(box(8,17),),(box(16,25),),(None,)]
    empty=tuple(torch.empty(0,dtype=torch.int64) for _ in range(3))
    assert independent_tiles(tiles,empty)==(0,1,2)
    indices=tuple(torch.tensor(t) for t in ((8,16,24),(4,3,11),(2,3,10)))
    # A touch at z=8 affects both boxes sharing the stencil input.
    assert independent_tiles(tiles,indices)==(2,)


def test_private_pml_only_published_after_the_matching_next_stage():
    class Aux:
        def __init__(self,v): self.data=torch.full((8,),v,dtype=torch.float64)
        def view(self,box): return self.data
    local=Aux(7)
    tile=(None,local,None,None,[(None,slice(2,5),None,slice(1,4))])
    ahead=WallRhsLookahead.__new__(WallRhsLookahead)
    ahead.busy=False
    ahead.consumed=ahead.discarded=0
    ahead.solver=SimpleNamespace(_rhs_tiles=[tile])
    q,base,out,dt=object(),object(),object(),object()
    aux=Aux(0)
    stage=(2,base,aux,dt)
    done=(2,q,base,aux,dt,out,(0,))
    for args in ((object(),aux,out,stage),(q,aux,out,(3,base,aux,dt)),
                 (q,aux,out,(2,base,aux,object())),(q,aux,object(),stage)):
        ahead.pending=done
        assert ahead.consume(*args)==()
        assert not aux.data.any()
    ahead.pending=done
    assert ahead.consume(q,aux,out,stage)==(0,)
    assert aux.data.tolist()==[0,0,7,7,7,0,0,0]
    assert ahead.consume(q,aux,out,stage)==()
    assert ahead.consumed==1 and ahead.discarded==4


def test_fused_planning_uses_the_next_flow_register_and_exact_rollback_identity():
    ahead = WallRhsLookahead.__new__(WallRhsLookahead)
    q0, q, base, aux, dt, current, destination = (object() for _ in range(7))
    ahead.planned = (q0, destination)
    ahead.arm((1,base,aux,dt), current)
    assert ahead.armed == (2,base,aux,dt,destination)
    assert ahead.frozen_base is q0 and ahead.planned is None
    ahead.busy = False
    ahead.consumed = ahead.discarded = 0
    ahead.solver = SimpleNamespace(_rhs_tiles=[(None,None,None,None,[])], _flow_rk_base=object())
    record = (2,q,base,aux,dt,destination,(0,))
    ahead.pending = record
    assert ahead.consume(q,aux,destination,(2,base,aux,dt)) == ()
    ahead.solver._flow_rk_base = q0
    ahead.pending = record
    assert ahead.consume(q,aux,destination,(2,base,aux,dt)) == (0,)
    ahead.planned = None
    ahead.arm((3,base,aux,dt), current)
    assert ahead.armed is None and ahead.frozen_base is None


def test_geometry_prediction_can_lose_tiles_before_private_pml_is_published():
    ahead=WallRhsLookahead.__new__(WallRhsLookahead)
    ahead.empty_only=False
    ahead.before_pose=True
    ahead.armed=None
    ahead.pending=(2,object(),object(),object(),object(),object(),(0,1,3))
    ahead.discarded=ahead.invalidated_tiles=0
    ahead.begin(ahead.pending[1],SimpleNamespace(independent_deep_tiles=(1,2,3)))
    assert ahead.pending[-1]==(1,3)
    assert ahead.previous_tiles==(1,2,3)
    assert ahead.discarded==ahead.invalidated_tiles==1


def test_speculative_rare_flags_follow_only_those_tiles_that_current_geometry_accepts():
    from pycartcaas.core3d.rare_flag_scope import current,publish,use
    g=torch.zeros(4,dtype=torch.int32)
    f=torch.zeros((3,4),dtype=torch.int32)
    with use(f[0]):
        assert current(g.device).data_ptr()==f[0].data_ptr()
        with use(f[1]):
            current(g.device)[0]=1
        assert current(g.device).data_ptr()==f[0].data_ptr()
    assert current(g.device) is None
    publish(g,f,(3,6,8),(3,8))
    assert not g.any()
    publish(g,f,(3,6,8),(6,8))
    assert g.tolist()==[1,0,0,0]
    f.zero_()
    publish(g,f,(3,6,8),(3,6,8))
    assert g.tolist()==[1,0,0,0]


def test_early_idle_rank_gate_tracks_live_surface_assignment():
    ahead=WallRhsLookahead.__new__(WallRhsLookahead)
    ahead.empty_only=ahead.before_pose=True
    ahead.solver=SimpleNamespace(ib=SimpleNamespace(points=[1]))
    ahead.armed=object()
    ahead.frozen_base=object()
    ahead.previous_tiles=(3,)
    launched=[]
    ahead._launch=lambda q,tiles:launched.append(tiles)
    ahead.pending=None
    ahead.predict(object())
    assert not launched and ahead.armed is None and ahead.previous_tiles==()
    ahead.solver.ib.points=[]
    ahead.armed=object()
    ahead.previous_tiles=(7,)
    ahead.predict(object())
    assert launched==[(7,)]


def test_combined_verdict_waits_for_private_tiles_before_scatter():
    from pycartcaas.core3d.brick_wall import RotorWallOwners
    q=torch.zeros((5,2,2,2),dtype=torch.float64)
    observed=[]
    ahead=SimpleNamespace(join=lambda:observed.append(('join',float(q.sum()))))
    proof=SimpleNamespace(before_write=lambda i:observed.append(('write',float(q.sum()))))
    fake=SimpleNamespace(_rhs_lookahead=ahead,_flow_proof=proof,_momentum_return=False)
    route=SimpleNamespace(write_indices=(torch.tensor([1]),)*3)
    RotorWallOwners._scatter_update(fake,q,route,torch.ones((1,4),dtype=q.dtype))
    assert observed==[('join',0.),('write',0.)] and q.sum()==4.


def test_post_wall_lookahead_joins_and_discards_private_results_on_rejection():
    import pytest
    from pycartcaas.core3d.distributed import DistributedSolver3D

    field = torch.full((5, 3, 3, 3), 1.0)
    accepted_field = field.clone()
    for cause in ('remote_wall_error', 'invalid_flow', 'provisional_rechecked'):
        events = []
        target = torch.zeros(4)
        private = torch.ones(4)
        token = object()
        ahead = WallRhsLookahead.__new__(WallRhsLookahead)
        ahead.during_validation = True
        ahead.discarded = ahead.consumed = ahead.validation_tiles = 0
        ahead.armed = ahead.frozen_base = token
        ahead.pending = None
        ahead.solver = SimpleNamespace(_rhs_tiles=[(None, slice(0, 1))])
        ahead.join = lambda: events.append('join')

        def launch(q, indices):
            assert torch.equal(q, accepted_field) and indices == (0,)
            ahead.pending = (2, q, token, target, token, private, indices)
            events.append('launch')

        def verdict(valid, *, provisional, kickoff):
            kickoff()
            assert events == ['launch']
            if cause == 'remote_wall_error':
                raise RuntimeError('remote wall projection failed')
            assert provisional == (cause == 'provisional_rechecked')
            return False

        ahead._launch = launch
        certificate = torch.tensor(False) if cause == 'provisional_rechecked' else None
        proof = SimpleNamespace(result=lambda q: certificate, fallbacks=0)
        wall = SimpleNamespace(_pending_stage_verdict=(None, None, None, None),
                               _flow_proof=proof, _rhs_lookahead=ahead, _mixed_collective=None,
                               stage_scalar_observer=None, finish_stage_validation=verdict,
                               _retry_flow_verdict=(cause == 'provisional_rechecked'))
        solver = SimpleNamespace(ib=wall, pml_coefficients=None,
                                 _local_valid=lambda q: torch.tensor(cause == 'provisional_rechecked'),
                                 _reduce=lambda value, op: value)
        if cause == 'provisional_rechecked':
            DistributedSolver3D._validate_coupled(solver, field, None)
            assert proof.fallbacks == 1
        else:
            exception = RuntimeError if cause == 'remote_wall_error' else FloatingPointError
            with pytest.raises(exception):
                DistributedSolver3D._validate_coupled(solver, field, None)
        assert events == ['launch', 'join']
        assert ahead.pending is ahead.armed is ahead.frozen_base is None
        assert ahead.validation_tiles == ahead.discarded == 1 and ahead.consumed == 0
        assert not target.any() and torch.equal(field, accepted_field)
