from types import SimpleNamespace

import torch

from pycartcaas.core3d.quiet_transverse_batch import PhaseVerdicts, _signature, _version, _writable_storage


def test_phase_proofs_require_a_single_use_of_the_same_field_stage_and_view():
    q=torch.zeros(5,7,9,11,dtype=torch.float64)
    view=q[:,1:-1,2:8,1:10]
    stage=(1,None,None,None)
    quiet=SimpleNamespace(attempts=0,hits=0,phase_used=0,phase_fallback=0,eligible=lambda v:False)
    evaluate=object()
    def ticket():
        return PhaseVerdicts(quiet,stage,q,_version(q),{(evaluate,_signature(view)):True})
    one=ticket()
    assert one.eligible(quiet,stage,q,evaluate,view)
    assert not one.eligible(quiet,stage,q,evaluate,view)
    for field,token,leaf in ((q.clone(),stage,view),(q,tuple(list(stage)),view),(q,stage,q[:,2:,2:8,1:10])):
        assert not ticket().eligible(quiet,token,field,evaluate,leaf)
    stale=ticket()
    q[2].add_(1.)
    assert not stale.eligible(quiet,stage,q,evaluate,view)
    assert quiet.attempts==quiet.hits==quiet.phase_used==1 and quiet.phase_fallback==5
    assert _writable_storage(q,[q[1].reshape(-1)]) and not _writable_storage(q,[q.clone(),None])
    with torch.inference_mode():
        assert _version(torch.empty(5)) is None


def test_unbatchable_geometry_returns_before_touching_device_or_native_tile_hooks():
    from pycartcaas.core3d.quiet_transverse_batch import scan_phase, stage_enabled
    eval_a,eval_b=object(),object()
    quiet=SimpleNamespace(evaluators={eval_a:None})
    assert not stage_enabled(None,quiet,None,None,None,None,())
    solver=SimpleNamespace(_rhs_tiles=[(eval_a,), (eval_b,)])
    quiet.evaluators={eval_a:None,object():None}
    assert scan_phase(solver,quiet,None,None,None,None,(i for i in (0,1)),False,'early') is None
