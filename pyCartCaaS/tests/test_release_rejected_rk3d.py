"""Check the original step driver's lifetime, aliases and rollback across an exact replay."""
from types import SimpleNamespace
import weakref
import pytest
import torch
from pycartcaas.core3d import energy_cute
from pycartcaas.core3d.pml_compact import CompactPMLAux
from pycartcaas.core3d.solver import Solver3D


@pytest.mark.parametrize("enabled,alias,error",[
    (False,"fresh",None), (True,"fresh",None), (True,"rollback",None),
    (True,"published",None), (True,"persistent",None),
    (True,"fresh","second"), (True,"fresh","first_and_second"),
])
def test_rejected_stage_lifetime(monkeypatch,enabled,alias,error):
    monkeypatch.setenv("PCC_RK_RELEASE_REJECTED",str(int(enabled)))
    monkeypatch.setattr(energy_cute,"step_fast_division",lambda:None)
    monkeypatch.setattr(energy_cute,"fast_division_active",lambda:True)
    original_q=torch.tensor([3.],dtype=torch.float64)
    def auxiliary():
        return CompactPMLAux([[],[],[]],torch.empty(0,dtype=torch.float64),(5,1,1,1))
    original_aux=auxiliary()
    solver=Solver3D.__new__(Solver3D)
    solver.config=SimpleNamespace(wall_refinement=None,low_memory_rk=True,persistent_rk_buffers=True)
    solver.state=SimpleNamespace(q=original_q,pml_aux=original_aux,time=2.,iteration=4,
                                 backend=SimpleNamespace(is_torch=True))
    history=[]
    solver.ib=SimpleNamespace(normal_guess_history=SimpleNamespace(
        begin=lambda t:history.append('begin'),commit=lambda t:history.append('commit'),abort=lambda:history.append('abort')))
    solver._update_incident=lambda t:None
    solver._fast_division_setup=lambda:True
    solver._rare_division_raised=lambda:True
    solver._redo_exact=lambda:history.append('redo')
    weak,external=[],[]
    def attempt(q,a,dt,t,scale):
        assert q is original_q and a is original_aux and q.item()==3. and solver.state.time==2.
        if not weak:
            if error=="first_and_second":
                weak.append(None)
                raise FloatingPointError("rejected initial stage")
            out,aux=(q,a) if alias=="rollback" else (q+1,auxiliary())
            if alias=="persistent":
                solver._private_test_registers=(out,aux)
            if alias=="published":
                external.extend((out,aux))
            weak.extend((weakref.ref(out),weakref.ref(aux)))
            return out,aux,{},{},{}
        if error!="first_and_second":
            assert [ref() is not None for ref in weak]==[not enabled or alias!="fresh"]*2
        if error:
            raise RuntimeError("failed exact retry")
        return q+2,auxiliary(),{},{},{}
    solver._advance_low_memory=attempt
    if error:
        with pytest.raises(RuntimeError,match="failed exact retry") as e:
            solver.step(.125,diagnostics=False)
        if error=="first_and_second":
            assert isinstance(e.value.__context__,FloatingPointError)
        assert solver.state.q is original_q and solver.state.pml_aux is original_aux
        assert (solver.state.time,solver.state.iteration)==(2.,4)
        assert history==['begin','redo','begin','abort']
    else:
        solver.step(.125,diagnostics=False)
        assert (solver.state.time,solver.state.iteration)==(2.125,5) and solver.state.q.item()==5.
        assert history==['begin','redo','begin','commit']
    assert getattr(solver,'early_rejected_register_drops',0)==int(enabled and error!='first_and_second')
