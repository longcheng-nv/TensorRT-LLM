"""Check the tiled conservative epilogue's buffer schedule on the full Cartesian step."""
import pytest
import torch

from test_owned_dc_register3d import make_solver
from pycartcaas.core3d.solver import Solver3D
from pycartcaas.core3d.pml_compact import aux_isfinite_all


def cpu_epilogue(solver):
    """Emulate only the final CUDA store with the existing CPU RK expressions."""
    solver._can_flow_rk = lambda q, workspace: True
    calls = []

    def rhs(q, aux, out, stage, base):
        assert q.data_ptr() != out.data_ptr() and out.data_ptr() != base.data_ptr()
        k, _, _, dt = stage
        partial = torch.empty_like(q)
        solver._rhs_stage(q, aux, partial, stage)
        if k == 1:
            solver._register_updates[0](q, partial, dt, out)
        else:
            out.copy_(q)
            solver._register_updates[k-1](base, out, partial, dt)
        calls.append((k, out.data_ptr()))

    solver._rhs_stage_into_flow = rhs
    return calls


def test_aux_validation_precedes_wall_and_retains_rollback():
    torch.set_num_threads(1)
    ref,moved=make_solver(True),make_solver(True)
    cpu_epilogue(ref);cpu_epilogue(moved)
    captures=[]
    class Check:
        def start(self,aux,finite):
            captures.append(('start',moved._projection_stage))
            self.aux,self.valid=aux,aux_isfinite_all(aux,finite)
        def take(self,aux):
            captures.append(('take',moved._projection_stage))
            assert self.aux is aux
            self.aux=None
            return self.valid
    moved._stage_aux_check=Check()
    for solver in (ref,moved):
        solver.state.q[4,5:10,6:14,4:13]+=.002
        solver.state.pml_aux.data.fill_(1.e-8)
        solver._farfield_aux(solver.state.pml_aux)
        Solver3D.step(solver,.0003,diagnostics=False)
    assert captures==[('start',0),('take',1),('start',1),('take',2),('start',2),('take',3)]
    assert torch.equal(ref.state.q,moved.state.q)
    assert torch.equal(ref.state.pml_aux.data,moved.state.pml_aux.data)
    mask=moved.state.pml_aux.clone()
    mask.data.fill_(1.)
    moved._farfield_aux(mask)
    live=mask.data.nonzero()[0].item()
    old_q,old_a=moved.state.q.clone(),moved.state.pml_aux.data.clone()
    native=moved._rhs_stage_into_flow
    def inject(q,a,out,stage,base):
        native(q,a,out,stage,base)
        if stage[0]==2:stage[2].data[live]=float('inf')
    moved._rhs_stage_into_flow=inject
    with pytest.raises(FloatingPointError):
        Solver3D.step(moved,.0003,diagnostics=False)
    assert torch.equal(moved.state.q,old_q)
    assert torch.equal(moved.state.pml_aux.data,old_a)


def test_conservative_stage_registers_and_retry():
    torch.set_num_threads(1)
    reference, fused = make_solver(True), make_solver(True)
    calls = cpu_epilogue(fused)
    for solver in (reference, fused):
        solver.state.q[4, 5:10, 6:14, 4:13] += .002
        solver.state.pml_aux.data.fill_(1e-8)
        solver._farfield_aux(solver.state.pml_aux)

    for scale in (0., .53, 1.):
        old, old_aux = fused.state.q, fused.state.pml_aux.data
        old_q, old_a = old.clone(), old_aux.clone()
        if scale == .53:
            validate = fused._validate_coupled

            def reject(q, aux):
                validate(q, aux)
                if fused._projection_stage == 3:
                    raise FloatingPointError("reject final stage")

            fused._validate_coupled = reject
            with pytest.raises(FloatingPointError, match="reject final stage"):
                fused.step(.0003, diagnostics=False, filter_scale=scale)
            del fused._validate_coupled
            assert fused.state.q is old and fused.state.pml_aux.data is old_aux
            assert old.equal(old_q) and old_aux.equal(old_a)

        for solver in (reference, fused):
            solver.step(.0003, diagnostics=False, filter_scale=scale)
        a, b, c = calls[-3:]
        assert [a[0], b[0], c[0]] == [1, 2, 3]
        assert a[1] == c[1] and b[1] == fused._rk_rhs_buffer.data_ptr() != a[1]
        assert fused.state.q.data_ptr() != b[1]
        assert fused.state.q.equal(reference.state.q)
        assert fused.state.pml_aux.data.equal(reference.state.pml_aux.data)
        assert old.equal(old_q) and old_aux.equal(old_a)
        assert (fused.state.iteration, fused.state.time) == (reference.state.iteration, reference.state.time)
