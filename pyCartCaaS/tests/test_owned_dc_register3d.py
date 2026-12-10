"""Exercise the Cartesian RK ownership contract with an observable CPU DC write."""

import pytest
import torch

from pycartcaas.core3d.brick_dc_owned import OwnedPressureDC
from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D


def make_solver(direct):
    cfg = CaseConfig3D(
        nx=19, ny=19, nz=21, pml_cells=5, backend="torch", device="cpu",
        ns_flag=1, viscous_scheme="energy_stable", reference_velocity=0.2,
        persistent_rk_buffers=True, streamed_energy_rhs=True, low_memory_rk=True,
        compact_pml_aux=True, filter_sigma=0.0,
    )
    solver = DistributedSolver3D.initialize(cfg, process_grid=(1, 1, 1))
    # Replace only the CUDA stencil. The actual transfer and clone entry
    # points, all RK updates, physical boundaries and rollback remain active.
    dc = OwnedPressureDC.__new__(OwnedPressureDC)
    dc.rk_inplace_calls = 0

    def pressure_impulse(q):
        q[4, 7:10, 8:11, 6:9].add_(1e-5)
        return q

    dc._filter_register = pressure_impulse
    solver._dc_filter = solver._gated_dc = dc
    if direct:
        solver._project_exclusive_rk = solver._project_exclusive_dc
        solver._standard_rk_filter = solver._filter
    return solver


@pytest.mark.parametrize("hook,count", [("native", 3), ("filter", 2), ("project", 0), ("wall", 0)])
def test_private_dc_projection_and_borrowed_filter(hook, count):
    reference, candidate = make_solver(False), make_solver(True)
    for solver in (reference, candidate):
        if hook == "filter":
            # Returning the same tensor still permits an external filter to
            # retain it. The final DC phase must leave that reference intact.
            def retain(q, solver=solver):
                solver._farfield(q)
                solver.retained = q, q.clone()
                return q
            solver._filter = retain
        elif hook == "project":
            original = solver._project
            solver._project = lambda q, dt, time, op=original: op(q, dt, time)
        elif hook == "wall":
            class Observer:
                def apply(self, q, dt, time):
                    self.saved = q
                    return {}
            solver.ib = Observer()
    old = candidate.state.q
    original = old.clone()
    for solver in (reference, candidate):
        solver.step(diagnostics=False)
    assert torch.equal(old.view(torch.int64), original.view(torch.int64))
    assert candidate._gated_dc.rk_inplace_calls == count
    assert torch.equal(reference.state.q.view(torch.int64), candidate.state.q.view(torch.int64))
    assert torch.equal(reference.state.pml_aux.data.view(torch.int64),
                       candidate.state.pml_aux.data.view(torch.int64))
    if hook == "filter":
        retained, before = candidate.retained
        assert torch.equal(retained.view(torch.int64), before.view(torch.int64))


def test_owned_dc_rejection_preserves_external_state_and_retry():
    reference, candidate = make_solver(False), make_solver(True)
    q, a = candidate.state.q, candidate.state.pml_aux.data
    saved, saved_aux = q.clone(), a.clone()

    validate = candidate._validate_coupled

    def reject(*args):
        validate(*args)
        if candidate._projection_stage == 3:
            raise FloatingPointError("reject after DC")
    candidate._validate_coupled = reject
    with pytest.raises(FloatingPointError, match="reject after DC"):
        candidate.step(diagnostics=False)
    assert candidate._gated_dc.rk_inplace_calls == 3
    assert candidate.state.q is q and candidate.state.pml_aux.data is a
    assert candidate.state.iteration == 0
    assert torch.equal(q.view(torch.int64), saved.view(torch.int64))
    assert torch.equal(a.view(torch.int64), saved_aux.view(torch.int64))
    del candidate._validate_coupled
    candidate.step(diagnostics=False)
    reference.step(diagnostics=False)
    assert torch.equal(reference.state.q.view(torch.int64), candidate.state.q.view(torch.int64))
    assert torch.equal(reference.state.pml_aux.data.view(torch.int64),
                       candidate.state.pml_aux.data.view(torch.int64))


def test_noncontiguous_register_uses_fresh_storage():
    dc = make_solver(True)._gated_dc
    storage = torch.zeros((5, 20, 20, 40), dtype=torch.float64)
    borrowed = storage[..., ::2]
    expected = dc(borrowed)
    result = dc.apply_owned_register(borrowed)
    assert result.is_contiguous()
    assert result.data_ptr() != borrowed.data_ptr()
    assert result.equal(expected) and storage.count_nonzero() == 0
    assert dc.rk_inplace_calls == 0

def test_owned_background_filter_respects_custom_passes():
    from types import SimpleNamespace
    from pycartcaas.core3d.cartesian import CartesianSolver3D
    import torch
    s = CartesianSolver3D.__new__(CartesianSolver3D)
    original = (lambda x: x + 2.,)
    s._standard_background_passes = original
    s._filters = (lambda x: x + 3.,)
    s._owned_filter_calls = 0
    s._owned_background_filter = original[0]
    s._filter_halo = SimpleNamespace(owned=(slice(None),)*3)
    s._exchange = lambda halo, x: x
    q = torch.zeros((5,2,3,4), dtype=torch.float64)
    assert torch.equal(s._apply_filters(q, s._filters), q + 3.)
    assert s._owned_filter_calls == 0
    assert torch.equal(s._apply_filters(q, original), q + 2.)
    assert s._owned_filter_calls == 1
