import pytest

torch = pytest.importorskip("torch")
from pycartcaas.core3d.quiet_rollback_lease import RollbackLease


def lease(monkeypatch, base):
    class Stream:
        cuda_stream = 4

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Stream())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return RollbackLease(base, 4)


def test_scope_requires_same_attempt_register_and_owner(monkeypatch):
    q0 = torch.zeros((5, 4, 7, 9), dtype=torch.float64)
    out = torch.empty_like(q0)
    tile = q0[:, 1:, 2:5, :7]
    other_tile = q0[:, 1:, 1:4, :7]
    first = (1, None, None, .25)
    second = (2, None, None, .25)
    third = (3, None, None, .25)
    operator = object()
    scope = lease(monkeypatch, q0)
    scope.begin_stage(q0, out, first, q0)
    assert not scope.after_exact_test(operator, first, q0, tile, tile, None)
    scope.begin_stage(out, out.clone(), second, q0)
    assert scope.after_exact_test(operator, second, out, tile, tile, None)
    assert not scope.after_exact_test(operator, second, out, tile, other_tile, None)
    assert not scope.after_exact_test(object(), second, out, tile, tile, None)
    assert not scope.after_exact_test(operator, (2, None, None, .125), out, tile, tile, None)
    replacement = q0.clone()
    scope.begin_stage(out, out.clone(), third, replacement)
    assert not scope.after_exact_test(operator, third, out, tile, tile, None)


def test_mutation_out_alias_and_retry_drop_rollback_proof(monkeypatch):
    q0 = torch.zeros((5, 2, 3, 4), dtype=torch.float64)
    out = torch.empty_like(q0)
    one = (1, None, None, .3)
    two = (2, None, None, .3)
    op = object()
    scope = lease(monkeypatch, q0)
    scope.begin_stage(q0, out, one, q0)
    scope.after_exact_test(op, one, q0, q0, q0, None)
    q0[0,0,0,0] = 17
    scope.begin_stage(out, out.clone(), two, q0)
    assert not scope.after_exact_test(op, two, out, q0, q0, None)
    fresh = lease(monkeypatch, q0)
    fresh.begin_stage(out, out.clone(), two, q0)
    assert not fresh.after_exact_test(op, two, out, q0, q0, None)
    alias = lease(monkeypatch, q0)
    alias.begin_stage(q0, q0.view_as(q0), one, q0)
    assert not alias.after_exact_test(op, one, q0, q0, q0, None)
    assert not alias.regions


def test_persistent_attempt_releases_proof_on_rejection_and_on_return(monkeypatch):
    from types import SimpleNamespace
    from pycartcaas.core3d import quiet_rollback_lease
    from pycartcaas.core3d.cartesian import CartesianSolver3D
    from pycartcaas.core3d.solver import Solver3D

    solver = object.__new__(CartesianSolver3D)
    quiet = SimpleNamespace(exact_loads="rollback", exact_words=True, fixed_rollback=False,
                            rollback_lease=None)
    solver._quiet_transverse_rhs = quiet
    created = []

    def install(*_):
        token = object()
        created.append(token)
        return token

    def reject(*_):
        assert quiet.rollback_lease is created[-1]
        raise FloatingPointError("native validation requested a new attempt")

    monkeypatch.setattr(quiet_rollback_lease, "attempt", install)
    monkeypatch.setattr(Solver3D, "_advance_persistent", reject)
    with pytest.raises(FloatingPointError):
        solver._advance_persistent(None, None, .03, 0., 1.)
    assert quiet.rollback_lease is None

    def accept(*_):
        assert quiet.rollback_lease is created[-1]
        return 17

    monkeypatch.setattr(Solver3D, "_advance_persistent", accept)
    assert solver._advance_persistent(None, None, .015, 0., 1.) == 17
    assert quiet.rollback_lease is None and created[0] is not created[1]


def test_storage_replacement_without_version_change_discards_proof(monkeypatch):
    q0 = torch.zeros((5, 2, 3, 4), dtype=torch.float64)
    destination = torch.empty_like(q0)
    one = (1, None, None, .125)
    two = (2, None, None, .125)
    op = object()
    scope = lease(monkeypatch, q0)
    scope.begin_stage(q0, destination, one, q0)
    scope.after_exact_test(op, one, q0, q0, q0, None)
    original_version = q0._version
    q0.data = torch.ones_like(q0)
    assert q0._version == original_version
    scope.begin_stage(destination, destination.clone(), two, q0)
    assert not scope.after_exact_test(op, two, destination, q0, q0, None)
    assert scope.stage is None


def test_custom_operand_predicate_disables_certificate_shortcuts():
    from pycartcaas.core3d.quiet_transverse_rhs import QuietTransverseRHS
    evidence = object.__new__(QuietTransverseRHS)
    assert evidence.native_operand_proof()
    evidence.eligible = lambda view: True
    assert not evidence.native_operand_proof()
