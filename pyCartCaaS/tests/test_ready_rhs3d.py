"""A delivered skin does not necessarily refresh the deep owned RK register."""
from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d import energy_cute
from pycartcaas.core3d.ready_rhs import ReadyRankRHS


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setattr(energy_cute, 'fast_division_active', lambda: False)
    monkeypatch.delenv('PCC_CUTE_UNIFORM_VISC', raising=False)
    monkeypatch.delenv('PCC_CUTE_REFERENCE_PROOF', raising=False)
    width = 6
    op = ReadyRankRHS.__new__(ReadyRankRHS)
    op.full_shape = (18, 19, 20)
    op.rank_shape = (5, 6, 7, 8)
    op.output_shape = (5, 6, 19, 20)
    op.owned = (slice(None),) + (slice(width, -width),) * 3
    op.plan = SimpleNamespace(owned_words=0, bind=lambda *args: ())
    padded = torch.full((5, *op.full_shape), -37., dtype=torch.float64)
    q = torch.arange(5 * 6 * 7 * 8, dtype=padded.dtype).reshape(op.rank_shape)
    out = torch.zeros_like(q)
    solver = SimpleNamespace(_rhs_storage=q.new_empty(1), _flow_rk_base=q.clone())
    op.candidates, op.hits = [0, 0, 0], [0, 0, 0]
    op.speculative_skips = op.owned_refreshes = 0

    def capture(field, _aux, *, out, stage, rk_output, owned_aux):
        assert out.shape == op.output_shape
        rk_output[1].copy_(field[op.owned])

    capture.owned_pml_available = lambda: True
    op.evaluate = capture
    return op, solver, q, padded, out


def test_repaired_halo_overwrites_exact_owned_box(ready):
    op, solver, q, field, out = ready
    expected = field.clone()
    expected[op.owned] = q
    assert op.run(solver, q, field, None, out, (2, None, None, None), refresh_owned=True)
    assert torch.equal(field, expected)
    assert torch.equal(q, out)
    assert op.hits == [0, 1, 0] and op.owned_refreshes == 1


@pytest.mark.parametrize('guard', ['speculative', 'padded_output', 'padded_rollback', 'aux_overlap', 'observer'])
def test_invalid_frames_leave_borrowed_halo_and_output_untouched(ready, monkeypatch, guard):
    op, solver, q, field, out = ready
    if guard == 'speculative':
        monkeypatch.setattr(energy_cute, 'fast_division_active', lambda: True)
    elif guard == 'padded_output':
        out = field[op.owned]
    elif guard == 'padded_rollback':
        solver._flow_rk_base = field[op.owned]
    elif guard == 'aux_overlap':
        op.plan.bind = lambda *args: None
    else:
        monkeypatch.setenv('PCC_CUTE_REFERENCE_PROOF', '4')
    old_out = out.clone()
    old_field = field.clone()
    assert not op.run(solver, q, field, None, out, (3, None, None, None), refresh_owned=True)
    assert torch.equal(field, old_field) and torch.equal(out, old_out)
    assert op.hits == [0, 0, 0] and op.owned_refreshes == 0
    assert op.speculative_skips == int(guard == 'speculative')
