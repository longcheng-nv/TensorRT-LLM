"""PCC_VALIDATE=step: the intermediate RK stages skip their validation; a valid run is unchanged bit for bit and
an invalid stage is still rejected by the validation that ends the step, which rolls the state back."""
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_low_memory_rk3d import configuration, impose_manufactured  # noqa: E402
from pycartcaas.core3d.solver import Solver3D  # noqa: E402


def _solver(low_memory):
    solver = Solver3D.initialize(replace(configuration(True, 1), low_memory_rk=low_memory))
    impose_manufactured(solver)
    return solver


@pytest.mark.parametrize('low_memory', [False, True])
def test_step_mode_is_bitwise_and_validates_once_per_step(monkeypatch, low_memory):
    torch.set_num_threads(1)
    results = {}
    for mode in ('stage', 'step'):
        monkeypatch.setenv('PCC_VALIDATE', mode)
        solver = _solver(low_memory)
        calls = []
        original = solver._validate_coupled

        def counted(q, aux, original=original, calls=calls):
            calls.append(1)
            return original(q, aux)

        monkeypatch.setattr(solver, '_validate_coupled', counted)
        for _ in range(2):
            solver.step(.0004, diagnostics=False, filter_scale=.63)
        results[mode] = (solver.state.q.clone(), solver.state.pml_aux.clone(), len(calls))
    assert torch.equal(results['stage'][0], results['step'][0])
    assert torch.equal(results['stage'][1], results['step'][1])
    assert results['stage'][2] == 6 and results['step'][2] == 2


@pytest.mark.parametrize('low_memory', [False, True])
def test_step_mode_still_rejects_an_invalid_stage_and_rolls_back(monkeypatch, low_memory):
    torch.set_num_threads(1)
    monkeypatch.setenv('PCC_VALIDATE', 'step')
    solver = _solver(low_memory)
    q_before = solver.state.q.clone()
    clock = (solver.state.time, solver.state.iteration)
    original = solver._project
    calls = []

    def poisoned(q, dt, time):
        q, diagnostic = original(q, dt, time)
        calls.append(1)
        if len(calls) == 1:
            q[0, 8, 8, 8] = -1.                       # nonpositive density after the first stage
        return q, diagnostic

    monkeypatch.setattr(solver, '_project', poisoned)
    with pytest.raises(FloatingPointError):
        solver.step(.0004, diagnostics=False)
    assert len(calls) == 3                            # no intermediate check stopped the step
    assert torch.equal(solver.state.q, q_before)
    assert (solver.state.time, solver.state.iteration) == clock


def test_validate_mode_is_checked(monkeypatch):
    monkeypatch.setenv('PCC_VALIDATE', 'never')
    solver = _solver(True)
    with pytest.raises(ValueError, match='PCC_VALIDATE'):
        solver.step(.0004, diagnostics=False)
