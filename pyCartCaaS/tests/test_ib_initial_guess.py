from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from pycartcaas.core3d.ib_guess_history import NormalGuessHistory
from pycartcaas.core3d.ib_root_gpu import RootGPUInfluenceSolve


@pytest.mark.parametrize("mode", ["last", "stage"])
def test_material_history_reject_retry_and_reassignment(mode):
    history = NormalGuessHistory(mode)
    history.begin(0.)
    assert history.candidate() is None
    for i in (1, 2, 3):
        history.append(i, {})
    history.commit(.1)
    for failure in (True, False):
        history.begin(.1)
        for j in (1, 2, 3):
            expected = j if mode == "stage" else (3 if j == 1 else j+9)
            assert history.candidate() == expected
            history.append(10+j, {})
        if failure:
            history.abort()
        else:
            history.commit(.2)
    history.begin(.1)  # reloaded at an earlier accepted time
    assert history.candidate() is None
    history.reset()
    assert history.candidate() is None


def test_current_density_residual_and_original_threshold():
    # Exercise the production scalar recurrence on a small changing SPD matrix.
    class Arrays:
        cuda = SimpleNamespace(Device=lambda i: nullcontext())
        asnumpy = staticmethod(np.asarray)
        def __getattr__(self, key):
            return getattr(np, key)
    h = RootGPUInfluenceSolve.__new__(RootGPUInfluenceSolve)
    h.cp, h.graph_batch_size, h.device_index = Arrays(), 0, 0
    h.ns_flag, h.count, h.normal_pattern = 0, 40, None
    h.block_size, h.block_storage_bytes, h.block_count = 8, 0, 5
    h.inner_rtol, h.tolerance, h.max_iterations = 1e-12, 1e-10, 128
    h.strategy = "spatial_block_pcg"
    eye = np.eye(h.count)
    interp = eye + .17*eye[:, ::-1]
    h._operator = lambda x, invrho: interp @ ((interp.T @ x) * invrho[:, None])
    h._precondition = lambda residual: residual.copy()
    b = np.cos(np.arange(h.count))[:, None]
    rho = np.linspace(.92, 1.08, h.count)
    last, _, _ = h._large_solve(b, rho)
    rho[3] *= 1.0001
    reference, _, _ = h._large_solve(b, rho)
    for guess, used in ((last, True), (-10*last, False), (np.full_like(last, np.nan), False)):
        x, residual, _ = h._large_solve(b, rho, initial_guess=guess)
        assert residual <= h.tolerance and h.last_info["root_gpu_guess_used"] == used
        np.testing.assert_allclose(reference, x, rtol=1e-10, atol=4e-12)
    exact = np.linalg.solve(interp @ np.diag(1/rho) @ interp.T, b)
    x, residual, iterations = h._large_solve(b, rho, initial_guess=exact)
    assert iterations == 0 and residual <= h.inner_rtol and np.array_equal(x, exact)
    x, residual, _ = h._large_solve(b*0., rho, initial_guess=exact)
    assert residual == 0 and not x.any() and not h.last_info["root_gpu_guess_used"]


def test_cartesian_step_commits_only_after_final_validation():
    from test_owned_dc_register3d import make_solver
    solver=make_solver(True)
    history=NormalGuessHistory('stage')
    guesses=[]
    def wall_apply(q,dt,time):
        guesses.append(history.candidate())
        history.append(len(guesses),{})
        return {}
    solver.ib=SimpleNamespace(normal_guess_history=history,apply=wall_apply)
    solver.step(.0003,diagnostics=False)
    assert guesses==[None,None,None] and history.accepted==(1,2,3)
    validate=solver._validate_coupled
    def reject(q,aux):
        validate(q,aux)
        if solver._projection_stage==3:raise FloatingPointError("rejected final state")
    solver._validate_coupled=reject
    with pytest.raises(FloatingPointError,match="rejected final state"):
        solver.step(.0003,diagnostics=False)
    assert guesses[-3:]==[1,2,3] and history.accepted==(1,2,3) and history.pending is None
    del solver._validate_coupled
    solver.step(.0003,diagnostics=False)
    assert guesses[-3:]==[1,2,3] and history.accepted==(7,8,9)

def test_stage_linear_uses_accepted_physical_stage_times_and_dt_guard():
    h=NormalGuessHistory("stage-linear")
    for step,base,times in ((0,0.,(.2,.1,.2)),(1,.2,(.5,.35,.5))):
        h.begin(base)
        for k,t in enumerate(times):
            assert h.candidate(t)==(None if not step else float(k))
            h.append(float(10*step+k),{},t)
        h.commit(times[0])
    for rejected in (True,False):
        h.begin(.5)
        for k,t in enumerate((.65,.575,.65)):
            previous=(.5,.35,.5)[k];older=(.2,.1,.2)[k]
            assert np.isclose(h.candidate(t),10+k+10*(t-previous)/(previous-older))
            assert h.candidate(99.)==10+k
            h.append(float(20+k),{},t)
        if rejected:h.abort()
        else:h.commit(.65)
    assert h.older==(10.,11.,12.)


def test_stage_linear_reports_extrapolation_and_startup_separately():
    h = NormalGuessHistory("stage-linear")
    for i in range(3):
        h.begin(float(i))
        for k in range(3):
            t = float(i) + (.5 if k == 1 else 1.)
            h.candidate(t)
            h.append(np.array([t]), {}, t)
        h.commit(float(i + 1))
    stats = h.statistics()
    assert (stats["extrapolated"], stats["stage_fallbacks"]) == (3, 3)
    assert stats["used"] == 0



def test_stage_innovation_is_causal_and_retry_discards_provisional_data():
    history=NormalGuessHistory('stage-innovation')
    for i,x in enumerate(((2.,10.,30.),(4.,13.,35.))):
        history.begin(i)
        for k,t in enumerate((1.,.5,1.)):
            history.append(np.array(x[k]),{},i+t)
        history.commit(i+1.)
    for first,second in ((11.,22.),(8.,20.)):
        history.begin(2.)
        assert history.candidate(3.)==6.
        history.append(np.array(first),{},3.)
        assert history.candidate(2.5)==16.+.25*(first-6.)
        history.append(np.array(second),{},2.5)
        assert history.candidate(3.)==40.+.5*(first-6.)+.25*(second-16.)
        history.abort()
    assert history.statistics()['innovation_uses']==4
    history.begin(2.)
    history.append(np.array(100.),{},12.)  # excessive sample interval
    assert history.candidate(2.5)==16.
    assert history.candidate(12.)==13.


def test_material_migration_keeps_only_the_matching_impulses():
    history=NormalGuessHistory("stage-linear")
    original=np.array([4,8,12,16,20])
    for t in (0.,1.):
        history.begin(t)
        for k in range(3):
            history.append(original.astype(float)+10*(t+k),{},t+k+.5)
        history.commit(t+1.)
    history.begin(2.)
    history.append(original+500.,{},2.5)
    history.remap_material(original,np.array([2,8,16,19]))
    np.testing.assert_array_equal(history.accepted[0],[0,18,26,0])
    np.testing.assert_array_equal(history.older[0],[0,8,16,0])
    np.testing.assert_array_equal(history.pending[0],[0,508,516,0])
    assert history.statistics()["material_remaps"]==1
    history.abort()
    history.begin(2.)
    np.testing.assert_array_equal(history.candidate(2.5),[0,28,36,0])
    history.remap_material(np.array([2,8,16,19]),np.array([7,11]))
    assert history.candidate(2.5) is None and history.pending==[]
    for k in range(3):
        history.append(np.full(2,k,dtype=float),{},2.5+k)
    history.commit(3.)
    assert len(history.accepted)==3
