"""Joint-state RK, restart and corruption checks for nonlinear PML."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from pycartcaas.core3d import CaseConfig3D, Solver3D, conservative


def config(**changes):
    values = dict(nx=12, ny=12, nz=12, length_x=3., length_y=3., length_z=3.,
                  mach=0., pml_cells=4, boundary_condition="nonlinear_pml", filter_sigma=0., cfl=.3)
    values.update(changes)
    return CaseConfig3D(**values)


def perturb(solver):
    state = solver.state
    z,y,x = np.meshgrid(state.z,state.y,state.x,indexing="ij")
    bump = 1e-4*np.maximum(0., 1-4*(x*x+y*y+z*z))**4
    velocity = np.zeros((3,)+solver.config.shape)
    for j,v in enumerate(solver.config.velocity):velocity[j] = v
    velocity[0] += bump
    state.q = state.backend.asarray(conservative(1+bump,velocity,1/solver.config.gamma+bump,solver.config.gamma))


@pytest.mark.parametrize("axis", (0,1,2))
@pytest.mark.parametrize("ns", (0,1))
def test_axis_permuted_real_pml_freestream(axis,ns):
    velocity = [0.,0.,0.]; velocity[axis] = -.12 if axis==1 else .12
    solver = Solver3D.initialize(config(freestream_velocity=tuple(velocity),ns_flag=ns,
        reference_velocity=.12,viscous_scheme="direct_laplacian"))
    before = solver.state.q.copy()
    for _ in range(3):solver.step(.001,diagnostics=False)
    np.testing.assert_allclose(solver.state.q,before,rtol=0,atol=3e-15)
    np.testing.assert_allclose(solver.state.pml_aux,0.,rtol=0,atol=3e-15)
    assert solver.diagnostics()["pml"]["beta_xyz"][axis] != 0.


def test_joint_ssprk_has_third_order_phase_accuracy():
    """An analytic two-state oscillator detects lagged auxiliary RK stages."""
    errors=[]
    for steps in (8,16,32):
        solver=Solver3D.initialize(config())
        point=(6,6,3)  # evolved x-layer point outside the three-cell terminal rim
        qindex=(0,*point); aindex=(0,0,*point)
        x0,y0,omega=.01,.002,2.
        solver.state.q[qindex]+=x0;solver.state.pml_aux[aindex]=y0
        def oscillator(q,aux):
            dq=q*0;da=aux*0
            dq[qindex]=-omega*aux[aindex]
            da[aindex]=omega*(q[qindex]-1)
            return dq,da
        solver._pml_rhs=oscillator
        end=.4
        for _ in range(steps):solver.step(end/steps,diagnostics=False)
        expected=np.array([x0*math.cos(omega*end)-y0*math.sin(omega*end),
                           x0*math.sin(omega*end)+y0*math.cos(omega*end)])
        actual=np.array([solver.state.q[qindex]-1,solver.state.pml_aux[aindex]])
        errors.append(float(np.linalg.norm(actual-expected)))
    assert 7.5<errors[0]/errors[1]<8.5
    assert 7.5<errors[1]/errors[2]<8.5


@pytest.mark.parametrize("failure", ("q", "aux"))
def test_stage_failure_rolls_back_both_states_and_clock(failure):
    solver=Solver3D.initialize(config());perturb(solver)
    q0=solver.state.q.copy();a0=solver.state.pml_aux.copy()
    calls=0
    def broken(q,aux):
        nonlocal calls
        calls+=1;dq=q*0;da=aux*0;da[0,0,6,6,3]=.01
        if calls==2:
            if failure=="q":dq[0,6,6,3]=-1e6
            else:da[0,0,6,6,3]=np.nan
        return dq,da
    solver._pml_rhs=broken
    with pytest.raises(FloatingPointError):solver.step(.01)
    np.testing.assert_array_equal(solver.state.q,q0)
    np.testing.assert_array_equal(solver.state.pml_aux,a0)
    assert solver.state.time==0 and solver.state.iteration==0 and solver.last_dt==0


def test_real_pml_checkpoint_continuation_retains_all_auxiliary_states(tmp_path):
    solver=Solver3D.initialize(config(freestream_velocity=(0.,0.,.04),ns_flag=1,
        reference_velocity=.2,viscous_scheme="direct_laplacian"));perturb(solver)
    for _ in range(3):solver.step(.001)
    assert abs(solver.state.pml_aux).max()>0
    path=solver.save_checkpoint(tmp_path/"pml.npz")
    with np.load(path) as saved:
        assert json.loads(str(saved["metadata"]))["format"]=="pycartcaas-core3d-v2"
    restart=Solver3D.load_checkpoint(path)
    np.testing.assert_array_equal(restart.state.pml_aux,solver.state.pml_aux)
    for _ in range(2):solver.step(.001);restart.step(.001)
    np.testing.assert_array_equal(restart.state.q,solver.state.q)
    np.testing.assert_array_equal(restart.state.pml_aux,solver.state.pml_aux)
    assert restart.state.time==solver.state.time and restart.state.iteration==5


@pytest.mark.parametrize("damage", ("missing", "shape", "dtype", "nonfinite", "model", "fractional_iteration", "nonfinite_time"))
def test_corrupted_pml_checkpoint_is_rejected(tmp_path,damage):
    solver=Solver3D.initialize(config());path=solver.save_checkpoint(tmp_path/"pml.npz")
    with np.load(path) as source:values={name:source[name].copy() for name in source.files}
    if damage=="missing":values.pop("pml_aux")
    elif damage=="shape":values["pml_aux"]=values["pml_aux"][:2]
    elif damage=="dtype":values["pml_aux"]=values["pml_aux"].astype(np.float32)
    elif damage=="nonfinite":values["pml_aux"][0,0,6,6,3]=np.nan
    else:
        metadata=json.loads(str(values["metadata"]))
        if damage=="model":metadata["pml"]["beta_xyz"]=[1.,0.,0.]
        elif damage=="fractional_iteration":metadata["iteration"]=1.5
        else:metadata["time"]=float("nan")
        values["metadata"]=np.array(json.dumps(metadata))
    np.savez_compressed(path,**values)
    with pytest.raises((ValueError,FloatingPointError)):Solver3D.load_checkpoint(path)


def test_active_pml_does_not_silently_fall_back_if_auxiliaries_are_missing():
    solver=Solver3D.initialize(config());solver.state.pml_aux=None
    with pytest.raises(ValueError,match="requires its auxiliary"):solver.step(.001)


def test_legacy_checkpoint_without_boundary_field_keeps_sponge_equations(tmp_path):
    solver=Solver3D.initialize(config(boundary_condition="sponge",sponge_cells=3,
        freestream_velocity=(.1,.02,.03)));perturb(solver);solver.step(.001)
    path=solver.save_checkpoint(tmp_path/"legacy.npz")
    with np.load(path) as source:values={name:source[name].copy() for name in source.files}
    metadata=json.loads(str(values["metadata"]))
    for key in list(metadata["config"]):
        if key.startswith("pml_") or key=="boundary_condition":metadata["config"].pop(key)
    metadata.pop("pml");values["metadata"]=np.array(json.dumps(metadata))
    np.savez_compressed(path,**values)
    restart=Solver3D.load_checkpoint(path)
    assert restart.config.boundary_condition=="sponge" and restart.state.pml_aux is None
    solver.step(.001);restart.step(.001)
    np.testing.assert_array_equal(restart.state.q,solver.state.q)


@pytest.mark.parametrize("compiled",(False,True))
@pytest.mark.parametrize("scheme",("direct_laplacian","energy_stable"))
def test_real_viscous_pml_numpy_torch_cpu_coupled_parity(compiled,scheme):
    pytest.importorskip("torch")
    c=config(ns_flag=1,reference_velocity=.2,reynolds=200.,viscous_scheme=scheme,
        freestream_velocity=(0.,0.,.04))
    reference=Solver3D.initialize(c);perturb(reference)
    other=Solver3D.initialize(replace(c,backend="torch",device="cpu",compile_rhs=compiled))
    other.state.q=other.state.backend.asarray(reference.state.q.copy())
    assert abs(other.estimate_dt()/reference.estimate_dt()-1)<5e-14
    for _ in range(2):reference.step(.001);other.step(.001)
    np.testing.assert_allclose(other.state.backend.to_numpy(other.state.q),reference.state.q,rtol=3e-14,atol=3e-15)
    np.testing.assert_allclose(other.state.backend.to_numpy(other.state.pml_aux),reference.state.pml_aux,rtol=3e-13,atol=3e-15)
