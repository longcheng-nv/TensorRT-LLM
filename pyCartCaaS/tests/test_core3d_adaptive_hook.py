"""Verify stage placement and equation-level behavior of optional 3D ADCF."""
from dataclasses import replace
import numpy as np
import pytest
from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative


def config(**kwargs):
    values=dict(nx=12,ny=12,nz=12,length_x=3.,length_y=3.,length_z=3.,mach=0.,
                periodic_axes=('x','y','z'),sponge_cells=0,filter_sigma=0.,
                dc_filter_enabled=True,dc_filter_threshold=1e-5,dc_filter_scale=.6)
    values.update(kwargs)
    return CaseConfig3D(**values)


def test_adaptive_axis_passes_precede_each_stage_boundary_projection(monkeypatch):
    import pycartcaas.core3d.adaptive_filter as adaptive
    import pycartcaas.core3d.solver as module
    calls=[]
    def known_increment(q,gamma,axis,*args,**kwargs):
        calls.append(axis)
        q=q.copy();q[1]+=1e-6
        return q
    monkeypatch.setattr(adaptive,'adaptive_filter_axis',known_increment)
    monkeypatch.setattr(module,'rhs',lambda q,*args:q*0)
    class ObserveBoundary:
        values=[]
        def apply(self,q,dt,time):
            self.values.append(float(q[1,0,0,0]))
            return {}
    ib=ObserveBoundary();solver=Solver3D.initialize(config(),ib=ib)
    solver.project_initial_boundary(.01)
    assert calls==[]
    ib.values.clear()
    solver.step(.01)
    assert calls==[-1,-2,-3]*3
    np.testing.assert_allclose(ib.values,[3e-6,3.75e-6,5.5e-6],atol=1e-20)


def test_adaptive_filter_preserves_freestream_and_default_off():
    for enabled in (False,True):
        c=config(dc_filter_enabled=enabled,freestream_velocity=(.1,-.07,.02))
        solver=Solver3D.initialize(c);before=solver.state.q.copy()
        solver.run(steps=3)
        np.testing.assert_allclose(solver.state.q,before,atol=2e-15,rtol=0)


def test_adaptive_checkerboard_pressure_step_conserves_integrals_and_matches_cuda():
    c=config();reference=Solver3D.initialize(c)
    mode=np.broadcast_to((-1.)**np.arange(c.nx)[None,None,:],c.shape)
    pressure=(1+.1*mode)/c.gamma
    q=conservative(np.ones(c.shape),np.zeros((3,)+c.shape),pressure,c.gamma)
    reference.state.q=q.copy();initial=reference._integrals()
    reference.step(.005)
    amplitude=abs(np.mean((reference.state.p-1/c.gamma)*mode))
    assert amplitude<.05/c.gamma
    np.testing.assert_allclose(reference._integrals(),initial,rtol=2e-14,atol=1e-12)
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():return
    gpu=Solver3D.initialize(replace(c,backend='torch',device='cuda:5',compile_rhs=True))
    gpu.state.q=gpu.state.backend.asarray(q)
    gpu.step(.005)
    np.testing.assert_allclose(gpu.state.backend.to_numpy(gpu.state.q),reference.state.q,atol=3e-15,rtol=3e-14)


def test_bad_adaptive_parameters_rejected():
    with pytest.raises(ValueError):config(dc_filter_threshold=0.)
    with pytest.raises(ValueError):config(dc_filter_scale=1.1)
