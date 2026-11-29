"""Actual FP64 compiled GPU PML operator and stage-memory parity."""
from dataclasses import replace
import numpy as np
import pytest

from pycartcaas.core3d import CaseConfig3D,Solver3D,conservative
from pycartcaas.core3d.pml import pml_rhs,make_compiled_pml_rhs


@pytest.mark.parametrize("ns,scheme,axis",[(0,"composed",2),(1,"composed",1),(1,"direct_laplacian",0),
    (1,"energy_stable",0),(1,"energy_stable",2)])
def test_compiled_pml_gpu_equations_and_coupled_stages(ns,scheme,axis):
    import torch
    if not torch.cuda.is_available():pytest.skip("CUDA required")
    mean=[0.,0.,0.];mean[axis]=.2
    cfg=CaseConfig3D(nx=20,ny=18,nz=16,pml_cells=4,ns_flag=ns,
        reference_velocity=.2,freestream_velocity=tuple(mean),viscous_scheme=scheme,
        filter_sigma=.01,dc_filter_enabled=True,backend="numpy")
    ref=Solver3D.initialize(cfg)
    rng=np.random.default_rng(321)
    q=ref.state.q+rng.normal(size=ref.state.q.shape)*1.e-5
    aux=rng.normal(size=ref.state.pml_aux.shape)*1.e-6
    # Memory is zero outside its directional layer and at the terminal rim.
    for j in range(3):aux[j]*=ref.pml_coefficients.sigma[j]>0
    ref._farfield(q);ref._farfield_aux(aux)
    ref.state.q=q.copy();ref.state.pml_aux=aux.copy()
    gpu=Solver3D.initialize(replace(cfg,backend="torch",device="cuda:0",compile_rhs=True))
    gpu.state.q=gpu.state.backend.asarray(q)
    gpu.state.pml_aux=gpu.state.backend.asarray(aux)
    compiled=make_compiled_pml_rhs(gpu.config,gpu.pml_coefficients)
    dq,da=compiled(gpu.state.q,gpu.state.pml_aux)
    rq,ra=pml_rhs(q,aux,cfg,ref.pml_coefficients)
    np.testing.assert_allclose(dq.cpu().numpy(),rq,atol=2.e-14,rtol=3.e-12)
    np.testing.assert_allclose(da.cpu().numpy(),ra,atol=2.e-14,rtol=3.e-12)
    for _ in range(3):
        dt=min(ref.estimate_dt(),gpu.estimate_dt())*.7
        ref.step(dt);gpu.step(dt)
    np.testing.assert_allclose(gpu.state.q.cpu().numpy(),ref.state.q,atol=8.e-15,rtol=8.e-14)
    np.testing.assert_allclose(gpu.state.pml_aux.cpu().numpy(),ref.state.pml_aux,atol=8.e-15,rtol=8.e-12)
    assert gpu.state.q.dtype==gpu.state.pml_aux.dtype==torch.float64
    assert float(gpu.state.pml_aux.abs().max())>0
