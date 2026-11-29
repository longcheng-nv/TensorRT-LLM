"""Same-operator root GPU strategies, including real distributed ownership."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pycartcaas.core3d.ib import ImmersedBoundary3D
from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
from pycartcaas.core3d.ib_root_gpu import RootGPUInfluenceSolve
from pycartcaas.geometry3d import generate_surface


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA is required for explicit root GPU solves")


def _case(ns):
    axis = (np.arange(22)-10.5)*.1
    axes = (axis,axis,axis)
    mesh = generate_surface(dict(type='sphere',radius=.23),.2)
    z,y,x = np.meshgrid(axis,axis,axis,indexing='ij')
    rho = 1.+.16*np.sin(x+2*y+z)
    velocity = np.stack((.17+.01*np.cos(z),-.03+.02*np.sin(x),.05+.01*np.cos(y)))
    q = np.zeros((5,)+rho.shape)
    q[0],q[1:4] = rho,rho*velocity
    q[4] = 1.8+.5*rho*np.sum(velocity*velocity,axis=0)
    return mesh,axes,q


@pytest.mark.parametrize('ns',[0,1])
@pytest.mark.parametrize('strategy',['small_dense','spatial_block_pcg'])
def test_root_gpu_projection_matches_cpu_original_operator(ns,strategy):
    if strategy=='spatial_block_pcg':
        pytest.importorskip('cupy')
    mesh,axes,q = _case(ns)
    cpu = ImmersedBoundary3D(mesh,axes,ns_flag=ns,density_mode='exact',tolerance=1e-12,
        omega=(.07,.03,.11),translation_velocity=(.01,0.,-.02))
    gpu = DistributedImmersedBoundary3D(mesh,axes,owned_z_start=0,owned_z_stop=len(axes[2]),
        ns_flag=ns,density_mode='exact',linear_solver='root_gpu',solve_device='cuda:0',
        root_gpu_dense_limit=2048 if strategy=='small_dense' else 0,root_gpu_block_size=8,
        tolerance=1e-12,omega=(.07,.03,.11),translation_velocity=(.01,0.,-.02))
    original_internal = q[4]-.5*np.sum(q[1:4]**2,axis=0)/q[0]
    for time in (.025,.0125,.025):
        expected,actual = q.copy(),q.copy()
        reference,diagnostic = cpu.apply(expected,.01,time),gpu.apply(actual,.01,time)
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=4e-12)
        np.testing.assert_allclose(diagnostic['force'],reference['force'],rtol=0.,atol=2e-12)
        np.testing.assert_allclose(diagnostic['torque'],reference['torque'],rtol=0.,atol=2e-12)
        internal = actual[4]-.5*np.sum(actual[1:4]**2,axis=0)/actual[0]
        np.testing.assert_allclose(internal,original_internal,rtol=0.,atol=5e-16)
        assert diagnostic['root_gpu_strategy']==strategy
        assert diagnostic['root_gpu_allocated_ranks']==[0]
        assert max(diagnostic['root_gpu_column_residuals'])<1e-12
        assert diagnostic['exact_energy_identity_error']<1e-12
        assert diagnostic['wall_error_max']<1e-11
    assert gpu.operator_builds==3
    assert len(gpu._operator_cache)==2
    assert all(entry['_factor'] is None for entry in gpu._operator_cache.values())
    assert all(entry['_root_gpu_solver'] is not None for entry in gpu._operator_cache.values())


def test_root_gpu_rejects_model_fallback_and_block_memory_overflow():
    mesh,axes,q = _case(1)
    with pytest.raises(RuntimeError,match='requires density_mode=exact'):
        DistributedImmersedBoundary3D(mesh,axes,owned_z_start=0,owned_z_stop=len(axes[2]),
            linear_solver='root_gpu',density_mode='momentum')
    pytest.importorskip('cupy')
    cpu = ImmersedBoundary3D(mesh,axes,density_mode='exact')
    with pytest.raises(MemoryError,match='max_block_bytes'):
        RootGPUInfluenceSolve(cpu.operators,cpu.normals,1,'cuda:0',small_dense_limit=0,max_block_bytes=1)
    helper = RootGPUInfluenceSolve(cpu.operators,cpu.normals,1,'cuda:0')
    with pytest.raises(ValueError,match='positive finite'):
        helper.solve(np.ones((len(cpu.points),3)),np.zeros(len(cpu.operators.active_indices)))
