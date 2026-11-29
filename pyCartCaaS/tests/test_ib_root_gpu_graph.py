"""Original-operator gates for the opt-in FP64 CUDA Graph PCG executor."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import sparse
import torch

from pycartcaas.core3d.ib import ImmersedBoundary3D
from pycartcaas.core3d.distributed_ib import DistributedImmersedBoundary3D
from pycartcaas.core3d.ib_root_gpu import RootGPUInfluenceSolve
from pycartcaas.geometry3d import generate_surface


def test_graph_requests_reject_unsupported_execution_before_cuda_allocation():
    operators=SimpleNamespace(interpolation=sparse.eye(2,format='csr'))
    normals=np.array([[1.,0.,0.],[1.,0.,0.]])
    for batch in (-1,1,16,True):
        with pytest.raises(ValueError,match='graph_batch_size'):
            RootGPUInfluenceSolve(operators,normals,1,'cuda:0',graph_batch_size=batch)
    for ns,limit in [(0,0),(1,2048)]:
        with pytest.raises(ValueError,match='large NS strategy'):
            RootGPUInfluenceSolve(operators,normals,ns,'cuda:0',small_dense_limit=limit,graph_batch_size=8)


def geometry():
    axis=(np.arange(22)-10.5)*.1
    axes=(axis,axis,axis)
    mesh=generate_surface(dict(type='sphere',radius=.23),.2)
    ib=ImmersedBoundary3D(mesh,axes,ns_flag=1,density_mode='exact',distribution_flag=3,tolerance=1e-12)
    return mesh,axes,ib


cuda=pytest.mark.skipif(not torch.cuda.is_available(),reason='Explicit CUDA Graph execution requires CUDA')


@cuda
def test_zero_tiny_rhs_freezing_and_changed_density_reuse_the_same_graph():
    cp=pytest.importorskip('cupy')
    from pycartcaas.core3d.ib_root_gpu_graph import GraphPCGExecution
    _,_,ib=geometry();n,m=ib.interpolation.shape
    graph=RootGPUInfluenceSolve(ib.operators,ib.normals,1,'cuda:0',small_dense_limit=0,
        block_size=256,graph_batch_size=8,tolerance=1e-10)
    caller=cp.cuda.Stream(non_blocking=True)
    with caller:
        graph._graph_execution=GraphPCGExecution(graph,8)
    # Capture with entirely inactive columns, then replay with real data.
    answer,residual,iterations=graph.solve(np.zeros((n,3)),np.ones(m))
    np.testing.assert_array_equal(answer,np.zeros((n,3)))
    assert residual==0. and iterations==0
    identity=id(graph._graph_execution.graph)
    reference=RootGPUInfluenceSolve(ib.operators,ib.normals,1,'cuda:0',small_dense_limit=0,
        block_size=256,tolerance=1e-10)
    rng=np.random.default_rng(508)
    base=rng.normal(size=(n,3));base[:,1]=0.;base[:,2]*=1e-20
    for phase in (0.,.7,1.4):
        rho=1.+(.12 if phase else 0.)*np.sin(np.arange(m)*.17+phase)
        rhs=base*(1.+phase)
        answer,residual,_=graph.solve(rhs,rho)
        expected,_,_=reference.solve(rhs,rho)
        for column in (0,2):
            assert np.linalg.norm(answer[:,column]-expected[:,column])/np.linalg.norm(expected[:,column])<2e-9
        np.testing.assert_array_equal(answer[:,1],np.zeros(n))
        assert graph.last_info['root_gpu_column_iterations'][1]==0
        if phase==0.:
            assert max(graph.last_info['root_gpu_column_iterations'])<8
        assert id(graph._graph_execution.graph)==identity
        assert max(graph.last_info['root_gpu_column_residuals'])<1e-10
        assert graph.last_info['root_gpu_preconditioner_parity_relative']<1e-12
        assert graph.last_info['root_gpu_execution']=='cuda_graph_raw_fp64'
        assert 'original CuPy' in graph.last_info['root_gpu_residual_oracle']


@cuda
def test_changed_predictor_projection_preserves_pressure_force_and_energy():
    pytest.importorskip('cupy')
    mesh,axes,cpu=geometry()
    graph=DistributedImmersedBoundary3D(mesh,axes,owned_z_start=0,owned_z_stop=len(axes[2]),
        ns_flag=1,density_mode='exact',distribution_flag=3,linear_solver='root_gpu',solve_device='cuda:0',
        root_gpu_dense_limit=0,root_gpu_graph_batch_size=8,tolerance=1e-10)
    z,y,x=np.meshgrid(axes[2],axes[1],axes[0],indexing='ij')
    identity=None
    for phase in (0.,.2,.4):
        rho=1.+.14*np.sin(x+2*y+z+phase)
        velocity=np.stack((.17+.01*np.cos(z+phase),-.03+.02*np.sin(x),.05+.01*np.cos(y)))
        q=np.empty((5,)+rho.shape);q[0]=rho;q[1:4]=rho*velocity
        q[4]=1.8+.5*rho*np.sum(velocity**2,axis=0)
        internal_before=q[4]-.5*np.sum(q[1:4]**2,axis=0)/q[0]
        expected,actual=q.copy(),q.copy()
        ref,diag=cpu.apply(expected,.01,phase),graph.apply(actual,.01,phase)
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2e-11)
        for key in ('force','torque','work_rate','surface_work_rate','projection_dissipation_rate'):
            np.testing.assert_allclose(diag[key],ref[key],rtol=1e-9,atol=2e-10)
        internal=actual[4]-.5*np.sum(actual[1:4]**2,axis=0)/actual[0]
        np.testing.assert_allclose(internal,internal_before,rtol=0.,atol=6e-16)
        assert diag['work_rate']<=0. and diag['exact_energy_identity_error']<1e-11
        assert diag['wall_error_max']<1e-9 and diag['linear_relative_residual']<1e-10
        assert diag['root_gpu_graph_batch_size']==8
        current=id(graph._root_gpu_solver._graph_execution.graph)
        assert identity in (None,current)
        identity=current
    assert graph.operator_builds==1


@cuda
def test_original_operator_oracle_rejects_a_captured_wrong_product():
    pytest.importorskip('cupy')
    from pycartcaas.core3d.ib_root_gpu_graph import GraphPCGExecution
    _,_,ib=geometry();n,m=ib.interpolation.shape
    helper=RootGPUInfluenceSolve(ib.operators,ib.normals,1,'cuda:0',small_dense_limit=0,
        graph_batch_size=8,tolerance=1e-9)
    engine=GraphPCGExecution(helper,8)
    engine.IT=helper.IT.copy();engine.IT.data*=1.02
    helper._graph_execution=engine
    with pytest.raises(RuntimeError,match='original-operator'):
        helper.solve(np.random.default_rng(7).normal(size=(n,3)),np.ones(m))


@cuda
def test_graph_honors_a_maximum_shorter_than_one_batch_without_fallback():
    pytest.importorskip('cupy')
    _,_,ib=geometry();n,m=ib.interpolation.shape
    helper=RootGPUInfluenceSolve(ib.operators,ib.normals,1,'cuda:0',small_dense_limit=0,
        graph_batch_size=8,max_iterations=1)
    with pytest.raises(RuntimeError,match='maximum iterations'):
        helper.solve(np.random.default_rng(9).normal(size=(n,3)),1.+.2*np.sin(np.arange(m)))
