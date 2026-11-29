"""Numerical contracts for the coupled xyz immersed-boundary operator."""
from __future__ import annotations

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from pycartcaas.core3d.ib import ImmersedBoundary3D,build_delta_operators,rotation_matrix
from pycartcaas.core2d.ib import distribution_1d


def axes(n=24,h=.1):
    a = (np.arange(n)-(n-1)/2)*h
    return a,a.copy(),a.copy()


def plane_mesh():
    x,y = np.meshgrid(np.linspace(-.35,.35,4),np.linspace(-.35,.35,4))
    points = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    normals = np.tile([0.,0.,1.],(len(points),1))
    areas = np.full(len(points),(.7/3)**2)
    return SimpleNamespace(vertex_quadrature=lambda:(points,normals,areas),metadata={})


def uniform_q(a,velocity=(.13,-.07,.11)):
    shape = tuple(len(v) for v in a[::-1])
    q = np.zeros((5,)+shape)
    q[0] = 1.
    for i,v in enumerate(velocity):
        q[i+1] = v
    q[4] = 1/1.4/.4+.5*sum(v*v for v in velocity)
    return q


def pressure(q):
    return .4*(q[4]-.5*np.sum(q[1:4]**2,axis=0)/q[0])


@pytest.mark.parametrize("flag",[2,3,4,5,105])
def test_tensor_delta_partition_first_moment_and_adjoint(flag):
    a = axes()
    points = np.array([[.032,.047,-.091],[-.22,.08,.16]])
    area = np.array([.03,.06])
    ops = build_delta_operators(points,a,area,distribution_flag=flag)
    I,S = ops.interpolation,ops.spreading
    assert ops.partition_error < 1e-13
    if flag == 4:
        # The original cosine kernel preserves constants, but does not have
        # the first-moment property of the polynomial/thesis kernels.
        assert np.max(np.abs(I@ops.active_coordinates-points)) < .003
    else:
        np.testing.assert_allclose(I@ops.active_coordinates,points,atol=1e-14)
    rng = np.random.default_rng(42)
    u = rng.normal(size=len(ops.active_indices))
    f = rng.normal(size=len(points))
    lhs = np.dot(I@u,ops.surface_volumes*f)
    rhs = np.dot(u,S@f)*ops.cell_volume
    assert lhs == pytest.approx(rhs,abs=3e-15)


def test_no_slip_force_balance_and_internal_energy():
    a = axes()
    ib = ImmersedBoundary3D(plane_mesh(),a,ns_flag=1)
    q = uniform_q(a)
    p0 = pressure(q)
    momentum0 = q[1:4].sum(axis=(1,2,3))*.001
    result = ib.apply(q,dt=.03,time=0.)
    np.testing.assert_allclose(pressure(q),p0,atol=3e-16)
    assert result["wall_slip_linf"] < 1e-13
    assert result["solve_relative_residual"] < 1e-12
    impulse = q[1:4].sum(axis=(1,2,3))*.001-momentum0
    np.testing.assert_allclose(impulse,-np.array(result["force"])*.03,atol=2e-15)
    assert result["force_balance_error"] < 2e-15
    assert result["work_rate"] < 0
    assert result["surface_work_rate"] == 0


def test_euler_corrects_normal_and_retains_planar_tangent():
    a = axes()
    ib = ImmersedBoundary3D(plane_mesh(),a,ns_flag=0)
    q = uniform_q(a)
    tangential = q[1:3].copy()
    result = ib.apply(q,dt=.03,time=0.)
    np.testing.assert_array_equal(q[1:3],tangential)
    assert result["normal_slip_linf"] < 1e-13
    assert result["tangential_slip_linf"] > .1
    assert result["force"][0] == 0 and result["force"][1] == 0


def test_nonuniform_density_uses_thesis_momentum_constraint():
    a = axes()
    mesh = plane_mesh()
    ib = ImmersedBoundary3D(mesh,a,translation_velocity=(0.,0.,.04))
    q = uniform_q(a)
    x = np.broadcast_to(a[0][None,None,:],q.shape[1:])
    q *= (1+.1*x)[None]
    result = ib.apply(q,dt=.03,time=0.)
    assert result["wall_slip_linf"] < 1e-12
    I,ind = ib.interpolation,ib.operators.active_indices
    rho = q[0].ravel()[ind]
    momentum = q[1:4].reshape(3,-1)[:,ind].T
    velocity = (I@momentum)/(I@rho)[:,None]
    np.testing.assert_allclose(velocity,np.tile([0,0,.04],(len(mesh.vertex_quadrature()[0]),1)),atol=3e-15)


def test_rotor_pose_and_rebuild_at_each_physical_stage_time():
    a = axes()
    omega = np.array([.1,.2,.5])
    v = np.array([.01,.02,0.])
    ib = ImmersedBoundary3D(plane_mesh(),a,omega=omega,translation_velocity=v)
    reference = ib.reference_points.copy()
    for time in (.1,.05,.1):
        q = uniform_q(a,velocity=(0.,0.,0.))
        result = ib.apply(q,.01,time)
        R = rotation_matrix(omega,time)
        expected = reference@R.T+v*time
        np.testing.assert_allclose(ib.points,expected,atol=1e-15)
        np.testing.assert_allclose(ib.wall_velocity,np.cross(omega,reference@R.T)+v,atol=1e-15)
        assert result["wall_slip_linf"] < 1e-12
    assert ib.maximum_wall_speed(.1) > .1
    np.testing.assert_allclose(R@R.T,np.eye(3),atol=2e-16)


def test_cg_coupled_solve_matches_direct():
    a = axes()
    direct = ImmersedBoundary3D(plane_mesh(),a)
    iterative = ImmersedBoundary3D(plane_mesh(),a,linear_solver="cg",tolerance=1e-10)
    q1,q2 = uniform_q(a),uniform_q(a)
    direct.apply(q1,.03,0)
    result = iterative.apply(q2,.03,0)
    assert result["linear_iterations"] > 0
    np.testing.assert_allclose(q1,q2,atol=1e-12)


def test_truncated_support_is_rejected_and_periodic_support_wraps():
    a = axes()
    point = np.array([[a[0][0]-.01,0.,0.]])
    with pytest.raises(ValueError,match="crosses the x grid edge"):
        build_delta_operators(point,a,np.array([.1]))
    ops = build_delta_operators(point,a,np.array([.1]),periodic_axes=("x",))
    assert ops.partition_error < 1e-13


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,reason="torch not installed")
@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_torch_reference_matches_numpy(device):
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    a = axes()
    q_numpy = uniform_q(a)
    q_torch = torch.as_tensor(q_numpy.copy(),dtype=torch.float64,device=device)
    ib1,ib2 = ImmersedBoundary3D(plane_mesh(),a),ImmersedBoundary3D(plane_mesh(),a)
    r1,r2 = ib1.apply(q_numpy,.03,.0),ib2.apply(q_torch,.03,.0)
    np.testing.assert_array_equal(q_numpy,q_torch.cpu().numpy())
    np.testing.assert_array_equal(r1["force"],r2["force"])


def test_duplicate_points_raise_without_penalty_regularization():
    mesh = plane_mesh()
    p,n,a = mesh.vertex_quadrature()
    mesh.vertex_quadrature = lambda:(np.vstack((p,p[0])),np.vstack((n,n[0])),np.r_[a,a[0]])
    ib = ImmersedBoundary3D(mesh,axes())
    with pytest.raises(RuntimeError,match="Singular"):
        ib.apply(uniform_q(axes()),.03,0)


def test_two_pose_cache_reuses_ssprk_final_stage_bit_for_bit():
    a=axes()
    ib=ImmersedBoundary3D(plane_mesh(),a,omega=(.1,.2,.5))
    initial_builds=ib.operator_builds
    for time in (.1,.05,.1):
        q=uniform_q(a)
        ib.apply(q,.01,time)
    assert ib.operator_builds==initial_builds+2
    assert ib.factorizations==2
    assert len(ib._operator_cache)==2
    # Rebuilding at the identical pose yields identical corrected flow/load.
    fresh=ImmersedBoundary3D(plane_mesh(),a,omega=(.1,.2,.5))
    reference=uniform_q(a);d=fresh.apply(reference,.01,.1)
    np.testing.assert_array_equal(reference,q)
    np.testing.assert_array_equal(d["force"],ib.last_diagnostics["force"])
    # Continuing motion is bounded in memory and needs two builds per step.
    for time in (.2,.15,.2):ib.apply(uniform_q(a),.01,time)
    assert ib.operator_builds==initial_builds+4
    assert ib.factorizations==4
    assert len(ib._operator_cache)==2


def _scalar_delta_oracle(points,xyz,flag,periodic):
    support={2:1.,3:1.5,4:2.,5:2.,105:2.5}[flag]
    nx,ny,nz=map(len,xyz)
    rows,columns,values=[],[],[]
    for row,point in enumerate(points):
        indices,weights=[],[]
        for dim,(axis,name) in enumerate(zip(xyz,("x","y","z"))):
            h=axis[1]-axis[0];coordinate=(point[dim]-axis[0])/h
            ind=np.arange(math.ceil(coordinate-support),math.floor(coordinate+support)+1,dtype=np.int64)
            phi=distribution_1d(np.abs(ind-coordinate),flag);keep=phi>1e-15
            ind,phi=ind[keep],phi[keep]
            if name in periodic:ind=ind%len(axis)
            indices.append(ind);weights.append(phi)
        iz,iy,ix=np.meshgrid(indices[2],indices[1],indices[0],indexing="ij")
        weight=weights[2][:,None,None]*weights[1][None,:,None]*weights[0][None,None,:]
        column=(iz*ny+iy)*nx+ix
        rows.append(np.full(column.size,row,dtype=np.int64));columns.append(column.ravel());values.append(weight.ravel())
    active,compact=np.unique(np.concatenate(columns),return_inverse=True)
    I=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),compact)),shape=(len(points),len(active))).tocsr()
    return active,I


@pytest.mark.parametrize("flag",[2,3,4,5,105])
@pytest.mark.parametrize("periodic",[(),("x",)])
def test_vectorized_windows_match_scalar_delta_oracle_exactly(flag,periodic):
    a=axes();rng=np.random.default_rng(1204)
    points=rng.uniform(-.72,.72,size=(37,3))
    if periodic:points[:4,0]=[-1.17,1.17,-1.2,1.2]
    # Include exact half/integer grid coordinates where support endpoints vanish.
    points[4:7]=[[0.,0.,0.],[.05,-.05,.15],[.1,-.1,.2]]
    active,I=_scalar_delta_oracle(points,a,flag,periodic)
    actual=build_delta_operators(points,a,np.full(len(points),.01),distribution_flag=flag,periodic_axes=periodic)
    np.testing.assert_array_equal(actual.active_indices,active)
    np.testing.assert_array_equal(actual.interpolation.indptr,I.indptr)
    np.testing.assert_array_equal(actual.interpolation.indices,I.indices)
    np.testing.assert_array_equal(actual.interpolation.data,I.data)


@pytest.mark.parametrize("ns_flag",[0,1])
def test_exact_density_stationary_projection_contracts_kinetic_energy(ns_flag):
    a=axes();rng=np.random.default_rng(250)
    q=uniform_q(a)
    rho=rng.uniform(.4,1.8,size=q.shape[1:])
    velocity=rng.normal(scale=.12,size=(3,)+q.shape[1:])
    q[0]=rho;q[1:4]=rho[None]*velocity
    q[4]=1/1.4/.4+.5*rho*np.sum(velocity**2,axis=0)
    before=q.copy();p_before=pressure(q)
    ib=ImmersedBoundary3D(plane_mesh(),a,ns_flag=ns_flag,density_mode="exact",tolerance=1e-10)
    result=ib.apply(q,.01,0.)
    energy_before=.5*np.sum(before[1:4]**2/np.broadcast_to(rho,before[1:4].shape))
    energy_after=.5*np.sum(q[1:4]**2/np.broadcast_to(rho,q[1:4].shape))
    assert energy_after<energy_before
    delta=q[1:4]-before[1:4]
    expected=-.5*np.sum(delta*delta/rho[None])*.001
    assert (energy_after-energy_before)*.001==pytest.approx(expected,abs=5e-14)
    np.testing.assert_allclose(pressure(q),p_before,atol=4e-16)
    assert result["wall_error_max"]<1e-10
    assert result["linear_relative_residual"]<1e-10
    assert result["linear_iterations"]>0
    assert result["linear_solver"]=="matrix_free_pcg_geometry_lu"
    assert result["exact_energy_identity_error"]<1e-11


@pytest.mark.parametrize("ns_flag",[0,1])
def test_exact_density_matches_legacy_for_constant_density(ns_flag):
    a=axes();q1=uniform_q(a)*1.37;q2=q1.copy()
    legacy=ImmersedBoundary3D(plane_mesh(),a,ns_flag=ns_flag)
    exact=ImmersedBoundary3D(plane_mesh(),a,ns_flag=ns_flag,density_mode="exact")
    d1=legacy.apply(q1,.01,0.);d2=exact.apply(q2,.01,0.)
    np.testing.assert_allclose(q1,q2,rtol=0.,atol=3e-15)
    np.testing.assert_allclose(d1["force"],d2["force"],rtol=1e-12,atol=2e-14)


def test_exact_density_moving_wall_energy_work_balance():
    a=axes();q=uniform_q(a)
    z,y,x=np.meshgrid(a[2],a[1],a[0],indexing="ij")
    q*=(1+.2*np.sin(x)*np.cos(y))[None]
    ib=ImmersedBoundary3D(plane_mesh(),a,omega=(.1,.2,.5),translation_velocity=(.01,.02,.03),density_mode="exact")
    d=ib.apply(q,.01,.1)
    assert d["wall_error_max"]<1e-9
    assert d["exact_energy_identity_error"]<1e-11
    assert d["projection_dissipation_rate"]>0
    assert d["work_rate"]==pytest.approx(d["surface_work_rate"]-d["projection_dissipation_rate"],abs=1e-11)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,reason="torch not installed")
@pytest.mark.parametrize("density_mode",["momentum","exact"])
def test_optional_torch_lu_integration_matches_sparse_reference(density_mode):
    a=axes();q1=uniform_q(a);q2=q1.copy()
    z,y,x=np.meshgrid(a[2],a[1],a[0],indexing="ij")
    factor=(1+.08*np.sin(x)*np.cos(z))[None]
    q1*=factor;q2*=factor
    direct=ImmersedBoundary3D(plane_mesh(),a,density_mode=density_mode)
    optional=ImmersedBoundary3D(plane_mesh(),a,density_mode=density_mode,linear_solver="torch",solve_device="cpu")
    d1=direct.apply(q1,.01,0.);d2=optional.apply(q2,.01,0.)
    np.testing.assert_allclose(q1,q2,rtol=1e-13,atol=3e-15)
    np.testing.assert_allclose(d1["force"],d2["force"],rtol=1e-12,atol=1e-13)
    assert optional.factorizations==1
    helper=optional._torch_solver
    optional.apply(q2,.01,.1)
    assert optional._torch_solver is helper
    assert optional.factorizations==1


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,reason="torch not installed")
@pytest.mark.parametrize("ns_flag",[0,1])
def test_optional_all_cuda_exact_hook_matches_cpu_and_caches_pose(ns_flag):
    import torch
    if not torch.cuda.is_available():pytest.skip("CUDA unavailable")
    a=axes();q1=uniform_q(a)
    z,y,x=np.meshgrid(a[2],a[1],a[0],indexing="ij")
    q1*=(1+.08*np.sin(x)*np.cos(z))[None]
    q2=torch.as_tensor(q1.copy(),device="cuda:0",dtype=torch.float64)
    # Tighten the reference solve as well: default PCG tolerance1e-9 need
    # not produce the same near-roundoff field as a direct Cholesky solve.
    cpu=ImmersedBoundary3D(plane_mesh(),a,ns_flag=ns_flag,density_mode="exact",omega=(.1,.2,.5),tolerance=1e-14)
    gpu=ImmersedBoundary3D(plane_mesh(),a,ns_flag=ns_flag,density_mode="exact",linear_solver="torch_exact",omega=(.1,.2,.5),tolerance=1e-14)
    d1=cpu.apply(q1,.01,.1);d2=gpu.apply(q2,.01,.1)
    np.testing.assert_allclose(q1,q2.cpu().numpy(),rtol=2e-13,atol=3e-15)
    np.testing.assert_allclose(d1["force"],d2["force"],rtol=2e-12,atol=1e-13)
    np.testing.assert_allclose(cpu.last_point_force,gpu.last_point_force,rtol=2e-11,atol=2e-13)
    assert d2["wall_error_max"]<1e-10
    assert d2["linear_relative_residual"]<1e-10
    assert d2["exact_energy_identity_error"]<1e-11
    helper=gpu._torch_exact_projector
    gpu.apply(q2,.01,.05);gpu.apply(q2,.01,.1)
    assert gpu._torch_exact_projector is helper
    assert gpu.operator_builds==3  # initial pose and two distinct stage poses
    assert gpu.factorizations==3  # density Gram is freshly factored each call
    assert gpu.last_diagnostics["pose_density_factorizations"]==2
    assert len(gpu._operator_cache)==2


def test_all_cuda_exact_requires_explicit_density_mode_and_cuda_state():
    with pytest.raises(ValueError,match="density_mode='exact'"):
        ImmersedBoundary3D(plane_mesh(),axes(),linear_solver="torch_exact")
    ib=ImmersedBoundary3D(plane_mesh(),axes(),linear_solver="torch_exact",density_mode="exact")
    with pytest.raises(ValueError,match="CUDA state"):
        ib.apply(uniform_q(axes()),.01,0.)
