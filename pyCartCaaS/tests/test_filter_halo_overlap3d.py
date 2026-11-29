"""Strict CPU filter equivalence and mocked transport; no process groups/GPU."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D
from pycartcaas.core3d.filter_overlap import make_z_filter_regions
from pycartcaas.core3d import halo
from pycartcaas.core3d.numerics_gpu import filter_axis


def cfg(periodic=(),nz=20,**kw):
    return CaseConfig3D(nx=14,ny=15,nz=nz,backend='torch',device='cpu',
        ns_flag=0,boundary_condition='farfield',periodic_axes=periodic,
        filter_sigma=.073,overlap_halo=True,**kw)


def global_reference_filter(q,reference,periodic,sigma):
    pad=torch.cat((q[:,-6:] if 'z' in periodic else reference.expand(5,6,q.shape[2],q.shape[3]),
                   q,q[:,:6] if 'z' in periodic else reference.expand(5,6,q.shape[2],q.shape[3])),dim=1)
    for axis,name in [(-1,'x'),(-2,'y'),(-3,'z')]:
        pad=filter_axis(pad,sigma,axis,True if name=='z' else name in periodic)
    return pad[:,6:-6].contiguous()


@pytest.mark.parametrize('periodic',[(),('x',),('y',),('z',),('x','y'),('x','z'),('y','z'),('x','y','z')])
def test_world1_filter_exact_original_order_and_reference_rounding(periodic):
    torch.set_num_threads(1)
    solver=DistributedSolver3D.initialize(cfg(periodic))
    q=torch.randn(solver.layout.owned_shape,dtype=torch.float64,generator=torch.Generator().manual_seed(41))
    solver.reference=torch.tensor([1.123,.173,.093,-.231,1.7865142857142862],dtype=torch.float64).reshape(5,1,1,1)
    expected=global_reference_filter(q,solver.reference,periodic,solver.config.filter_sigma)
    alias=q.clone();actual=solver._filter_owned(q)
    assert torch.equal(actual,expected) and torch.equal(q,alias)
    # Reference-cache invalidation also keeps a changed physical farfield exact.
    solver.reference.add_(.013)
    assert torch.equal(solver._filter_owned(q),global_reference_filter(q,solver.reference,periodic,solver.config.filter_sigma))
    assert solver.halo_workspace_metadata['staging_nbytes']==0


@pytest.mark.parametrize('nz',[8,12])
def test_small_slabs_preselect_original_synchronous_path(monkeypatch,nz):
    solver=DistributedSolver3D.initialize(cfg(('x','y','z'),nz=nz))
    q=torch.randn(solver.layout.owned_shape,dtype=torch.float64)
    def forbidden(*a):raise AssertionError('Unsafe small-slab overlap')
    monkeypatch.setattr(solver,'_filter_owned_overlap',forbidden)
    assert torch.equal(solver._filter_owned(q),global_reference_filter(q,solver.reference,solver.config.periodic_axes,.073))


@pytest.mark.parametrize('world,periodic',[(2,('x','y','z')),(3,()),(4,('x','z'))])
def test_mocked_many_slab_math_and_interior_before_wait(monkeypatch,world,periodic):
    config=cfg(periodic,nz=20*world)
    global_q=torch.randn((5,config.nz,config.ny,config.nx),dtype=torch.float64,generator=torch.Generator().manual_seed(72))
    reference=torch.tensor([1.123,.173,.093,-.231,1.7865142857142862],dtype=torch.float64).reshape(5,1,1,1)
    expected=global_reference_filter(global_q,reference,periodic,.073)
    xy=filter_axis(filter_axis(global_q,.073,-1,'x' in periodic),.073,-2,'y' in periodic)
    current=[0];rounds={r:0 for r in range(world)};trace=[]
    monkeypatch.setattr(halo.dist,'P2POp',lambda op,tensor,peer,group=None:SimpleNamespace(op=op,tensor=tensor,peer=peer))
    class Work:
        def wait(self):trace.append('wait');return True
    def post(ops):
        rank=current[0];index=rounds[rank];rounds[rank]+=1;trace.append('post')
        for op in ops:
            if op.op is halo.dist.irecv:
                peer=halo.SlabLayout(config.nz,config.ny,config.nx,op.peer,world)
                slab=xy[:,peer.z_start:peer.z_stop]
                op.tensor.copy_(slab[:,:6] if index==0 else slab[:,-6:])
        return [Work() for _ in ops]
    monkeypatch.setattr(halo.dist,'batch_isend_irecv',post)
    for rank in range(world):
        # One actual CPU solver, then a mocked local slab; no distributed group.
        solver=DistributedSolver3D.initialize(config)
        layout=halo.SlabLayout(config.nz,config.ny,config.nx,rank,world)
        q=global_q[:,layout.z_start:layout.z_stop].contiguous()
        solver.layout=layout;solver.rank=rank;solver.world_size=world;solver.reference=reference
        solver.padded_q=q.new_empty(layout.padded_shape)
        solver._halo_workspace=halo.HaloWorkspace(q,layout,out=solver.padded_q)
        funcs=make_z_filter_regions(layout,.073)
        def wrapped(f,name):
            def run(*args):trace.append(name);return f(*args)
            return run
        solver._overlap_filter_regions=tuple(wrapped(f,n) for f,n in zip(funcs,['interior','lower','upper']))
        trace.clear();current[0]=rank
        got=solver._filter_owned(q)
        assert torch.equal(got,expected[:,layout.z_start:layout.z_stop])
        assert trace[:3]==['post','post','interior']
        assert trace.index('interior')<trace.index('wait')<trace.index('lower')<trace.index('upper')


def test_interior_failure_drains_mock_transport_and_preserves_source(monkeypatch):
    solver=DistributedSolver3D.initialize(cfg(('x','y','z')))
    q=torch.randn(solver.layout.owned_shape,dtype=torch.float64);before=q.clone()
    # World1 still has a pending lease and must be released on local failure.
    def fail(*a):raise RuntimeError('interior kernel failed')
    solver._overlap_filter_regions=(fail,fail,fail)
    with pytest.raises(RuntimeError,match='interior kernel'):solver._filter_owned(q)
    assert solver._halo_workspace._active is None and torch.equal(q,before)


def test_inference_reference_without_version_is_recomputed_after_mutation():
    solver=DistributedSolver3D.initialize(cfg())
    q=torch.randn(solver.layout.owned_shape,dtype=torch.float64)
    with torch.inference_mode():
        solver.reference=torch.tensor([1.123,.173,.093,-.231,1.7865142857142862],dtype=torch.float64).reshape(5,1,1,1)
    for offset in [0.,.017]:
        if offset:
            with torch.inference_mode():solver.reference.add_(offset)
        got=solver._filter_owned(q)
        assert torch.equal(got,global_reference_filter(q,solver.reference,(),.073))
        assert solver._filtered_reference_key is None


@pytest.mark.parametrize('path',['rhs','pml','filter','dc'])
def test_output_consumer_fence_follows_even_identity_owned_copy(monkeypatch,path):
    solver=DistributedSolver3D.initialize(replace(cfg(),overlap_halo=False))
    q=solver.state.q.clone();trace=[];original=torch.Tensor.contiguous
    def contiguous(value,*a,**k):trace.append('contiguous');return original(value,*a,**k)
    monkeypatch.setattr(torch.Tensor,'contiguous',contiguous)
    monkeypatch.setattr(solver._halo_workspace,'record_output_use',lambda:trace.append('fence'))
    if path=='rhs':solver._local_rhs=lambda value:value;solver._rhs_owned(q)
    elif path=='pml':
        aux=torch.zeros((3,*q.shape),dtype=q.dtype)
        solver._pml_rhs=lambda value,a:(value[:,solver.layout.owned_slice],a)
        solver._rhs_coupled(q,aux)
    elif path=='filter':
        solver._filter_passes=(lambda x:x,)*3;solver._filter_owned(q)
    else:
        solver._dc_passes=(lambda x:x,)*3;solver._dc_owned(q)
    assert trace[-2:]==['contiguous','fence']


def test_compiled_cpu_z_regions_match_compiled_original_stencil():
    torch.set_num_threads(1)
    layout=halo.SlabLayout(20,8,9,0,1)
    q=torch.randn(layout.owned_shape,dtype=torch.float64,generator=torch.Generator().manual_seed(8))
    padded=torch.cat((q[:,-6:],q,q[:,:6]),dim=1);out=torch.empty_like(q)
    inside,lower,upper=make_z_filter_regions(layout,.073,compiled=True)
    inside(q,out);lower(padded,out);upper(padded,out)
    original=torch.compile(lambda a:filter_axis(a,.073,-3,True),fullgraph=True)(padded)[:,6:-6]
    torch.testing.assert_close(out,original,rtol=1e-14,atol=3e-15)


@pytest.mark.parametrize('pml,ns_flag',[(False,0),(False,1),(True,1)])
def test_actual_cpu_projected_rk_q_aux_equivalence(pml,ns_flag):
    torch.set_num_threads(1)
    base=CaseConfig3D(nx=18,ny=18,nz=20,length_x=2.25,length_y=2.25,length_z=2.5,
        backend='torch',device='cpu',ns_flag=ns_flag,viscous_scheme='energy_stable' if ns_flag else 'composed',
        boundary_condition='nonlinear_pml' if pml else 'farfield',pml_cells=4,
        periodic_axes=() if pml else ('x','y','z'),filter_sigma=.01,dc_filter_enabled=True,
        low_memory_rk=True,overlap_halo=False)
    solvers=[DistributedSolver3D.initialize(base),DistributedSolver3D.initialize(replace(base,overlap_halo=True))]
    generator=torch.Generator().manual_seed(9)
    perturb=.0001*torch.randn(solvers[0].state.q.shape,dtype=torch.float64,generator=generator)
    for solver in solvers:
        solver.state.q.add_(perturb);solver._farfield(solver.state.q)
    for dt,scale in [(.0003,.4),(.0004,.7),(.0002,1.)]:
        for solver in solvers:solver.step(dt,diagnostics=False,filter_scale=scale)
        torch.testing.assert_close(solvers[0].state.q,solvers[1].state.q,rtol=0,atol=0)
        if pml:torch.testing.assert_close(solvers[0].state.pml_aux,solvers[1].state.pml_aux,rtol=0,atol=0)
