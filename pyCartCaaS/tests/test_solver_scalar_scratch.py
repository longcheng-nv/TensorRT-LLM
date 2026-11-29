"""CPU and fake-stream checks; these tests never create a CUDA context."""
from dataclasses import replace
from types import SimpleNamespace
import torch
import pytest

from pycartcaas.core3d import CaseConfig3D
from pycartcaas.core3d.low_memory_rk import DeviceScalarScratch,first
from pycartcaas.core3d.solver import Solver3D


def test_cpu_scalar_storage_reused_without_new_tensor_or_cuda_calls(monkeypatch):
    q=torch.ones((5,12,10,10),dtype=torch.float64)
    scratch=DeviceScalarScratch(q)
    pointers=(scratch.dt.data_ptr(),scratch.scale.data_ptr())
    def forbidden(*a,**k):raise AssertionError('Unexpected tensor copy or CUDA API')
    monkeypatch.setattr(torch.Tensor,'new_tensor',forbidden)
    monkeypatch.setattr(torch.cuda,'current_stream',forbidden)
    monkeypatch.setattr(torch.cuda,'Event',forbidden)
    for dt,scale in [(1e-4,.31),(3e-4,.72),(2e-4,1.)]:
        a,b=scratch.fill(q,dt,scale);scratch.record_use(q)
        assert (a.data_ptr(),b.data_ptr())==pointers
        assert a.ndim==b.ndim==0 and a.dtype==b.dtype==torch.float64
        assert a.item()==dt and b.item()==scale
    with pytest.raises(ValueError,match='FP64'):DeviceScalarScratch(q.float())


def test_fake_cuda_stream_switch_waits_before_scalar_overwrite():
    events=[]
    class Stream:
        def __init__(self,name):self.name=name
        def wait_event(self,event):events.append(('wait',self.name,event.index))
    class Event:
        def __init__(self,index):self.index=index
        def record(self,stream):events.append(('record',stream.name,self.index))
    class Scalar:
        dtype='FP64';device='fake:0'
        def fill_(self,value):events.append(('fill',value));return self
        def record_stream(self,stream):events.append(('retain',stream.name))
    current=[Stream('A')];allocated=[];created=[]
    def empty(*a,**k):v=Scalar();allocated.append(v);return v
    def event(**k):v=Event(len(created));created.append(v);return v
    fake=SimpleNamespace(float64='FP64',empty=empty,cuda=SimpleNamespace(current_stream=lambda _:current[0],Event=event))
    q=SimpleNamespace(dtype='FP64',device='fake:0',is_cuda=True)
    scratch=DeviceScalarScratch(q,torch_module=fake)
    scratch.fill(q,.1,.2);scratch.record_use(q)
    current[0]=Stream('B');begin=len(events)
    scratch.fill(q,.3,.4);scratch.record_use(q)
    assert events[begin]==('wait','B',0)
    assert len(allocated)==2 and len(created)==1
    assert events.index(('wait','B',0))<events.index(('fill',.3))


def cfg(**kw):
    return CaseConfig3D(nx=12,ny=10,nz=12,backend='torch',device='cpu',
        ns_flag=0,periodic_axes=('x','y','z'),filter_sigma=.03,**kw)


def test_variable_steps_match_original_legacy_algebra_and_preserve_aliases():
    torch.set_num_threads(1)
    legacy=Solver3D.initialize(cfg(low_memory_rk=False))
    low=Solver3D.initialize(cfg(low_memory_rk=True))
    for solver in (legacy,low):
        solver._rhs=lambda q:.013*q
        solver._filter=lambda q:q+.001*torch.sin(q)
    ptr=None
    for dt,scale in [(1e-3,.31),(7e-4,.72),(9e-4,0.),(8e-4,1.)]:
        alias=low.state.q;before=alias.clone()
        legacy.step(dt,diagnostics=False,filter_scale=scale)
        low.step(dt,diagnostics=False,filter_scale=scale)
        torch.testing.assert_close(low.state.q,legacy.state.q,rtol=0,atol=0)
        assert torch.equal(alias,before) and alias is not low.state.q
        pointers=(low._rk_scalar_scratch.dt.data_ptr(),low._rk_scalar_scratch.scale.data_ptr())
        if ptr is not None:assert pointers==ptr
        ptr=pointers


def test_ib_prepare_hook_precedes_rhs_and_failure_keeps_rollback_alias():
    order=[]
    class IB:
        fail=False
        def prepare_step(self,t,dt):
            order.append(('prepare',t,dt))
            if self.fail:raise RuntimeError('prefetch failed')
        def apply(self,q,dt,t):order.append(('project',t));return {}
    ib=IB();solver=Solver3D.initialize(cfg(low_memory_rk=True),ib=ib)
    def rhs(q):order.append(('rhs',));return q*0
    solver._rhs=rhs
    solver.step(.001,diagnostics=False,filter_scale=.4)
    assert order[0]==('prepare',0.,.001)
    assert sum(v[0]=='rhs' for v in order)==3
    alias=solver.state.q;before=alias.clone();clock=(solver.state.time,solver.state.iteration,solver.last_dt)
    ib.fail=True;order.clear()
    with pytest.raises(RuntimeError,match='prefetch failed'):solver.step(.002,diagnostics=False)
    assert order==[('prepare',.001,.002)]
    assert solver.state.q is alias and torch.equal(alias,before)
    assert (solver.state.time,solver.state.iteration,solver.last_dt)==clock


def test_scalar_tensor_value_changes_do_not_specialize_cpu_graphs():
    from torch._dynamo.testing import CompileCounter
    counter=CompileCounter();run=torch.compile(first,backend=counter,fullgraph=True)
    q=torch.ones((5,4,3,2),dtype=torch.float64);dq=q*.03
    scratch=DeviceScalarScratch(q)
    for dt in [.001,.002,.0015]:
        scalar,_=scratch.fill(q,dt,.3)
        out,aux=run(q,dq,None,None,scalar)
        assert aux is None
        torch.testing.assert_close(out,q+dt*dq,rtol=0,atol=0)
    assert counter.frame_count==1
