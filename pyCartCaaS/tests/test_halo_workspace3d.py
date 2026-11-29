"""Single-process CPU transports test FIFO, reuse and cleanup without MPI/GPU."""
from collections import defaultdict,deque
import gc
from types import SimpleNamespace
import weakref
import pytest
import torch

from pycartcaas.core3d import halo


class FakeTransport:
    def __init__(self,monkeypatch):
        self.rank=0;self.trace=[];self.queues=defaultdict(lambda:[deque(),deque()]);self.work=[]
        monkeypatch.setattr(halo.dist,'P2POp',lambda op,tensor,peer,group=None:SimpleNamespace(op=op,tensor=tensor,peer=peer))
        monkeypatch.setattr(halo.dist,'batch_isend_irecv',self.batch)
    def batch(self,ops):
        owner=self.rank;self.trace.append(('post',owner,[('recv' if o.op is halo.dist.irecv else 'send',o.peer) for o in ops]));result=[]
        for op in ops:
            network=self
            class Work:
                done=False;fail=False
                def wait(self):
                    network.trace.append(('wait',owner))
                    if self.fail:raise RuntimeError('synthetic work error')
                    if not self.done:raise RuntimeError('Unmatched fake P2P work')
                    return True
            w=Work();self.work.append(w);result.append(w)
            receiving=op.op is halo.dist.irecv
            key=(op.peer,owner) if receiving else (owner,op.peer)
            self.queues[key][int(receiving)].append((op.tensor,w))
            sends,receives=self.queues[key]
            while sends and receives:
                source,sw=sends.popleft();target,rw=receives.popleft();target.copy_(source);sw.done=rw.done=True
        return result


def q_for(layout,offset=0):
    return torch.arange(5*layout.local_nz*layout.ny*layout.nx,dtype=torch.float64).reshape(layout.owned_shape)+offset


def test_two_periodic_ranks_same_peer_fifo_lifetime_and_storage_reuse(monkeypatch):
    net=FakeTransport(monkeypatch)
    layouts=[halo.SlabLayout(36,7,8,r,2) for r in range(2)]
    q=[q_for(l,10000*r) for r,l in enumerate(layouts)];original=[v.clone() for v in q]
    work=[halo.HaloWorkspace(v,l) for v,l in zip(q,layouts)];handles=[]
    for r in range(2):net.rank=r;handles.append(work[r].begin(q[r],periodic=True))
    assert all(e[0]=='post' for e in net.trace)
    assert [e[1] for e in net.trace]==[0,0,1,1]
    refs=[weakref.ref(v) for v in q];q.clear();gc.collect()
    assert all(r() is not None for r in refs)
    with pytest.raises(RuntimeError,match='pending'):work[0].begin(original[0],periodic=True)
    pointers=[[v.data_ptr() for v in (*w.sends,*w.receives)] for w in work]
    for rank,handle in enumerate(handles):
        result=handle.finish();g=layouts[rank].halo_width;peer=1-rank
        assert torch.equal(result[:,g:-g],original[rank])
        assert torch.equal(result[:,:g],original[peer][:,-g:])
        assert torch.equal(result[:,-g:],original[peer][:,:g])
        assert handle.finish() is result
    gc.collect();assert all(r() is None for r in refs)
    handles=[]
    for r in range(2):net.rank=r;handles.append(work[r].begin(original[r],periodic=True))
    for h in handles:h.finish()
    assert pointers==[[v.data_ptr() for v in (*w.sends,*w.receives)] for w in work]


def test_nonperiodic_actual_peer_buffers_and_reference(monkeypatch):
    net=FakeTransport(monkeypatch);layouts=[halo.SlabLayout(54,7,8,r,3) for r in range(3)]
    q=[q_for(l,10000*r) for r,l in enumerate(layouts)];ref=torch.full((5,1,1,1),.125,dtype=torch.float64)
    spaces=[halo.HaloWorkspace(v,l) for v,l in zip(q,layouts)];pending=[]
    for r in range(3):net.rank=r;pending.append(spaces[r].begin(q[r],reference=ref))
    for r,h in enumerate(pending):
        padded=h.finish();g=6
        assert torch.equal(padded[:,:g],ref.expand(5,g,7,8) if r==0 else q[r-1][:,-g:])
        assert torch.equal(padded[:,-g:],ref.expand(5,g,7,8) if r==2 else q[r+1][:,:g])
    face=5*6*7*8*8
    assert [w.staging_nbytes for w in spaces]==[2*face,4*face,2*face]


@pytest.mark.parametrize('periodic',[False,True])
def test_world1_no_transport_faces_and_unchanged_default_interface(monkeypatch,periodic):
    def forbidden(*a,**k):raise AssertionError('World1 must not post P2P')
    monkeypatch.setattr(halo.dist,'batch_isend_irecv',forbidden)
    layout=halo.SlabLayout(18,7,8,0,1);q=q_for(layout);before=q.clone();ref=q.new_full((5,1,1,1),.37)
    workspace=halo.HaloWorkspace(q,layout)
    result=halo.exchange_halos(q,layout,periodic=periodic,reference=ref,workspace=workspace)
    expected=torch.cat((q[:,-6:] if periodic else ref.expand(5,6,7,8),q,q[:,:6] if periodic else ref.expand(5,6,7,8)),dim=1)
    assert torch.equal(result,expected) and torch.equal(q,before)
    assert workspace.staging_nbytes==0 and workspace.output_nbytes==result.numel()*8


def test_validation_before_posting_and_no_aliasing():
    layout=halo.SlabLayout(18,7,8,0,1);q=q_for(layout)
    with pytest.raises(ValueError,match='dtype/device'):halo.HaloWorkspace(q,layout,out=torch.empty(layout.padded_shape))
    with pytest.raises(ValueError,match='dtype/device'):halo.HaloWorkspace(q,layout,out=torch.empty(layout.padded_shape,dtype=torch.float64,device='meta'))
    with pytest.raises(ValueError,match='layout device'):halo.HaloWorkspace(q,halo.SlabLayout(18,7,8,0,1,device='cuda:0'))
    w=halo.HaloWorkspace(q,layout)
    with pytest.raises(ValueError,match='farfield'):w.begin(q)
    with pytest.raises(ValueError,match='dtype/device'):w.begin(q.float(),periodic=True)
    with pytest.raises(ValueError,match='reference dtype'):w.begin(q,reference=torch.zeros(5,1,1,1))
    with pytest.raises(ValueError,match='broadcast'):w.begin(q,reference=q.new_zeros((4,)))
    assert w._active is None
    big=torch.empty(layout.padded_shape,dtype=torch.float64)
    alias=big.flatten()[:q.numel()].reshape(q.shape)
    with pytest.raises(ValueError,match='alias'):halo.HaloWorkspace(alias,layout,out=big)


@pytest.mark.parametrize('failure',[ValueError,KeyboardInterrupt])
def test_context_local_failure_drains_pending_work(monkeypatch,failure):
    net=FakeTransport(monkeypatch);layouts=[halo.SlabLayout(36,7,8,r,2) for r in range(2)]
    q=[q_for(l) for l in layouts];w=[halo.HaloWorkspace(v,l) for v,l in zip(q,layouts)]
    net.rank=0;a=w[0].begin(q[0],periodic=True);net.rank=1;b=w[1].begin(q[1],periodic=True)
    with pytest.raises(failure,match='local kernel'):
        with a:raise failure('local kernel failed')
    b.finish()
    assert a.finished and w[0]._active is None and w[0]._poisoned is None
    assert sum(e[0]=='wait' for e in net.trace)==8


def test_request_failure_drains_remaining_and_rejects_reuse(monkeypatch):
    net=FakeTransport(monkeypatch);layouts=[halo.SlabLayout(36,7,8,r,2) for r in range(2)]
    q=[q_for(l) for l in layouts];w=[halo.HaloWorkspace(v,l) for v,l in zip(q,layouts)]
    net.rank=0;a=w[0].begin(q[0],periodic=True);net.rank=1;b=w[1].begin(q[1],periodic=True)
    a.requests[0].fail=True
    with pytest.raises(RuntimeError,match='synthetic'):a.finish()
    b.finish()
    assert sum(e[0]=='wait' for e in net.trace)==8
    with pytest.raises(RuntimeError,match='unusable'):w[0].begin(q[0],periodic=True)


@pytest.mark.parametrize('failure',[RuntimeError,KeyboardInterrupt])
def test_posting_failure_drains_prior_round(monkeypatch,failure):
    waits=[];calls=[]
    class Work:
        def wait(self):waits.append(1);return True
    monkeypatch.setattr(halo.dist,'P2POp',lambda *a,**k:object())
    def post(ops):
        calls.append(1)
        if len(calls)==2:raise failure('post failed')
        return [Work() for _ in ops]
    monkeypatch.setattr(halo.dist,'batch_isend_irecv',post)
    l=halo.SlabLayout(36,7,8,0,2);q=q_for(l);w=halo.HaloWorkspace(q,l)
    with pytest.raises(failure,match='post failed'):w.begin(q,periodic=True)
    assert len(waits)==2 and w._active is None
    with pytest.raises(RuntimeError,match='unusable'):w.begin(q,periodic=True)


def test_fake_cuda_cross_stream_reuse_fenced_after_consumers(monkeypatch):
    trace=[]
    class Stream:
        def __init__(self,name):self.name=name
        def wait_event(self,event):trace.append(('wait',self.name,event.tag))
    class Event:
        def __init__(self,tag):self.tag=tag
        def record(self,stream):trace.append(('record',stream.name,self.tag))
    current=[Stream('A')];events=[]
    def new_event(**k):v=Event(len(events));events.append(v);return v
    monkeypatch.setattr(torch.Tensor,'is_cuda',property(lambda _:True))
    monkeypatch.setattr(torch.Tensor,'record_stream',lambda self,s:trace.append(('retain',s.name)))
    monkeypatch.setattr(torch.cuda,'current_stream',lambda _:current[0])
    monkeypatch.setattr(torch.cuda,'Event',new_event)
    l=halo.SlabLayout(18,7,8,0,1);q=q_for(l);w=halo.HaloWorkspace(q,l)
    a=w.begin(q,periodic=True);current[0]=Stream('B');a.finish()
    trace.append(('consumer','B'));w.record_output_use()
    current[0]=Stream('C');mark=len(trace)
    with w.begin(q,periodic=True):pass
    assert trace[mark]==('wait','C',1)
    assert ('wait','B',0) in trace and len(events)==2
