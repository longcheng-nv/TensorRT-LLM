"""Pure CPU proofs for the opt-in storage layout; never import real CuPy."""
from pathlib import Path
from types import SimpleNamespace
import ast
import numpy as np
import pytest
from scipy import sparse
from pycartcaas.core3d import ib_root_gpu_graph
from pycartcaas.core3d.ib_root_gpu_graph import GraphPCGExecution


def sequential_block_product(matrix,value,*,transpose=False,coalesced=False):
    """Literal FP64 kernel j-order, including all three independent RHS."""
    blocks,bs,_=matrix.shape;flat=matrix.ravel();inp=value.ravel();out=np.empty_like(value)
    for row in range(blocks*bs):
        block,local=divmod(row,bs);sums=[np.float64(0.)]*3
        for j in range(bs):
            address=block*bs*bs+(j*bs+local if transpose or coalesced else local*bs+j)
            weight=flat[address];source=(block*bs+j)*3
            for rhs in range(3):sums[rhs]=np.float64(sums[rhs]+np.float64(weight*inp[source+rhs]))
        out.reshape(-1,3)[row]=sums
    return out


@pytest.mark.parametrize('bs',[1,3,8,17])
def test_transposed_mirror_addresses_and_two_pass_sums_are_bitwise_equal(bs):
    rng=np.random.default_rng(207);matrix=np.ascontiguousarray(np.tril(rng.normal(size=(3,bs,bs))))
    mirror=np.ascontiguousarray(matrix.swapaxes(1,2));value=rng.normal(size=(3,bs,3))
    value[-1,max(1,bs//2):]=0. # valid/padding slots, unchanged RHS and matrix.
    for block in range(3):
        for local in range(bs):
            for j in range(bs):
                assert matrix[block,local,j]==mirror.ravel()[block*bs*bs+j*bs+local]
    original_first=sequential_block_product(matrix,value)
    candidate_first=sequential_block_product(mirror,value,coalesced=True)
    original_second=sequential_block_product(matrix,original_first,transpose=True)
    candidate_second=sequential_block_product(matrix,candidate_first,coalesced=True)
    np.testing.assert_array_equal(original_first.view(np.uint64),candidate_first.view(np.uint64))
    np.testing.assert_array_equal(original_second.view(np.uint64),candidate_second.view(np.uint64))
    assert mirror.flags.c_contiguous and not np.shares_memory(matrix,mirror) if bs>1 else mirror.flags.c_contiguous


@pytest.mark.parametrize('coalesced',[False,True])
def test_actual_graph_dispatch_preserves_mask_permutation_and_payload(coalesced):
    rng=np.random.default_rng(41);count,bs=19,8;order=rng.permutation(count)
    graph=GraphPCGExecution.__new__(GraphPCGExecution);graph.coalesced_blocks=coalesced
    graph.fast_block=None  # constructor default without PCC_IB_ROOT_FAST
    graph.index=np.r_[order,np.zeros(5,dtype=int)].reshape(3,8)
    graph.inverse_order=np.argsort(order);graph.valid=(np.arange(24)<count).reshape(3,8,1)
    graph.inverse_lower=np.ascontiguousarray(np.tril(rng.normal(size=(3,8,8))))
    graph.inverse_lower[-1,3:,:]=0.;graph.inverse_lower[-1,:,3:]=0.
    graph.inverse_lower[-1,3:,3:]=np.eye(5)
    graph.inverse_lower_T=np.ascontiguousarray(graph.inverse_lower.swapaxes(1,2))
    graph.buffer={'r':rng.normal(size=(count,3)),'z':np.empty((count,3))}
    graph.selected=np.empty((3,8,3));graph.lower=np.empty_like(graph.selected);graph.unsorted=np.empty_like(graph.selected)
    graph.cp=SimpleNamespace(take=np.take,multiply=np.multiply)
    seen=[]
    def original(grid,threads,args):
        _,_,transpose,matrix,value,out=args;seen.append(('old',int(transpose),matrix))
        out[:]=sequential_block_product(matrix,value,transpose=bool(transpose))
    def candidate(grid,threads,args):
        _,_,matrix,value,out=args;seen.append(('new',None,matrix))
        out[:]=sequential_block_product(matrix,value,coalesced=True)
    graph.block_kernel=original;graph.coalesced_block_kernel=candidate
    selected=graph.buffer['r'][graph.index]*graph.valid
    expected=sequential_block_product(graph.inverse_lower,sequential_block_product(graph.inverse_lower,selected),transpose=True)
    expected=expected.reshape(-1,3)[:count][graph.inverse_order]
    graph.precondition()
    np.testing.assert_array_equal(graph.buffer['z'].view(np.uint64),expected.view(np.uint64))
    if coalesced:
        assert seen[0][2] is graph.inverse_lower_T and seen[1][2] is graph.inverse_lower
    else:
        assert [entry[:2]for entry in seen]==[('old',0),('old',1)]


@pytest.mark.parametrize('coalesced',[False,True])
def test_graph_constructor_owns_mirror_and_private_pool_on_existing_TLS_stream(coalesced,monkeypatch):
    events=[]
    class Device:
        def __init__(self,index):self.index=index
        def __enter__(self):return self
        def __exit__(self,*a):pass
    class Stream:
        def __init__(self,**kw):events.append('new_stream')
        def wait_event(self,event):events.append('wait_event')
    class Event:
        def record(self,stream):events.append('record_event')
    class Pool:pass
    cuda=SimpleNamespace(Device=Device,Stream=Stream,Event=Event,MemoryPool=Pool,get_current_stream=lambda:'caller')
    cp=SimpleNamespace(cuda=cuda,ascontiguousarray=np.ascontiguousarray,empty=np.empty,float64=np.float64,int32=np.int32,int64=np.int64,
        RawKernel=lambda source,name,**kw:SimpleNamespace(source=source,name=name),ElementwiseKernel=lambda *a:None)
    monkeypatch.setattr(ib_root_gpu_graph._POSE_STREAMS,'by_device',{},raising=False)
    class Owner:pass
    def owner(seed):
        value=Owner();value.cp=cp;value.strategy='spatial_block_pcg';value.ns_flag=1;value.device_index=0
        value.count=value.active_count=5;value.I=sparse.eye(5,format='csr');value.IT=value.I.copy()
        value.index=np.array([[0,1,2],[3,4,0]]);value.valid=np.array([1,1,1,1,1,0]).reshape(2,3,1)
        value.inverse_order=np.arange(5);value.inner_rtol=1e-12;value.tolerance=1e-9;value.max_iterations=100
        value.block_size=3;value.block_storage_bytes=2*3*3*8;value.block_mirror_bytes=value.block_storage_bytes if coalesced else 0
        value.inverse_lower=np.ascontiguousarray(np.tril(np.random.default_rng(seed).normal(size=(2,3,3))))
        value.coalesced_blocks=coalesced
        return value
    first_owner,second_owner=owner(2),owner(5)
    first=GraphPCGExecution(first_owner);second=GraphPCGExecution(second_owner)
    assert first.stream is second.stream and first.capture_pool is not second.capture_pool
    assert events.count('new_stream')==1 and events[-2:]==['record_event','wait_event']
    assert first._owner_ref() is first_owner
    if coalesced:
        assert first.inverse_lower_T is first_owner.inverse_lower_T
        assert first.inverse_lower_T.flags.c_contiguous
        np.testing.assert_array_equal(first.inverse_lower_T,first_owner.inverse_lower.swapaxes(1,2))
        assert not np.shares_memory(first.inverse_lower_T,first_owner.inverse_lower)
        assert not np.shares_memory(first.inverse_lower_T,second.inverse_lower_T)
        assert 'matrix[j*bs+local]' in first.coalesced_block_kernel.source
    else:
        assert not hasattr(first,'inverse_lower_T') and not hasattr(first_owner,'inverse_lower_T')


def test_default_cuda_kernel_body_and_thread_stream_lifecycle_stay_unchanged():
    project=Path(__file__).resolve().parents[1]
    baseline=project/'output/three_dimensional/gpu_code_optimization_20261102/baseline/pycartcaas/core3d/ib_root_gpu_graph.py'
    if not baseline.exists():pytest.skip('Optional sealed baseline unavailable in standalone source checkout')
    original=ast.parse(baseline.read_text());current=ast.parse((project/'pycartcaas/core3d/ib_root_gpu_graph.py').read_text())
    def raw_kernel(tree,name):
        return next(node.args[0].value for node in ast.walk(tree)if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Attribute)and node.func.attr=='RawKernel' and len(node.args)>1 and node.args[1].value==name)
    for name in ['block_three_rhs','csr_three_rhs']:
        assert raw_kernel(original,name)==raw_kernel(current,name)
    old_stream=next(node for node in original.body if isinstance(node,ast.FunctionDef)and node.name=='_pose_stream')
    new_stream=next(node for node in current.body if isinstance(node,ast.FunctionDef)and node.name=='_pose_stream')
    assert ast.dump(old_stream,include_attributes=False)==ast.dump(new_stream,include_attributes=False)
    old_class=next(node for node in original.body if isinstance(node,ast.ClassDef))
    new_class=next(node for node in current.body if isinstance(node,ast.ClassDef))
    for name in ['step','csr_product','initialize']:
        old=next(node for node in old_class.body if isinstance(node,ast.FunctionDef)and node.name==name)
        new=next(node for node in new_class.body if isinstance(node,ast.FunctionDef)and node.name==name)
        assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False)
    old=next(node for node in old_class.body if isinstance(node,ast.FunctionDef)and node.name=='solve')
    new=next(node for node in new_class.body if isinstance(node,ast.FunctionDef)and node.name=='solve')
    info=next(node.value for node in ast.walk(new)if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name)and target.id=='info'for target in node.targets))
    retained=[(k,v)for k,v in zip(info.keys,info.values)if k.value not in {'root_gpu_coalesced_blocks','root_gpu_block_mirror_bytes'}]
    info.keys=[k for k,v in retained];info.values=[v for k,v in retained]
    assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False)
