"""CPU-only exact principal blocks and fake-CuPy root setup; no CUDA import."""
from types import SimpleNamespace,ModuleType
import sys
import numpy as np
import pytest
from scipy import sparse
from pycartcaas.core3d.ib_root_gpu_blocks import block_layout,interpolation_csr,principal_blocks,principal_blocks_from_matrix
from pycartcaas.core3d.ib_root_gpu import RootGPUInfluenceSolve,_morton_order


def case(count=19):
    rng=np.random.default_rng(774)
    I=sparse.hstack([sparse.eye(count),sparse.csr_matrix(rng.normal(size=(count,7))*.13)],format='csr')
    normals=rng.normal(size=(count,3));normals/=np.linalg.norm(normals,axis=1)[:,None]
    return I,normals,rng.permutation(count)


def legacy_blocks(I,normals,ns,order,bs):
    gram=(I@I.T).tocsr()
    if not ns:
        coo=gram.tocoo();gram=sparse.coo_matrix((coo.data*np.einsum('ij,ij->i',normals[coo.row],normals[coo.col]),(coo.row,coo.col)),shape=coo.shape).tocsr()
    result=np.broadcast_to(np.eye(bs),((len(order)+bs-1)//bs,bs,bs)).copy()
    for b,start in enumerate(range(0,len(order),bs)):
        select=order[start:start+bs];result[b,:len(select),:len(select)]=gram[select][:,select].toarray()
    return result


@pytest.mark.parametrize('ns',[0,1])
@pytest.mark.parametrize('compact',[False,True])
def test_blocks_and_padding_equal_original_full_gram(ns,compact):
    I,normals,order=case();result=principal_blocks(I,normals,ns,order,block_size=8,compact_columns=compact)
    np.testing.assert_array_equal(result.blocks,legacy_blocks(I,normals,ns,order,8))
    assert result.blocks.dtype==np.float64 and result.blocks.flags.c_contiguous
    np.testing.assert_array_equal(result.blocks[-1,3:,3:],np.eye(5))
    np.testing.assert_array_equal(result.blocks[-1,:3,3:],np.zeros((3,5)))
    assert result.storage_bytes==3*8*8*8 and result.valid.sum()==len(order)


def test_readonly_canonical_pose_arrays_keep_identity_and_values():
    I,normal,order=case();arrays=(I.data,I.indices,I.indptr)
    for value in arrays:value.flags.writeable=False
    expected=[value.copy()for value in arrays];wrapper=interpolation_csr(I)
    assert wrapper is not I
    for old,new in zip(arrays,(wrapper.data,wrapper.indices,wrapper.indptr)):assert np.shares_memory(old,new)
    principal_blocks(I,normal,1,order,block_size=8)
    assert all(a is b for a,b in zip(arrays,(I.data,I.indices,I.indptr)))
    for original,copy in zip(arrays,expected):np.testing.assert_array_equal(original,copy);assert not original.flags.writeable


def test_large_declared_storage_rejected_before_sparse_or_dense_allocation(monkeypatch):
    I,normal,order=case()
    monkeypatch.setattr(sparse.csr_matrix,'__matmul__',lambda *a:pytest.fail('Sparse product before bounds rejection'))
    monkeypatch.setattr(np,'empty',lambda *a,**k:pytest.fail('Dense allocation before bounds rejection'))
    with pytest.raises(MemoryError,match='max_block_bytes'):principal_blocks(I,normal,1,order,block_size=8,max_block_bytes=1)
    with pytest.raises(MemoryError):block_layout(10**12,256,512*1024**2)


def test_each_product_is_local_and_empty_global_columns_are_compacted(monkeypatch):
    I,normals,order=case(25);I=sparse.hstack([I,sparse.csr_matrix((25,100000))],format='csr')
    seen=[];original=sparse.csr_matrix.__matmul__
    def bounded(left,right):
        seen.append((left.shape,right.shape));assert left.shape[0]<=8
        return original(left,right)
    monkeypatch.setattr(sparse.csr_matrix,'__matmul__',bounded)
    result=principal_blocks(I,normals,1,order,block_size=8)
    assert len(seen)==4 and max(shape[0][1]for shape in seen)<=15
    assert result.maximum_compact_columns<=15


def test_cached_matrix_slices_are_bitwise_exact_and_never_form_another_gram(monkeypatch):
    I,normals,order=case();gram=(I@I.T).tocsr();expected=legacy_blocks(I,normals,1,order,8)
    arrays=(gram.data,gram.indices,gram.indptr);copies=[array.copy()for array in arrays]
    for value in arrays:value.flags.writeable=False
    monkeypatch.setattr(sparse.csr_matrix,'__matmul__',lambda *a:pytest.fail('Cached principal slices must not multiply sparse matrices'))
    result=principal_blocks_from_matrix(gram,order,block_size=8)
    np.testing.assert_array_equal(result.blocks,expected)
    assert all(a is b for a,b in zip(arrays,(gram.data,gram.indices,gram.indptr)))
    for value,copy in zip(arrays,copies):np.testing.assert_array_equal(value,copy);assert not value.flags.writeable


def fake_cupy(monkeypatch):
    cp=ModuleType('cupy');cp.__version__='CPU_TEST_ONLY'
    for key in ['asarray','isfinite','eye','broadcast_to','matmul','sum']:setattr(cp,key,getattr(np,key))
    cp.linalg=np.linalg
    class Device:
        def __init__(self,index):self.index=index
        def __enter__(self):return self
        def __exit__(self,*a):pass
    cp.cuda=SimpleNamespace(Device=Device)
    cupyx=ModuleType('cupyx');cupyx.errstate=lambda **kwargs:np.errstate()
    scipy=ModuleType('cupyx.scipy');scipy.sparse=sparse
    for name,value in [('cupy',cp),('cupyx',cupyx),('cupyx.scipy',scipy),('cupyx.scipy.sparse',sparse)]:monkeypatch.setitem(sys.modules,name,value)
    return cp


@pytest.mark.parametrize('ns',[0,1])
def test_fake_CuPy_setup_preserves_original_preconditioner_action(ns,monkeypatch):
    fake_cupy(monkeypatch);I,normals,_=case();points=np.random.default_rng(9).normal(size=(I.shape[1],3))
    helper=RootGPUInfluenceSolve(SimpleNamespace(interpolation=I,active_coordinates=points),normals,ns,'cuda:0',small_dense_limit=0,block_size=8)
    order=_morton_order(I@points);blocks=legacy_blocks(I,normals,ns,order,8)
    residual=np.random.default_rng(4).normal(size=(I.shape[0],3 if ns else 1))
    expected=np.zeros_like(residual)
    for b,start in enumerate(range(0,len(order),8)):
        select=order[start:start+8];expected[select]=np.linalg.solve(blocks[b,:len(select),:len(select)],residual[select])
    np.testing.assert_allclose(helper._precondition(residual),expected,rtol=3e-14,atol=3e-14)
    assert helper.block_storage_bytes==blocks.nbytes


def test_fake_CuPy_reuses_existing_NS_matrix_and_reports_strategy(monkeypatch):
    fake_cupy(monkeypatch);I,normals,_=case();gram=(I@I.T).tocsr();points=np.random.default_rng(9).normal(size=(I.shape[1],3))
    original=sparse.csr_matrix.__matmul__
    def no_sparse_product(left,right):
        if sparse.issparse(right):pytest.fail('Root duplicated existing NS Gram')
        return original(left,right)
    monkeypatch.setattr(sparse.csr_matrix,'__matmul__',no_sparse_product)
    helper=RootGPUInfluenceSolve(SimpleNamespace(interpolation=I,active_coordinates=points),normals,1,'cuda:0',
        small_dense_limit=0,block_size=8,geometry_matrix=gram)
    assert helper.geometry_matrix is gram and helper.geometry_matrix_reused
    # Exercise only reporting around a stub solve, never any CUDA recurrence.
    monkeypatch.setattr(helper,'_large_solve',lambda rhs,rho:(rhs.copy(),0.,0))
    result=helper.solve(np.zeros((I.shape[0],3)),np.ones(I.shape[1]))
    assert result[1:]==(0.,0) and helper.last_info['root_gpu_geometry_matrix_reused'] is True
    assert helper.last_info['root_gpu_block_mirror_bytes']==0


def test_small_dense_accepts_but_does_not_consume_geometry_matrix(monkeypatch):
    I,normals,_=case();module=ModuleType('pycartcaas.core3d.ib_gpu_exact')
    module.TorchExactIBProjector=lambda *a,**kw:SimpleNamespace()
    monkeypatch.setitem(sys.modules,module.__name__,module)
    helper=RootGPUInfluenceSolve(SimpleNamespace(interpolation=I),normals,1,'cuda:0',geometry_matrix=(I@I.T).tocsr())
    assert helper.strategy=='small_dense' and not helper.geometry_matrix_reused


def test_Euler_explicitly_rejects_reused_normal_weighted_matrix():
    I,normals,_=case()
    with pytest.raises(ValueError,match='only for NS'):
        RootGPUInfluenceSolve(SimpleNamespace(interpolation=I),normals,0,'cuda:0',geometry_matrix=(I@I.T).tocsr())


@pytest.mark.parametrize('bad',['shape','nan','complex','dense'])
def test_invalid_cached_matrix_rejected_before_GPU_import(bad,monkeypatch):
    import builtins
    I,normals,_=case();matrix=(I@I.T).tocsr();points=np.zeros((I.shape[1],3))
    if bad=='shape':matrix=matrix[:2,:2]
    elif bad=='nan':matrix.data[0]=np.nan
    elif bad=='complex':matrix=matrix.astype(np.complex128)
    else:matrix=matrix.toarray()
    original=builtins.__import__
    def no_cuda(name,*a,**kw):
        if name.startswith(('cupy','cupyx')):pytest.fail('Invalid cached matrix reached GPU import')
        return original(name,*a,**kw)
    monkeypatch.setattr(builtins,'__import__',no_cuda)
    with pytest.raises(ValueError):RootGPUInfluenceSolve(SimpleNamespace(interpolation=I,active_coordinates=points),normals,1,'cuda:0',
        small_dense_limit=0,geometry_matrix=matrix)


def test_budget_rejects_root_constructor_before_optional_GPU_import(monkeypatch):
    import builtins
    I,normals,_=case();original=builtins.__import__
    def no_cuda(name,*a,**k):
        if name.startswith(('cupy','cupyx')):pytest.fail('GPU import before bounds rejection')
        return original(name,*a,**k)
    monkeypatch.setattr(builtins,'__import__',no_cuda)
    with pytest.raises(MemoryError):RootGPUInfluenceSolve(SimpleNamespace(interpolation=I),normals,1,'cuda:0',small_dense_limit=0,max_block_bytes=1)


def test_opt_in_mirror_is_budgeted_before_any_sparse_dense_or_GPU_work(monkeypatch):
    import builtins
    I,normals,_=case();single=3*8*8*8;original=builtins.__import__
    def no_cuda(name,*a,**k):
        if name.startswith(('cupy','cupyx')):pytest.fail('GPU import before mirror bounds rejection')
        return original(name,*a,**k)
    monkeypatch.setattr(builtins,'__import__',no_cuda)
    monkeypatch.setattr(sparse.csr_matrix,'__matmul__',lambda *a:pytest.fail('Product before mirror bounds rejection'))
    monkeypatch.setattr(np,'empty',lambda *a,**k:pytest.fail('Dense allocation before mirror bounds rejection'))
    with pytest.raises(MemoryError):RootGPUInfluenceSolve(SimpleNamespace(interpolation=I),normals,1,'cuda:0',small_dense_limit=0,
        block_size=8,max_block_bytes=single,graph_batch_size=8,coalesced_blocks=True)
    assert block_layout(19,8,2*single,mirror=True)==(8,3,single)


def test_opt_in_mirror_positive_budget_and_cached_matrix_route(monkeypatch):
    fake_cupy(monkeypatch);I,normals,_=case();gram=(I@I.T).tocsr();single=3*8*8*8
    helper=RootGPUInfluenceSolve(SimpleNamespace(interpolation=I,active_coordinates=np.zeros((I.shape[1],3))),normals,1,'cuda:0',
        small_dense_limit=0,block_size=8,max_block_bytes=2*single,graph_batch_size=8,coalesced_blocks=True,geometry_matrix=gram)
    assert helper.block_storage_bytes==helper.block_mirror_bytes==single
    assert helper.coalesced_blocks and helper.geometry_matrix_reused


@pytest.mark.parametrize('flag',[1,None,'true',np.bool_(True)])
def test_mirror_flag_is_strict_bool(flag):
    I,normals,_=case()
    with pytest.raises(ValueError,match='coalesced_blocks must be a bool'):
        RootGPUInfluenceSolve(SimpleNamespace(interpolation=I),normals,1,'cuda:0',coalesced_blocks=flag)


@pytest.mark.parametrize('ns,limit,batch',[(0,0,0),(0,0,8),(1,2048,0),(1,2048,8),(1,0,0)])
def test_mirror_rejects_unsupported_strategy_before_GPU_import(ns,limit,batch):
    I,normals,_=case()
    with pytest.raises(ValueError):RootGPUInfluenceSolve(SimpleNamespace(interpolation=I),normals,ns,'cuda:0',
        small_dense_limit=limit,graph_batch_size=batch,coalesced_blocks=True)


def test_singular_original_block_is_not_regularized(monkeypatch):
    fake_cupy(monkeypatch);I=sparse.csr_matrix(np.ones((3,4)));normals=np.tile([1.,0.,0.],(3,1))
    with pytest.raises(np.linalg.LinAlgError):RootGPUInfluenceSolve(SimpleNamespace(interpolation=I,active_coordinates=np.ones((4,3))),normals,1,'cuda:0',small_dense_limit=0,block_size=3)


@pytest.mark.parametrize('surface',['sphere','three_blade'])
@pytest.mark.parametrize('ns',[0,1])
def test_actual_tensor_delta_surface_principal_blocks_are_exact(surface,ns):
    from pycartcaas.core3d.ib import build_delta_operators,rotation_matrix
    if surface=='sphere':
        i=np.arange(151);z=1.-2.*(i+.5)/len(i);angle=i*np.pi*(3.-np.sqrt(5.))
        normals=np.column_stack([np.sqrt(1.-z*z)*np.cos(angle),np.sqrt(1.-z*z)*np.sin(angle),z])
        points=.4*normals
    else:
        radius,chord=np.meshgrid(np.linspace(.2,.7,11),np.linspace(-.1,.1,5),indexing='ij')
        panel=np.column_stack([radius.ravel(),chord.ravel(),np.zeros(radius.size)])
        pitch=rotation_matrix([1.,0.,0.],.2);points=[];normals=[]
        for angle in [0.,2*np.pi/3,4*np.pi/3]:
            rotate=rotation_matrix([0.,0.,1.],angle)@pitch
            points.append(panel@rotate.T);normals.append(np.tile([0.,0.,1.],(len(panel),1))@rotate.T)
        points=np.concatenate(points);normals=np.concatenate(normals)
    rotation=rotation_matrix([0.,0.,.24],.137);points=points@rotation.T;normals=normals@rotation.T
    axis=(np.arange(40)+.5)*.075-1.5
    ops=build_delta_operators(points,(axis,axis,axis),np.full(len(points),.01),distribution_flag=3)
    I=ops.interpolation;transpose=ops.interpolation_transpose;order=_morton_order(I@ops.active_coordinates)
    result=principal_blocks(I,normals,ns,order,block_size=32)
    assert ops.interpolation_transpose is transpose
    np.testing.assert_array_equal(result.blocks,legacy_blocks(I,normals,ns,order,32))


@pytest.mark.parametrize('kind',['nan','complex','bad_order'])
def test_invalid_inputs_are_rejected(kind):
    I,normals,order=case()
    if kind=='nan':I.data[0]=np.nan
    elif kind=='complex':I=I.astype(np.complex128);I.data[0]+=1j
    else:order[1]=order[0]
    with pytest.raises(ValueError):principal_blocks(I,normals,1,order,block_size=8)
