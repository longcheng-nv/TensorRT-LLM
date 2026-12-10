"""The optional joint x/y/z kernel may reorder only independently owned rectangular views."""
import torch

from pycartcaas.core3d.joint_reference_pml import independent


def test_disjoint_pitched_boxes_accept_shared_rank_pool_and_disjoint_stages():
    pool=torch.empty(300,dtype=torch.float64)
    rollback=pool.clone()
    def row(start):
        offsets=(start,start+20)
        def views(state):
            return tuple((i,i+1,state[off:off+16]) for i,off in enumerate(offsets))
        return views(pool),views(rollback),((4,2,1),)*2
    assert independent((row(0),row(60),row(140)))
    assert independent((row(0),row(60),((),(),())))
    assert not independent((row(0),row(12),row(140)))
    assert not independent((row(0),row(0),row(140)))
    assert not independent((((),(),()),)*3)
    assert not independent(None)
    overlap=row(60)
    assert not independent((row(0),(overlap[0],overlap[0],overlap[2]),row(140)))


def test_private_reference_graph_only_admits_multi_axis_owned_pml_with_matching_operator(monkeypatch):
    from pycartcaas.core3d.rhs_graph import CartesianRHSGraph
    graph=CartesianRHSGraph(None,None)
    thickness=(182,176,248)
    cells=188*188*254
    one=((True,),(),())
    rows=((True,),(),(True,))
    assert not graph.eligible(cells,thickness,rows)
    monkeypatch.setenv('PCC_CARTESIAN_REFERENCE_GRAPH_MAX_CELLS',str(cells))
    monkeypatch.setenv('PCC_CUTE_REFERENCE_PROOF','3')
    for option in ('TILE','TILE_ACTIVE','PML','SPARSE_XY','ANCHOR','PRECHECK'):
        monkeypatch.setenv('PCC_CUTE_REFERENCE_'+option,'1')
    rows=(('pml','rollback',()),((),(),()),('pml','rollback',()))
    one=(('pml','rollback',()),((),(),()),((),(),()))
    assert graph.eligible(cells,thickness,rows)
    assert not graph.eligible(cells+1,thickness,rows)
    assert not graph.eligible(cells,thickness,one)
    assert not graph.eligible(cells,thickness,None)
    monkeypatch.setenv('PCC_CUTE_REFERENCE_PRECHECK','0')
    assert not graph.eligible(cells,thickness,rows)
    assert graph.eligible(1000,(6,20,20),None)


def test_flux_cache_preserves_signed_words_and_nested_capture_lifetimes():
    from types import SimpleNamespace
    from pycartcaas.core3d.reference_pml_flux import _CAPTURE, retain_for_graph, word_key

    assert word_key((1.0, 0.0)) != word_key((1.0, -0.0))
    rows = (1.0, -0.0, 0.3, 0.0, 2.963125)
    assert word_key(rows) == word_key(tuple(float(v) for v in rows))
    outer, inner = SimpleNamespace(), SimpleNamespace()
    with retain_for_graph(outer):
        _CAPTURE.keep.append('first')
        with retain_for_graph(inner):
            _CAPTURE.keep.append('second')
        _CAPTURE.keep.append('third')
    assert outer._pycart_reference_flux_tables == ['first', 'third']
    assert inner._pycart_reference_flux_tables == ['second']
    assert getattr(_CAPTURE, 'keep', None) is None


def test_pitched_reference_plan_and_graph_require_private_lease(monkeypatch):
    from types import SimpleNamespace
    from pycartcaas.core3d.prepare_cute import _PackedInput
    from pycartcaas.core3d.reference_strided_input import eligible_plan, rebindable

    plan=SimpleNamespace(rows=((1,2),(),(1,)))
    assert not eligible_plan(plan)
    monkeypatch.setenv('PCC_CUTE_REFERENCE_PROOF','3')
    for key in ('STRIDED_SCAN','JOINT_PML','TILE','TILE_ACTIVE','PML','SPARSE_XY','ANCHOR','PRECHECK'):
        monkeypatch.setenv('PCC_CUTE_REFERENCE_'+key,'1')
    assert eligible_plan(plan)
    assert not eligible_plan(SimpleNamespace(rows=((),(1,),())))
    monkeypatch.setenv('PCC_CUTE_REFERENCE_BOUNDARY_AXES','3')
    assert not eligible_plan(plan)
    assert eligible_plan(SimpleNamespace(rows=((1,),(1,),(1,))))
    src=torch.zeros((5,14,17,25),dtype=torch.float64)[:,:,:,2:21]
    lease=_PackedInput(src)
    assert lease.arguments is not None
    assert not rebindable(lease,lease.dense)
    monkeypatch.setenv('PCC_CARTESIAN_REFERENCE_STRIDED_GRAPH','1')
    assert rebindable(lease,lease.dense)
    assert not rebindable(lease,src)
    assert not rebindable(src,lease.dense)
    assert not rebindable(SimpleNamespace(dense=lease.dense,arguments=lease.arguments),lease.dense)


def test_capture_owned_intermediate_views_have_private_python_tags_and_thread_scope():
    from concurrent.futures import ThreadPoolExecutor
    from pycartcaas.core3d.graph_prepare_scratch import PrepareScratch, capture_scratch, private_views

    q=torch.zeros((5,11,13,17),dtype=torch.float64)
    cache=PrepareScratch(q)
    assert private_views(q) is None
    with capture_scratch(cache):
        first=private_views(q)
        assert [t.numel() for t in first]==[n*q[0].numel() for n in (5,1,6,1)]
        first[0]._pcc_previous_stage=True
        second=private_views(q)
        assert all(a is not b and a.data_ptr()==b.data_ptr() for a,b in zip(first,second))
        assert not hasattr(second[0],'_pcc_previous_stage')
        assert private_views(q[:,:,:,:-1]) is None
        with ThreadPoolExecutor(max_workers=1) as threads:
            assert threads.submit(private_views,q).result() is None
    assert private_views(q) is None


def test_positive_zero_auxiliary_preserves_native_signed_spatial_and_all_three_rk_words():
    """Signed flux zeros, subnormal coefficients, and a stale first-stage target."""
    from itertools import product
    import math
    import struct

    def bits(value):
        return struct.pack('>d', value)

    tiny = math.ulp(0.0)
    for flux, ref_flux, beta, sigma, dt, spatial in product(
        (0.0, -0.0), (0.0, -0.0), (-1.0, -tiny, -0.0, 0.0, tiny, 1.0),
        (tiny, 0.5, 1e33), (tiny, 3e-4, 1e32), (-0.0, 0.0)
    ):
        current, rollback = 0.0, float('nan')
        for stage in (1, 2, 3):
            contribution = spatial - sigma * (current + beta * (flux - ref_flux))
            assert bits(contribution) == bits(spatial)
            euler = current + dt * contribution
            if stage == 1:
                rollback = euler
            elif stage == 2:
                current = 0.75 * rollback + 0.25 * euler
            else:
                current = rollback / 3.0 + (2.0 / 3.0) * euler
            assert bits(current) == bits(0.0)
            assert bits(rollback) == bits(0.0)
