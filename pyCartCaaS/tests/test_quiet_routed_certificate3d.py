from itertools import product
from math import prod
import numpy as np
from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.rhs_halo import face_regions
from pycartcaas.core3d.quiet_routed_certificate import first_gap


def test_native_face_publication_equals_composed_sixth_order_stencil_for_each_physical_side():
    # A single derivative or axial dissipation reaches six cells. A D6 gradient
    # feeding a D6 divergence reaches at most three cells along each of two axes.
    offsets={(i if a==0 else 0,i if a==1 else 0,i if a==2 else 0) for a in range(3) for i in range(-6,7)}
    for a,b in ((0,1),(0,2),(1,2)):
        for i,j in product(range(-3,4),repeat=2):
            point=[0,0,0];point[a]=i;point[b]=j;offsets.add(tuple(point))
    for dims,grid in [((32,37,41),(2,2,2)),((52,44,35),(3,2,2)),((45,30,56),(3,1,3)),((23,29,31),(1,1,1))]:
        for r in range(prod(grid)):
            layout=BrickLayout(dims,grid,r,(),(1,1,1))
            padded=layout.padded_bounds(6)
            shape=tuple(b-a for a,b in reversed(padded))
            covered=np.zeros(shape,dtype=bool);supported=covered.copy()
            owned=layout.owned_slices(6);covered[owned]=True
            for axis,side in product(range(3),(-1,1)):
                if layout.peer(axis,side) is not None:
                    for _,rx in face_regions(layout,axis,side):covered[rx]=True
            for shift in offsets:
                moved=tuple(slice(max(0,s.start+d),min(n,s.stop+d)) for s,d,n in zip(owned,reversed(shift),shape))
                supported[moved]=True
            assert np.array_equal(supported,covered)
            origin=tuple(a-c for (a,_),(c,_) in zip(padded,layout.bounds))
            count,pt=first_gap(origin,tuple(reversed(shape)),tuple(b-a for a,b in layout.bounds))
            assert count==int((~covered).sum())
            if count:assert tuple(reversed(np.argwhere(~covered)[0]))==pt


def test_batched_final_evidence_is_per_view_and_invalidated(monkeypatch):
    from types import SimpleNamespace
    import torch
    from pycartcaas.core3d.quiet_routed_certificate import RoutedVerdicts
    quiet = SimpleNamespace(scannable=lambda view: True, eligible=lambda view: False, routed_witness=None,
                            bad=None, phase_groups=0, phase_views=0, phase_counts={}, phase_fallback=0,
                            phase_used=0, attempts=0, hits=0, routed_checks=0, routed_hits=0)
    field = torch.zeros((5, 2, 4, 9), dtype=torch.float64)
    left, right = field[:, :, :, :5], field[:, :, :, 5:]
    one, two = object(), object()
    stage = (1, None, None, .125)
    layout = SimpleNamespace(bounds=((0,9),(0,4),(0,2)))
    verdict = RoutedVerdicts(quiet,stage,field,layout,{one:(left,(0,0,0)),two:(right,(5,0,0))})
    scans = []

    def scan(ev, view, origin, dst):
        scans.append(ev)
        dst.fill_(int(bool(view.count_nonzero())))

    monkeypatch.setattr(verdict, "_flag", scan)
    assert verdict.prefetch([(one,left)], field._version) is None
    assert verdict.prefetch([(one,right),(two,left)], field._version) is None
    assert scans == []
    assert verdict.prefetch([(one,left),(two,right)], field._version) is verdict
    assert scans == [one,two] and quiet.phase_groups == 1
    assert verdict.eligible(quiet,stage,field,one,left)
    assert quiet.phase_used == 1
    left[0,0,0,0] = 1.
    right[0,0,0,0] = 3.
    assert not verdict.eligible(quiet,stage,field,two,right)
    assert not verdict.eligible(quiet,stage,field,one,left)
    assert scans == [one,two,two,one] and quiet.phase_fallback == 2


def test_cached_receive_spans_reinspect_replaced_targets():
    import torch
    from types import SimpleNamespace
    from pycartcaas.core3d.rhs_halo import RhsHaloExchange, _Face
    from pycartcaas.core3d.quiet_routed_certificate import _native_receives

    layout = BrickLayout((67, 72, 79), (3, 3, 3), 13, (), (1, 1, 1))
    shape = (5, *(h-l for l,h in reversed(layout.padded_bounds(6))))
    field = torch.empty(shape, dtype=torch.float64)
    halo = object.__new__(RhsHaloExchange)
    halo.layout, halo.out, halo.shape, halo._out_begin = layout, field, field.shape, field.data_ptr()
    halo.sweeps = []
    for axis in range(3):
        faces = {}
        for side in (-1, 1):
            face = object.__new__(_Face)
            face.pieces = [(None, field[(slice(None),*rx)], None, None) for _,rx in face_regions(layout,axis,side)]
            faces[side] = face
        halo.sweeps.append((faces,None))
    solver = SimpleNamespace(layout=layout, _quiet_transverse_rhs=SimpleNamespace(cached_receive_geometry=True))
    assert _native_receives(solver, halo, field)
    assert _native_receives(solver, halo, field)
    face = halo.sweeps[2][0][1]
    original = face.pieces[-1]
    v = original[1]
    for substitute in (v.clone(), v[..., :1], v.as_strided(v.shape, (*v.stride()[:-1], 0))):
        face.pieces[-1] = (None, substitute, None, None)
        assert not _native_receives(solver, halo, field)
    face.pieces[-1] = original
    assert _native_receives(solver, halo, field)
    removed = halo.sweeps[0][0].pop(-1)
    assert not _native_receives(solver, halo, field)
    halo.sweeps[0][0][-1] = removed
    assert _native_receives(solver, halo, field)


def test_cached_geometry_rechecks_native_send_pointers_and_transport_methods(monkeypatch):
    import torch
    from types import SimpleNamespace
    from pycartcaas.core3d.rhs_halo import _Face
    from pycartcaas.core3d.quiet_skin_copy import _native_sends, received_rectangles
    from pycartcaas.core3d.quiet_selective_copy import _describe, _cached_description

    monkeypatch.setenv("PCC_BRICK_GEOMETRY_CACHE", "1")
    layout = BrickLayout((67, 72, 79), (3, 3, 3), 13, (), (1, 1, 1))
    shape = (5, *(hi - lo for lo, hi in reversed(layout.padded_bounds(6))))
    field = torch.empty(shape, dtype=torch.float64)
    sweeps = []
    for axis in range(3):
        faces = {}
        for side in (-1, 1):
            face = object.__new__(_Face)
            face.pieces = [(field[(slice(None), *src)], field[(slice(None), *dst)], None, None)
                           for src, dst in face_regions(layout, axis, side)]
            faces[side] = face
        sweeps.append((faces, None, None))
    halo = SimpleNamespace(layout=layout, out=field, sweeps=sweeps)
    expected = received_rectangles(layout)
    assert received_rectangles(layout, cached=True) == expected
    assert _native_sends(halo, cached=True) and _native_sends(halo)
    face = sweeps[2][0][-1]
    src, *rest = face.pieces[-1]
    for foreign in (src.clone(), src[..., :1], src.as_strided(src.shape, (*src.stride()[:-1], 0))):
        face.pieces[-1] = (foreign, *rest)
        assert not _native_sends(halo, cached=True)
    face.pieces[-1] = (src, *rest)
    face.pack = lambda: None
    assert not _native_sends(halo, cached=True)
    del face.pack
    assert _native_sends(halo, cached=True)
    halo.sweeps = sweeps[:2]
    assert not _native_sends(halo, cached=True)
    bound = layout.bounds
    half = tuple((lo,(lo + hi)//2) for lo,hi in bound)
    for regular, chosen in [((), (bound,)), ((half,), (bound,)), ((bound,), (half,))]:
        args = (layout, regular, chosen, expected)
        after = _cached_description(*args)
        assert after == _describe(*args)
        assert after is _cached_description(*args)


def test_historical_failure_is_rechecked_and_recovers_on_the_current_field(monkeypatch):
    import torch
    import pytest
    from types import SimpleNamespace
    pytest.importorskip("triton")
    from pycartcaas.core3d import quiet_routed_triton, quiet_witness_triton
    from pycartcaas.core3d.quiet_negative_witness import check

    class Kernel:
        def __init__(self, op):
            self.op = op

        def __getitem__(self, grid):
            return self.op

    # The host cache contains only a checked coordinate. These small CPU
    # kernels emulate the device result to exercise lease transitions in CI.
    def record(view, flag, *args, **kwargs):
        assert kwargs["RECORD"] and kwargs["RECTANGULAR"]
        bad = torch.nonzero(view[1].reshape(-1) != 0).flatten()
        flag.fill_(0 if bad.numel() == 0 else int(bad[-1]) + 1)

    def check_site(view, flag, offset, pitch, *args, **kwargs):
        assert view.is_contiguous()
        flag.fill_(int(view[1].flatten()[offset] != 0))

    monkeypatch.setattr(quiet_routed_triton, "certify_published", Kernel(record))
    monkeypatch.setattr(quiet_witness_triton, "check_site", Kernel(check_site))
    q = torch.zeros((5, 3, 4, 5), dtype=torch.float64)
    quiet = SimpleNamespace(negative_witnesses={}, bad=None, exact_words=True, ref_bits=(0, 0, 0),
                            witness_rejected=0, witness_recovered=0, witness_full_scans=0)
    evaluate = object()
    def verdict(t):
        return check(quiet, evaluate, t, (0, 0, 0), (5, 4, 3), rectangular=True)

    q[1, -1, -2, 0] = 7
    assert not verdict(q)
    assert not verdict(q)
    assert (quiet.witness_full_scans, quiet.witness_rejected) == (1, 1)
    q2 = torch.zeros_like(q)
    q2[1, 0, 0, 0] = 1
    assert not verdict(q2)
    assert quiet.witness_recovered == 1
    assert quiet.negative_witnesses[evaluate][1] == (0, 0, 0)
    q2.zero_()
    assert verdict(q2)
    assert quiet.negative_witnesses == {}
    assert (quiet.witness_full_scans, quiet.witness_recovered) == (3, 2)
