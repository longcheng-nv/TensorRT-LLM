from itertools import product
from random import Random
from pycartcaas.core3d.quiet_copy_certificate import pieces


def test_exact_partition_for_overlaps_physical_boundaries_and_disjoint_ghosts():
    rng=Random(712)
    def points(box):
        return set(product(*(range(a,b) for a,b in box)))
    for _ in range(350):
        owned=tuple(tuple(sorted(rng.sample(range(10),2))) for _ in range(3))
        box=tuple(tuple(sorted(rng.sample(range(10),2))) for _ in range(3))
        inside,outside=pieces(box,owned)
        expected=points(box)
        if inside is not None:
            internal=points(tuple((a+x,b+x) for (a,b),(x,_) in zip(inside,owned)))
            assert internal==expected & points(owned)
        else:
            internal=set()
            assert not expected & points(owned)
        assert len(outside)<=6
        seen=internal
        for piece in outside:
            shell=points(piece)
            assert not seen & shell
            seen=seen|shell
        assert seen==expected


def test_fused_bitmap_launch_covers_each_received_word_and_no_unpublished_cell():
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.rhs_halo import face_regions
    from pycartcaas.core3d.quiet_owned_lease import overlap
    from pycartcaas.core3d.quiet_fused_copy import schedule
    layout = BrickLayout((101, 105, 89), (3, 3, 3), 13, (), (1, 1, 1))
    owned = tuple((s.start, s.stop) for s in reversed(layout.owned_slices(6)))
    shape = tuple(b-a for a,b in layout.padded_bounds(6))
    for box in (tuple((0,n) for n in shape), ((8,29),(2,22),(17,39)), ((19,24),(7,11),(9,27))):
        inside, _ = pieces(box, owned)
        shell = []
        for axis,side in product(range(3),(-1,1)):
            for _,target in face_regions(layout,axis,side):
                region = tuple((s.start,s.stop) for s in reversed(target))
                part = overlap(box,region)
                if part is not None: shell.append(part)
        owners, blocks, segments = schedule(inside,tuple(shell))
        expected = set()
        for region in shell:
            cells = set(product(*(range(a,b) for a,b in region)))
            assert cells.isdisjoint(expected)
            expected.update(cells)
        seen = set()
        for cta in range(owners,blocks):
            start,x,y,z,width,height,n = next(s for s in reversed(segments) if s[0]<=cta)
            for i in range((cta-start)*256,min(n,(cta-start+1)*256)):
                seen.add((x+i%width,y+i//width%height,z+i//(width*height)))
        assert seen == expected
        (x0,x1),(y0,y1),(z0,z1) = inside
        words = ((x1+31)//32-x0//32)*(y1-y0)*(z1-z0)
        assert owners == (words+255)//256


def test_deferred_core_is_outside_every_outgoing_and_forwarded_message():
    from math import prod
    import numpy as np
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.quiet_skin_copy import unneeded_owner_core,received_rectangles
    from pycartcaas.core3d.rhs_halo import face_regions
    for grid in ((1,1,1),(3,1,2),(2,3,3)):
        for rank in range(prod(grid)):
            layout=BrickLayout((67,77,79),grid,rank,(),(1,1,1))
            pad=layout.padded_bounds(6)
            reliable=np.zeros(tuple(b-a for a,b in reversed(pad)),dtype=bool)
            owned=reliable[layout.owned_slices(6)]
            owned[:]=True
            core=unneeded_owner_core(layout)
            owned[tuple(slice(a,b) for a,b in reversed(core))]=False
            for axis in range(3):
                received=[]
                for side in (-1,1):
                    if layout.peer(axis,side) is not None:
                        for transmit,receive in face_regions(layout,axis,side):
                            assert reliable[transmit].all()
                            received.append(receive)
                for receive in received:reliable[receive]=True
            for region in received_rectangles(layout):
                assert reliable[tuple(slice(a,b) for a,b in reversed(region))].all()
            assert not owned[tuple(slice(a,b) for a,b in reversed(core))].any()


def test_native_single_stage_restores_owned_register_if_packet_exchange_raises():
    from types import SimpleNamespace
    import pytest
    import torch
    from pycartcaas.core3d.quiet_skin_copy import SingleOwnerLease

    class BrokenExchange:
        owned=(slice(1,5),slice(2,7),slice(3,9))
        def __init__(self):self.out=torch.full((5,7,9,11),17.,dtype=torch.float64)
        def __call__(self, q, *, _owned_transverse):
            _owned_transverse.bad=torch.tensor(0)
            self.out[(slice(None),*self.owned)].fill_(float('nan'))
            raise RuntimeError('transport stopped')

    q=torch.arange(5*4*5*6,dtype=torch.float64).reshape(5,4,5,6)
    lease=object.__new__(SingleOwnerLease)
    lease.halo=BrokenExchange();lease.q=q;lease.bad=None
    lease.quiet=SimpleNamespace(skin_restores=0)
    with pytest.raises(RuntimeError,match='transport stopped'):
        lease.exchange(q)
    assert torch.equal(lease.halo.out[(slice(None),*lease.halo.owned)],q)
    assert torch.all(lease.halo.out[:,0]==17.)
    assert lease.bad is None and lease.quiet.skin_restores==1
    lease.restore()
    assert lease.quiet.skin_restores==1


def test_selective_copy_never_skips_a_regular_read_or_send_and_is_disjoint():
    import numpy as np
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.quiet_copy_geometry import omitted,clip
    from pycartcaas.core3d.quiet_skin_copy import unneeded_owner_core
    rng=Random(71421)
    for rank in (0,1,12,26):
        layout=BrickLayout((104,107,111),(3,3,3),rank,(),(1,1,1))
        bounds=layout.bounds;shape=tuple(h-l for l,h in reversed(bounds))
        def sl(box):
            return tuple(slice(a-offset,b-offset) for (a,b),(offset,_) in zip(reversed(box),reversed(bounds)))
        for _ in range(12):
            obstacles=[]
            for j in range(5):
                obstacles.append(tuple(tuple(sorted(rng.sample(range(a-4,b+5),2))) for a,b in bounds))
            permitted=np.zeros(shape,dtype=bool)
            permitted[tuple(slice(a,b) for a,b in reversed(unneeded_owner_core(layout)))]=True
            for box in obstacles:
                inter=clip(box,bounds)
                if inter is not None:permitted[sl(inter)]=False
            seen=permitted.copy();seen[:]=False
            boxes=omitted(layout,obstacles,limit=1000)
            for box in boxes:
                assert not seen[sl(box)].any()
                seen[sl(box)]=True
            assert np.array_equal(seen,permitted)
            assert omitted(layout,obstacles)==boxes[:4]


def test_exact_scan_window_file_binds_the_partition_and_keeps_an_empty_rank_native(tmp_path):
    import json
    from hashlib import sha256
    import pytest
    from pycartcaas.core3d.brick_halo import BrickLayout
    from pycartcaas.core3d.quiet_scan_windows import load_windows

    layout = BrickLayout((48, 32, 24), (2, 1, 1), 0, (), (1, 1, 1))
    partition = tmp_path / 'partition.json'
    partition.write_text('{}')
    window = tmp_path / 'windows.json'
    record = {'bounds': layout.bounds, 'eligible': []}
    data = {'version': 1, 'shape_xyz': layout.shape_xyz, 'grid_xyz': layout.partitions,
            'partition_sha256': sha256(partition.read_bytes()).hexdigest(), 'regions': {'0,0,0': record}}

    def read():
        window.write_text(json.dumps(data))
        return load_windows(layout, partition, window)

    assert not read()
    box = ((3, 12), (1, 15), (4, 21))
    record['eligible'] = [box]
    assert read() == {box}
    record['eligible'] = [box, box]
    with pytest.raises(ValueError, match='Duplicate'):
        read()
    record['eligible'] = [((3, 25), (1, 15), (4, 21))]
    with pytest.raises(ValueError, match='contained'):
        read()
    partition.write_text('{ }')
    with pytest.raises(ValueError, match='original brick partition'):
        read()


def test_validated_owner_rejects_a_changed_stage_input_and_replaced_rk_base():
    import torch
    from types import SimpleNamespace
    from pycartcaas.core3d.quiet_skin_copy import _stamp
    from pycartcaas.core3d.quiet_validated_owner import ValidatedOwner

    q = torch.zeros(5, 1, 3, 7, dtype=torch.float64)
    base, dst = q.clone(), q.clone()
    ticket = ValidatedOwner(None, SimpleNamespace(validated_owner_uses=0), base)
    flags = torch.tensor([1], dtype=torch.int32)
    for change in ('replace', 'version', 'stage', 'base'):
        ticket.pending = (2, q, _stamp(q), flags)
        if change == 'version':
            q.add_(1.)
        incoming = q.clone() if change == 'replace' else q
        k = 1 if change == 'stage' else 2
        ticket.enter_rhs((k,), incoming, dst, base.clone() if change == 'base' else base)
        assert ticket.take(incoming, k) is None
        assert ticket.pending is None and ticket.quiet.validated_owner_uses == 0
    ticket.enter_rhs((3,), q, dst, base)
    assert ticket.expected is None
