"""Validate physical/periodic transport and dependent FP64 operators separately."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import BrickExchange, BrickLayout
from pycartcaas.core3d.rhs_halo import RhsHaloExchange


def _classes(owned, shape):
    distance = []
    for j, (s, n) in enumerate(zip(owned, shape)):
        dims = [1] * 3
        dims[j] = n
        pos = torch.arange(n).reshape(dims)
        distance.append(torch.maximum(s.start - pos, pos - s.stop + 1).clamp_min(0))
    crossed = sum((d > 0).int() for d in distance)
    depth = torch.maximum(torch.maximum(distance[0], distance[1]), distance[2])
    return (
        (crossed == 0) | ((crossed == 1) & (depth <= 3)),
        (crossed == 1) & (depth > 3) & (depth <= 6),
        (crossed == 2) & (depth <= 3),
    )


def _worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=90),
    )
    try:
        shape = (23, 27, 31)
        full = torch.rand(
            (5, *reversed(shape)),
            generator=torch.Generator().manual_seed(10023),
            dtype=torch.float64,
        )
        full[0] += 0.9
        full[4] += 2.5
        # Valid positive pressure and temperature even though E/rho overflows.
        # Every physical plane includes adversarial states for variable rescaling.
        full[0, ::3, ::3, ::3] = 0.25
        full[1:4, ::3, ::3, ::3] = 0.0
        full[4, ::3, ::3, ::3] = 0.375 * torch.finfo(torch.float64).max
        for periodic in [(), ("x", "y", "z")]:
            layout = BrickLayout(shape, (2, 2, 2), rank, periodic, (2, 1, 1))
            q = full[
                (slice(None), *(slice(a, b) for a, b in reversed(layout.bounds)))
            ].contiguous()
            baseline = BrickExchange(layout, q, 6)
            op = RhsHaloExchange(layout, q)
            assert op.sent_bytes < baseline.sent_bytes
            for v in (q, q * 1.25):
                ref = baseline(v)
                out = op(v)
                near, outer, edge = _classes(op.owned, out.shape[1:])
                kept = near | outer | edge
                assert torch.equal(
                    out[:, kept].view(torch.int64), ref[:, kept].view(torch.int64)
                )
                assert torch.isfinite(out).all() and (out[0] > 0).all()
    finally:
        dist.destroy_process_group()


def test_eight_rank_all_sweeps_periodic_and_exterior(tmp_path):
    mp.start_processes(
        _worker, args=(str(tmp_path / "rendezvous"),), nprocs=8, start_method="fork"
    )


class _CpuPredictiveFace:
    """A stateful, variable-size protocol oracle for the Gloo schedule test."""

    def __init__(self, send, receive):
        self.src = send.view(torch.uint8)
        self.dst = receive.view(torch.uint8)
        self.rx = torch.empty_like(self.dst)
        self.tx_history = torch.zeros_like(self.src)
        self.rx_history = torch.zeros_like(self.dst)

    def measure(self):
        import zlib

        encoded = zlib.compress((self.src ^ self.tx_history).numpy().tobytes(), level=1)
        self.compressed = torch.frombuffer(bytearray(encoded), dtype=torch.uint8)
        n = len(self.compressed)
        self.count.fill_(n if n < len(self.src) else -len(self.src))

    def pack(self, size):
        self.tx_history.copy_(self.src)
        return self.src if size < 0 else self.compressed

    def receive(self, size):
        return self.dst if size < 0 else self.rx[:size]

    def unpack(self, size):
        import zlib

        if size > 0:
            bytewords = bytearray(zlib.decompress(self.rx[:size].numpy().tobytes()))
            self.dst.copy_(torch.frombuffer(bytewords, dtype=torch.uint8) ^ self.rx_history)
        self.rx_history.copy_(self.dst)


def _pipeline_worker(rank, path):
    import os
    from itertools import product
    from unittest.mock import patch
    from pycartcaas.core3d.cartesian import _local_slices, _tile_ready_stage

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank,
                            world_size=8, timeout=timedelta(seconds=90))
    try:
        periodic_xyz = ("x", "y", "z")
        cases = [
            ((2,2,2), (1,2,2), (), None),
            ((2,2,2), (1,2,2), periodic_xyz, None),
            ((2,4,1), (1,2,1), periodic_xyz, None),  # mixed Y locality and X sizes
            ((4,2,1), (2,2,1), (), None),           # mixed X locality
            ((2,2,2), (1,1,2), (), None),           # remote Y, local Z
            ((2,2,2), (1,2,2), periodic_xyz, (4,1,6,3,0,5,2,7)),
            ((2,2,2), (1,2,2), periodic_xyz, (0,1,2,4,3,5,6,7)),
        ]
        for partitions, block, periodic, mapping in cases:
            layout = BrickLayout((39,33,34), partitions, rank, periodic, block, brick_rank_map=mapping)
            gen = torch.Generator().manual_seed(12470+rank)
            q = torch.randn(layout.owned_shape, dtype=torch.float64, generator=gen)
            q.view(torch.int64)[0, 0, 0, ::2] = 0x7ff8123400000001
            q.view(torch.int64)[1, 1, 1, ::3] = -(2**63)
            for codec in (False, "byteplane"):
                with patch("pycartcaas.core3d.halo_codec.LosslessFace", _CpuPredictiveFace):
                    with patch.dict(os.environ, PCC_RHS_PIPELINE_FACES="0"):
                        ref = RhsHaloExchange(layout, q, compress_inter_node=codec)
                    with patch.dict(os.environ, PCC_RHS_PIPELINE_FACES="1"):
                        piped = RhsHaloExchange(layout, q, compress_inter_node=codec)
                    with patch.dict(os.environ, PCC_RHS_PIPELINE_FACES="staged-tiles"):
                        local = RhsHaloExchange(layout, q, compress_inter_node=codec)
                assert ref._face_pipeline is None and piped._face_pipeline is not None
                assert local._face_pipeline is not None
                # Include every promised face and edge, including when both
                # face owners are local but an irregular diagonal owner is not.
                padded = layout.padded_bounds(6)
                ready_boxes = [[], [], [], []]
                for signs in product((-1,0,1),repeat=3):
                    extent=[]
                    for s, (a,b), (lo,hi) in zip(signs,padded,layout.bounds):
                        extent.append({-1:(a,lo),0:(lo,hi),1:(hi,b)}[s])
                    if all(a<b for a,b in extent):
                        phase = _tile_ready_stage(layout,extent)
                        ready_boxes[phase].append(_local_slices(extent,padded))
                # First and second full copy exercise incompressible and
                # predictable state. Arbitrary later patches may retain old data.
                src = (slice(None),slice(2,5),slice(0,4),slice(1,7))
                dst = (slice(None), *(slice(o.start+s.start,o.start+s.stop)
                                       for s,o in zip(src[1:],ref.owned)))
                for val, patches in [(q,None),(q,None),(-q,[(src,dst)])]:
                    a = ref(val, owned_patches=patches)
                    b = piped(val, owned_patches=patches)
                    assert torch.equal(a.view(torch.int64), b.view(torch.int64))
                    if local._face_pipeline is not None:
                        seen = []
                        def validate_phase(phase):
                            seen.append(phase)
                            for box in ready_boxes[phase]:
                                assert torch.equal(local.out[box].view(torch.int64),a[box].view(torch.int64))
                        c = local(val,owned_patches=patches,stage_ready=validate_phase)
                        assert seen == [0,1,2]
                        assert torch.equal(c.view(torch.int64),a.view(torch.int64))
                        assert (local.wire_bytes,local.raw_network_bytes) == (ref.wire_bytes,ref.raw_network_bytes)
                    assert (ref.sent_bytes,ref.wire_bytes,ref.raw_network_bytes) == (
                        piped.sent_bytes,piped.wire_bytes,piped.raw_network_bytes)
                    for alternative in (piped,local) if local._face_pipeline is not None else (piped,):
                        for (faces,_,_), (other,_,_) in zip(ref.sweeps,alternative.sweeps):
                            for side, f in faces.items():
                                g = other[side]
                                for buf in ("send","recv"):
                                    assert torch.equal(getattr(f,buf).view(torch.int64),getattr(g,buf).view(torch.int64))
                                if f.codec is not None:
                                    assert torch.equal(f.codec.tx_history,g.codec.tx_history)
                                    assert torch.equal(f.codec.rx_history,g.codec.rx_history)
                assert piped._face_pipeline.calls == 3
                if local._face_pipeline is not None:
                    assert local._face_pipeline.ready_calls == 3
    finally:
        dist.destroy_process_group()


def test_pipelined_faces_eight_rank_words_history_and_counts(tmp_path):
    mp.start_processes(_pipeline_worker, args=(str(tmp_path/"pipeline"),), nprocs=8,
                       start_method="fork")


@pytest.mark.parametrize("rank,periodic", [(0, ()), (7, ()), (3, ("x", "y", "z"))])
def test_direct_x_packet_matches_staged_words(rank, periodic):
    from pycartcaas.core3d.rhs_halo import _Face

    layout = BrickLayout((25, 27, 31), (2, 2, 2), rank, periodic, (1, 2, 2))
    fields, nz, ny, nx = layout.owned_shape
    bits = torch.randint(
        -(2**63), 2**63 - 1, (fields, nz, ny, 2 * nx + 1),
        generator=torch.Generator().manual_seed(532), dtype=torch.int64,
    )
    # Non-contiguous source starting one word into storage, including signed
    # zero and NaN payloads to test the transfer as words.
    bits[..., 1] = -(2**63)
    bits[..., 3] = 0x7ff8000000001234
    owned = bits[..., 1::2].view(torch.float64)
    padded = owned.new_zeros((5, *(b - a for a, b in reversed(layout.padded_bounds(6)))))
    padded[(slice(None), *layout.owned_slices(6))].copy_(owned)
    for side in (-1, 1):
        if layout.peer(0, side) is None:
            continue
        face = _Face(layout, 0, side, padded, None, False, None)
        face.pack()
        before = face.send.view(torch.int64).clone()
        face.send.zero_()
        face.pack_owned_x(owned, side)
        assert torch.equal(face.send.view(torch.int64), before)


@pytest.mark.parametrize("rank,periodic", [(0, ()), (7, ()), (3, ("x", "y", "z"))])
def test_direct_x_eligibility_and_mutated_plan(rank, periodic, monkeypatch):
    from pycartcaas.core3d import rhs_halo
    from pycartcaas.core3d.cartesian import _local_slices, _split_shell

    layout = BrickLayout((81, 83, 85), (2, 2, 2), rank, periodic, (1, 2, 2))
    q = torch.empty(layout.owned_shape, dtype=torch.float64)
    halo = rhs_halo.RhsHaloExchange(layout, q)
    patches = [
        (_local_slices(r, layout.bounds), _local_slices(r, layout.padded_bounds(6)))
        for r in _split_shell(layout, 12)[1:]
    ]
    assert halo._can_pack_owned(q, patches)
    # The stable plan reuses its proof across calls.
    with monkeypatch.context() as m:
        def unexpected(*args):
            pytest.fail("Repeated geometry validation for the unchanged solver plan")
        m.setattr(rhs_halo, "_covers_x_faces", unexpected)
        assert halo._can_pack_owned(q, patches)
    assert not halo._can_pack_owned(halo.out[(slice(None), *halo.owned)], patches)
    # Separate PyTorch storage objects can wrap overlapping external memory.
    offset_alias = torch.frombuffer(
        halo.out.numpy(), dtype=q.dtype, count=q.numel(), offset=q.element_size()
    ).view_as(q)
    assert offset_alias.untyped_storage().data_ptr() != halo.out.untyped_storage().data_ptr()
    assert not halo._can_pack_owned(offset_alias, patches)
    assert not halo._can_pack_owned(q, [])
    assert not halo._can_pack_owned(q, iter(patches))
    assert not halo._can_pack_owned(q, [(list(patches[0][0]), patches[0][1])])
    partial = patches.copy()
    partial.pop(0)
    assert not halo._can_pack_owned(q, partial)
    # The same list identity with a changed destination must lose eligibility.
    src, dst = patches[-1]
    z = dst[1]
    patches[-1] = (src, (dst[0], slice(z.start + 1, z.stop + 1), *dst[2:]))
    assert not halo._can_pack_owned(q, patches)
    patches[-1] = (src, dst)
    assert halo._can_pack_owned(q, patches)


@pytest.mark.parametrize(
    "compiled",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA CuTe RHS"
            ),
        ),
    ],
)
def test_rhs_support_in_wale_ns_and_pml(compiled, monkeypatch):
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.solver import Solver3D
    from pycartcaas.core3d.sgs import effective_diffusivity

    cfg = CaseConfig3D.with_mesh(
        dict(
            kind="thesis_quartic",
            h=0.125,
            q0=1.04,
            **{a: dict(block=[-0.75, 0.75], physical=[-1.5, 1.5]) for a in "xyz"},
        ),
        10,
        backend="torch",
        device="cuda" if compiled else "cpu",
        compile_rhs=compiled,
        fused_energy_kernels=compiled,
        energy_kernel_backend="cute_dsl" if compiled else "triton",
        ns_flag=1,
        viscous_scheme="energy_stable",
        les_model="wale",
        reynolds=10000,
        reference_velocity=0.2,
        freestream_velocity=(0.0, 0.0, 0.2),
        persistent_rk_buffers=True,
        streamed_energy_rhs=True,
        low_memory_rk=True,
        compact_pml_aux=True,
    )
    directions = set()
    if compiled:
        from pycartcaas.core3d import energy_cute

        fused = energy_cute.fused_energy_direction

        def record_direction(q, common, config, axis, **kwargs):
            directions.add(axis)
            return fused(q, common, config, axis, **kwargs)

        monkeypatch.setattr(energy_cute, "fused_energy_direction", record_direction)

    sol = Solver3D.initialize(cfg)
    q, aux = sol.state.q, sol.state.pml_aux
    rng = torch.Generator(device=q.device).manual_seed(8133)
    q.add_(
        0.23
        * (torch.rand(q.shape, generator=rng, dtype=q.dtype, device=q.device) - 0.5)
    )
    aux.data.copy_(
        0.003
        * (
            torch.rand(aux.data.shape, generator=rng, dtype=q.dtype, device=q.device)
            - 0.5
        )
    )

    def evaluate(q):
        dq, da = sol._rhs_coupled(q, aux)
        return (dq, *(da.dense_direction(j) for j in range(3)))

    base = evaluate(q)
    for limits in [[(6, n - 6) for n in q.shape[1:]], [(14, 25), (10, 30), (7, 21)]]:
        owned = tuple(slice(a, b) for a, b in limits)
        near, outer, edge = _classes(owned, q.shape[1:])
        modified = torch.zeros_like(q)
        modified[0] = 1
        modified[4] = 1
        kept = near | outer | edge
        modified[:, kept] = q[:, kept]
        for ref, new in zip(base, evaluate(modified)):
            index = (slice(None), *owned)
            assert torch.equal(
                new[index].contiguous().view(torch.int64),
                ref[index].contiguous().view(torch.int64),
            )
        assert torch.equal(
            effective_diffusivity(modified, cfg)[owned],
            effective_diffusivity(q, cfg)[owned],
        )
        modified[1, near & ~_owned_mask(owned, q.shape[1:])] += 0.125
        assert (
            evaluate(modified)[0][(slice(None), *owned)]
            - base[0][(slice(None), *owned)]
        ).abs().max() > 1e-5
    if compiled:
        assert directions == {0, 1, 2}


def _owned_mask(owned, shape):
    a = torch.zeros(shape, dtype=torch.bool)
    a[owned] = True
    return a


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA face packing")
def test_fused_pack_unpack_matches_cpu_boxes_on_all_axes():
    from pycartcaas.core3d.rhs_halo import _Face

    layout = BrickLayout((23, 27, 31), (2, 2, 2), 0, ("x", "y", "z"), (2, 1, 1))
    shape = (5, *(b - a for a, b in reversed(layout.padded_bounds(6))))
    rng = torch.Generator().manual_seed(5631)
    start = torch.rand(shape, generator=rng, dtype=torch.float64)
    start[0] += 0.6
    for axis in range(3):
        for side in (-1, 1):
            host = start.clone()
            device = start.cuda()
            a = _Face(layout, axis, side, host, None, False, None)
            b = _Face(layout, axis, side, device, None, False, None)
            a.pack()
            b.pack()
            assert torch.equal(a.send, b.send.cpu())
            a.recv.copy_(a.send)
            b.recv.copy_(b.send)
            a.unpack()
            b.unpack()
            assert torch.equal(host.view(torch.int64), device.cpu().view(torch.int64))


class _CpuChunkCountCodec(_CpuPredictiveFace):
    chunk = 4096

    def __init__(self, send, receive, algorithm, workspace):
        super().__init__(send, receive)
        self.chunks = (len(self.src) + self.chunk-1)//self.chunk


class _CpuSplitControl:
    """Exercise independently signed P2P subframes for repeated periodic peers."""
    def __init__(self, codec, owned):
        self.c = codec
        self.iteration = 0
        self.early_rx = torch.empty(16, dtype=torch.uint8)

    def measure_head(self):
        self.iteration += 1
        self.head_count.fill_(16 if (dist.get_rank()+self.iteration)%3 else -1)

    def send_head(self, size):
        return self.c.src[:16] if size > 0 else None

    def receive_head(self, size):
        self.expect_early = size > 0
        return self.early_rx if self.expect_early else None

    def measure_tail(self):
        self.c.measure()

    def send_tail(self, size, head):
        wire = self.c.pack(size)
        return (wire[:3],wire[3:]) if head>0 and size>0 else (None,wire)

    def receive_tail(self, size, head):
        wire = self.c.receive(size)
        return (wire[:3],wire[3:]) if head>0 and size>0 else (None,wire)


def _split_chunks_worker(rank, path, mode):
    import os
    from unittest.mock import patch

    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method="file://"+path,rank=rank,world_size=8,
                            timeout=timedelta(seconds=60))
    try:
        # Each sign of a periodic axis has the same rank peer. Irregular
        # placement produces a mixture of same-node and network faces.
        for block,mapping in (((1,2,2),None), ((1,2,2),(0,4,5,6,7,1,2,3)),
                              ((1,1,1),None)):
            layout = BrickLayout((41,37,39),(2,2,2),rank,("x","y","z"),block,
                                 brick_rank_map=mapping)
            gen = torch.Generator().manual_seed(3047+rank)
            q = torch.randint(-(2**63),2**63-1,layout.owned_shape,dtype=torch.int64,
                              generator=gen).view(torch.float64)
            with patch("pycartcaas.core3d.halo_nvcomp.PredictiveFace", _CpuChunkCountCodec), \
                 patch("pycartcaas.core3d.rhs_chunk_frame.RhsChunkFrame",_CpuSplitControl):
                with patch.dict(os.environ,PCC_RHS_PIPELINE_FACES="0"):
                    reference = RhsHaloExchange(layout,q,compress_inter_node="predictive-bitcomp")
                with patch.dict(os.environ,PCC_RHS_PIPELINE_FACES=mode):
                    actual = RhsHaloExchange(layout,q,compress_inter_node="predictive-bitcomp")
            for state in (q, q, torch.ones_like(q)):
                expected = reference(state)
                seen = []
                result = actual(state,stage_ready=seen.append)
                assert seen == [0,1,2]
                assert torch.equal(result.view(torch.int64),expected.view(torch.int64))
                assert actual.raw_network_bytes == reference.raw_network_bytes
                # Every mock encoded and raw fallback packet retains both
                # directional states and the original signed-byte ledger.
                assert actual._face_pipeline.original_encoded_bytes == reference.wire_bytes
                for (f0,_,_), (f1,_,_) in zip(reference.sweeps,actual.sweeps):
                    for side,candidate in f1.items():
                        c = candidate.codec
                        if c is not None:
                            ref = f0[side].codec
                            assert torch.equal(c.tx_history,ref.tx_history)
                            assert torch.equal(c.rx_history,ref.rx_history)
                for parts in actual._face_pipeline.parts[1:]:
                    for frame,_,_ in parts.values():
                        if frame.expect_early:
                            assert torch.equal(frame.early_rx,frame.c.dst[:16])
            count = torch.tensor(actual._face_pipeline.early_frames)
            dist.all_reduce(count)
            if mapping is not None or block == (1,1,1):
                assert count.item() > 0
            if mode == "staged-chunks-dual":
                dual = actual._face_pipeline
                assert dual.dual_rounds == (0 if block == (1,1,1) else 3)
                dual.close()
                dual.close()
                assert dual.local_group is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["staged-chunks", "staged-chunks-dual"])
def test_early_chunks_periodic_mixed_raw_and_compressed(tmp_path,mode):
    mp.start_processes(_split_chunks_worker,args=(str(tmp_path/"split-ctrl"),mode),
                       nprocs=8,start_method="fork")


def test_shared_axis_verdict_commits_only_after_all_faces_pass():
    from types import SimpleNamespace

    state = torch.tensor([1,0],dtype=torch.int64)
    phases = []
    def face(i):
        return SimpleNamespace(codec=SimpleNamespace(
            prepare_unpack=lambda size:phases.append(("prepare",i,size)),
            commit_unpack=lambda size:phases.append(("commit",i,size))))
    halo = SimpleNamespace(sweeps=[(None,[(-1,face(0)),(1,face(1))],None)],_decode_health=[state])
    with pytest.raises(ValueError,match="received RHS face"):
        RhsHaloExchange._restore_encoded(halo,0,[13,-512])
    assert phases==[("prepare",0,13),("prepare",1,-512)]
    phases.clear()
    state[1]=1
    RhsHaloExchange._restore_encoded(halo,0,[13,-512])
    assert phases==[("prepare",0,13),("prepare",1,-512),("commit",0,13),("commit",1,-512)]


class _CpuSectionCodec(_CpuPredictiveFace):
    def __init__(self, send, recv, workspace):
        super().__init__(send, recv)

    def share_verdict(self, verdict):
        self.verdict = verdict

    def prepare_unpack(self, size):
        self.verdict.fill_(1)

    def commit_unpack(self, size):
        self.unpack(size)


class _CpuQuietSection(_CpuSectionCodec):
    def measure(self):
        super().measure()
        if torch.equal(self.src,self.tx_history):self.count.fill_(0)

    def pack(self,size):
        return super().pack(size) if size else self.src[:0]

    def receive(self,size):
        return self.rx[:0] if not size else super().receive(size)

    def commit_unpack(self,size):
        if size:super().commit_unpack(size)
        else:self.dst.copy_(self.rx_history)


def _primary_edges_worker(rank, path, schedule):
    from itertools import product
    import os
    from unittest.mock import patch
    from pycartcaas.core3d.cartesian import _local_slices, _tile_ready_stage

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://"+path,rank=rank,world_size=8,
                            timeout=timedelta(seconds=60))
    try:
        actual_hosts=schedule.startswith("hosts-")
        schedule=schedule.removeprefix("hosts-")
        static_counts=schedule.startswith("static-")
        schedule=schedule.removeprefix("static-")
        owned_wan=schedule.startswith("ownedwan-")
        schedule=schedule.removeprefix("ownedwan-")
        coarse=schedule.startswith("coarse-")
        schedule=schedule.removeprefix("coarse-")
        prefix = next((name for name in ("previous","phase") if schedule.startswith(name+"-")),None)
        if prefix:schedule=schedule.removeprefix(prefix+"-")
        adaptive = schedule.startswith("adaptive-")
        schedule = schedule.removeprefix("adaptive-")
        gateway_changes=0
        overlap = schedule.startswith("overlap-")
        schedule = schedule.removeprefix("overlap-")
        quiet = schedule.startswith("quiet-")
        routed = schedule.removeprefix("quiet-")
        bundled = routed.startswith("bundled-")
        route = routed.removeprefix("bundled-")
        cases = [((2,2,2), (1,2,2), (), None),
                 ((2,2,2), (1,2,2), ("x","y","z"), (0,4,5,6,7,1,2,3)),
                 ((2,2,2), (2,1,1), ("x","y","z"), (0,4,1,7,5,3,2,6)),
                 ((2,2,2), (1,1,1), ("x","y","z"), None),
                 ((2,4,1), (1,2,1), ("y",), None)]
        for case_index,(grid,block,periodic,mapping) in enumerate(cases):
            labels=(0,1,0,2,1,0,1,0) if case_index%2==0 else (0,0,0,0,1,1,2,2)
            if actual_hosts:block=(1,1,1)
            if coarse:
                block=(1,2,1)
                labels=(0,0,1,1,0,0,2,2) if case_index%2==0 else (0,0,0,0,1,1,2,2)
            layout = BrickLayout((41,37,39),grid,rank,periodic,block,brick_rank_map=mapping)
            gen = torch.Generator().manual_seed(6871+rank)
            q = torch.randint(-(2**63),2**63-1,layout.owned_shape,dtype=torch.int64,
                              generator=gen).view(torch.float64)
            if adaptive and rank in (1,3,6):q.fill_(1.0)
            for mode in (False, "predictive-bitcomp"):
                with patch("pycartcaas.core3d.halo_nvcomp.PredictiveFace", _CpuChunkCountCodec), \
                     patch.dict(os.environ,PCC_RHS_PIPELINE_FACES="0",PCC_RHS_BLOCK_PACK="0"):
                    reference = RhsHaloExchange(layout, q, compress_inter_node=mode)
                with patch("pycartcaas.core3d.halo_adaptive.AdaptiveBitpackFace", _CpuSectionCodec), \
                     patch("pycartcaas.core3d.halo_identical.IdenticalAdaptiveFace", _CpuQuietSection), \
                     patch.dict(os.environ,PCC_RHS_SAME_STATE="1" if quiet else "0",PCC_RHS_PIPELINE_FACES=route,PCC_RHS_BLOCK_PACK="1",
                                PCC_RHS_NODE_BUNDLE="1" if bundled else "0",PCC_RHS_NODE_BUNDLE_MIN_LINKS="3",
                                PCC_RHS_NODE_BUNDLE_OVERLAP="1" if overlap else "0",
                                PCC_RHS_NODE_PREFIX=prefix or "0",
                                PCC_RHS_ACTUAL_HOSTS="1" if actual_hosts else "0",
                                PCC_RHS_WAN_OWNED_ONLY="1" if owned_wan else "0",
                                PCC_RHS_STATIC_EMPTY_COUNTS="1" if static_counts else "0",
                                PCC_ALLOCATED_HOST=f"test-node-{labels[rank]}",
                                PCC_RHS_NODE_GATEWAY="previous-bytes" if adaptive else "hash"):
                    actual = RhsHaloExchange(layout, q, compress_inter_node=mode)
                pipeline=actual._face_pipeline
                if owned_wan:
                    assert not pipeline._pre_each
                    assert all(not packet.late.parts for packet in pipeline.remote)
                if actual_hosts:
                    assert actual.physical_hosts.nodes==labels
                    assert all(labels[p.peer]==labels[rank] for p in pipeline.local)
                    assert all(labels[p.peer]!=labels[rank] for p in pipeline.remote)
                direct = route == "direct-edges"
                assert pipeline.direct_edges if direct else pipeline.primary_edges
                assert all(not faces for _, faces, _ in actual.sweeps)
                boxes = [[],[],[]]
                padded = layout.padded_bounds(6)
                for signs in product((-1,0,1),repeat=3):
                    ext=[{-1:(a,lo),0:(lo,hi),1:(hi,b)}[sgn]
                         for sgn,(a,b),(lo,hi) in zip(signs,padded,layout.bounds)]
                    if all(b>a for a,b in ext):
                        phase = (actual.physical_tile_phase(ext) if actual_hosts else
                                 _tile_ready_stage(layout,ext,primary_edges=not direct,direct_edges=direct))
                        boxes[phase].append(_local_slices(ext,padded))
                src=(slice(None),slice(1,4),slice(1,5),slice(0,3))
                dst=(slice(None), *(slice(o.start+s.start,o.start+s.stop)
                                    for o,s in zip(actual.owned,src[1:])))
                for state,patches in ((q,None),(q,None),(torch.ones_like(q),None),(q,[(src,dst)])):
                    expected = reference(state,owned_patches=patches)
                    seen=[]
                    def check(phase):
                        seen.append(phase)
                        for box in boxes[phase]:
                            assert torch.equal(actual.out[box].view(torch.int64),expected[box].view(torch.int64))
                    result=actual(state,owned_patches=patches,stage_ready=check)
                    assert seen==([0,1] if direct else [0,1,2])
                    assert torch.equal(result.view(torch.int64),expected.view(torch.int64))
                    if route == "local-relay-edges":
                        volume=torch.tensor(actual.sent_bytes-reference.sent_bytes)
                        dist.all_reduce(volume)
                        assert volume.item()==0
                        for p in pipeline.encoded:
                            assert torch.equal(p.codec.tx_history,p.send.view(torch.uint8))
                            assert torch.equal(p.codec.rx_history,p.recv.view(torch.uint8))
                            if p.padding_words:
                                assert not p.send[-p.padding_words:].view(torch.int64).any()
                            for source,tx in (*p.early.parts,*p.late.parts):
                                assert torch.equal(source.view(torch.int64),tx.view(torch.int64))
                            for target,rx in p.targets.parts:
                                assert torch.equal(target.view(torch.int64),rx.view(torch.int64))
                        continue
                    assert actual.sent_bytes==reference.sent_bytes
                    if direct:
                        # Direct packets can have a different sending rank from
                        # a forwarded reference edge. Compare both histories to
                        # the observed bytes at the absolute send/receive cells.
                        for p in pipeline.encoded:
                            assert torch.equal(p.codec.tx_history,p.send.view(torch.uint8))
                            assert torch.equal(p.codec.rx_history,p.recv.view(torch.uint8))
                            for source,target,tx,rx in p.pieces:
                                assert torch.equal(source.view(torch.int64),tx.view(torch.int64))
                                assert torch.equal(target.view(torch.int64),rx.view(torch.int64))
                        continue
                    assert actual.raw_network_bytes==reference.raw_network_bytes
                    words={}
                    for wave in (pipeline.primary,pipeline.edges):
                        for axis,side,_,c in wave.encoded:
                            words.setdefault((axis,side),[]).append(c)
                    for (axis,side),parts in words.items():
                        full=reference.sweeps[axis][0][side].codec
                        assert torch.equal(torch.cat([p.tx_history for p in parts]),full.tx_history)
                        assert torch.equal(torch.cat([p.rx_history for p in parts]),full.rx_history)
                if quiet and mode:
                    total=torch.tensor([pipeline.zero_packet_sends,pipeline.zero_packet_receives])
                    dist.all_reduce(total)
                    assert total[0]==total[1] and total[0]>0
                    if static_counts:
                        assert pipeline.suppressed_count_sends==4*sum(p.empty_send for p in pipeline.encoded)
                        sent=torch.tensor(pipeline.suppressed_count_sends);dist.all_reduce(sent)
                        if case_index in (0,1):assert sent>0
                if bundled:
                    bundle = pipeline.node_bundle
                    if bundle is not None:
                        assert bundle.calls == 4
                        assert bundle.overlap_calls == (4 if overlap else 0)
                        gateway_changes += bundle.gateway_changes
                        if prefix:
                            assert bundle.prefix_calls==4
                            tails=torch.tensor([bundle.first_only_sends,bundle.tail_sends,bundle.padding_wire_bytes])
                            dist.all_reduce(tails)
                            assert tails[0]>0 and tails[1]>0, tails
                            if quiet and mode: assert tails[2]>0
                        counts=torch.tensor([bundle.logical_bundled_packets,bundle.wan_bundles,
                                             bundle.local_gather_bytes,bundle.local_scatter_bytes])
                        dist.all_reduce(counts)
                        assert counts[0] >= 3*counts[1] and counts[1]>0
                        assert counts[2]>0 and counts[3]>0
                        pipeline.close();pipeline.close()
                        assert bundle.local_group is None
        if adaptive:
            changes=torch.tensor(gateway_changes);dist.all_reduce(changes);assert changes.item()>0
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("schedule", ["primary-edges", "direct-edges", "local-relay-edges", "bundled-local-relay-edges", "quiet-bundled-local-relay-edges", "overlap-quiet-bundled-local-relay-edges", "adaptive-overlap-quiet-bundled-local-relay-edges", "previous-adaptive-quiet-bundled-local-relay-edges", "phase-adaptive-quiet-bundled-local-relay-edges", "hosts-direct-edges", "hosts-quiet-bundled-local-relay-edges","hosts-phase-adaptive-quiet-bundled-local-relay-edges","hosts-coarse-quiet-bundled-local-relay-edges","ownedwan-quiet-local-relay-edges","hosts-ownedwan-quiet-bundled-local-relay-edges","hosts-static-ownedwan-quiet-local-relay-edges"])
def test_primary_edge_two_wave_periodic_histories_and_milestones(tmp_path,schedule):
    mp.start_processes(_primary_edges_worker,args=(str(tmp_path/"primary-edges"),schedule),
                       nprocs=8,start_method="fork")
