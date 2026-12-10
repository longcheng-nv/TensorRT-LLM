"""Bit-exact distributed transport and the collective CFL reuse guard."""

from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.brick_halo import BrickExchange, BrickLayout, PREDICTIVE_CODECS


def _require_nvcomp():
    pytest.importorskip("cupy")
    from pycartcaas.core3d.halo_nvcomp import _library

    try:
        _library()
    except RuntimeError as exc:
        pytest.skip(str(exc))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA face packet")
@pytest.mark.parametrize("algorithm", list(PREDICTIVE_CODECS.values()))
def test_independent_predictive_histories_and_raw_fallback(algorithm):
    _require_nvcomp()
    from pycartcaas.core3d.halo_nvcomp import NvcompWorkspace, PredictiveFace

    n = 16443  # Two complete chunks and a partial tail for Bitcomp.
    rng = np.random.default_rng(1871)
    words = rng.bit_generator.random_raw(n)
    edge = np.array(
        [
            0,
            1 << 63,
            1,
            (1 << 63) | 1,
            0x7FF0000000000000,
            0x7FF8000000001234,
            0xFFF8000000005678,
        ],
        dtype=np.uint64,
    )
    special = np.resize(edge, n)
    tx, rx = [torch.empty(n, device="cuda", dtype=torch.float64) for _ in range(2)]
    scratch = NvcompWorkspace()
    sender = PredictiveFace(tx, torch.empty_like(tx), algorithm, scratch)
    receiver = PredictiveFace(torch.empty_like(tx), rx, algorithm, scratch)
    counts = []
    for payload in (special, words, words.copy(), special, special):
        tx.copy_(torch.from_numpy(payload.view(np.float64)))
        sender.measure()
        size = sender.count.item()
        counts.append(size)
        receiver.receive(size).copy_(sender.pack(size))
        receiver.unpack(size)
        assert torch.equal(tx.view(torch.int64), rx.view(torch.int64))
    assert counts[1] == -tx.numel() * 8 and counts[2] > 0
    with pytest.raises(ValueError, match="length"):
        receiver.receive(-2)
    receiver.rx[:4].fill_(255)
    with pytest.raises(ValueError, match="directory"):
        receiver.unpack(counts[-1])


def _mixed_faces(rank, rendezvous):
    from pycartcaas.core3d.brick_wall import _PeerExchange

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=4,
        device_id=device,
        timeout=timedelta(seconds=60),
    )
    try:
        # x interiors send raw NVLink payloads concurrently with compressed
        # off-node size words. At physical boundaries ranks 0/3 are raw-only.
        for periodic in ((), ("x",)):
            layout = BrickLayout((81, 33, 29), (4, 1, 1), rank, periodic, (2, 1, 1))
            (lo, hi), _, _ = layout.bounds
            x = torch.arange(81, device=device)
            template = (
                torch.arange(5 * 29 * 33, device=device).reshape(5, 29, 33, 1) * 81
            )
            q = (template + x[lo:hi]).double()
            exchange = BrickExchange(
                layout, q, 6, compress_inter_node="predictive-bitcomp"
            )
            x0, x1 = layout.padded_bounds(6)[0]
            for shift in (0.0, 0.125, -0.375):
                expected = (
                    template + (torch.arange(x0, x1, device=device) % 81)
                ).double() + shift
                assert torch.equal(
                    exchange(q + shift).view(torch.int64), expected.view(torch.int64)
                )
        # A two-way periodic axis addresses the same off-node rank twice. The
        # two histories and count slots must retain the order of opposite faces.
        layout = BrickLayout((81, 64, 35), (2, 2, 1), rank, ("x", "y"), (1, 2, 1))
        template = torch.arange(35 * 64 * 81, device=device).reshape(35, 64, 81)
        (x0, x1), (y0, y1), _ = layout.bounds
        q = template[:, y0:y1, x0:x1].expand(5, -1, -1, -1).double().contiguous()
        exchange = BrickExchange(layout, q, 6, compress_inter_node="predictive-bitcomp")
        (xa, xb), (ya, yb), _ = layout.padded_bounds(6)
        ref = template[:, torch.arange(ya, yb, device=device) % 64][
            :, :, torch.arange(xa, xb, device=device) % 81
        ].double()
        for shift in (0.0, -0.25):
            assert torch.equal(exchange(q + shift), (ref + shift).expand(5, -1, -1, -1))
        # Rank 0 sends only, rank 1 receives only, rank 2 is empty, rank 3 copies locally.
        routes = [[0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
        outgoing = routes[rank]
        incoming = [v[rank] for v in routes]
        op = _PeerExchange(outgoing, incoming, rank, None)
        data = torch.full((sum(outgoing), 4), float(rank + 1), device=device)
        result = op(data)
        assert result.shape == (sum(incoming), 4)
        if sum(incoming):
            assert torch.all(result == (1 if rank == 1 else 4))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="four local CUDA devices")
def test_mixed_nccl_faces_and_empty_sparse_peers(tmp_path):
    _require_nvcomp()
    mp.spawn(_mixed_faces, args=(str(tmp_path / "nccl"),), nprocs=4)


def _cfl_guard(rank, rendezvous):
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.distributed import DistributedSolver3D

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        c = CaseConfig3D(
            nx=40,
            ny=28,
            nz=28,
            backend="torch",
            device="cpu",
            ns_flag=1,
            viscous_scheme="energy_stable",
            les_model="wale",
            les_dt_interval=1,
            reynolds=10000,
            reference_velocity=0.2,
            pml_cells=6,
            persistent_rk_buffers=True,
            streamed_energy_rhs=True,
            low_memory_rk=True,
            compact_pml_aux=True,
        )
        old, new = (
            DistributedSolver3D.initialize(c, process_grid=(2, 1, 1), reuse_cfl_halo=v)
            for v in (False, True)
        )
        for s in (old, new):
            # A one-rank write before RK1 invalidates the cached CFL snapshot for everyone.
            original = s._rhs_stage

            def touch(q, aux, out, stage, original=original, solver=s):
                if solver.state.iteration == 0 and stage[0] == 1 and rank == 0:
                    q[0, 12, 12, -1] += 0.001
                return original(q, aux, out, stage)

            s._rhs_stage = touch
        for i in range(2):
            for s in (old, new):
                s.step(diagnostics=False)
            assert new.reused_cfl_halos == i
            assert torch.equal(old.state.q, new.state.q)
            assert torch.equal(old.state.pml_aux.data, new.state.pml_aux.data)
        dt = new.estimate_dt()
        assert new._step_cfl_face is None
        for s in (old, new):
            s.step(dt=dt, diagnostics=False)
        assert new.reused_cfl_halos == 1 and torch.equal(old.state.q, new.state.q)
    finally:
        dist.destroy_process_group()


def test_cfl_guard_observes_one_rank_in_place_mutation(tmp_path):
    mp.start_processes(
        _cfl_guard, args=(str(tmp_path / "gloo"),), nprocs=2, start_method="fork"
    )


def test_node_block_is_geometric_and_respects_physical_hosts():
    from pycartcaas.core3d.brick_halo import node_block_from_hosts

    shape, grid = (1128, 1128, 1013), (6, 6, 4)
    hosts = [f"node{i // 8}" for i in range(144)]
    assert node_block_from_hosts(shape, grid, (), hosts) == (2, 2, 2)
    assert node_block_from_hosts((96, 64, 64), (2, 2, 1), (), ["a"] * 4) == (2, 2, 1)
    with pytest.raises(ValueError, match="contiguous"):
        node_block_from_hosts((96, 64, 64), (2, 2, 1), (), ["a", "b", "a", "b"])
    with pytest.raises(ValueError, match="equal"):
        node_block_from_hosts((96, 64, 64), (3, 3, 1), (), ["a"] + ["b"] * 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Bitcomp RHS frames")
@pytest.mark.parametrize("adaptive", [False, True])
def test_rhs_early_chunks_raw_declined_and_encoded_paths(adaptive):
    from pycartcaas.core3d.halo_nvcomp import PredictiveFace
    from pycartcaas.core3d.rhs_chunk_frame import RhsChunkFrame

    _require_nvcomp()
    chunks = 4
    words = 8192
    n = chunks*words - 11
    rng = np.random.default_rng(3771)
    random = rng.bit_generator.random_raw(n)
    mostly_zero = np.zeros(n, dtype=np.uint64)
    mostly_zero[:words] = random[:words]
    for mode, payload in (("all_raw", random), ("late_compressed", mostly_zero),
                          ("early_compressed", np.zeros(n, dtype=np.uint64))):
        src = torch.from_numpy(payload.view(np.float64)).cuda()
        if adaptive:
            from pycartcaas.core3d.halo_adaptive import AdaptiveBitpackFace
            make_codec = AdaptiveBitpackFace
        else:
            make_codec = lambda tx, rx: PredictiveFace(tx, rx, "Bitcomp")
        base = make_codec(src, torch.empty_like(src))
        result = torch.empty_like(src)
        c = make_codec(src, result)
        f = RhsChunkFrame(c,words+1)
        base.measure()
        expected_size = int(base.count.item())
        expected = base.pack(expected_size)
        f.measure_head()
        head = int(f.head_count.item())
        early = f.send_head(head)
        if early is not None:
            f.receive_head(head).copy_(early)
        f.measure_tail()
        size = int(c.count.item())
        assert size == expected_size
        assert (size<0) == (mode=="all_raw")
        assert (head>0) == (mode=="early_compressed")
        tx_patch,tx_body = f.send_tail(size,head)
        rx_patch,rx_body = f.receive_tail(size,head)
        if rx_patch is not None:
            rx_patch.copy_(tx_patch)
        rx_body.copy_(tx_body)
        assert torch.equal(c.receive(size),expected)
        c.unpack(size)
        assert torch.equal(result.view(torch.int64),src.view(torch.int64))
        assert torch.equal(torch.from_dlpack(c.predictor.tx_history).view(torch.int64),src.view(torch.int64))
        assert torch.equal(torch.from_dlpack(c.predictor.rx_history).view(torch.int64),src.view(torch.int64))

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA adaptive residual blocks")
def test_damaged_adaptive_frame_leaves_receive_history_retryable():
    _require_nvcomp()
    from pycartcaas.core3d.halo_adaptive import AdaptiveBitpackFace

    n = 17033
    src = torch.zeros(n, device="cuda", dtype=torch.float64)
    src[110:127] = 3.5
    target = torch.full_like(src, 77.0)
    codec = AdaptiveBitpackFace(src, target)
    codec.measure()
    size = int(codec.count.item())
    frame = codec.pack(size)
    assert size > 0
    wire = codec.receive(size)
    wire.copy_(frame)
    # Keep the length directory valid and damage the last chunk's payload.
    tail = codec.header + int(codec.offsets[codec.chunks-1].item())
    wire[tail] = 211
    with pytest.raises(ValueError, match="residual group"):
        codec.unpack(size)
    assert torch.all(target == 77.0).item()
    assert torch.count_nonzero(torch.from_dlpack(codec.predictor.rx_history).view(torch.int64)).item() == 0
    wire.copy_(frame)
    codec.unpack(size)
    assert torch.equal(target.view(torch.int64),src.view(torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph packet guards")
def test_packet_graph_mixed_signs_corrupt_frame_and_retry():
    from pycartcaas.core3d.halo_adaptive import AdaptiveBitpackFace
    from pycartcaas.core3d.rhs_cuda_graph import PacketGraphs, GraphCodecBatch

    _require_nvcomp()
    rng=np.random.default_rng(7632)
    dev=torch.device('cuda',torch.cuda.current_device())
    tx=[torch.zeros(n,dtype=torch.float64,device=dev) for n in (19513,17019)]
    rx=[torch.full_like(t,63.) for t in tx]
    alt=[AdaptiveBitpackFace(s,d) for s,d in zip(tx,rx)]
    ref=[AdaptiveBitpackFace(s,torch.empty_like(s)) for s in tx]
    health=torch.empty(2,dtype=torch.int64,device=dev)
    for i,c in enumerate(alt):c.share_verdict(health[i:i+1])
    graphs=PacketGraphs(dev);batch=GraphCodecBatch(alt,graphs);masks=set()
    try:
        for turn in range(12):
            for i,buf in enumerate(tx):
                if turn%4 in (i*2,i*2+1):
                    buf.copy_(torch.from_numpy(rng.bit_generator.random_raw(buf.numel()).view(np.float64)).to(dev))
            for c in ref:c.measure()
            def measure():
                for c in alt:c.measure()
            graphs.run('test-measure',measure)
            sizes=[int(c.count.item()) for c in alt]
            masks.add(tuple(x>0 for x in sizes))
            assert sizes==[int(c.count.item()) for c in ref]
            candidate=batch.pack(sizes)
            truth=[c.pack(s) for c,s in zip(ref,sizes)]
            for c,a,b,s in zip(alt,candidate,truth,sizes):
                assert torch.equal(a,b)
                c.receive(s).copy_(b)
            encoded=next(i for i,s in enumerate(sizes) if s>0)
            c=alt[encoded];frame=c.receive(sizes[encoded]);saved=frame.clone()
            history_copies=[torch.from_dlpack(x.predictor.rx_history).clone() for x in alt]
            last_word=rx[encoded].clone()
            if turn%2:
                frame[:4].zero_()
            else:
                offset=c.header+int(c.offsets[c.chunks-1].item())
                frame[offset]=219
            batch.prepare(sizes)
            assert not bool(health[encoded].item())
            for other,before in zip(alt,history_copies):
                assert torch.equal(torch.from_dlpack(other.predictor.rx_history),before)
            assert torch.equal(rx[encoded].view(torch.int64),last_word.view(torch.int64))
            frame.copy_(saved);batch.prepare(sizes)
            assert all(health.tolist());batch.commit(sizes)
            for c,d,t,s in zip(ref,rx,truth,sizes):
                c.receive(s).copy_(t);c.unpack(s)
                assert torch.equal(d.view(torch.int64),torch.from_dlpack(c.target).view(torch.int64))
        assert len(masks)==2 and graphs.replays>0
    finally:
        graphs.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA identical-state packet guards")
def test_identical_packet_mixed_full_raw_and_empty_with_retry():
    from pycartcaas.core3d.halo_identical import IdenticalAdaptiveFace
    _check_identical_packet_mixed(IdenticalAdaptiveFace)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA sparse residual group guards")
def test_group_sparse_packet_mixed_full_raw_and_empty_with_retry():
    from pycartcaas.core3d.halo_sparse_groups import GroupSparseFace
    _check_identical_packet_mixed(GroupSparseFace)


def _check_identical_packet_mixed(make):
    from pycartcaas.core3d.halo_adaptive import AdaptiveBitpackFace
    from pycartcaas.core3d.rhs_cuda_graph import PacketGraphs, GraphCodecBatch

    _require_nvcomp()
    rng=np.random.default_rng(83641);dev=torch.device('cuda',torch.cuda.current_device())
    tx=[torch.zeros(n,dtype=torch.float64,device=dev) for n in (16429,16451,16497)]
    dst=[torch.full_like(v,73.0) for v in tx]
    full=[AdaptiveBitpackFace(v,torch.empty_like(v)) for v in tx]
    reduced=[make(v,d) for v,d in zip(tx,dst)]
    health=torch.empty(len(tx),dtype=torch.int64,device=dev)
    for i,c in enumerate(reduced):c.share_verdict(health[i:i+1])
    graphs=PacketGraphs(dev);batch=GraphCodecBatch(reduced,graphs);masks=set()
    try:
        for turn in range(16):
            if turn%4!=3:
                # Exactly one fresh, incompressible direction, one entire
                # unchanged direction, one changed word in an otherwise quiet face.
                raw,sparse=(turn%3,(turn+1)%3)
                tx[raw].copy_(torch.from_numpy(rng.bit_generator.random_raw(tx[raw].numel()).view(np.float64)).to(dev))
                tx[sparse].view(torch.int64)[8200+turn]=0x7ff8000000000000+turn+1
            for c in full:c.measure()
            def measure():
                for c in reduced:c.measure()
            graphs.run('test-quiet',measure)
            sizes=[int(c.count.item()) for c in reduced];masks.add(tuple(np.sign(s) for s in sizes))
            old_sizes=[int(c.count.item()) for c in full];packets=batch.pack(sizes);truth=[c.pack(s) for c,s in zip(full,old_sizes)]
            old_h=[torch.from_dlpack(c.predictor.rx_history).clone() for c in reduced]
            old_d=[v.clone() for v in dst]
            for c,p,t,s,old in zip(reduced,packets,truth,sizes,old_sizes):
                if s:assert s==old and torch.equal(p,t)
                else:assert p.numel()==0
                c.receive(s).copy_(p)
            if turn%4!=3:
                damaged=next(i for i,s in enumerate(sizes) if s>0)
                codec=reduced[damaged];buf=codec.receive(sizes[damaged]);valid=buf.clone()
                if turn%2:buf[:4].zero_()
                else:buf[codec.header+int(codec.offsets[codec.chunks-1].item())]=255
                batch.prepare(sizes)
                assert not bool(health[damaged].item())
                for c,d,h,before in zip(reduced,dst,old_h,old_d):
                    assert torch.equal(torch.from_dlpack(c.predictor.rx_history),h)
                    assert torch.equal(d.view(torch.int64),before.view(torch.int64))
                buf.copy_(valid)
            batch.prepare(sizes);assert all(health.tolist());batch.commit(sizes)
            for v,c,r,t,s in zip(tx,reduced,full,truth,old_sizes):
                r.receive(s).copy_(t);r.unpack(s)
                assert torch.equal(torch.from_dlpack(r.target).view(torch.int64),torch.from_dlpack(c.target).view(torch.int64))
                assert torch.equal(torch.from_dlpack(c.predictor.tx_history).view(torch.int64),v.view(torch.int64))
                assert torch.equal(torch.from_dlpack(c.predictor.rx_history).view(torch.int64),v.view(torch.int64))
        assert (0,0,0) in masks and len(masks)>=4 and graphs.replays>0
    finally:graphs.close()
