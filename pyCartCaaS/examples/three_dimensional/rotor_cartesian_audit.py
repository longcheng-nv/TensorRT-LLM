"""Optional post-step virtual-face and wall-return checks for the coupled rotor runner."""
import numpy as np
import torch
import torch.distributed as dist

from pycartcaas.core3d.brick_halo import BrickLayout


def node_bytes(width):
    sends = np.zeros(18, np.int64)
    for rank in range(144):
        layout = BrickLayout(
            (1128, 1128, 1013), (6, 6, 4), rank, ranks_per_node_xyz=(2, 2, 2)
        )
        dims = [b - a for a, b in layout.bounds]
        extended = layout.padded_bounds(width)
        for j in range(3):
            size = (
                width * 5 * 8 * int(np.prod([n for k, n in enumerate(dims) if k != j]))
            )
            for side in (-1, 1):
                peer = layout.peer(j, side)
                if peer is not None and peer // 8 != rank // 8:
                    sends[rank // 8] += size
            dims[j] = extended[j][1] - extended[j][0]
    return sends


def audit_state(
    solver,
    widths=(6, 3),
    values=None,
    sample_dir=None,
    tag="final",
    *,
    capture_only=False,
):
    """Reconstruct the inter-node faces of each maximally loaded virtual node, bit for bit."""
    from pycartcaas.core3d.cartesian import _local_slices, _intersect
    from pycartcaas.core3d.halo_codec import LosslessFace

    c = solver.config
    shape = (c.nx, c.ny, c.nz)
    if shape != (1128, 1128, 1013):
        raise ValueError("The 144-rank halo audit uses the full R/256 domain")
    node_total = 3.1 * node_bytes(6) + 4 * node_bytes(3)
    targets = np.flatnonzero(node_total == node_total.max()).tolist()
    q = solver.state.q if values is None else values
    if sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)
    layout = solver.layout
    bound = (
        layout.bounds
        if isinstance(layout, BrickLayout)
        else ((0, c.nx), (0, c.ny), (layout.z_start, layout.z_stop))
    )
    records = []
    for node in targets:
        for width in widths:
            wire = raw = 0
            for rank in range(8 * node, 8 * node + 8):
                virtual = BrickLayout(
                    shape, (6, 6, 4), rank, ranks_per_node_xyz=(2, 2, 2)
                )
                limits = list(virtual.bounds)
                padded = virtual.padded_bounds(width)
                for j in range(3):
                    for side in (-1, 1):
                        peer = virtual.peer(j, side)
                        if peer is None or peer // 8 == node:
                            continue
                        face = list(limits)
                        lo, hi = face[j]
                        face[j] = (lo, lo + width) if side == -1 else (hi - width, hi)
                        common = _intersect(face, bound)
                        fields = q.new_empty((5, *(b - a for a, b in reversed(face))))
                        bits = fields.view(torch.int64)
                        bits.fill_(-(2**63))
                        if all(a < b for a, b in common):
                            bits[_local_slices(common, face)] = q[
                                _local_slices(common, bound)
                            ].view(torch.int64)
                        root = rank % solver.world_size
                        dist.reduce(bits, root, op=dist.ReduceOp.MAX)
                        if solver.rank == root:
                            if not capture_only:
                                codec = LosslessFace(fields, torch.empty_like(fields))
                                codec.measure()
                                wire += abs(codec.count.item()) + 8
                            raw += fields.numel() * 8
                            if sample_dir is not None:
                                path = (
                                    sample_dir
                                    / f"{tag}-w{width}-r{rank}-a{j}-s{side}.npy"
                                )
                                np.save(path, fields.cpu().numpy())
                    limits[j] = padded[j]
            sums = torch.tensor((raw, wire), device=q.device, dtype=torch.int64)
            dist.all_reduce(sums)
            raw, wire = sums.tolist()
            if raw != int(node_bytes(width)[node]):
                raise RuntimeError("Incomplete halo audit")
            records.append(
                dict(
                    node=node,
                    width=width,
                    raw_bytes=raw,
                    wire_bytes=None if capture_only else wire,
                )
            )
    return dict(
        iteration=solver.state.iteration,
        time=solver.state.time,
        faces=records,
        tag=tag,
        scope=(
            "Actual input to this exchange reconstructed on the maximally loaded virtual nodes."
            if values is not None
            else "Post-step q on maximally loaded virtual nodes, sampled at one instant."
        ),
    )


def audit_dc_axis(solver, field, axis, *, column_audit=False):
    """Rebuild both true pressure strips at each virtual interface immediately before its update."""
    from math import sqrt
    from pycartcaas.core3d.brick_dc_exchange import (
        PressureGatedDC,
        _pressure_range,
        quiet_pressure_interval,
    )
    from pycartcaas.core3d.cartesian import _intersect, _local_slices

    shape = (solver.config.nx, solver.config.ny, solver.config.nz)
    if shape != (1128, 1128, 1013):
        raise ValueError("The interface audit expects the full R/256 domain")
    node = int(np.argmax(3.1 * node_bytes(6) + 4 * node_bytes(3)))
    raw = sent = active = tiles = column_wire = column_active = 0
    tile = PressureGatedDC.tile
    ratio = 0.5 * sqrt(max(0.0, solver.config.dc_filter_threshold - 1e-16))
    for rank in range(8 * node, 8 * node + 8):
        mapping = BrickLayout(shape, (6, 6, 4), rank, ranks_per_node_xyz=(2, 2, 2))
        root = rank % solver.world_size
        for side in (-1, 1):
            peer = mapping.peer(axis, side)
            if peer is None or peer // 8 == node:
                continue
            face = list(mapping.bounds)
            cut = face[axis][0 if side < 0 else 1]
            face[axis] = (cut - 6, cut + 6)
            common = _intersect(face, solver.layout.bounds)
            values = field.new_empty((5, *(b - a for a, b in reversed(face))))
            bits = values.view(torch.int64)
            bits.fill_(-(2**63))
            if all(a < b for a, b in common):
                bits[_local_slices(common, face)] = field[
                    _local_slices(common, solver.layout.bounds)
                ].view(torch.int64)
            dist.reduce(bits, root, op=dist.ReduceOp.MAX)
            if solver.rank != root:
                continue
            strip = values.movedim(3 - axis, 1).reshape(5, 12, -1)
            bounds = [
                _pressure_range(part, solver.config.gamma, tile)
                for part in strip.split(6, dim=1)
            ]
            low = torch.minimum(bounds[0][0], bounds[1][0])
            high = torch.maximum(bounds[0][1], bounds[1][1])
            affected = ~quiet_pressure_interval(low, high, ratio)
            columns = strip.shape[-1]
            baseline_columns = int(affected.repeat_interleave(tile)[:columns].sum())
            if column_audit:
                from pycartcaas.core3d.brick_dc_owned import (
                    active_columns,
                    column_summary,
                )

                sa, sb = [
                    column_summary(v, solver.config.gamma, ratio)
                    for v in strip.split(6, dim=1)
                ]
                mask = active_columns(
                    sa, sb, columns, ratio, torch.arange(8, device=field.device)
                )
                n_active = int(mask.reshape(-1)[:columns].sum())
                column_active += n_active
                column_wire += sa.nbytes + 88 * n_active
            active += int(affected.sum())
            tiles += affected.numel()
            raw += columns * 3 * 5 * 8
            sent += bounds[0].numel() * 8 + baseline_columns * 3 * 5 * 8
    result = torch.tensor(
        (raw, sent, active, tiles, column_wire, column_active),
        device=field.device,
        dtype=torch.int64,
    )
    dist.all_reduce(result)
    raw, sent, active, tiles, column_wire, column_active = result.tolist()
    return dict(
        node=node,
        axis=axis,
        kind="pressure_gated_dc",
        raw_bytes=raw,
        wire_bytes=sent,
        active_tiles=active,
        total_tiles=tiles,
        column_wire_bytes=column_wire if column_audit else None,
        column_active_pencils=column_active if column_audit else None,
    )


def audit_distributed_returns(wall):
    """Run the sparse reverse path beside the production return and check every word."""
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.brick_wall import _exchange

    project, apply = wall._project, wall.apply
    counters = dict(
        stages=0, cells_checked=0, probe_only_skipped=0, payload_rows_to_peers=0
    )
    projected = None

    def capture(*args):
        nonlocal projected
        result = project(*args)
        projected = result[0]
        return result

    def split_counts(mask, counts):
        offsets = torch.as_tensor(np.cumsum([0, *counts]), device=mask.device)
        cum = torch.cat((offsets.new_zeros(1), mask.cumsum(0, dtype=torch.int64)))
        return cum[offsets].diff().tolist()

    def checked(q, dt, time, source_weight=1.0):
        nonlocal projected
        pose, route = wall._pose(time)
        mark = torch.zeros_like(route.order, dtype=torch.bool)
        if pose is not None:
            mark[torch.from_dlpack(pose.normal)] = True
            mark[torch.from_dlpack(pose.stress)] = True
        outgoing = mark[route.order]
        # Transmit a separate flag here for an independent comparison. The offline
        # route test also validates encoding the flag in a fresh pose's requested ID.
        incoming = _exchange(
            outgoing.to(torch.uint8), route.outgoing, route.incoming, wall.group
        ).bool()
        before = q[(slice(1, 5), *route.indices)].T.contiguous()
        result = apply(q, dt, time, source_weight)
        data = projected[route.order[outgoing]].contiguous()
        projected = None
        send, recv = (
            split_counts(outgoing, route.outgoing),
            split_counts(incoming, route.incoming),
        )
        landed = data.new_empty((sum(recv), 4))
        out_parts, in_parts = data.split(send), landed.split(recv)
        ops = []
        for i, (source, target) in enumerate(zip(out_parts, in_parts)):
            if i == wall.rank:
                target.copy_(source)
                continue
            peer = i if wall.group is None else dist.get_global_rank(wall.group, i)
            if send[i]:
                ops.append(dist.P2POp(dist.isend, source, peer, wall.group))
            if recv[i]:
                ops.append(dist.P2POp(dist.irecv, target, peer, wall.group))
        if ops:
            for request in dist.batch_isend_irecv(ops):
                request.wait()
        before[incoming] = landed
        expected = q[(slice(1, 5), *route.indices)].T.contiguous()
        if not torch.equal(before.view(torch.int64), expected.view(torch.int64)):
            raise ValueError(
                "Sparse reverse route differs from the production wall return"
            )
        counters["stages"] += 1
        counters["cells_checked"] += len(before)
        counters["probe_only_skipped"] += len(before) - len(landed)
        counters["payload_rows_to_peers"] += len(data) - send[wall.rank]
        return result

    wall._project, wall.apply = capture, checked
    return counters
