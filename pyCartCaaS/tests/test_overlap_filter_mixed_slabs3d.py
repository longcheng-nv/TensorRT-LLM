"""overlap_halo with uneven / straddling z slabs: every rank takes the same background-filter path,
so the owned result equals a single-domain filter bit for bit (CPU, mocked P2P transport).

A per-rank choice of the path would make a 12-plane slab next to a >12-plane slab exchange raw q
against Fy(Fx(q)) planes; the slab mixes below include that case."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pycartcaas.core3d import CaseConfig3D, halo  # noqa: E402
from pycartcaas.core3d.distributed import DistributedSolver3D  # noqa: E402
from pycartcaas.core3d.numerics_gpu import filter_axis  # noqa: E402

SIGMA = .073


def _config(nz, periodic):
    return CaseConfig3D(nx=14, ny=15, nz=nz, backend='torch', device='cpu', ns_flag=0,
                        boundary_condition='farfield', periodic_axes=periodic,
                        filter_sigma=SIGMA, overlap_halo=True)


def _global_filter(q, reference, periodic):
    pad = torch.cat((q[:, -6:] if 'z' in periodic else reference.expand(5, 6, q.shape[2], q.shape[3]),
                     q, q[:, :6] if 'z' in periodic else reference.expand(5, 6, q.shape[2], q.shape[3])), dim=1)
    for axis, name in [(-1, 'x'), (-2, 'y'), (-3, 'z')]:
        pad = filter_axis(pad, SIGMA, axis, True if name == 'z' else name in periodic)
    return pad[:, 6:-6].contiguous()


@pytest.mark.parametrize('planes', [[20, 12], [20, 12, 20], [13, 13, 13, 13, 12, 12, 12, 12], [20, 20], [14, 26, 13]])
@pytest.mark.parametrize('periodic', [(), ('x', 'y', 'z')])
def test_overlap_choice_is_global_and_exact(planes, periodic):
    torch.set_num_threads(1)
    world, nz = len(planes), sum(planes)
    bounds = [0]
    for p in planes:
        bounds.append(bounds[-1] + p)
    config = _config(nz, periodic)
    global_q = torch.randn((5, nz, config.ny, config.nx), dtype=torch.float64,
                           generator=torch.Generator().manual_seed(72))
    reference = torch.tensor([1.123, .173, .093, -.231, 1.7865142857142862], dtype=torch.float64).reshape(5, 1, 1, 1)
    expected = _global_filter(global_q, reference, periodic)

    solvers = []
    for rank in range(world):
        solver = DistributedSolver3D.initialize(config)
        layout = halo.SlabLayout(nz, config.ny, config.nx, rank, world, 6, 'cpu', tuple(bounds))
        q = global_q[:, layout.z_start:layout.z_stop].contiguous()
        solver.layout = layout; solver.rank = rank; solver.world_size = world; solver.reference = reference
        solver.padded_q = q.new_empty(layout.padded_shape)
        solver._halo_workspace = halo.HaloWorkspace(q, layout, out=solver.padded_q)
        solver._overlap_filter_regions = None
        solvers.append((solver, layout, q))
    paths = {solver.halo_workspace_metadata['overlap_background_filter_active'] for solver, _, _ in solvers}
    assert len(paths) == 1, 'every rank must choose the same background-filter path'
    overlap = paths.pop()

    def sent_owned(rank):
        solver, _, q = solvers[rank]
        return solver._filter_passes[1](solver._filter_passes[0](q)).contiguous() if overlap else q

    current, rounds = [0], {}
    saved = halo.dist.P2POp, halo.dist.batch_isend_irecv
    halo.dist.P2POp = lambda op, tensor, peer, group=None: SimpleNamespace(op=op, tensor=tensor, peer=peer)

    class Work:
        def wait(self):
            return True

    def post(ops):
        rank = current[0]
        index = rounds[rank]; rounds[rank] += 1
        for op in ops:
            if op.op is halo.dist.irecv:
                source = sent_owned(op.peer)
                op.tensor.copy_(source[:, :6] if index == 0 else source[:, -6:])
        return [Work() for _ in ops]

    halo.dist.batch_isend_irecv = post
    try:
        for rank in range(world):
            solver, layout, q = solvers[rank]
            current[0] = rank; rounds[rank] = 0
            got = solver._filter_owned(q)
            assert torch.equal(got, expected[:, layout.z_start:layout.z_stop]), (planes, periodic, rank)
    finally:
        halo.dist.P2POp, halo.dist.batch_isend_irecv = saved
