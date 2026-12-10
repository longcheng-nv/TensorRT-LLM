"""Exercise host milestone scheduling and failure/retry without needing two GPUs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations
from math import prod
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.cartesian import CartesianSolver3D, _split_shell, _tile_needs_only_node_halos


@pytest.mark.parametrize("grid,block,periodic", [
    ((6,6,4),(2,2,2),()), ((2,2,2),(2,1,2),()), ((2,2,2),(1,2,2),("x","y","z"))])
def test_remote_first_tiles_preserve_coverage_and_local_support(grid,block,periodic):
    for rank in range(prod(grid)):
        layout=BrickLayout((1128,1128,1013),grid,rank,periodic,block)
        original = _split_shell(layout,6)
        reordered = _split_shell(layout,6,remote_first=True)
        assert original[0] == reordered[0] and len(original) == len(reordered)
        assert sum(prod(b-a for a,b in region) for region in reordered) == prod(layout.owned_shape[1:])
        for one,two in combinations(reordered,2):
            assert any(max(a,c)>=min(b,d) for (a,b),(c,d) in zip(one,two))
        early_count=0
        for region in reordered[1:]:
            ext=tuple((max(a,lo-6),min(b,hi+6)) for (a,b),(lo,hi) in zip(layout.padded_bounds(6),region))
            early_count += _tile_needs_only_node_halos(layout,ext)
        local_sides=sum(p is not None and p//prod(block)==rank//prod(block)
                        for j in range(3) for p in (layout.peer(j,-1),layout.peer(j,1)))
        assert early_count==local_sides


@pytest.mark.parametrize("multi", [False, True])
def test_local_tile_runs_before_final_halo_and_retry_releases_waiter(monkeypatch, multi):
    stream = SimpleNamespace(wait_event=lambda event: None, wait_stream=lambda other: None)
    gpu_event = SimpleNamespace(record=lambda *args: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **kw: gpu_event)
    q = torch.arange(40,dtype=torch.float64).reshape(5,8,1,1)
    key = (slice(None),slice(None),slice(None),slice(None))
    early_ran = [Event(),Event()]
    order = []

    class Halo:
        out = torch.empty_like(q)
        fail = True
        def __call__(self, q, *, owned_patches, local_ready=None, stage_ready=None):
            if self.fail:
                raise RuntimeError("injected failure before local milestone")
            self.out[:,2:4] = q[:,2:4]+2
            if multi:
                stage_ready(0)
                if not early_ran[0].wait(3):
                    raise RuntimeError("local face tile was blocked by a later phase")
                stage_ready(1)  # This rank has no tile at the X milestone.
            self.out[:,4:6] = q[:,4:6]+4
            if multi:
                stage_ready(2)
            else:
                local_ready()
            # Detect a wait on the *full* worker before evaluating the ready tile.
            if not all(signal.wait(3) for signal in early_ran):
                raise RuntimeError("ready tile was held behind the final halo")
            self.out[:,6:] = q[:,6:]+3

    def evaluator(index):
        def evaluate(tile, aux, *, out, stage):
            out.copy_(tile)
            order.append(index)
            if index in (1,2):
                early_ran[index-1].set()
        return evaluate

    solver = object.__new__(CartesianSolver3D)
    solver._volume_halo = Halo()
    solver._wall_rhs_ahead = None
    solver._step_cfl_face = None
    solver._comm_stream = stream
    solver._has_local_rhs_tiles = True
    solver._rhs_multi_ready = multi
    solver._early_rhs_groups = {0:[1],2:[2]} if multi else {0:[1,2]}
    solver._rhs_evaluated_by_phase = [0,0,0]
    solver._local_rhs_tiles_evaluated = 0
    solver._rhs_copy_patches = []
    solver._rhs_local_tiles = [False,True,True,False]
    solver._rhs_direct_z = [None]*4
    solver._rhs_storage = q.new_empty(10)
    solver._rhs_tiles = []
    for index in range(4):
        spatial = (slice(None),slice(2*index,2*index+2),slice(None),slice(None))
        aux = SimpleNamespace(owned_shape=(5,2,1,1))
        solver._rhs_tiles.append((evaluator(index),aux,aux,aux,[],spatial,key,spatial,
                                  spatial if index==0 else None))
    with ThreadPoolExecutor(max_workers=1) as pool:
        solver._comm_pool = pool
        with pytest.raises(RuntimeError, match="injected failure"):
            solver._rhs_stage(q,None,torch.empty_like(q),(1,None,None,0.1))
        assert order == [0]
        order.clear()
        solver._volume_halo.fail = False
        result = solver._rhs_stage(q,None,torch.empty_like(q),(1,None,None,0.1))
    assert order == [0,1,2,3]
    assert solver._local_rhs_tiles_evaluated == 2
    assert solver._rhs_evaluated_by_phase == ([1,0,1] if multi else [2,0,0])
    assert torch.equal(result[:,:2], q[:,:2])
    assert torch.equal(result[:,2:4], q[:,2:4]+2)
    assert torch.equal(result[:,4:6], q[:,4:6]+4)
    assert torch.equal(result[:,6:], q[:,6:]+3)
