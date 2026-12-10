from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.wall_prefetch_counts import finish_counts, prepare_counts


def exercise(rank, url):
    n = 3
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=n,
                            timeout=timedelta(seconds=40))
    control = dist.new_group(backend="gloo")
    try:
        for broken in (None, 1):
            def rows(sender, receiver, time):
                return 0 if sender == 2 else (sender + 2*receiver + time) % 5

            def operators(time):
                if broken is not None and time == 2 and rank == broken:
                    raise ValueError("late pose failed")
                chunks = [torch.arange(rows(rank, dst, time), dtype=torch.int64) + 100*rank + 10*dst
                          for dst in range(n)]
                return time, torch.cat(chunks)

            def request(ids, time):
                counts = torch.tensor([rows(rank, dst, time) for dst in range(n)])
                writable = ids % 2 == 0
                return torch.arange(ids.numel()), counts, torch.where(writable, ids, ~ids), writable, None

            def route(ids, time, *, prepared):
                req, send, recv, write_send, write_recv = prepared
                assert send == [rows(rank, dst, time) for dst in range(n)]
                assert recv == [rows(src, rank, time) for src in range(n)]
                assert write_send == [(v+1)//2 for v in send] and write_recv == [(v+1)//2 for v in recv]
                incoming = torch.empty(sum(recv), dtype=torch.int64)
                dist.all_to_all_single(incoming, req[2], recv, send)
                return incoming

            wall = SimpleNamespace(world=n, _operators=operators, _request_layout=request, _route=route,
                                   prefetched_count_routes=0, route_support_certified=True)
            first = prepare_counts(wall, 1, control, lambda: rank == 1)
            second = prepare_counts(wall, 2, control, False)
            pose, values = finish_counts(wall, first)
            assert pose == 1 and values.numel()==sum(rows(src,rank,1) for src in range(n))
            assert not wall.route_support_certified and wall.prefetched_count_routes == 1
            if broken is None:
                assert finish_counts(wall, second)[0] == 2 and wall.prefetched_count_routes == 2
            else:
                with pytest.raises(RuntimeError, match="rank 1: ValueError: late pose failed"):
                    finish_counts(wall, second)
    finally:
        dist.destroy_process_group(control)
        dist.destroy_process_group()


def test_counts_can_finish_out_of_phase_with_device_payloads(tmp_path):
    mp.start_processes(exercise, args=((tmp_path/"init").as_uri(),), nprocs=3, join=True, start_method="fork")
