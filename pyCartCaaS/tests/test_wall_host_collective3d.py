from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.wall_host_collective import HostWallCollective, fold_records


def test_exceptional_reductions_return_to_native():
    rows = np.array([[1., -0., np.inf], [2., 0., 1.]])
    assert fold_records(rows, 1) is None
    rows[1, 1] = -0.
    result = fold_records(rows, 1)
    assert result[0] == 3. and np.signbit(result[1]) and result[2] == np.inf
    rows[0, 0] = np.inf
    assert fold_records(rows, 1) is None
    rows[0, 0], rows[1, 2] = 1., np.nan
    assert fold_records(rows, 1) is None


def exercise(rank, url):
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=3, timeout=timedelta(seconds=30))
    try:
        host = HostWallCollective(None, dist.group.WORLD)
        calls = []
        for number in (0, 1, 2):
            loads = torch.tensor([float(rank), .25 * number], dtype=torch.float64)
            maxima = torch.tensor([-float(rank+1), float(rank), -np.inf, rank == 2], dtype=torch.float64)
            values = host.result(loads, maxima, lambda: calls.append(number))
            np.testing.assert_array_equal(values, [3., .75 * number, -1., 2., -np.inf, 1.])
        assert calls == [0, 1, 2] and host.calls == 3
    finally:
        dist.destroy_process_group()


def test_cpu_exchange_carries_every_rank_and_calls_lookahead(tmp_path):
    mp.start_processes(exercise, args=((tmp_path/'init').as_uri(),), nprocs=3, join=True, start_method='fork')
