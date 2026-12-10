"""The production Cartesian CFL entry preserves cached steps, halo scope and callback order."""
import os
import struct
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.multiprocessing import start_processes

from pycartcaas.core3d.brick_wall import RotorWallOwners
from pycartcaas.core3d.cartesian import CartesianSolver3D


def _worker(rank, address):
    dist.init_process_group('gloo', init_method='file://'+address, world_size=2, rank=rank)
    try:
        def factory(wall_kind, les):
            cfg = SimpleNamespace(les_model='wale' if les else 'none', les_dt_interval=3, cfl=.567, dt_max=None,
                                  gamma=1.4, prandtl=.71, viscous_scheme='energy_stable')
            state = SimpleNamespace(q=torch.zeros(1, dtype=torch.float64), iteration=0, time=0.)
            solver = SimpleNamespace(config=cfg, state=state, _sponge_max=.01234, _cfl_spacing=(.125,.25,.125),
                                     _capture_step_cfl=True, _step_cfl_face=None, _volume_halo=object(), n_exchange=0,
                                     packets=[], observed=[], ib=None)
            def reduce(x, op):
                solver.packets.append(x.numel())
                z=x.clone();dist.all_reduce(z,op);return z
            solver._reduce=reduce
            def local(q):
                v=state.iteration
                return q.new_tensor((1 + rank*0.75 + v*.01, 2-rank*.25, .7+rank*.3, .05625 + rank*.025))
            solver._local_cfl=local
            def exchange(halo,q):
                assert halo is solver._volume_halo
                solver.n_exchange+=1
                return q.new_tensor([rank+state.iteration*.25])
            solver._exchange=exchange
            solver._max_diffusivity=lambda padded: padded.sum()*.125+.03125
            if wall_kind=='native' or (wall_kind=='mixed' and rank==1):
                solver.ib=RotorWallOwners.__new__(RotorWallOwners)
                solver.ib._constant_speed=0.34+rank*.075
            elif wall_kind in ('foreign','mixed'):
                def speed(t):
                    old = getattr(solver,'_les_dt_cache',None)
                    solver.observed.append((t,old,solver.n_exchange))
                    if les:assert old is not None
                    return .34+rank*.075 + .005*solver.n_exchange
                solver.ib=SimpleNamespace(maximum_wall_speed=speed)
            return solver

        for kind in ('native','foreign','mixed','absent'):
            for les in (False,True):
                a=factory(kind,les); b=factory(kind,les)
                for idx,it in enumerate((0,1,2,3,0,0,9)):
                    result=[]
                    for flag,s in (('0',a),('1',b)):
                        os.environ['PCC_CARTESIAN_PACKED_CFL']=flag
                        s.state.iteration=it;s.state.time=it*.05
                        s._capture_step_cfl=idx%2==0
                        s._step_cfl_face=None
                        if idx==5:s.config.dt_max=.00031
                        start=len(s.packets)
                        result.append(CartesianSolver3D.estimate_dt(s))
                        if flag=='1':assert len(s.packets)-start == (2 if kind in ('mixed','foreign') else 1)
                    assert struct.pack('<d',result[0])==struct.pack('<d',result[1])
                    assert a.observed==b.observed and a.n_exchange==b.n_exchange
                    assert getattr(a,'_les_dt_cache',None)==getattr(b,'_les_dt_cache',None)
                    if a._step_cfl_face is None:assert b._step_cfl_face is None
                    else:assert torch.equal(a._step_cfl_face,b._step_cfl_face)
                assert b._packed_cfl_calls==7 and b._packed_cfl_refreshes==a.n_exchange
    finally:
        dist.destroy_process_group()


def test_grouped_maxima_on_two_ranks(tmp_path):
    start_processes(_worker,args=(str(tmp_path/'rendezvous'),),nprocs=2,join=True,start_method='fork')


def test_joint_refresh_reuses_only_this_invocation_and_keeps_cached_step_rates():
    from pycartcaas.core3d.packed_cfl import reduced_components

    q = torch.tensor(1., dtype=torch.float64)
    cfg = SimpleNamespace(les_model='wale', les_dt_interval=10)
    s = SimpleNamespace(config=cfg, state=SimpleNamespace(q=q, iteration=0, time=0.),
                        _volume_halo=object(), _capture_step_cfl=True, ib=None)
    s._reduce = lambda values, op: values.clone()
    calls = []
    p = object()

    def joint(field):
        assert field is q
        calls.append('joint')
        return q.new_tensor([1., 2., 3., .01, .04]), p

    def local(field):
        calls.append('local')
        return q.new_tensor([2., 3., 4., .02])

    s._cfl_reductions = SimpleNamespace(joint_supported=lambda field: True, refresh=joint)
    s._local_cfl = local
    assert reduced_components(s) == (6., .04, None)
    assert s._step_cfl_face is p and s._les_dt_cache == (0, .04)
    s._step_cfl_face = None
    s.state.iteration = 1
    assert reduced_components(s) == (9., .04, None)
    assert s._step_cfl_face is None
    s.state.iteration = 10
    s._capture_step_cfl = False
    assert reduced_components(s) == (6., .04, None)
    assert s._step_cfl_face is None and calls == ['joint', 'local', 'joint']
