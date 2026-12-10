"""Distributed LES (DistributedSolver3D, gloo, 2 ranks) against the single-volume solver on CPU: the eddy-viscosity
prepare across slab boundaries (halo planes), the LES time-step limit (collective, refreshed every
les_dt_interval steps) and three SSPRK3 steps, for every SGS model."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d import CaseConfig3D, Solver3D, conservative
from pycartcaas.core3d.distributed import DistributedSolver3D


def _worker(rank, world, init_file, result_file):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + init_file, rank=rank, world_size=world)
    out = []
    try:
        for model in ('smagorinsky', 'wale', 'vreman'):
            c = CaseConfig3D(boundary_condition='sponge', nx=12, ny=11, nz=max(25, world * 7 + 1), length_x=3.,
                             length_y=2.75, length_z=6.25, ns_flag=1, viscous_scheme='energy_stable',
                             reference_velocity=.2, reynolds=50, periodic_axes=('x', 'y', 'z'), sponge_cells=0,
                             filter_sigma=.03, backend='torch', device='cpu', cfl=.2,
                             freestream_velocity=(.15, -.04, .06), les_model=model, les_dt_interval=2)
            solver = DistributedSolver3D.initialize(c)
            reference = Solver3D.initialize(replace(c, compile_rhs=False))
            b = reference.state.backend
            z, y, x = np.meshgrid(reference.state.z, reference.state.y, reference.state.x, indexing='ij')
            phase = 1.3 * x + .6 * y + .8 * z
            rho = 1 + .025 * np.sin(phase) + .005 * np.cos(5 * z)
            velocity = np.stack([c.velocity[i] + .05 * np.sin((i + 1) * phase) + .02 * np.cos(7 * z + i) for i in range(3)])
            pressure = 1 / c.gamma + .02 * np.cos(phase) + .006 * np.cos(9 * z + 2 * x)
            reference.state.q = conservative(b.asarray(rho), b.asarray(velocity), b.asarray(pressure), c.gamma, b)
            layout = solver.layout
            solver.state.q = reference.state.q[:, layout.z_start:layout.z_stop].clone()
            dt_ref, dt_dist = reference.estimate_dt(), solver.estimate_dt()
            assert abs(dt_ref - dt_dist) <= 2e-15 * dt_ref, (model, dt_ref, dt_dist)
            got = solver._rhs(solver.state.q)
            want = reference._rhs(reference.state.q)[:, layout.z_start:layout.z_stop]
            rhs_error = float((got - want).abs().max())
            assert rhs_error < 2e-13, (rank, model, 'rhs', rhs_error)
            difference = 0.0
            for _ in range(3):
                dt = min(solver.estimate_dt(), reference.estimate_dt()) * .8
                solver.step(dt)
                reference.step(dt)
                difference = float((solver.state.q - reference.state.q[:, layout.z_start:layout.z_stop]).abs().max())
                assert difference < 4e-13, (rank, model, difference)
            m = torch.tensor([rhs_error, difference], dtype=torch.float64)
            dist.all_reduce(m, op=dist.ReduceOp.MAX)
            out.append(dict(model=model, rhs=float(m[0]), step=float(m[1]), dt=dt_ref))
        dist.barrier()
        if rank == 0:
            Path(result_file).write_text(json.dumps(out))
    finally:
        dist.destroy_process_group()


def test_two_process_gloo_les_parity(tmp_path):
    mp.spawn(_worker, args=(2, str(tmp_path / 'init'), str(tmp_path / 'result.json')), nprocs=2, join=True)
    result = json.loads((tmp_path / 'result.json').read_text())
    assert [r['model'] for r in result] == ['smagorinsky', 'wale', 'vreman']
