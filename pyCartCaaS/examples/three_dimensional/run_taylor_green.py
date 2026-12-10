#!/usr/bin/env python
"""Taylor-Green vortex, Re = 1600, Ma = 0.1, periodic box [-pi L, pi L)^3: the DNS / LES test case of docs/LES_3D.md.

Initial condition (Brachet et al. 1983; test case of the International Workshops on High-Order CFD Methods):
    u =  V0 sin(x/L) cos(y/L) cos(z/L),  v = -V0 cos(x/L) sin(y/L) cos(z/L),  w = 0,
    p = p0 + rho0 V0^2 / 16 (cos(2x/L) + cos(2y/L)) (cos(2z/L) + 2),  uniform temperature T0 (rho = gamma p / T0),
with c0 = 1 (p0 = 1 / gamma, rho0 = 1), V0 = Ma, mu = rho0 V0 L / Re (constant law), Pr = 0.71.
Time unit t* = t V0 / L; the dissipation rate peaks near t* = 9.

Every --sample steps the run records, normalised by rho0 V0^2 (energy) and rho0 V0^3 / L (rates):
    E_k   = <rho |u|^2 / 2>,
    eps_w = 2 (mu / rho0) <rho |omega|^2 / 2>    (enstrophy-based, molecular),
    eps_t = <mu_t * 2 S:S> / rho0                 (resolved-strain dissipation of the eddy viscosity, LES only),
and at the end eps_k = -dE_k/dt* (central differences of the samples). The solver is the production path of the
3-D code (persistent low-memory SSPRK3, streamed fused CuTe energy kernels), single GPU.

    python examples/three_dimensional/run_taylor_green.py --n 64 --model wale --out output/tgv/n64_wale
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def build(args):
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.solver import Solver3D
    from pycartcaas.core3d.state import conservative
    from pycartcaas.backend import get_backend
    L, v0 = 1.0, args.mach
    side = 2 * math.pi * L
    execution = (dict(compile_rhs=False, low_memory_rk=True) if args.plain else
                 dict(compile_rhs=True, low_memory_rk=True, streamed_energy_rhs=True, persistent_rk_buffers=True,
                      fused_energy_kernels=True, energy_kernel_backend=args.energy_backend))
    config = CaseConfig3D(nx=args.n, ny=args.n, nz=args.n, length_x=side, length_y=side, length_z=side,
                          origin=(-math.pi * L,) * 3, periodic_axes=('x', 'y', 'z'), ns_flag=1,
                          viscous_scheme='energy_stable', reynolds=args.re, reference_velocity=v0,
                          reference_length=L, viscosity_law='constant', prandtl=0.71, mach=0.0,
                          freestream_velocity=(0.0, 0.0, 0.0), cfl=args.cfl, filter_sigma=args.filter_sigma,
                          backend='torch', device=args.device, les_model=args.model,
                          les_constant=args.constant, total_steps=10 ** 9, **execution)
    if args.distributed:
        from pycartcaas.core3d.distributed import DistributedSolver3D
        solver = DistributedSolver3D.initialize(config)
    else:
        solver = Solver3D.initialize(config)
    s = solver.state
    dev = s.q.device
    x = torch.as_tensor(s.x, dtype=torch.float64, device=dev).view(1, 1, -1)
    y = torch.as_tensor(s.y, dtype=torch.float64, device=dev).view(1, -1, 1)
    z = torch.as_tensor(s.z, dtype=torch.float64, device=dev).view(-1, 1, 1)
    gamma = config.gamma
    p0 = 1.0 / gamma
    u = v0 * torch.sin(x / L) * torch.cos(y / L) * torch.cos(z / L)
    v = -v0 * torch.cos(x / L) * torch.sin(y / L) * torch.cos(z / L)
    w = torch.zeros_like(u * v)
    u, v = u.expand_as(w), v.expand_as(w)
    p = p0 + v0 * v0 / 16.0 * (torch.cos(2 * x / L) + torch.cos(2 * y / L)) * (torch.cos(2 * z / L) + 2.0)
    p = p.expand_as(w)
    rho = gamma * p                      # T = gamma p / rho = 1 everywhere
    q = conservative(rho, torch.stack([u, v, w]), p, gamma, get_backend('torch', args.device))
    s.q.copy_(q.contiguous())
    return config, solver


D6_WEIGHTS = (1.0 / 60.0, -9.0 / 60.0, 45.0 / 60.0)      # f'(0) = sum_k w_k (f_k - f_-k) / h, k = 3, 2, 1


def _padded_gradient(padded, halo, config):
    """Sixth-order central velocity gradient on the owned planes of a z-padded slab (periodic x, y; z from halos)."""
    from pycartcaas.core3d.state import primitive
    rho_p, vel_p, _ = primitive(padded, config.gamma)
    n = padded.shape[1] - 2 * halo
    hx, hy, hz = config.spacing
    owned = slice(halo, halo + n)
    g = [[None] * 3 for _ in range(3)]
    for i in range(3):
        f = vel_p[i]
        fo = f[owned]
        for j, (axis, h) in enumerate(((2, hx), (1, hy))):
            acc = 0
            for k, w in zip((3, 2, 1), D6_WEIGHTS):
                acc = acc + w * (torch.roll(fo, -k, dims=axis) - torch.roll(fo, k, dims=axis))
            g[i][j] = acc / h
        acc = 0
        for k, w in zip((3, 2, 1), D6_WEIGHTS):
            acc = acc + w * (f[halo + k:halo + k + n] - f[halo - k:halo - k + n])
        g[i][2] = acc / hz
    return rho_p[owned], vel_p[:, owned], g


def statistics(q, config, solver=None):
    """Volume averages; with a distributed solver the gradient uses fresh halo planes and the sums are reduced
    over the ranks (collective: every rank calls it)."""
    from pycartcaas.core3d.energy_viscosity import D6
    from pycartcaas.core3d.numerics import spatial_derivative
    from pycartcaas.core3d.state import primitive
    from pycartcaas.core3d import sgs
    v0 = config.reference_velocity
    distributed = solver is not None and hasattr(solver, 'layout')
    if distributed:
        rho, vel, g = _padded_gradient(solver.refresh_halos(), solver.layout.halo_width, config)
        p = primitive(q, config.gamma)[2]
    else:
        rho, vel, p = primitive(q, config.gamma)
        g = [[spatial_derivative(vel[i], config, j, coefficients=D6) for j in range(3)] for i in range(3)]
    wx, wy, wz = g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]
    sums = [(0.5 * rho * (vel * vel).sum(0)).sum(), (0.5 * rho * (wx * wx + wy * wy + wz * wz)).sum()]
    les = sgs.les_active(config)
    if les:
        mu_t = sgs.eddy_viscosity(rho, g, config)
        s2 = sum((0.5 * (g[i][j] + g[j][i])) ** 2 for i in range(3) for j in range(3))
        sums += [(mu_t * 2.0 * s2).sum(), mu_t.sum()]
    totals = torch.stack([torch.as_tensor(v, dtype=torch.float64, device=q.device) for v in sums])
    extrema = torch.stack([-p.min(), -rho.min()] + ([mu_t.max()] if les else []))
    if distributed:
        import torch.distributed as dist
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(extrema, op=dist.ReduceOp.MAX)
    count = config.nx * config.ny * config.nz
    totals = (totals / count).tolist()
    extrema = extrema.tolist()
    nu = config.viscosity                # rho0 = 1
    rate = v0 ** 3 / config.reference_length
    out = {'Ek': totals[0] / v0 ** 2, 'eps_w': 2 * nu * totals[1] / rate, 'p_min': -extrema[0],
           'rho_min': -extrema[1]}
    if les:
        out['eps_t'] = totals[2] / rate
        out['mut_over_mu_mean'] = totals[3] / nu
        out['mut_over_mu_max'] = extrema[2] / nu
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n', '--cells', dest='n', type=int, default=64, help='cells per side (--cells under torchrun)')
    ap.add_argument('--model', default='none', choices=('none', 'smagorinsky', 'wale', 'vreman'))
    ap.add_argument('--constant', type=float, default=None)
    ap.add_argument('--re', type=float, default=1600.0)
    ap.add_argument('--mach', type=float, default=0.1)
    ap.add_argument('--cfl', type=float, default=0.5)
    ap.add_argument('--filter-sigma', type=float, default=0.01)
    ap.add_argument('--t-end', type=float, default=20.0, help='end time in t* = t V0 / L')
    ap.add_argument('--sample', type=int, default=20, help='steps between samples')
    ap.add_argument('--print-every', type=int, default=20, help='samples between progress lines')
    ap.add_argument('--energy-backend', default='cute_dsl', choices=('cute_dsl', 'triton'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--plain', action='store_true', help='reference Torch operators (no compile / fused kernels; CPU ok)')
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--distributed', action='store_true',
                    help='z slabs over the ranks of torch.distributed.run (NCCL on CUDA, Gloo on CPU)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    from pycartcaas.core3d.sgs import model_constant
    rank, world = 0, 1
    if args.distributed:
        import os
        import torch.distributed as dist
        if not dist.is_initialized():
            cuda = args.device.startswith('cuda')
            if cuda:
                torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
            dist.init_process_group('nccl' if cuda else 'gloo')
        rank, world = dist.get_rank(), dist.get_world_size()
    args.out.mkdir(parents=True, exist_ok=True)
    config, solver = build(args)
    t_scale = config.reference_length / config.reference_velocity
    t_end = args.t_end * t_scale
    samples = []

    def record():
        row = statistics(solver.state.q, config, solver if args.distributed else None)
        row['t'] = solver.state.time / t_scale
        row['step'] = solver.state.iteration
        samples.append(row)

    record()
    sync = torch.cuda.synchronize if torch.cuda.is_available() and args.device.startswith('cuda') else (lambda: None)
    sync()
    started = time.perf_counter()
    timed_from, timed_steps = None, 0
    while solver.state.time < t_end - 1e-12 and (args.max_steps is None or solver.state.iteration < args.max_steps):
        dt = min(solver.estimate_dt(), t_end - solver.state.time)
        solver.step(dt=dt, diagnostics=False)
        if solver.state.iteration == 20:          # exclude compilation from the timing
            sync()
            timed_from = time.perf_counter()
        elif timed_from is not None:
            timed_steps += 1
        if solver.state.iteration % args.sample == 0:
            record()
            r = samples[-1]
            if len(samples) % args.print_every or rank:
                continue
            print(f"step {r['step']:6d} t* {r['t']:7.3f} Ek {r['Ek']:.6f} eps_w {r['eps_w']:.6f}"
                  + (f" eps_t {r['eps_t']:.6f} mut/mu max {r['mut_over_mu_max']:.2f}" if 'eps_t' in r else ''),
                  flush=True)
    if samples[-1]['step'] != solver.state.iteration:
        record()
    sync()
    elapsed = time.perf_counter() - started
    per_step = (time.perf_counter() - timed_from) / max(1, timed_steps) if timed_from else float('nan')
    t = np.array([r['t'] for r in samples])
    ek = np.array([r['Ek'] for r in samples])
    eps_k = np.full_like(ek, np.nan)
    eps_k[1:-1] = -(ek[2:] - ek[:-2]) / (t[2:] - t[:-2])
    for row, value in zip(samples, eps_k):
        row['eps_k'] = None if not np.isfinite(value) else float(value)
    peak = int(np.nanargmax(eps_k)) if np.isfinite(eps_k).any() else 0
    summary = {'case': 'taylor_green', 'n': args.n, 'model': args.model,
               'constant': None if args.model == 'none' else model_constant(config),
               're': args.re, 'mach': args.mach, 'cfl': args.cfl, 'filter_sigma': args.filter_sigma,
               'energy_backend': args.energy_backend, 'steps': solver.state.iteration, 'wall_seconds': elapsed,
               'ms_per_step': 1000 * per_step, 'cells': args.n ** 3,
               'device': torch.cuda.get_device_name() if sync is not None and args.device.startswith('cuda') else 'cpu',
               'fast_division_redos': getattr(solver, 'fast_division_redos', 0),
               'ranks': world, 'eps_k_peak': float(eps_k[peak]), 't_eps_k_peak': float(t[peak]),
               'eps_w_peak': float(max(r['eps_w'] for r in samples)),
               't_eps_w_peak': float(samples[int(np.argmax([r['eps_w'] for r in samples]))]['t']),
               'Ek_end': float(ek[-1]), 'samples': samples}
    if rank == 0:
        (args.out / 'tgv.json').write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != 'samples'}, indent=1), flush=True)
    if args.distributed:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    return summary


if __name__ == '__main__':
    main()
