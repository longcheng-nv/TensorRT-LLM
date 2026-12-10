#!/usr/bin/env python
"""Turbulent channel flow with wall-modelled LES (WMLES) at immersed-boundary walls: the WMLES test of docs/LES_3D.md.

Walls are two planes of IB markers at y = -delta and y = +delta (normals into the channel) in a box periodic in x, y
and z; a thin fictitious layer outside the walls (|y| > delta) closes the y period and is neither forced nor wall
modelled. The flow is driven by a constant mean pressure gradient (body force f = u_tau^2 / delta inside the
channel), so that in statistically steady state the wall shear stress is tau_w = rho u_tau^2 with the nominal
Re_tau = u_tau delta / nu. Walls: ``--wall model`` (EquilibriumWallModel: no penetration + Spalding wall stress from
the velocity at ``--probe-cells`` cells from the wall) or ``--wall noslip`` (the plain IB no-slip projection, the
under-resolved reference). SGS model: ``--model`` (default WALE). With the wall model the molecular and eddy
viscosity are kept only for |y| <= delta - 3 h (``--viscous-band-cells``): the wall model supplies the wall shear,
and the normal-only immersed boundary would otherwise let viscous and subgrid stresses carry momentum across the wall
into the fictitious fluid behind it. The default modelled planes also reflect crossing Euler fluxes and filter each
side independently. An explicit wall-refinement request reduces the near-wall spacing h used for the default probe,
stress position and viscous band. Fixed physical lengths can be supplied for a controlled mesh study.

Statistics over the last ``--average-fraction`` of the run: the plane- and time-averaged streamwise velocity U(y),
the wall-model friction velocity, the IB wall load against the driving force, U_b, and the derived
u+(y+), U_b+ = U_b / u_tau, C_f = 2 / U_b+^2 against Dean's correlation C_f = 0.073 Re_b^-1/4 (Re_b = 2 delta U_b /
nu) and the log law u+ = ln(y+) / 0.41 + 5.2. The separate C_f_load uses the measured mean wall force in its numerator.

    python examples/three_dimensional/run_channel_wmles.py --out output/channel/wm --eddy-times 30
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def reichardt(yplus, kappa=0.41):
    return (np.log(1 + kappa * yplus) / kappa
            + 7.8 * (1 - np.exp(-yplus / 11.0) - yplus / 11.0 * np.exp(-yplus / 3.0)))


def build(args):
    from pycartcaas.backend import get_backend
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.ib import ImmersedBoundary3D
    from pycartcaas.core3d.mesh import wall_config, wall_ib_spacing
    from pycartcaas.core3d.solver import Solver3D
    from pycartcaas.core3d.state import conservative
    from pycartcaas.core3d.wall_model import EquilibriumWallModel
    delta, h = 1.0, 2.0 / args.cells
    nx, nz = args.nx, args.nz
    ny = args.cells + 2 * args.outside
    u_tau = args.u_tau
    sealed = getattr(args, "wall_interface", "impermeable") == "impermeable" and args.wall == "model"
    band = args.viscous_band_cells if args.viscous_band_cells is not None else ((3 if sealed else 2) if args.wall == 'model' else 0)
    ratio = getattr(args, "wall_refine", 1)
    target = getattr(args, "wall_y_plus", None)
    option = None
    if ratio > 1 or target is not None:
        option = dict(axes="y", ratio=ratio, padding=getattr(args, "refine_padding", 3),
                      transition=getattr(args, "refine_transition", 6), regions={"y": [[-delta, -delta], [delta, delta]]})
        if target is not None:
            option.update(target_y_plus=target, u_tau=u_tau, nu=u_tau*delta/args.re_tau)
    from dataclasses import replace
    execution = (dict(compile_rhs=False, low_memory_rk=True) if args.plain else
                 dict(compile_rhs=True, low_memory_rk=True, streamed_energy_rhs=True, persistent_rk_buffers=True,
                      fused_energy_kernels=True, energy_kernel_backend='cute_dsl'))
    config = CaseConfig3D(nx=nx, ny=ny, nz=nz, length_x=getattr(args, "length_x", None) or nx*h,
                          length_y=ny*h, length_z=getattr(args, "length_z", None) or nz*h,
                          origin=(0.0, -ny * h / 2, 0.0), periodic_axes=('x', 'y', 'z'), ns_flag=1,
                          viscous_scheme='energy_stable', reynolds=args.re_tau, reference_velocity=u_tau,
                          reference_length=delta, viscosity_law='constant', prandtl=0.71, mach=0.0,
                          freestream_velocity=(0.0, 0.0, 0.0), cfl=args.cfl, filter_sigma=args.filter_sigma,
                          backend='torch', device=args.device, les_model=args.model,
                          body_force=(u_tau * u_tau / delta, 0.0, 0.0),
                          body_force_bounds=(-1e30, 1e30, -delta, delta, -1e30, 1e30), total_steps=10 ** 9,
                          channel_wall_planes=("y", -delta, delta) if sealed else None,
                          wall_refinement=option, **execution)
    config = wall_config(config)
    normal_h = wall_ib_spacing(config)[1] if option else h
    band_width = getattr(args, "viscous_band_width", None)
    if band_width is None:
        band_width = band*normal_h
    if band_width < 0 or band_width >= delta:
        raise ValueError("viscous band width must be in [0, delta)")
    if band_width:
        config = replace(config, viscous_bounds=(-1e30, 1e30, -delta+band_width, delta-band_width, -1e30, 1e30))
    state_solver = Solver3D.initialize(config)
    s = state_solver.state
    xs, ys, zs = (np.asarray(a, dtype=np.float64) for a in (s.x, s.y, s.z))
    # Two marker planes on the x / z cell-centre lattice, normals into the channel.
    gx, gz = np.meshgrid(xs, zs, indexing='ij')
    lower = np.column_stack((gx.ravel(), np.full(gx.size, -delta), gz.ravel()))
    upper = np.column_stack((gx.ravel(), np.full(gx.size, delta), gz.ravel()))
    points = np.vstack((lower, upper))
    normals = np.vstack((np.tile([0., 1., 0.], (gx.size, 1)), np.tile([0., -1., 0.], (gx.size, 1))))
    areas = np.full(len(points), (config.length_x/nx)*(config.length_z/nz))
    mesh = SimpleNamespace(vertex_quadrature=lambda: (points, normals, areas), metadata={})
    probe_height = getattr(args, "probe_height", None)
    if probe_height is None:
        probe_height = args.probe_cells*normal_h
    offset = getattr(args, "stress_offset", None)
    if offset is None and sealed:
        offset = 1.5*normal_h  # distribution_flag=3, wall normal along y
    wall_model = (EquilibriumWallModel(config, probe_height, stress_offset=offset) if args.wall == 'model' else None)
    ib = ImmersedBoundary3D(mesh, (xs, ys, zs), ns_flag=1, distribution_flag=3, density_mode=args.density_mode,
                            linear_solver=args.ib_solver, periodic_axes=('x', 'y', 'z'), wall_model=wall_model,
                            local_spacing=wall_ib_spacing(config))
    solver = Solver3D(s, ib)
    # Initial state: Reichardt mean profile inside the channel, rest outside, random perturbations.
    rng = np.random.default_rng(args.seed)
    nu = config.viscosity
    dist = delta - np.abs(ys)
    profile = np.where(dist > 0, u_tau * reichardt(np.maximum(dist, 0) * u_tau / nu), 0.0)
    inside = (np.abs(ys) < delta).astype(np.float64)
    shape = (nz, len(ys), nx)
    u = np.broadcast_to(profile[None, :, None], shape).copy()
    bulk = float(np.average(profile[inside > 0], weights=channel_widths(config)[inside > 0]))
    noise = args.noise * bulk * inside[None, :, None]
    u += noise * rng.standard_normal(shape)
    v = noise * rng.standard_normal(shape)
    w = noise * rng.standard_normal(shape)
    rho = np.ones(shape)
    p = np.full(shape, 1.0 / config.gamma)
    q = conservative(torch.tensor(rho), torch.tensor(np.stack([u, v, w])), torch.tensor(p), config.gamma,
                     get_backend('torch', 'cpu'))
    initial_file=getattr(args,"initial_q",None)
    if initial_file is not None:
        initial=np.load(initial_file,allow_pickle=False)
        if initial.shape!=tuple(s.q.shape) or not np.isfinite(initial).all():
            raise ValueError("initial_q must contain a finite conservative field on the resolved grid")
        q=torch.as_tensor(initial)
    s.q.copy_(q.to(s.q.device))
    solver._validate(s.q)
    solver.project_initial_boundary()
    return config, solver, ys


def channel_widths(config):
    from pycartcaas.core3d.mesh import mesh_axes
    axes = mesh_axes(config)
    return axes[1].metric*config.spacing[1] if axes else np.full(config.ny, config.spacing[1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--wall', choices=('model', 'noslip'), default='model')
    ap.add_argument('--model', default='wale', choices=('none', 'smagorinsky', 'wale', 'vreman'))
    ap.add_argument('--re-tau', type=float, default=2000.0)
    ap.add_argument('--u-tau', type=float, default=0.01)
    ap.add_argument('--cells', type=int, default=40, help='cells across the channel (2 delta)')
    ap.add_argument('--outside', type=int, default=8, help='fictitious cells beyond each wall')
    ap.add_argument('--nx', type=int, default=128)
    ap.add_argument('--nz', type=int, default=64)
    ap.add_argument('--probe-cells', type=float, default=3.0)
    ap.add_argument('--wall-interface', choices=('impermeable','legacy'), default='impermeable',
                    help='Euler stencil and filter treatment at the modelled channel planes')
    ap.add_argument('--wall-refine', type=int, choices=(1,2,4,8), default=1)
    ap.add_argument('--wall-y-plus', type=float, help='nominal first-cell y+ target, subject to an 8x cap')
    ap.add_argument('--refine-padding', type=int, default=3)
    ap.add_argument('--refine-transition', type=int, default=6)
    ap.add_argument('--length-x', type=float)
    ap.add_argument('--length-z', type=float)
    ap.add_argument('--initial-q', type=Path, help='conservative [5,nz,ny,nx] NPY at physical time zero')
    ap.add_argument('--stress-offset', type=float, help='fixed physical offset for depositing wall stress')
    ap.add_argument('--probe-height', type=float, help='fixed physical wall-model sampling height')
    ap.add_argument('--viscous-band-width', type=float, help='fixed physical viscous exclusion width')
    ap.add_argument('--viscous-band-cells', type=int, default=None,
                    help='molecular and eddy viscosity only for |y| <= delta - n h (default: 3 with impermeable walls, 2 with legacy walls, '
                         '0 = everywhere with no-slip): the wall model supplies the wall shear, so no viscous flux may '
                         'cross the wall into the fictitious fluid behind it')
    ap.add_argument('--cfl', type=float, default=0.5)
    ap.add_argument('--filter-sigma', type=float, default=0.01)
    ap.add_argument('--noise', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--eddy-times', type=float, default=30.0, help='run length in delta / u_tau')
    ap.add_argument('--average-fraction', type=float, default=0.5)
    ap.add_argument('--sample', type=int, default=20)
    ap.add_argument('--ib-solver', default='torch_resident', choices=('direct', 'cg', 'torch', 'torch_resident'),
                    help='IB linear solver (torch_resident: the whole projection on the device of the state)')
    ap.add_argument('--density-mode', default='momentum', choices=('momentum', 'exact'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    config, solver, ys = build(args)
    delta, u_tau, nu = 1.0, args.u_tau, config.viscosity
    t_end = args.eddy_times * delta / u_tau
    t_avg = (1.0 - args.average_fraction) * t_end
    inside = torch.as_tensor(np.abs(ys) < delta, device=solver.state.q.device)
    widths = channel_widths(config)
    weights = torch.as_tensor(widths[np.abs(ys) < delta], device=solver.state.q.device)
    profile_sum = torch.zeros(len(ys), dtype=torch.float64, device=solver.state.q.device)
    count, history = 0, []
    u_tau_sum, force_sum, force_count = 0.0, 0.0, 0
    started = time.perf_counter()
    sync = torch.cuda.synchronize if solver.state.q.is_cuda else (lambda: None)
    timed_from, timed_steps = None, 0
    while solver.state.time < t_end - 1e-12 and (args.max_steps is None or solver.state.iteration < args.max_steps):
        dt = min(solver.estimate_dt(), t_end - solver.state.time)
        diag = solver.step(dt=dt, diagnostics=False)
        if solver.state.iteration == 20:          # exclude compilation and the LU factorisation from the timing
            sync()
            timed_from = time.perf_counter()
        elif timed_from is not None:
            timed_steps += 1
        q = solver.state.q
        if solver.state.iteration % args.sample == 0:
            u = (q[1] / q[0]).mean(dim=(0, 2))
            ub = float(torch.dot(u[inside], weights)/weights.sum())
            wm = diag.get('wall_model', {})
            row = {'step': solver.state.iteration, 't_eddy': solver.state.time * u_tau / delta, 'U_b': ub,
                   'force_x': float(diag['force'][0]), 'u_tau_model': wm.get('u_tau_mean')}
            history.append(row)
            if solver.state.time >= t_avg:
                profile_sum += u
                count += 1
                force_sum += row['force_x']
                force_count += 1
                if row['u_tau_model'] is not None:
                    u_tau_sum += row['u_tau_model']
            if solver.state.iteration % (args.sample * 50) == 0:
                print(f"step {row['step']:7d} t u_tau/delta {row['t_eddy']:7.2f} U_b {ub:.5f} "
                      f"Fx {row['force_x']:.4e} u_tau(model) {row['u_tau_model']}", flush=True)
    sync()
    elapsed = time.perf_counter() - started
    per_step = (time.perf_counter() - timed_from) / max(1, timed_steps) if timed_from else float('nan')
    profile = (profile_sum / max(count, 1)).cpu().numpy()
    channel = np.abs(ys) < delta
    u_bulk = float(np.average(profile[channel],weights=widths[channel])) if count else float('nan')
    driving = u_tau * u_tau / delta * float(widths[channel].sum() * config.length_x * config.length_z)
    # wall-load friction velocity: the mean x force on the walls per wall area
    wall_area = 2 * config.length_x * config.length_z
    f_mean = force_sum / max(force_count, 1)
    u_tau_load = math.sqrt(max(f_mean, 0.0) / wall_area) if force_count else float('nan')
    u_tau_mean_model = u_tau_sum / max(force_count, 1) if args.wall == 'model' and force_count else None
    re_b = 2 * delta * u_bulk / nu
    cf_dean = 0.073 * re_b ** -0.25
    ub_plus = u_bulk / u_tau
    first_yplus = float(np.min(delta-np.abs(ys[channel]))*u_tau/nu)
    yplus = (ys[channel] + delta) * u_tau / nu
    summary = {'case': 'channel_wmles', 'wall': args.wall, 'model': args.model, 're_tau_nominal': args.re_tau,
               'cells_across': args.cells, 'grid': [args.nx, len(ys), args.nz], 'probe_cells': args.probe_cells,
        'viscous_bounds': config.viscous_bounds,
               'h_plus': widths[channel].min() * u_tau / nu, 'eddy_times': args.eddy_times,
               'average_from_eddy_time': t_avg * u_tau / delta, 'samples_averaged': count,
               'U_b': u_bulk, 'U_b_plus': ub_plus, 'Re_b': re_b,  'C_f': 2.0 / ub_plus ** 2, 'C_f_load': 2*u_tau_load**2/u_bulk**2,
               'wall_interface': args.wall_interface, 'initial_q': args.initial_q.name if args.initial_q else None, 'first_cell_y_plus': first_yplus,
               'stress_offset': solver.ib.wall_model.stress_offset if solver.ib.wall_model else None,
               'probe_height': solver.ib.wall_model.height if solver.ib.wall_model else None,
               'wall_refinement': json.loads(config.wall_refinement) if config.wall_refinement else None,
               'peak_gpu_MiB': torch.cuda.max_memory_allocated()/2**20 if solver.state.q.is_cuda else None,
               'C_f_dean': cf_dean, 'U_b_plus_dean': math.sqrt(2.0 / cf_dean),
               'u_tau_from_wall_load': u_tau_load, 'u_tau_model_mean': u_tau_mean_model,
               'wall_force_over_driving_force': f_mean / driving if driving else None,
               'steps': solver.state.iteration, 'wall_seconds': elapsed, 'ms_per_step': 1000 * per_step,
               'ib_solver': args.ib_solver, 'density_mode': args.density_mode,
               'device': torch.cuda.get_device_name() if solver.state.q.is_cuda else 'cpu',
               'profile': {'y': ys.tolist(), 'U': profile.tolist()},
               'yplus_lower': yplus.tolist(), 'uplus_lower': (profile[channel] / u_tau).tolist(),
               'history': history}
    (args.out / 'channel.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('profile', 'history', 'yplus_lower',
                                                                     'uplus_lower')}, indent=1), flush=True)
    return summary


if __name__ == '__main__':
    main()
