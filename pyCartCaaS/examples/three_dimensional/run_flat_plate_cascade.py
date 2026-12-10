#!/usr/bin/env python
"""Unsteady flat-plate cascade (Euler, immersed-boundary plates): harmonic blade vibration, convected gusts and
incident acoustic waves, first-harmonic blade loading and acoustic modes.

Geometry (axial frame, lengths in chords c = 1): N zero-thickness flat plates, blade n with its leading edge at
(0, Y0 + n s), chord direction t = (cos zeta, sin zeta) (stagger zeta from the axial direction X), normal
n = (-sin zeta, cos zeta); uniform mean flow U t at zero incidence (Mach M, sound speed 1, rho0 = 1). The pitchwise
direction Y is periodic over N s, so the interblade phase angle sigma (blade n moves with exp(i n sigma)) must
satisfy N sigma = 0 mod 2 pi; a thin periodic z span of eight cells makes the problem two-dimensional. Inflow and
outflow use Euler-form nonlinear PML by default. A prescribed incident wave
enters through its incoming face. The historical sponge is selectable.

Excitations (time dependence exp(i omega t), reduced frequency lambda = omega c / U, small amplitude epsilon):
    bending   blade velocity normal to the chord  dh/dt = epsilon U exp(i(omega t + n sigma));
    torsion   rotation about the leading edge     alpha = epsilon exp(i(omega t + n sigma)) (trailing edge to +n);
    gust      convected vortical gust, normal velocity v = epsilon U exp(i(omega t - omega x / U)) along blade 0's
              chord (x from its leading edge), solenoidal, phase exp(i n sigma) on blade n;
    wave_up / wave_down   the r = 0 cascade acoustic mode (pitchwise wavenumber -sigma / s in Y) propagating
              upstream / downstream, pressure epsilon rho0 U^2 at blade 0's leading edge.
Vibrating blades stay at their mean position: the wall carries the linearised (transpiration) normal velocity
w = dh/dt + x dalpha/dt + U alpha, which is what a small-amplitude theory imposes.

Results (complex first harmonics over the last --average-periods periods, per unit excitation, blade 0's phase):
    force   F_n / (rho0 U^2 c)    (normal to the chord, +n)        per blade and the blade average;
    moment  M / (rho0 U^2 c^2)    (about the leading edge, positive with alpha);
    jump    (p+ - p-) / (rho0 U^2) along the chord (+ = the +n side), from the stage-weighted marker forces;
    up / down   outgoing r = 0 mode pressure / (rho0 U^2) at blade 0's leading edge (incident wave removed),
and the first-harmonic pressure field. Written to <out>/cascade.json and <out>/field.npz.

    python examples/three_dimensional/run_flat_plate_cascade.py --s-over-c 1 --stagger 45 --mach 0.7 --lam 1 \\
        --sigma 90 --excitation torsion --out output/cascade/verdon_torsion
"""
import argparse
import cmath
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

EXCITATIONS = ('bending', 'torsion', 'gust', 'wave_up', 'wave_down')


def blade_count(sigma_deg, limit=36):
    """Smallest N with N sigma = 0 mod 360 (sigma a multiple of 360/N)."""
    frac = Fraction(sigma_deg / 360.0).limit_denominator(limit)
    if abs(float(frac) * 360.0 - sigma_deg) > 1e-9:
        raise ValueError(f'sigma = {sigma_deg} deg is not a multiple of 360/N for N <= {limit}')
    return max(frac.denominator, 1)


from examples.cascade_harmonics import acoustic_axial_wavenumbers


def absorbing_layer_check(omega, ky0, s_c, velocity, sponge, modes=3, min_ratio=0.5):
    """Cut-on acoustic modes r = -modes..modes (pitchwise wavenumber ky0 + 2 pi r / s) and the longest axial
    wavelength the absorbing layers have to take. Sponges much shorter than that wavelength reflect it (e.g. a 3-chord
    sponge returned 22-49 % of a 28.7-chord wave); at low reduced frequency the r = 0 mode of a small interblade phase
    angle is cut on with an axial wavelength that grows as the frequency falls, so the layers must grow with it."""
    cut_on = []
    for r in range(-modes, modes + 1):
        ky = ky0 + 2 * math.pi * r / s_c
        roots = acoustic_axial_wavenumbers(omega, ky, velocity)
        if roots is not None:
            cut_on.append(dict(r=r, ky=float(ky),
                               axial_wavelengths=[float(2 * math.pi / abs(k)) if k else float('inf') for k in roots]))
    longest = max((w for m in cut_on for w in m['axial_wavelengths']), default=None)
    ratio = None if longest is None else float(sponge / longest)
    return dict(cut_on_modes=cut_on, longest_axial_wavelength=longest, sponge_over_longest=ratio,
                ok=bool(ratio is None or ratio >= min_ratio), min_ratio=float(min_ratio))


def activity_regions(x, y, les, t_hat, n_hat, span_y, h):
    """Cells (y, x) by position relative to the nearest blade (chord coordinate xi along t_hat from the leading edge,
    normal distance eta; periodic in Y over span_y): within 3h of a chord line the leading edge |xi| <= 0.1, the chord
    0.1 < xi < 0.9, the trailing edge |xi - 1| <= 0.1 and the wake xi > 1.1; everything else is 'elsewhere'. The band
    edge carries a relative tolerance: on grids where 3h is not exact in binary (h = 1/65) the cell rows exactly 3h
    from an unstaggered chord would otherwise fall outside the band by round-off."""
    X, Y = np.meshgrid(x, y)
    xi = np.full(X.shape, np.inf)
    eta = np.full(X.shape, np.inf)
    for le in les:
        dy = (Y - le[1] + span_y / 2) % span_y - span_y / 2
        dx = X - le[0]
        a = dx * t_hat[0] + dy * t_hat[1]
        b = dx * n_hat[0] + dy * n_hat[1]
        closer = np.abs(b) < np.abs(eta)
        xi = np.where(closer, a, xi)
        eta = np.where(closer, b, eta)
    band = np.abs(eta) <= 3 * h * (1 + 1e-9)
    regions = {'leading_edge': band & (np.abs(xi) <= 0.1), 'chord': band & (xi > 0.1) & (xi < 0.9),
               'trailing_edge': band & (np.abs(xi - 1.0) <= 0.1), 'wake': band & (xi > 1.1)}
    regions['elsewhere'] = ~(regions['leading_edge'] | regions['chord'] | regions['trailing_edge'] | regions['wake'])
    return regions


def build(args):
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.ib import ImmersedBoundary3D
    from pycartcaas.core3d.incident import PlaneWaveIncidence, acoustic_wave, vortical_gust
    from pycartcaas.core3d.solver import Solver3D
    s_c, zeta, mach, lam = args.s_over_c, math.radians(args.stagger), args.mach, args.lam
    sigma = math.radians(args.sigma)
    n_blades = args.blades or blade_count(args.sigma)
    if (n_blades * args.sigma) % 360.0 > 1e-9 and 360.0 - (n_blades * args.sigma) % 360.0 > 1e-9:
        raise ValueError('blades * sigma must be a multiple of 360 deg')
    h = 1.0 / args.cells_per_chord
    t_hat = np.array([math.cos(zeta), math.sin(zeta), 0.0])
    n_hat = np.array([-math.sin(zeta), math.cos(zeta), 0.0])
    U = mach
    velocity = (float(U * t_hat[0]), float(U * t_hat[1]), 0.0)
    omega = lam * U
    # Legacy --sponge / --sponge-strength explicitly select the historical boundary.
    legacy_sponge = args.sponge is not None or args.sponge_strength is not None
    boundary = getattr(args, 'boundary_condition', None) or ('sponge' if legacy_sponge else 'nonlinear_pml')
    length = getattr(args, 'layer_length', None)
    if boundary == 'nonlinear_pml' and legacy_sponge:
        raise ValueError('Use --layer-length and --pml-sigma-max for nonlinear_pml')
    if args.sponge is not None and length is not None:
        raise ValueError('Specify the layer thickness once')
    if length is None:
        length = 3.0 if args.sponge is None else args.sponge
    if not math.isfinite(length) or length <= 0:
        raise ValueError('Layer length must be finite and positive')
    cells = int(round(length / h))
    if cells == 0 or (boundary == 'nonlinear_pml' and getattr(args,'pml_sigma_max',20.) <= 0):
        raise ValueError('The selected absorbing layer needs a positive thickness and damping')
    x_lo = -args.upstream - cells * h
    x_hi = math.cos(zeta) + args.downstream + cells * h
    nx = int(math.ceil((x_hi - x_lo) / h))
    ny = int(round(n_blades * s_c / h))
    if abs(ny * h - n_blades * s_c) > 1e-9:
        raise ValueError('choose --cells-per-chord so that the pitch is a whole number of cells')
    nz = 8
    execution = (dict(compile_rhs=False, low_memory_rk=True) if args.plain else
                 dict(compile_rhs=True, low_memory_rk=True))
    config = CaseConfig3D(nx=nx, ny=ny, nz=nz, length_x=nx * h, length_y=ny * h, length_z=nz * h,
                          origin=(x_lo, 0.0, 0.0), periodic_axes=('y', 'z'), ns_flag=0, mach=mach,
                          freestream_velocity=velocity, boundary_condition=boundary, sponge_cells=cells,
                          pml_cells=cells if boundary == 'nonlinear_pml' else None,
                          pml_sigma_max=getattr(args, 'pml_sigma_max', 20.), pml_exponent=getattr(args, 'pml_exponent', 4.),
                          sponge_strength=4. if args.sponge_strength is None else args.sponge_strength,
                          cfl=args.cfl, filter_sigma=args.filter_sigma,
                          dc_filter_enabled=args.dc_filter, dc_filter_threshold=args.dc_threshold,
                          dc_filter_scale=args.dc_scale,
                          backend='torch', device=args.device, total_steps=10 ** 9, **execution)
    solver0 = Solver3D.initialize(config)
    state = solver0.state
    xs, ys, zs = (np.asarray(a, dtype=np.float64) for a in (state.x, state.y, state.z))
    # markers: chord stations (trapezoid areas) x eight z rows (cell centres)
    m_chord = int(math.ceil(1.0 / (h / args.marker_ratio))) + 1
    chord = np.linspace(0.0, 1.0, m_chord)
    ds = np.full(m_chord, 1.0 / (m_chord - 1))
    ds[0] = ds[-1] = 0.5 / (m_chord - 1)
    y0 = args.y0 * s_c
    les = np.array([[0.0, y0 + n * s_c, 0.0] for n in range(n_blades)])
    pts, nrm, areas, blade_of, station_of = [], [], [], [], []
    for n in range(n_blades):
        for k, z in enumerate(zs):
            for j, xc in enumerate(chord):
                pts.append(les[n] + xc * t_hat + np.array([0.0, 0.0, z]))
                nrm.append(n_hat)
                areas.append(ds[j] * h)
                blade_of.append(n)
                station_of.append(j)
    pts, nrm, areas = np.array(pts), np.array(nrm), np.array(areas)
    blade_of, station_of = np.array(blade_of), np.array(station_of)
    mesh = SimpleNamespace(vertex_quadrature=lambda: (pts, nrm, areas), metadata={})
    bodies = [dict(name=f'blade{n}', omega=(0.0, 0.0, 0.0),
                   rotation_center=(les[n][0], les[n][1], float(zs.mean()))) for n in range(n_blades)]
    eps = args.amplitude
    # transpiration normal velocity of the vibrating blades (stationary markers)
    chord_x = chord[station_of]
    blade_phase = np.exp(1j * sigma * blade_of)
    if args.excitation == 'bending':
        shape = np.full(len(pts), U, dtype=np.complex128)
    elif args.excitation == 'torsion':
        shape = U + 1j * omega * chord_x
    else:
        shape = None
    ramp_time = args.ramp_periods * 2 * math.pi / omega

    def ramp(t):
        if ramp_time <= 0 or t >= ramp_time:
            return 1.0
        return 0.5 * (1.0 - math.cos(math.pi * t / ramp_time))

    wall_function = None
    if shape is not None:
        amplitude = eps * shape * blade_phase

        def wall_function(t):
            w = ramp(t) * (amplitude * cmath.exp(1j * omega * t)).real
            return w[:, None] * nrm

    ib = ImmersedBoundary3D(mesh, (xs, ys, zs), ns_flag=0, distribution_flag=args.kernel, density_mode='momentum',
                            linear_solver=args.ib_solver, periodic_axes=('y', 'z'), bodies=bodies,
                            body_vertex_ids=blade_of, wall_velocity_function=wall_function)
    solver = Solver3D(state, ib)
    # incident waves (phase zero at blade 0's leading edge)
    ky0 = -sigma / s_c                                     # r = 0 pitchwise wavenumber: p(Y + s) = e^{i sigma} p
    acoustic = acoustic_axial_wavenumbers(omega, ky0, velocity[:2])
    layers = absorbing_layer_check(omega, ky0, s_c, velocity[:2], cells*h)
    if boundary == 'nonlinear_pml':
        layers['layer_over_longest'] = layers.pop('sponge_over_longest')
        layers.pop('ok')
        layers.pop('min_ratio')
    elif not layers['ok']:
        print(f"warning: sponge {cells*h:g} c is shorter than {layers['min_ratio']:g} x the longest cut-on axial "
              f"wavelength {layers['longest_axial_wavelength']:.2f} c: expect reflections (use a longer, weaker sponge)",
              flush=True)
    incidence, incident_k = None, None
    le0 = les[0]
    if args.excitation == 'gust':
        # chord frame: k = (omega / U) t + kappa n, kappa from blade n's phase n sigma (smallest |kappa|)
        kx_c = omega / U
        base = -(sigma + kx_c * s_c * math.sin(zeta)) / (s_c * math.cos(zeta))
        step = 2 * math.pi / (s_c * math.cos(zeta))
        kappa = base - step * round(base / step)
        k = kx_c * t_hat + kappa * n_hat
        a = eps * U * (-(kappa / kx_c) * t_hat + n_hat)
        wave = vortical_gust(velocity, k, a * cmath.exp(1j * float(np.dot(k, le0))))
        incident_k = k
    elif args.excitation in ('wave_up', 'wave_down'):
        if acoustic is None:
            raise ValueError('the r = 0 acoustic mode is cut off for these parameters: no incident wave')
        kx = acoustic[0] if args.excitation == 'wave_up' else acoustic[1]
        k = np.array([kx, ky0, 0.0])
        wave = acoustic_wave(velocity, omega, k, eps * U * U * cmath.exp(1j * float(np.dot(k, le0))))
        incident_k = k
    if incident_k is not None:
        incidence = PlaneWaveIncidence(solver, [wave])
        if args.initial_incident:
            # start with the incident wave everywhere: only the scattered field has to develop (a long weak sponge
            # would otherwise inject it far from the blades, several periods of travel away)
            state.q.copy_(incidence.full_field(0.0))
        solver.set_incident_field(incidence)
    geometry = dict(n_blades=n_blades, les=les, t_hat=t_hat, n_hat=n_hat, chord=chord, ds=ds, blade_of=blade_of,
                    station_of=station_of, areas=areas, h=h, omega=omega, U=U, sigma=sigma, ky0=ky0,
                    acoustic=acoustic, absorbing_layers=layers, incidence=incidence, incident_k=incident_k, wave=None if incident_k is None
                    else wave, velocity=velocity, ramp=ramp)
    return config, solver, ib, geometry


class StageWeightedMarkerForce:
    """Marker forces of one SSPRK3 step with the solver's stage weights 1/6, 2/3, 1 (the net impulse / dt)."""
    WEIGHTS = (1.0 / 6.0, 2.0 / 3.0, 1.0)

    def __init__(self, ib):
        self.ib = ib
        self.original = ib.apply
        self.count = 0
        self.accumulated = np.zeros_like(ib.reference_points)
        self.step_force = np.zeros_like(ib.reference_points)
        ib.apply = self

    def __call__(self, q, dt, t):
        d = self.original(q, dt, t)
        w = self.WEIGHTS[self.count % 3]
        self.accumulated += w * np.asarray(self.ib.last_point_force)
        self.count += 1
        if self.count % 3 == 0:
            self.step_force = self.accumulated
            self.accumulated = np.zeros_like(self.accumulated)
        return d

    def reset(self):
        self.count = 0
        self.accumulated = np.zeros_like(self.accumulated)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--s-over-c', type=float, default=1.0)
    ap.add_argument('--stagger', type=float, default=45.0, help='deg from the axial direction')
    ap.add_argument('--mach', type=float, default=0.7)
    ap.add_argument('--lam', type=float, default=1.0, help='reduced frequency omega c / U')
    ap.add_argument('--sigma', type=float, default=90.0, help='interblade phase angle (deg)')
    ap.add_argument('--blades', type=int, default=None, help='passages in the periodic span (default: smallest N)')
    ap.add_argument('--excitation', choices=EXCITATIONS, default='torsion')
    ap.add_argument('--amplitude', type=float, default=1e-3)
    ap.add_argument('--cells-per-chord', type=int, default=64)
    ap.add_argument('--marker-ratio', type=float, default=0.95, help='h / marker spacing')
    ap.add_argument('--kernel', type=int, default=3, help='IB delta kernel (3: the three-point kernel)')
    ap.add_argument('--upstream', type=float, default=2.5, help='physical inflow length before the leading edges')
    ap.add_argument('--downstream', type=float, default=3.0, help='physical length after the trailing edges')
    ap.add_argument('--boundary-condition', choices=('nonlinear_pml', 'sponge'),
                    help='axial boundary (default: nonlinear_pml)')
    ap.add_argument('--layer-length', type=float, help='length in chords at each end (default: 3)')
    ap.add_argument('--pml-sigma-max', type=float, default=20.)
    ap.add_argument('--pml-exponent', type=float, default=4.)
    ap.add_argument('--sponge', type=float, help='select sponge and set its length in chords at each end')
    ap.add_argument('--sponge-strength', type=float, help='select sponge and set its peak strength (default: 4)')
    ap.add_argument('--y0', type=float, default=0.25, help="blade 0's leading edge at Y = y0 * s")
    ap.add_argument('--cfl', type=float, default=0.5)
    ap.add_argument('--steps-per-period', type=int,
                    help='use an exact harmonic sampling interval within the solver CFL limit')
    ap.add_argument('--filter-sigma', type=float, default=0.02)
    ap.add_argument('--dc-filter', action='store_true',
                    help='adaptive discontinuity-capturing filter (pressure sensor) at every stage projection')
    ap.add_argument('--dc-threshold', type=float, default=1e-5, help='sensor threshold r_th of the adaptive filter')
    ap.add_argument('--dc-scale', type=float, default=1.0, help='scale of the adaptive filter flux')
    ap.add_argument('--periods', type=float, default=12.0)
    ap.add_argument('--average-periods', type=int, default=3)
    ap.add_argument('--ramp-periods', type=float, default=1.0, help='smooth start of the blade vibration')
    ap.add_argument('--no-initial-incident', dest='initial_incident', action='store_false',
                    help='start from the mean flow and let the incident wave enter through the boundary')
    ap.add_argument('--probe-upstream', type=float, default=None, help='axial station of the upstream mode probe')
    ap.add_argument('--probe-downstream', type=float, default=None)
    ap.add_argument('--ib-solver', default='torch_resident', choices=('direct', 'torch_resident'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    config, solver, ib, g = build(args)
    from pycartcaas.core3d.state import primitive
    state = solver.state
    dev = state.q.device
    omega, U, sigma, n_blades = g['omega'], g['U'], g['sigma'], g['n_blades']
    period = 2 * math.pi / omega
    steps_per_period = int(math.ceil(period / solver.estimate_dt()))
    if args.steps_per_period is not None:
        if args.steps_per_period < steps_per_period:
            ap.error(f'--steps-per-period must be at least {steps_per_period} for this grid, layer and CFL')
        steps_per_period = args.steps_per_period
    dt = period / steps_per_period
    total_steps = int(round(args.periods * steps_per_period))
    window = args.average_periods * steps_per_period
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
        window = min(window, max(total_steps // 2, 1))
    start_window = total_steps - window
    prev_start = start_window - window           # the window before, for the periodicity check
    tracker = StageWeightedMarkerForce(ib)
    solver.project_initial_boundary(dt)
    tracker.reset()
    # probes of the r = 0 mode (axial stations) and the pressure field accumulator (z-averaged)
    xs = np.asarray(state.x)
    les, t_hat, n_hat = g['les'], g['t_hat'], g['n_hat']
    x_up = args.probe_upstream if args.probe_upstream is not None else -0.5 * args.upstream
    x_dn = args.probe_downstream if args.probe_downstream is not None else math.cos(math.radians(args.stagger)) + 0.5 * args.downstream
    i_up, i_dn = int(np.argmin(np.abs(xs - x_up))), int(np.argmin(np.abs(xs - x_dn)))
    ys = torch.as_tensor(np.asarray(state.y), dtype=torch.float64, device=dev)
    mode_weight = torch.exp(1j * g['ky0'] * ys.to(torch.complex128))     # avg_Y p e^{i ky0 Y}
    field_acc = torch.zeros((config.ny, config.nx), dtype=torch.complex128, device=dev)
    # first-harmonic velocity (z-averaged): wake vorticity / shed circulation and absorbing-layer diagnostics
    vel_acc = torch.zeros((2, config.ny, config.nx), dtype=torch.complex128, device=dev)
    blade_of, station_of, areas = g['blade_of'], g['station_of'], g['areas']
    n_chord = len(g['chord'])
    eps = args.amplitude
    acc = dict(force=np.zeros(n_blades, complex), moment=np.zeros(n_blades, complex),
               jump=np.zeros((n_blades, n_chord), complex), up=0j, down=0j,
               force_prev=np.zeros(n_blades, complex), moment_prev=np.zeros(n_blades, complex))
    history = []
    # adaptive-filter activity over the averaging window: z-maximum of the larger of the x / y sensor coefficients
    dc_acc, dc_every = None, max(1, min(steps_per_period // 20, window // 20))
    if args.dc_filter:
        from pycartcaas.core3d.adaptive_filter import pressure_sensor
        dc_acc = dict(max=torch.zeros((config.ny, config.nx), dtype=torch.float64, device=dev),
                      sum=torch.zeros((config.ny, config.nx), dtype=torch.float64, device=dev), n=0)
    timed_from, timed_steps = None, 0
    sync = torch.cuda.synchronize if state.q.is_cuda else (lambda: None)
    started = time.perf_counter()
    for step in range(1, total_steps + 1):
        solver.step(dt=dt, diagnostics=False)
        if step == 20:
            sync()
            timed_from = time.perf_counter()
        elif timed_from is not None:
            timed_steps += 1
        t = state.time
        d = solver.last_ib
        span = config.length_z
        bf = np.asarray(d['body_force'])
        bt = np.asarray(d['body_torque'])
        force = bf @ n_hat / span                          # normal force per unit span on each blade
        moment = bt[:, 2] / span                           # z torque about each leading edge per unit span
        if step % max(1, steps_per_period // 40) == 0:
            history.append(dict(step=step, t=t, force0=float(force[0]), moment0=float(moment[0])))
        if step % steps_per_period == 0:
            print(f"period {step // steps_per_period:3d}/{total_steps // steps_per_period} step {step:7d} t {t:9.3f} "
                  f"F0/(eps rho U^2 c) {force[0] / (args.amplitude * U * U):+.4f} "
                  f"elapsed {time.perf_counter() - started:7.1f} s", flush=True)
        e = cmath.exp(-1j * omega * t)
        em = cmath.exp(-1j * omega * (t - 0.5 * dt))      # step-mean loads belong to the step's midpoint
        if step > prev_start and step <= start_window:
            acc['force_prev'] += force * em
            acc['moment_prev'] += moment * em
        if step > start_window:
            acc['force'] += force * em
            acc['moment'] += moment * em
            fn = tracker.step_force @ n_hat / areas      # (p+ - p-) per marker
            jump = np.zeros((n_blades, n_chord))
            np.add.at(jump, (blade_of, station_of), fn)
            acc['jump'] += (jump / config.nz) * em
            rho, vel, p = primitive(state.q[:, :, :, [i_up, i_dn]], config.gamma)
            pz = p.mean(dim=0)                             # (ny, 2)
            modes = (pz.to(torch.complex128) * mode_weight[:, None]).mean(dim=0)
            acc['up'] += complex(modes[0].item()) * e
            acc['down'] += complex(modes[1].item()) * e
            _, vf, pf = primitive(state.q, config.gamma)
            field_acc += pf.mean(dim=0).to(torch.complex128) * e
            vel_acc += vf[:2].mean(dim=1).to(torch.complex128) * e
            if dc_acc is not None and (step - start_window) % dc_every == 0:
                coefficient = torch.maximum(
                    pressure_sensor(state.q, config.gamma, -1, False, args.dc_threshold),
                    pressure_sensor(state.q, config.gamma, -2, True, args.dc_threshold)).amax(dim=0)
                dc_acc['max'] = torch.maximum(dc_acc['max'], coefficient)
                dc_acc['sum'] += coefficient
                dc_acc['n'] += 1
    sync()
    elapsed = time.perf_counter() - started
    per_step = (time.perf_counter() - timed_from) / max(1, timed_steps) if timed_from else float('nan')
    norm = 2.0 / max(window, 1)
    q_dyn = U * U                                      # rho0 U^2
    phase = np.exp(-1j * sigma * np.arange(n_blades))  # back to blade 0
    force_c = acc['force'] * norm / (eps * q_dyn) * phase
    moment_c = acc['moment'] * norm / (eps * q_dyn) * phase
    force_prev = acc['force_prev'] * norm / (eps * q_dyn) * phase
    jump_c = acc['jump'] * norm / (eps * q_dyn) * phase[:, None]
    # r = 0 modes: remove the incident wave, refer to blade 0's leading edge
    up_m, dn_m = acc['up'] * norm, acc['down'] * norm
    out_modes = {}
    if g['acoustic'] is not None:
        k_up, k_dn = g['acoustic']
        if g['wave'] is not None and args.excitation in ('wave_up', 'wave_down'):
            _, k, a = g['wave']
            # the incident r = 0 mode at a probe: a_p e^{-i k_X X} (its pitchwise factor is the mode weight); it
            # fills the region it comes from and passes the blade row (transmission = incident + scattered)
            up_m -= a[4] * cmath.exp(-1j * k[0] * xs[i_up])
            dn_m -= a[4] * cmath.exp(-1j * k[0] * xs[i_dn])
        le0 = les[0]
        out_modes['up'] = up_m * cmath.exp(1j * k_up * (xs[i_up] - le0[0])) * cmath.exp(-1j * g['ky0'] * le0[1]) / (eps * q_dyn)
        out_modes['down'] = dn_m * cmath.exp(1j * k_dn * (xs[i_dn] - le0[0])) * cmath.exp(-1j * g['ky0'] * le0[1]) / (eps * q_dyn)

    def cpx(z):
        return [float(np.real(z)), float(np.imag(z))]

    dc_summary, dc_fields = None, {}
    if dc_acc is not None:
        dmax = dc_acc['max'].cpu().numpy()
        dmean = (dc_acc['sum'] / max(dc_acc['n'], 1)).cpu().numpy()
        dc_fields = dict(dc_max=dmax, dc_mean=dmean)
        regions = activity_regions(xs, np.asarray(state.y), les, t_hat, n_hat, n_blades * args.s_over_c, g['h'])
        active = dmax > 0
        dc_summary = dict(samples=dc_acc['n'], active_cells=int(active.sum()), max_sigma=float(dmax.max()),
                          active_by_region={k: int((active & m).sum()) for k, m in regions.items()},
                          cells_by_region={k: int(m.sum()) for k, m in regions.items()},
                          mean_sigma_by_region={k: float(dmean[m].mean()) if m.any() else 0.0
                                                for k, m in regions.items()})

    summary = {
        'case': 'flat_plate_cascade', 'excitation': args.excitation, 's_over_c': args.s_over_c,
        'stagger_deg': args.stagger, 'mach': args.mach, 'lam': args.lam, 'sigma_deg': args.sigma,
        'blades': n_blades, 'amplitude': eps, 'cells_per_chord': args.cells_per_chord, 'grid': list(config.shape[::-1]),
        'kernel': args.kernel, 'marker_ratio': args.marker_ratio, 'markers_per_chord': n_chord,
        'upstream': args.upstream, 'downstream': args.downstream, 'boundary_condition': config.boundary_condition,
        'absorbing_cells': config.absorbing_cells, 'layer_length': config.absorbing_cells*g['h'],
        'ns_flag': config.ns_flag, 'periodic_axes': list(config.periodic_axes), 'origin': config.origin,
        'filter_sigma': args.filter_sigma, 'cfl': args.cfl,
        'dc_filter': bool(args.dc_filter), 'dc_threshold': args.dc_threshold if args.dc_filter else None,
        'dc_scale': args.dc_scale if args.dc_filter else None, 'dc_activity': dc_summary,
        'initial_incident': bool(args.initial_incident and g['incidence'] is not None),
        'dt': dt, 'steps_per_period': steps_per_period, 'steps': total_steps, 'periods': total_steps / steps_per_period,
        'average_periods': window / steps_per_period, 'probe_x': [float(xs[i_up]), float(xs[i_dn])],
        'acoustic_r0_cut_on': g['acoustic'] is not None, 'absorbing_layers': g['absorbing_layers'],
        'acoustic_kx_up_down': None if g['acoustic'] is None else list(g['acoustic']),
        'ky0': g['ky0'],
        'force_blades': [cpx(v) for v in force_c], 'moment_blades': [cpx(v) for v in moment_c],
        'force': cpx(force_c.mean()), 'moment': cpx(moment_c.mean()),
        'force_blade_spread': float(np.abs(force_c - force_c.mean()).max()),
        'force_previous_window': cpx(force_prev.mean()),
        'periodicity_error': float(abs(force_prev.mean() - force_c.mean()) / max(abs(force_c.mean()), 1e-30)),
        'chord_x': g['chord'].tolist(), 'jump': [cpx(v) for v in jump_c.mean(axis=0)],
        'jump_blades': [[cpx(v) for v in row] for row in jump_c],
        'blade_leading_edges': les[:, :2].tolist(), 't_hat': t_hat[:2].tolist(), 'n_hat': n_hat[:2].tolist(),
        'h': g['h'], 'y0': args.y0,
        'jump_blade_spread': float(np.abs(jump_c - jump_c.mean(axis=0)).max()),
        'modes': {k: cpx(v) for k, v in out_modes.items()},
        'wall_seconds': elapsed, 'ms_per_step': 1000 * per_step,
        'device': torch.cuda.get_device_name() if state.q.is_cuda else 'cpu',
        'ib_solver': args.ib_solver, 'history': history,
    }
    layer_fields = dict(absorbing_cells=config.absorbing_cells, boundary_condition=config.boundary_condition)
    if config.boundary_condition == 'sponge':
        summary.update(sponge=summary['layer_length'], sponge_strength=config.sponge_strength)
        layer_fields['sponge'] = config.absorbing_cells
    else:
        summary.update(pml_sigma_max=config.pml_sigma_max, pml_exponent=config.pml_exponent,
                       pml_formulation=config.pml_formulation, pml_model=solver.pml_coefficients.metadata['model_id'])
    (args.out / 'cascade.json').write_text(json.dumps(summary, indent=1))
    field = (field_acc * norm / (eps * q_dyn)).cpu().numpy()
    vel = (vel_acc * norm / (eps * U)).cpu().numpy()          # (u, v) first harmonic per unit excitation, units of U
    np.savez_compressed(args.out / 'field.npz', p=field, u=vel[0], v=vel[1], x=xs, y=np.asarray(state.y), les=les,
                        t_hat=t_hat, sigma=sigma, s_over_c=args.s_over_c, **layer_fields, **dc_fields)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('history', 'jump', 'chord_x', 'force_blades',
                                                                     'moment_blades')}, indent=1), flush=True)
    return summary


if __name__ == '__main__':
    main()
