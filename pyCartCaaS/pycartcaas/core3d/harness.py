"""Reproducible geometry -> 3D direct simulation -> evidence harness.

Use ``python examples/run_3d_cases.py --help``. All generated results live in
the requested output directory; failures leave a machine-readable record.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np

from .acoustics import pressure_spectrum, stationary_window_check,harmonic_fit
from .config import CaseConfig3D


CASES = ("sphere_ns", "car_ns", "rotor_euler", "rotor_ns")


def write_json(path, obj):
    def encode(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                   allow_nan=False, default=encode)+"\n")


def case_spec(case, preset="smoke", *, dx=None, backend="numpy", device="cpu"):
    if case not in CASES or preset not in ("smoke", "demo", "research"):
        raise ValueError("Unknown case or preset")
    h, lengths, duration = {
        "smoke": (.25, (6., 6., 6.), 2.5),
        "demo": (.125, (8., 6., 6.), 10.),
        "research": (.05, (16., 10., 10.), 500.),
    }[preset]
    if dx is not None: h = dx
    if not math.isfinite(h) or h <= 0: raise ValueError("dx must be positive")
    dims = tuple(max(12, int(round(l/h))) for l in lengths)
    # Use exactly isotropic spacing: body-force h and the requested surface
    # size then have one unambiguous interpretation in all three directions.
    lengths = tuple(n*h for n in dims)
    rotor = case.startswith("rotor")
    cfg = CaseConfig3D(nx=dims[0], ny=dims[1], nz=dims[2],
        length_x=lengths[0], length_y=lengths[1], length_z=lengths[2],
        ns_flag=int(case != "rotor_euler"), mach=.2 if not rotor else 0.,
        viscous_scheme="energy_stable" if case != "rotor_euler" else "composed",
        freestream_velocity=(0., 0., .04) if rotor else (.2, 0., 0.),
        reference_velocity=.24 if rotor else .2,
        reference_length=1. if case == "sphere_ns" else (2. if case == "car_ns" else .45),
        reynolds=300. if case == "sphere_ns" else 200.,
        boundary_condition="nonlinear_pml",
        pml_cells=4 if preset == "smoke" else max(6, int(round(.9/h))),
        pml_sigma_max=20., pml_exponent=4., cfl=.4, filter_sigma=.01,
        backend=backend, device=device)
    geom = ({"type": "sphere", "radius": .5, "center": [0., 0., 0.]}
            if case == "sphere_ns" else
            {"type": "car", "length": 2., "width": .85, "height": .75}
            if case == "car_ns" else
            {"type": "rotor", "blades": 3, "root_radius": .2, "tip_radius": 1.,
             "chord": .45, "pitch_degrees": 20., "camber": .025})
    # Fix the filter's reference interval in the case file. It then has a
    # fixed rate when a user changes CFL or sponge strength for a sensitivity
    # study. The reference matches the initial legacy strength3 CFL estimate;
    # it is a numerical time scale, not an additional source term.
    rate_ref=sum((abs(v)+1)/dh for v,dh in zip(cfg.velocity,cfg.spacing))+9.
    if cfg.ns_flag:
        rate_ref+=2*cfg.viscosity*max(4/3,cfg.gamma/cfg.prandtl)*sum(1/dh**2 for dh in cfg.spacing)
    if rotor:rate_ref+=.24*math.sqrt(1+.225**2)/min(cfg.spacing)
    return {"schema": "pycartcaas.core3d.case.v1", "case": case, "preset": preset,
            "config": asdict(cfg), "geometry": geom, "surface_edge": 1.15*h,
            "omega": [0., 0., .24] if rotor else [0., 0., 0.],
            "end_time": duration,
            "filter_reference_dt":cfg.cfl/rate_ref,
            "sample_every": 2 if preset == "smoke" else 5,
            "probe_points": [[-1.6, 0., .2], [1.6, 0., .2], [0., 1.6, .2],
                             [0., 0., 1.6], [0., 0., -1.6]],
            "seed_wake": case in ("sphere_ns", "car_ns"),
            "purpose": "workflow verification" if preset == "smoke" else
                       "finite-duration direct compressible simulation; convergence must be assessed"}


def _hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def _provenance(spec):
    here = Path(__file__).resolve().parent
    files = list(here.glob('*.py')) + list((here.parent/'geometry3d').glob('*.py'))
    files += [here.parent/'backend.py',here.parent/'core2d'/'ib.py',here.parent/'core2d'/'dc_filter.py']
    import scipy
    environment={"scipy":scipy.__version__,"dtype":"float64"}
    cfg=spec.get('config',{})
    if cfg.get('backend')=='torch':
        import torch
        environment.update(torch=torch.__version__,cuda_runtime=torch.version.cuda)
        if str(cfg.get('device','cpu')).startswith('cuda'):
            environment['gpu']=torch.cuda.get_device_name(cfg['device'])
    return {"python": sys.version, "platform": platform.platform(),"environment":environment,
            "numpy": np.__version__, "source_sha256": {str(p.relative_to(here.parent)): _hash_file(p) for p in files},
            "case_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()}


def _validate_setup(cfg, mesh, spec):
    axes_origin = cfg.origin or (-cfg.length_x/2, -cfg.length_y/2, -cfg.length_z/2)
    h = np.asarray(cfg.spacing)
    if not np.allclose(h, h[0], rtol=1e-10):
        raise ValueError("Current harness expects isotropic fluid spacing")
    # The full compact delta support must stay outside both the frozen rim
    # and the absorbing layer for every rotor angle, including off-axis chord.
    p = mesh.vertices
    from .bodies import mesh_bodies, swept_bounds
    if mesh_bodies(mesh):
        # Several rigid bodies: the union of every body's swept envelope.
        lo, hi = swept_bounds(mesh)
    elif np.linalg.norm(spec.get('omega', [0.,0.,0.])):
        axis = np.asarray(spec['omega'], float)
        axis /= np.linalg.norm(axis)
        center = np.asarray(spec.get('rotation_center',mesh.metadata.get('center',[0.,0.,0.])),float)
        rel = p-center
        axial = (rel@axis)[:,None]*axis
        rad = np.linalg.norm(rel-axial, axis=1)
        lo = center+np.min(axial-rad[:,None]*np.sqrt(1-axis*axis)[None,:],axis=0)
        hi = center+np.max(axial+rad[:,None]*np.sqrt(1-axis*axis)[None,:],axis=0)
    else:
        lo, hi = p.min(axis=0), p.max(axis=0)
    inner_lo = np.array(axes_origin)+(max(3,cfg.absorbing_cells)+2.5)*h
    inner_hi = np.array(axes_origin)+np.array([cfg.length_x,cfg.length_y,cfg.length_z])-(max(3,cfg.absorbing_cells)+2.5)*h
    from .mesh import mesh_axes
    stretched = mesh_axes(cfg)
    if stretched is not None:
        # Stretched mesh: the body (+ support) must lie in the uniform blocks (also checked by
        # mesh.ib_reference_axes for all rotor angles); probes inside the physical faces.
        inner_lo = np.array([a.faces[a.block[0]] for a in stretched])+2.5*h
        inner_hi = np.array([a.faces[a.block[1]] for a in stretched])-2.5*h
    from .mesh import is_wall_mesh
    if is_wall_mesh(cfg.mesh):
        from .ib import _SUPPORT
        reach=_SUPPORT[int(spec.get("ib_distribution_flag",105))]
        inner_lo=np.array([a.faces[a.physical[0]]+reach*a.info["ib_spacing"] if a.name not in cfg.periodic_axes else -np.inf for a in stretched])
        inner_hi=np.array([a.faces[a.physical[1]]-reach*a.info["ib_spacing"] if a.name not in cfg.periodic_axes else np.inf for a in stretched])
    if np.any(lo <= inner_lo) or np.any(hi >= inner_hi):
        raise ValueError(f"Surface/delta support intersects absorbing layer or boundary: body bounds {lo,hi}, admissible {inner_lo,inner_hi}")
    probes = np.asarray(spec['probe_points'], float)
    probe_lo = np.array(axes_origin)+(max(3,cfg.absorbing_cells)+.5)*h
    probe_hi = np.array(axes_origin)+np.array([cfg.length_x,cfg.length_y,cfg.length_z])-(max(3,cfg.absorbing_cells)+.5)*h
    if stretched is not None:
        probe_lo = np.array([a.faces[a.physical[0]] for a in stretched])
        probe_hi = np.array([a.faces[a.physical[1]] for a in stretched])
    if probes.ndim != 2 or probes.shape[1] != 3 or np.any(probes < probe_lo) or np.any(probes > probe_hi):
        raise ValueError("Pressure probes must lie inside the undamped flow domain")
    from scipy.spatial import cKDTree
    markers=getattr(mesh,'wall_points',mesh.vertices)
    nearest=cKDTree(markers).query(markers,k=2)[0][:,1]
    quality=mesh.quality_report()
    from .pml import pml_metadata
    return {"delta_support_clear_of_sponge": True, "probes_clear_of_sponge": True,
            "delta_support_clear_of_absorbing_layer":True,"probes_clear_of_absorbing_layer":True,
            "absorbing_boundary":pml_metadata(cfg),
            "spacing": h.tolist(), "surface_edge_over_h": float(spec['surface_edge']/h.min()),
            "actual_mean_edge_over_h":quality['edge_mean']/h.min(),
            "actual_nearest_marker_min_over_h":float(nearest.min()/h.min()),
            "actual_nearest_marker_mean_over_h":float(nearest.mean()/h.min())}


def _seed_wake(solver,relative_amplitude=.002,exclude_sphere=None):
    # A small, smooth transverse velocity perturbation breaks exact discrete
    # symmetry. It is an initial condition, and its initial transient is excluded
    # from late-window spectra. No sustained acoustic or volume-force source.
    from .state import conservative
    s = solver.state
    z, y, x = np.meshgrid(s.z,s.y,s.x,indexing='ij')
    envelope = np.exp(-((x-.8)**2/.7**2+y*y/.5**2+z*z/.5**2))
    if exclude_sphere is not None:
        radius,center=exclude_sphere
        r2=(x-center[0])**2+(y-center[1])**2+(z-center[2])**2
        # Smoothly turn on outside the body; interior initial momentum stays0.
        envelope*=np.where(r2>radius**2,(1-np.exp(-np.maximum(0.,np.sqrt(r2)-radius)**2/.15**2)),0.)
    if not math.isfinite(relative_amplitude) or not 0 <= relative_amplitude <= .1:
        raise ValueError('seed_relative_amplitude must be finite and between 0 and .1')
    dv = relative_amplitude*solver.state.config.viscosity_velocity*envelope
    rho, vel, pressure = s.rho, s.velocity, s.p
    vel = vel.clone() if s.backend.is_torch else vel.copy()
    vel[1] += s.backend.asarray(dv)
    vel[2] += s.backend.asarray(.37*dv)
    s.q = conservative(rho, vel, pressure, s.config.gamma, s.backend)


def run_case(spec, output, *, max_steps=None, restart=None, make_plots=True):
    from .solver import Solver3D
    from .ib import ImmersedBoundary3D
    from ..geometry3d import generate_surface, load_geometry, save_mesh, plot_mesh
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if max_steps is not None and (not isinstance(max_steps,int) or isinstance(max_steps,bool) or max_steps<1):
        raise ValueError('max_steps must be a positive integer')
    old_spec = None
    old_provenance = None
    if restart:
        case_path = Path(restart).resolve().parent/'case.json'
        if not case_path.is_file():
            raise ValueError('Harness restart needs the original case.json beside the checkpoint to bind rigid geometry and motion')
        old_spec = json.loads(case_path.read_text())
        p = case_path.parent/'provenance.json'
        if p.is_file(): old_provenance = json.loads(p.read_text())
        for key, default in (('geometry',None),('omega',[0.,0.,0.]),('rotation_center',None),('ib_distribution_flag',105),('ib_density_mode','momentum'),('bodies',None)):
            if old_spec.get(key,default) != spec.get(key,default):
                raise ValueError(f'Restart {key} differs from original case')
    write_json(out/'case.json', spec)
    write_json(out/'provenance.json', _provenance(spec))
    started = time.perf_counter()
    try:
        cfgdict = dict(spec['config'])
        for k in ('origin','periodic_axes','freestream_velocity','body_force','body_force_bounds','viscous_bounds'):
            if cfgdict.get(k) is not None: cfgdict[k] = tuple(cfgdict[k])
        cfg = CaseConfig3D.from_dict(cfgdict)
        from .bodies import build_case_mesh, has_bodies, ib_motion_kwargs, mesh_bodies, write_bodies_json
        multi_body = has_bodies(spec)
        geom = spec.get('geometry')
        mesh = build_case_mesh(spec)
        if cfg.wall_refinement is not None:
            from .mesh import case_wall_config
            cfg=case_wall_config(cfg,mesh,spec)
        surface_digest = hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest()
        if restart:
            if old_provenance and old_provenance.get('surface_sha256'):
                if old_provenance['surface_sha256'] != surface_digest:
                    raise ValueError('Restart surface mesh differs from the original surface')
            elif isinstance(geom,str) or multi_body:
                raise ValueError('Imported-surface restart lacks a saved surface digest; use a checkpoint produced by this harness version')
            elif old_spec.get('surface_edge') != spec.get('surface_edge'):
                raise ValueError('Restart surface spacing differs from original case')
        prov = _provenance(spec)
        prov['surface_sha256'] = surface_digest
        write_json(out/'provenance.json',prov)
        setup = _validate_setup(cfg, mesh, spec)
        write_json(out/'mesh_quality.json', mesh.quality_report())
        save_mesh(mesh, out/'surface.obj')
        save_mesh(mesh, out/'surface.stl')
        if multi_body: write_bodies_json(out/'bodies.json', mesh)
        if make_plots: plot_mesh(mesh,out/'surface.png')
        solver = Solver3D.initialize(cfg)
        s = solver.state
        from .mesh import ib_reference_axes,wall_ib_spacing
        ib_axes = ib_reference_axes(cfg, (s.x,s.y,s.z), mesh.vertices, omega=spec.get('omega',(0.,0.,0.)),
                rotation_center=spec.get('rotation_center') or mesh.metadata.get('center',(0.,0.,0.)),
                distribution_flag=int(spec.get('ib_distribution_flag',105)), bodies=mesh_bodies(mesh))
        solver.ib = ImmersedBoundary3D(mesh, axes=ib_axes, ns_flag=cfg.ns_flag,local_spacing=wall_ib_spacing(cfg),
                **ib_motion_kwargs(spec, mesh, with_translation=False),
                distribution_flag=int(spec.get('ib_distribution_flag',105)),
                tolerance=float(spec.get('ib_tolerance',1e-9)),
                linear_solver=spec.get('ib_linear_solver','direct'),
                density_mode=spec.get('ib_density_mode','momentum'))
        if restart:
            solver = Solver3D.load_checkpoint(restart, ib=solver.ib)
            s = solver.state
            if asdict(s.config) != asdict(cfg):
                raise ValueError('Restart configuration does not match requested case')
        else:
            initial_condition=spec.get('initial_condition','uniform')
            if initial_condition=='stokes_sphere':
                if mesh.metadata.get('type')!='sphere':
                    raise ValueError('stokes_sphere initial condition requires an analytic sphere geometry')
                from .initial import initialize_stokes_sphere
                initialize_stokes_sphere(solver,mesh.metadata.get('radius',.5),mesh.metadata.get('center',(0.,0.,0.)))
            elif initial_condition!='uniform':
                raise ValueError('Unknown initial_condition')
            if spec.get('seed_wake', False):
                exclusion=(mesh.metadata.get('radius',.5),mesh.metadata.get('center',(0.,0.,0.))) if initial_condition=='stokes_sphere' else None
                _seed_wake(solver,float(spec.get('seed_relative_amplitude',.002)),exclude_sphere=exclusion)
            setup['initial_projection'] = solver.project_initial_boundary()
            setup['initial_load_convention'] = 't=0 force/torque history row is zero; initial projection impulse excluded from measured time-step loads'
        sample_every = spec.get('sample_every',2)
        if not isinstance(sample_every,int) or isinstance(sample_every,bool) or sample_every <= 0:
            raise ValueError('sample_every must be a positive integer')
        end = float(spec['end_time'])
        if not math.isfinite(end) or end <= s.time: raise ValueError('end_time must exceed current time')
        filter_reference_dt=spec.get('filter_reference_dt')
        if filter_reference_dt is not None and (not math.isfinite(filter_reference_dt) or filter_reference_dt<=0):
            raise ValueError('filter_reference_dt must be positive and finite')
        probe_points = np.asarray(spec['probe_points'],float)
        rows, pressure = [], []
        body_names = [e['name'] for e in mesh_bodies(mesh)] if multi_body else []
        body_rows = []
        dt_prev = 0.
        n_start = s.iteration
        last_info = {}

        def sample():
            nonlocal last_info
            diag = solver.diagnostics()
            last_info = diag
            ibd = diag.get('ib', {})
            f = np.asarray(ibd.get('force',[0.,0.,0.]),float)
            torque = np.asarray(ibd.get('torque',[0.,0.,0.]),float)
            if not restart and s.iteration == n_start:
                f, torque = np.zeros(3), np.zeros(3)
            wall = float(ibd.get('wall_error_max',0.))
            residual = float(ibd.get('linear_relative_residual',0.))
            rows.append([s.iteration,s.time,dt_prev,*f,*torque,wall,residual,
                         float(diag['density_min']),float(diag['pressure_min'])])
            if multi_body:
                from .bodies import body_load_row
                measured = {} if (not restart and s.iteration == n_start) else ibd
                body_rows.append(body_load_row(s.iteration, s.time, measured, len(body_names)))
            pressure.append(np.asarray(solver.sample_pressure(probe_points,perturbation=False),float).reshape(-1))
        sample()
        def save_history():
            hist = np.asarray(rows)
            np.savetxt(out/'history.csv',hist,delimiter=',',comments='',
                       header='step,time,dt,fx_body,fy_body,fz_body,tx_body,ty_body,tz_body,wall_error_max,linear_relative_residual,rho_min,p_min')
            if multi_body:
                from .bodies import body_load_header
                np.savetxt(out/'body_loads.csv',np.asarray(body_rows),delimiter=',',comments='',header=body_load_header(body_names))
            np.savez_compressed(out/'probes.npz',time=hist[:,1],pressure=np.asarray(pressure),
                                points=probe_points,pressure_inf=1/cfg.gamma)
        checkpoint_every = int(spec.get('checkpoint_every',2000))
        while s.time < end-1e-12:
            if max_steps is not None and s.iteration-n_start >= max_steps: break
            # Fluid CFL, viscosity, and immersed-wall speed all enter this dt.
            nominal_dt = solver.estimate_dt()
            dt_prev = min(nominal_dt,end-s.time)
            filter_scale=dt_prev/(nominal_dt if filter_reference_dt is None else filter_reference_dt)
            if filter_scale>1+1e-12:
                raise ValueError('filter_reference_dt must be at least the current time step; reduce CFL or increase the reference interval')
            solver.step(dt_prev,diagnostics=False,filter_scale=min(filter_scale,1.))
            if s.iteration % sample_every == 0 or s.time >= end-1e-12:
                sample()
            if s.iteration % max(100, sample_every*20) == 0:
                print(f"{spec['case']}: step={s.iteration} t={s.time:.5f}/{end:g} dt={dt_prev:.4g}",flush=True)
            if checkpoint_every > 0 and s.iteration % checkpoint_every == 0:
                solver.save_checkpoint(out/'checkpoint.npz')
                save_history()
                write_json(out/'progress.json',{'step':s.iteration,'time':s.time,'end_time':end,
                    'elapsed_seconds':time.perf_counter()-started,'diagnostics':solver.diagnostics()})
        if not rows or rows[-1][0] != s.iteration: sample()
        hist = np.asarray(rows)
        probes = np.asarray(pressure)
        save_history()
        solver.save_checkpoint(out/'checkpoint.npz')
        q = s.backend.to_numpy(s.q)
        np.savez_compressed(out/'flow.npz',q=q,x=s.x,y=s.y,z=s.z,time=s.time)
        spectrum = pressure_spectrum(hist[:,1],probes,
                   pressure_scale_pa=spec.get('pressure_scale_pa')) if len(hist)>1 else {'status':'insufficient_samples'}
        write_json(out/'spectrum.json',spectrum)
        force_spectrum = pressure_spectrum(hist[:,1],hist[:,3:6]) if len(hist)>1 else {'status':'insufficient_samples'}
        if force_spectrum.get('status') == 'computed':
            force_spectrum['meaning'] = 'body force spectrum; not an acoustic PSD'
        write_json(out/'force_spectrum.json', force_spectrum)
        duration = float(hist[-1,1]-hist[0,1])
        if multi_body:
            from .bodies import rotor_rows
            body_rows_info = rotor_rows(mesh)
            omega = max((r['omega_norm'] for r in body_rows_info), default=0.)
            bpfs = [r['blade_passing_frequency'] for r in body_rows_info if r['blade_passing_frequency']]
            bpf = max(bpfs) if bpfs else 0.
            if bpfs and len(hist)>1:
                write_json(out/'rotor_harmonics.json',{r['name']:harmonic_fit(hist[:,1],probes,r['blade_passing_frequency'])
                                                        for r in body_rows_info if r['blade_passing_frequency']})
        else:
            omega = float(np.linalg.norm(spec.get('omega',(0.,0.,0.))))
            blades = int(mesh.metadata.get('blades',spec.get('blades',3)))
            bpf = blades*omega/(2*np.pi)
            if bpf and len(hist)>1:
                tones=harmonic_fit(hist[:,1],probes,bpf)
                write_json(out/'rotor_harmonics.json',tones)
        physical = {"convective_time": duration*cfg.viscosity_velocity/cfg.reference_length,
                    "rotations": duration*omega/(2*np.pi), "blade_passing_frequency": bpf,
                    "sampled_bpf_cycles": spectrum.get('window_duration',0.)*bpf,
                    "force_window_check": stationary_window_check(hist[:,1],hist[:,3:6]),
                    "pressure_window_check": stationary_window_check(hist[:,1],probes),
                    "grid_cells_per_reference_length": cfg.reference_length/min(cfg.spacing),
                    "maximum_saved_wall_error": float(hist[:,9].max()),
                    "maximum_saved_linear_residual": float(hist[:,10].max()),
                    "force_peak_frequency":force_spectrum.get('peak_frequency'),
                    "interpretation": "finite-duration instantaneous static pressure and force; grid/time/domain convergence and acoustic separation required"}
        late = hist[len(hist)//2:,3:6]
        physical['late_mean_force_on_body'] = late.mean(axis=0).tolist()
        physical['late_rms_force_on_body'] = late.std(axis=0).tolist()
        if not omega:
            reference_area = np.pi*.5**2 if spec['case']=='sphere_ns' else (.85*.75)
            if isinstance(geom,dict):
                reference_area = np.pi*geom.get('radius',.5)**2 if geom.get('type')=='sphere' else geom.get('width',.85)*geom.get('height',.75)
            elif 'reference_frontal_area' not in spec:
                from scipy.spatial import ConvexHull
                speed=np.asarray(cfg.velocity,float)
                direction=speed/np.linalg.norm(speed)
                seed=np.array([1.,0.,0.]) if abs(direction[0])<.9 else np.array([0.,1.,0.])
                e1=seed-direction*np.dot(seed,direction);e1/=np.linalg.norm(e1)
                e2=np.cross(direction,e1)
                reference_area=float(ConvexHull(np.column_stack((mesh.vertices@e1,mesh.vertices@e2))).volume)
                physical['reference_area_convention']='convex hull projected normal to freestream; set reference_frontal_area to override'
            reference_area = float(spec.get('reference_frontal_area',reference_area))
            if not math.isfinite(reference_area) or reference_area <= 0: raise ValueError('reference_frontal_area must be positive')
            norm = .5*cfg.viscosity_velocity**2*reference_area
            physical['force_coefficient_definition']='F_body/(0.5*rho_inf*U_ref^2*A_frontal), axes x,y,z'
            physical['reference_frontal_area']=reference_area
            physical['mean_force_coefficients']=(late.mean(axis=0)/norm).tolist()
            physical['rms_force_coefficients']=(late.std(axis=0)/norm).tolist()
        elif multi_body:
            loads = np.asarray(body_rows)[len(body_rows)//2:, 2:].reshape(-1, len(body_names), 6)
            for info, entry, k in zip(body_rows_info, mesh_bodies(mesh), range(len(body_names))):
                info['rotations'] = duration*info['omega_norm']/(2*np.pi)
                info['late_mean_force_on_body'] = loads[:, k, 0:3].mean(axis=0).tolist()
                info['late_mean_torque_on_body'] = loads[:, k, 3:6].mean(axis=0).tolist()
                if info['omega_norm'] and info['tip_radius']:
                    n = info['omega_norm']/(2*np.pi)
                    axis = np.asarray(entry['omega'], float)/info['omega_norm']
                    info['thrust_coefficient_CT'] = float(loads[:, k, 0:3].mean(axis=0)@axis/(n*n*(2*info['tip_radius'])**4))
            physical['bodies'] = body_rows_info
            physical['CT_definition']='per body: F_body_dot_axis/(rho_inf*n^2*D^4), n=|omega|/(2*pi), D=2*swept tip radius'
        else:
            radius = geom.get('radius',geom.get('tip_radius',1.)) if isinstance(geom,dict) else spec.get('rotor_radius',1.)
            n = omega/(2*np.pi)
            axis = np.asarray(spec['omega'])/omega
            physical['thrust_coefficient_CT']=float(late.mean(axis=0)@axis/(n*n*(2*radius)**4))
            physical['CT_definition']='F_body_dot_axis/(rho_inf*n^2*D^4), n=omega/(2*pi)'
        if spectrum.get('status')=='computed':
            physical['peak_strouhal']=(np.asarray(spectrum['peak_frequency'])*cfg.reference_length/cfg.viscosity_velocity).tolist()
            coarsest = max(cfg.spacing)
            if cfg.mesh is not None:
                from .mesh import mesh_axes
                coarsest = max(float(np.diff(a.faces)[a.physical[0]:a.physical[1]].max()) for a in mesh_axes(cfg))
            physical['bpf_points_per_wavelength'] = 1/(bpf*coarsest) if bpf else None
        complete = s.time >= end-1e-10
        quality = mesh.quality_report()
        checks={"finite_fields":bool(np.isfinite(q).all()),
                "positive_density":bool(np.all(hist[:,-2]>0)),
                "positive_pressure":bool(np.all(hist[:,-1]>0)),
                "wall_constraint":bool(np.max(hist[:,9])<1e-6),
                "influence_solve":bool(np.max(hist[:,10])<1e-8),
                "manifold_surface":quality['nonmanifold_edges']==0,
                "consistent_surface_orientation":quality['inconsistent_interior_edges']==0}
        numerical_pass = all(checks.values())
        report = {"schema":"pycartcaas.core3d.run.v1", "case":spec['case'],
                "status":"passed" if complete and numerical_pass else ('failed' if not numerical_pass else 'incomplete'),
                "requested_end_reached":complete,"steps":s.iteration-n_start,"time":s.time,
                "elapsed_seconds":time.perf_counter()-started,
                "setup":setup,"final_diagnostics":last_info,"physical_evidence":physical,
                "validation_level":"workflow" if spec.get('preset')=='smoke' else 'numerical_run',
                "physical_validation":"not_established_by_single_run",
                "checks":checks,
                "artifacts":["surface.obj","surface.stl","mesh_quality.json","history.csv",
                             "probes.npz","spectrum.json","force_spectrum.json","flow.npz","checkpoint.npz"]
                            +(["bodies.json","body_loads.csv"] if multi_body else [])}
        write_json(out/'report.json',report)
        if make_plots: plot_run(out, mesh=mesh)
        return report
    except Exception as exc:
        if 'solver' in locals():
            solver.save_checkpoint(out/'failure_checkpoint.npz')
        if 'save_history' in locals() and rows:
            save_history()
        write_json(out/'failure.json',{"status":"failed","error_type":type(exc).__name__,
                   "message":str(exc),"elapsed_seconds":time.perf_counter()-started})
        raise


def plot_run(output, mesh=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(output)
    a=np.genfromtxt(out/'history.csv',delimiter=',',names=True)
    a=np.atleast_1d(a)
    with np.load(out/'probes.npz') as f: t,p=f['time'],f['pressure']
    with np.load(out/'flow.npz') as f: q,x,y,z=f['q'],f['x'],f['y'],f['z']
    from .state import primitive
    spec=json.loads((out/'case.json').read_text())
    gamma=spec['config'].get('gamma',1.4)
    rho,v,pfield=primitive(q,gamma)
    iz=int(np.argmin(abs(z)))
    # Full 3D curl, followed by a z slice.
    vx,vy,vz=v
    dx,dy,dz=(float(np.diff(a).mean()) if np.allclose(np.diff(a),np.diff(a)[0],rtol=1e-12,atol=1e-14) else a for a in (x,y,z))
    wx=np.gradient(vz,dy,axis=1)-np.gradient(vy,dz,axis=0)
    wy=np.gradient(vx,dz,axis=0)-np.gradient(vz,dx,axis=2)
    wz=np.gradient(vy,dx,axis=2)-np.gradient(vx,dy,axis=1)
    vort=np.sqrt(wx*wx+wy*wy+wz*wz)
    fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,data,title,cmap in ((axs[0,0],pfield[iz]-1/gamma,'Direct pressure p-p∞ (z≈0)','RdBu_r'),
                               (axs[0,1],vort[iz],'3D vorticity magnitude (z≈0)','magma')):
        im=ax.pcolormesh(x,y,data,shading='auto',cmap=cmap)
        ax.set(xlabel='x',ylabel='y',title=title,aspect='equal')
        fig.colorbar(im,ax=ax)
    for name in ('fx_body','fy_body','fz_body'): axs[1,0].plot(a['time'],a[name],label=name)
    axs[1,0].set(xlabel='t',ylabel='Force on body'); axs[1,0].legend()
    for j in range(p.shape[1]): axs[1,1].plot(t,p[:,j]-1/gamma,label=f'probe {j}')
    axs[1,1].set(xlabel='t',ylabel='p-p∞',title='Direct pressure histories'); axs[1,1].legend(fontsize=7)
    fig.suptitle(f"{spec['case']} | {spec['preset']} | finite-duration simulation")
    fig.savefig(out/'flow_and_history.png',dpi=160); plt.close(fig)
    s=json.loads((out/'spectrum.json').read_text())
    if s.get('status')=='computed':
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        f,psd=np.array(s['frequency']),np.array(s['psd'])
        for j in range(psd.shape[1]): ax.loglog(f[1:],np.maximum(psd[1:,j],1e-40),label=f'probe {j}')
        omega=np.linalg.norm(spec.get('omega',[0,0,0]))
        if omega:
            g=spec['geometry']
            blades=g.get('blades',g.get('n_blades',g.get('B',3))) if isinstance(g,dict) else spec.get('blades',3)
            bpf=blades*omega/(2*np.pi)
            for n in (1,2,3): ax.axvline(n*bpf,color='k',alpha=.3,linestyle='--')
        ax.set(xlabel='Nondimensional frequency',ylabel='Pressure PSD',title='Late-window static-pressure spectrum')
        ax.legend(); fig.savefig(out/'spectrum.png',dpi=160); plt.close(fig)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sp=ap.add_subparsers(dest='command',required=True)
    for command in ('run','suite','config'):
        p=sp.add_parser(command)
        p.add_argument('--case',choices=CASES,default='sphere_ns')
        p.add_argument('--preset',choices=('smoke','demo','research'),default='smoke')
        p.add_argument('--dx',type=float)
        p.add_argument('--backend',choices=('numpy','torch'),default='numpy')
        p.add_argument('--device',default='cpu')
        p.add_argument('--end-time',type=float)
        p.add_argument('--steps',type=int,help='Explicit step cap; reaching it produces status incomplete')
        p.add_argument('--config',type=Path,help='Read a complete JSON case (run/config only)')
        p.add_argument('--output',type=Path,default=Path('output/three_dimensional'))
        p.add_argument('--no-plots',action='store_true')
        p.add_argument('--restart',type=Path)
    p=sp.add_parser('mesh')
    p.add_argument('geometry',type=Path)
    p.add_argument('--edge',type=float,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=sp.add_parser('analyze'); p.add_argument('output',type=Path)
    args=ap.parse_args(argv)
    if args.command=='mesh':
        from ..geometry3d import load_geometry,save_mesh,plot_mesh
        mesh=load_geometry(args.geometry,args.edge)
        args.output.mkdir(parents=True,exist_ok=True)
        save_mesh(mesh,args.output/'surface.obj'); save_mesh(mesh,args.output/'surface.stl')
        plot_mesh(mesh,args.output/'surface.png'); write_json(args.output/'mesh_quality.json',mesh.quality_report())
        print(json.dumps(mesh.quality_report(),indent=2)); return 0
    if args.command=='analyze': plot_run(args.output); return 0
    reports=[]
    for case in CASES if args.command=='suite' else (args.case,):
        spec=json.loads(args.config.read_text()) if args.config else case_spec(case,args.preset,dx=args.dx,backend=args.backend,device=args.device)
        if args.config:
            from .bodies import resolve_case_paths
            resolve_case_paths(spec,args.config)
        if args.end_time is not None: spec['end_time']=args.end_time
        if args.command=='config':
            args.output.parent.mkdir(parents=True,exist_ok=True)
            write_json(args.output,spec); return 0
        out=args.output/case if args.command=='suite' else args.output
        report=run_case(spec,out,max_steps=args.steps,restart=args.restart,make_plots=not args.no_plots)
        reports.append(report)
        print(json.dumps({k:report[k] for k in ('case','status','steps','time','elapsed_seconds')},indent=2),flush=True)
    if args.command=='suite':
        write_json(args.output/'suite_report.json',{'status':'passed' if all(r['status']=='passed' for r in reports) else 'incomplete','runs':reports})
    return 0 if all(r['status']=='passed' for r in reports) else 2


if __name__=='__main__': raise SystemExit(main())
