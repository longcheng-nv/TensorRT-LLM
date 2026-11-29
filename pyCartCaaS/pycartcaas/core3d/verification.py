"""Standalone equation-level numerical verification, independent of pytest.

Analytic weak-acoustic waves and viscous shear decay exercise the complete
time integrator in x/y/z.  Continuous manufactured viscous/thermal derivatives
also check the stress and heat-conduction factors.  IB tests check conservation,
adjointness, rigid motion, and the actual SSPRK projection load accounting.
Passing these checks verifies numerical contracts; it does not establish
resolved sphere shedding, car aerodynamics, or rotor far-field sound levels.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from .config import CaseConfig3D
from .solver import Solver3D
from .state import conservative
from .numerics import rhs
from .ib import ImmersedBoundary3D,build_delta_operators,rotation_matrix


THRESHOLDS = {
    "acoustic_fine_relative_l2":5e-5,
    "minimum_observed_order":3.,
    "shear_fine_relative_amplitude":2e-6,
    "manufactured_fine_relative_l2":1e-4,
    "periodic_integral_relative_drift":2e-12,
    "freestream_max_error":1e-13,
    "ib_wall_error":1e-8,
    "ib_solve_relative_residual":1e-9,
    "ib_adjoint_absolute_error":1e-13,
    "ib_load_balance_absolute_error":1e-11,
    "ib_internal_energy_error":1e-13,
    "rigid_motion_coordinate_error":1e-13,
    "rigid_compatible_projection_error":1e-12,
}


def _json_default(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def _periodic(n,backend,device,**kwargs):
    settings=dict(nx=n,ny=n,nz=n,length_x=2*math.pi,length_y=2*math.pi,
        length_z=2*math.pi,mach=0.,periodic_axes=("x","y","z"),
        sponge_cells=0,filter_sigma=0.,cfl=.12,backend=backend,device=device)
    settings.update(kwargs)
    return CaseConfig3D(**settings)


def _numpy(s,value):
    return s.state.backend.to_numpy(value)


def _set_state(s,rho,velocity,pressure):
    s.state.q=s.state.backend.asarray(conservative(rho,velocity,pressure,s.config.gamma))
    s.initial_integrals=s._integrals()


def _advance(s,end):
    while s.state.time < end-1e-14:
        s.step(min(s.estimate_dt(),end-s.state.time),diagnostics=False)


def _coordinates(s):
    z,y,x=np.meshgrid(s.state.z,s.state.y,s.state.x,indexing="ij")
    return x,y,z


def _orders(rows,key):
    return [float(math.log(a[key]/b[key])/math.log(b["n"]/a["n"]))
            for a,b in zip(rows[:-1],rows[1:])]


def acoustic_convergence(grid_sizes,backend="numpy",device="cpu"):
    result=[]
    for mode in ((1,0,0),(0,1,0),(0,0,1),(1,1,1)):
        rows=[]
        for n in grid_sizes:
            c=_periodic(n,backend,device)
            s=Solver3D.initialize(c)
            xyz=_coordinates(s)
            phase=sum(k*x for k,x in zip(mode,xyz))
            kmag=float(np.linalg.norm(mode)); amplitude=1e-6
            perturbation=amplitude*np.cos(phase)
            _set_state(s,1+perturbation,np.stack([perturbation*k/kmag for k in mode]),
                       1/c.gamma+perturbation)
            initial=s._integrals(); end=.35
            _advance(s,end)
            exact=amplitude*np.cos(phase-kmag*end)
            actual=_numpy(s,s.state.p)-1/c.gamma
            relative=float(np.linalg.norm(actual-exact)/np.linalg.norm(exact))
            drift=float(np.max(np.abs(s._integrals()-initial))/max(1.,np.max(np.abs(initial))))
            rows.append({"n":int(n),"h":2*math.pi/n,"relative_l2":relative,
                         "integral_relative_drift":drift,"steps":s.state.iteration,
                         "rms_numerical":float(np.sqrt(np.mean(actual**2))),
                         "rms_analytic":float(np.sqrt(np.mean(exact**2)))})
        orders=_orders(rows,"relative_l2")
        result.append({"mode":list(mode),"rows":rows,"observed_orders":orders,
                       "checks":{"fine_error":rows[-1]["relative_l2"]<THRESHOLDS["acoustic_fine_relative_l2"],
                                 "observed_order":min(orders)>=THRESHOLDS["minimum_observed_order"],
                                 "conservation":max(r["integral_relative_drift"] for r in rows)<THRESHOLDS["periodic_integral_relative_drift"]}})
    return result


def shear_convergence(grid_sizes,backend="numpy",device="cpu"):
    result=[]
    # Each off-diagonal velocity gradient and each momentum component appears.
    for component,direction in ((0,2),(1,0),(2,1)):
        rows=[]
        for n in grid_sizes:
            c=_periodic(n,backend,device,ns_flag=1,reference_velocity=1.,reynolds=20.,viscosity_law="constant")
            s=Solver3D.initialize(c)
            shape=np.sin(_coordinates(s)[direction]); amplitude=1e-4
            velocity=np.zeros((3,)+c.shape);velocity[component]=amplitude*shape
            _set_state(s,np.ones(c.shape),velocity,np.full(c.shape,1/c.gamma))
            initial=s._integrals(); end=.3
            _advance(s,end)
            measured=float(np.sum(_numpy(s,s.state.velocity[component])*shape)/np.sum(shape**2))
            expected=amplitude*math.exp(-c.viscosity*end)
            relative=abs(measured/expected-1)
            drift=float(np.max(np.abs(s._integrals()-initial))/max(1.,np.max(np.abs(initial))))
            rows.append({"n":int(n),"h":2*math.pi/n,"relative_amplitude_error":relative,
                         "measured_amplitude":measured,"analytic_amplitude":expected,
                         "integral_relative_drift":drift,"steps":s.state.iteration})
        orders=_orders(rows,"relative_amplitude_error")
        result.append({"velocity_component":component,"variation_direction":direction,
                       "rows":rows,"observed_orders":orders,
                       "checks":{"fine_error":rows[-1]["relative_amplitude_error"]<THRESHOLDS["shear_fine_relative_amplitude"],
                                 "observed_order":min(orders)>=THRESHOLDS["minimum_observed_order"],
                                 "conservation":max(r["integral_relative_drift"] for r in rows)<THRESHOLDS["periodic_integral_relative_drift"]}})
    return result


def manufactured_flux_convergence(grid_sizes,backend="numpy",device="cpu"):
    rows=[]
    for n in grid_sizes:
        c=_periodic(n,backend,device,ns_flag=1,reference_velocity=1.,reynolds=10.,viscosity_law="constant")
        s=Solver3D.initialize(c);x,y,z=_coordinates(s)
        amplitude=1e-5
        velocity=np.zeros((3,)+c.shape);velocity[2]=amplitude*np.sin(z)
        _set_state(s,np.ones(c.shape),velocity,np.full(c.shape,1/c.gamma))
        visc=_numpy(s,rhs(s.state.q,c)-rhs(s.state.q,replace(c,ns_flag=0)))
        longitudinal=-(4/3)*c.viscosity*amplitude*np.sin(z)
        e_stress=float(np.linalg.norm(visc[3]-longitudinal)/np.linalg.norm(longitudinal))
        _set_state(s,np.ones(c.shape),np.zeros((3,)+c.shape),(1+amplitude*np.cos(x))/c.gamma)
        visc=_numpy(s,rhs(s.state.q,c)-rhs(s.state.q,replace(c,ns_flag=0)))
        heat=-c.viscosity/((c.gamma-1)*c.prandtl)*amplitude*np.cos(x)
        e_heat=float(np.linalg.norm(visc[4]-heat)/np.linalg.norm(heat))
        rows.append({"n":int(n),"h":2*math.pi/n,"stress_relative_l2":e_stress,"heat_relative_l2":e_heat})
    return {"rows":rows,"stress_orders":_orders(rows,"stress_relative_l2"),
            "heat_orders":_orders(rows,"heat_relative_l2"),
            "checks":{"longitudinal_stress":rows[-1]["stress_relative_l2"]<THRESHOLDS["manufactured_fine_relative_l2"],
                      "heat_conduction":rows[-1]["heat_relative_l2"]<THRESHOLDS["manufactured_fine_relative_l2"],
                      "stress_order":min(_orders(rows,"stress_relative_l2"))>=THRESHOLDS["minimum_observed_order"],
                      "heat_order":min(_orders(rows,"heat_relative_l2"))>=THRESHOLDS["minimum_observed_order"]}}


def freestream_verification(backend="numpy",device="cpu"):
    rows=[]
    for ns in (0,1):
        for periodic in (True,False):
            c=_periodic(12,backend,device,ns_flag=ns,reference_velocity=.2,
                freestream_velocity=(.1,-.07,.04),periodic_axes=("x","y","z") if periodic else (),
                sponge_cells=0 if periodic else 4,sponge_strength=3.,filter_sigma=.02)
            s=Solver3D.initialize(c);before=_numpy(s,s.state.q).copy()
            for _ in range(5):s.step(diagnostics=False)
            error=float(np.max(abs(_numpy(s,s.state.q)-before)))
            rows.append({"ns_flag":ns,"periodic":periodic,"max_error":error,
                         "passed":error<THRESHOLDS["freestream_max_error"]})
    return {"rows":rows,"checks":{"freestream_preserved":all(r["passed"] for r in rows)}}


def immersed_boundary_verification(backend="numpy",device="cpu"):
    from ..geometry3d import generate_surface
    c=_periodic(24,backend,device,ns_flag=1,reference_velocity=.15,reynolds=300.,
                length_x=4.8,length_y=4.8,length_z=4.8,freestream_velocity=(.15,0.,0.))
    s=Solver3D.initialize(c);axes=(s.state.x,s.state.y,s.state.z)
    sphere=generate_surface({"type":"sphere","radius":.5},.24)
    points,normals,areas=sphere.vertex_quadrature()
    ops=build_delta_operators(points,axes,areas)
    rng=np.random.default_rng(2026)
    v=rng.normal(size=len(ops.active_indices));f=rng.normal(size=len(points))
    adjoint=abs(np.dot(ops.interpolation@v,ops.surface_volumes*f)-
                np.dot(v,ops.spreading@f)*ops.cell_volume)
    ib=ImmersedBoundary3D(sphere,axes,ns_flag=1)
    initial=_numpy(s,s.state.q).copy()
    diagnostic=ib.apply(s.state.q,.01,0.)
    corrected=_numpy(s,s.state.q)
    internal=lambda q:q[4]-.5*np.sum(q[1:4]*q[1:4],axis=0)/q[0]
    energy_error=float(np.max(abs(internal(corrected)-internal(initial))))
    impulse=(corrected[1:4]-initial[1:4]).sum(axis=(1,2,3))*math.prod(c.spacing)
    balance=float(np.linalg.norm(impulse+.01*np.asarray(diagnostic["force"])))
    first_moment=float(np.max(abs(ops.interpolation@ops.active_coordinates-points)))
    # A rigid velocity field is reproduced exactly by the moment-preserving
    # interpolation, including arbitrary-axis rotation and translation.
    rotor=generate_surface({"type":"rotor","blades":3,"root_radius":.2,
        "tip_radius":.75,"chord":.35,"pitch_degrees":25.,"camber":.02},.24)
    omega=np.array([.07,.11,.23]);translation=np.array([.01,-.02,.03]);sample_time=.13
    rigid_ib=ImmersedBoundary3D(rotor,axes,ns_flag=1,omega=omega,translation_velocity=translation)
    x,y,z=_coordinates(s);coordinates=np.stack((x,y,z),axis=-1)
    center=translation*sample_time
    velocity=np.moveaxis(np.cross(omega,coordinates-center)+translation,-1,0)
    _set_state(s,np.ones(c.shape),velocity,np.full(c.shape,1/c.gamma))
    before=_numpy(s,s.state.q).copy();compatible=rigid_ib.apply(s.state.q,.01,sample_time)
    rigid_error=float(np.max(abs(_numpy(s,s.state.q)-before)))
    R=rotation_matrix(omega,sample_time)
    expected_points=rigid_ib.reference_points@R.T+center
    pose_error=float(np.max(abs(rigid_ib.points-expected_points)))
    # An initially resting fluid checks nonzero moving-wall corrections for
    # both Euler normal slip and viscous no slip on actual 3D blade geometry.
    moving=[]
    for ns in (0,1):
        body=ImmersedBoundary3D(rotor,axes,ns_flag=ns,omega=omega)
        _set_state(s,np.ones(c.shape),np.zeros((3,)+c.shape),np.full(c.shape,1/c.gamma))
        d=body.apply(s.state.q,.01,sample_time)
        moving.append({"ns_flag":ns,"wall_error":d["wall_error_max"],
                       "relative_residual":d["linear_relative_residual"],
                       "force":d["force"],"torque":d["torque"],
                       "normal_slip":d["normal_slip_linf"],
                       "tangential_slip":d["tangential_slip_linf"]})
    # Actual SSPRK3, actual IMM, periodic fluxes: global momentum and energy
    # changes must equal the three algebraically weighted projection impulses.
    coupled=Solver3D.initialize(c)
    coupled.ib=ImmersedBoundary3D(sphere,axes,ns_flag=1)
    coupled.project_initial_boundary()
    before=coupled._integrals();force_impulse=np.zeros(3);energy_injection=0.
    for _ in range(6):
        dt=min(.01,coupled.estimate_dt());coupled.step(dt,diagnostics=False)
        force_impulse+=dt*np.asarray(coupled.last_ib["force"])
        energy_injection+=dt*coupled.last_ib["work_rate"]
    difference=coupled._integrals()-before
    stage_momentum_error=float(np.linalg.norm(difference[1:4]+force_impulse))
    stage_energy_error=abs(float(difference[4]-energy_injection))
    checks={"adjoint":adjoint<THRESHOLDS["ib_adjoint_absolute_error"],
            "partition":ops.partition_error<1e-12,"first_moment":first_moment<1e-12,
            "stationary_no_slip":diagnostic["wall_error_max"]<THRESHOLDS["ib_wall_error"],
            "influence_residual":diagnostic["linear_relative_residual"]<THRESHOLDS["ib_solve_relative_residual"],
            "force_balance":balance<THRESHOLDS["ib_load_balance_absolute_error"],
            "internal_energy":energy_error<THRESHOLDS["ib_internal_energy_error"],
            "rigid_compatible_velocity":rigid_error<THRESHOLDS["rigid_compatible_projection_error"],
            "rotated_pose":pose_error<THRESHOLDS["rigid_motion_coordinate_error"],
            "moving_euler_and_ns_wall":all(r["wall_error"]<THRESHOLDS["ib_wall_error"] for r in moving),
            "moving_solve_residual":all(r["relative_residual"]<THRESHOLDS["ib_solve_relative_residual"] for r in moving),
            "ssprk_momentum_balance":stage_momentum_error<THRESHOLDS["ib_load_balance_absolute_error"],
            "ssprk_energy_balance":stage_energy_error<THRESHOLDS["ib_load_balance_absolute_error"]}
    return {"adjoint_absolute_error":float(adjoint),"partition_error":ops.partition_error,
            "first_moment_error":first_moment,"stationary_sphere":diagnostic,
            "pressure_preserving_internal_energy_error":energy_error,"force_balance_error":balance,
            "rigid_compatible_projection_error":rigid_error,"rigid_pose_error":pose_error,
            "moving_blades":moving,"ssprk_momentum_balance_error":stage_momentum_error,
            "ssprk_energy_balance_error":stage_energy_error,"checks":checks}


def _failed_checks(value,path=""):
    failed=[]
    if isinstance(value,dict):
        for k,v in value.items():
            if k=="checks":
                failed.extend(f"{path}.{name}" for name,passed in v.items() if not passed)
            else:failed.extend(_failed_checks(v,f"{path}.{k}" if path else k))
    elif isinstance(value,list):
        for i,v in enumerate(value):failed.extend(_failed_checks(v,f"{path}[{i}]"))
    return failed


def plot_verification(report,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
    for result in report["acoustic_convergence"]:
        rows=result["rows"]
        axs[0].loglog([r["h"] for r in rows],[r["relative_l2"] for r in rows],"o-",label=f"k={result['mode']}")
    axs[0].set(xlabel="Cartesian spacing h",ylabel="Relative pressure L2 error",title="Direct acoustic propagation")
    for result in report["shear_convergence"]:
        rows=result["rows"]
        axs[1].loglog([r["h"] for r in rows],[r["relative_amplitude_error"] for r in rows],"o-",
                      label=f"u{result['velocity_component']} varies in x{result['variation_direction']}")
    axs[1].set(xlabel="Cartesian spacing h",ylabel="Relative decay amplitude error",title="Navier-Stokes shear decay")
    rows=report["manufactured_flux_convergence"]["rows"]
    for key,label in (("stress_relative_l2","Longitudinal stress"),("heat_relative_l2","Heat conduction")):
        axs[2].loglog([r["h"] for r in rows],[r[key] for r in rows],"o-",label=label)
    axs[2].set(xlabel="Cartesian spacing h",ylabel="Relative RHS L2 error",title="Continuous manufactured fluxes")
    for ax in axs:
        ax.grid(True,which="both",alpha=.25);ax.legend(fontsize=7)
    fig.savefig(Path(output)/"convergence.png",dpi=180);plt.close(fig)


def run_verification(output,*,backend="numpy",device="cpu",grid_sizes=(12,18,24),make_plots=True):
    """Run all verification gates, save reviewable JSON/plot, return report."""
    grids=tuple(int(n) for n in grid_sizes)
    if len(grids)<3 or any(n<8 for n in grids) or any(b<=a for a,b in zip(grids[:-1],grids[1:])):
        raise ValueError("Use at least three strictly increasing grid sizes >=8")
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    report={"schema":"pycartcaas.core3d.verification.v1","backend":backend,"device":device,
            "grid_sizes":list(grids),"thresholds":THRESHOLDS,"platform":platform.platform(),
            "numpy":np.__version__,"scope":"numerical verification, not physical validation of body-noise cases"}
    try:
        for name,function in (("freestream",freestream_verification),
                              ("acoustic_convergence",lambda b,d:acoustic_convergence(grids,b,d)),
                              ("shear_convergence",lambda b,d:shear_convergence(grids,b,d)),
                              ("manufactured_flux_convergence",lambda b,d:manufactured_flux_convergence(grids,b,d)),
                              ("immersed_boundary",immersed_boundary_verification)):
            report[name]=function(backend,device)
            print(f"verification: {name} finished",flush=True)
        failures=_failed_checks(report)
        report.update(status="passed" if not failures else "failed",failed_checks=failures,
                      elapsed_seconds=time.perf_counter()-start)
        (out/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False,default=_json_default)+"\n")
        if make_plots:plot_verification(report,out)
        return report
    except Exception as error:
        report.update(status="failed",error_type=type(error).__name__,message=str(error),
                      elapsed_seconds=time.perf_counter()-start)
        (out/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False,default=_json_default)+"\n")
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/three_dimensional/verification"))
    parser.add_argument("--backend",choices=("numpy","torch"),default="numpy")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--grids",type=int,nargs="+",default=(12,18,24))
    parser.add_argument("--no-plots",action="store_true")
    args=parser.parse_args(argv)
    report=run_verification(args.output,backend=args.backend,device=args.device,
                            grid_sizes=args.grids,make_plots=not args.no_plots)
    print(json.dumps({k:report[k] for k in ("status","failed_checks","elapsed_seconds")},indent=2))
    return 0 if report["status"]=="passed" else 1


if __name__=="__main__":raise SystemExit(main())
