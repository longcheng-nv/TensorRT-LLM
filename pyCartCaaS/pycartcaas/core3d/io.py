"""Portable, pickle-free 3D snapshots and checkpoints."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import os
import numpy as np
from .state import primitive


def save_checkpoint(solver,path):
    """Flow checkpoint; moving-body definition is reconstructed by the caller."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    auxiliary=solver.state.pml_aux
    metadata={"format":"pycartcaas-core3d-v2" if auxiliary is not None else "pycartcaas-core3d-v1","config":asdict(solver.config),
              "time":solver.state.time,"iteration":solver.state.iteration,
              "last_dt":solver.last_dt,"initial_integrals":solver.initial_integrals.tolist(),
              "last_ib":solver.last_ib,
              "pml":None if solver.pml_coefficients is None else solver.pml_coefficients.metadata}
    from .incident import PlaneWaveIncidence
    if isinstance(getattr(solver,'incident',None), PlaneWaveIncidence):
        metadata['incident_waves'] = solver.incident.wave_data()
    temporary=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as f:
            payload={"q":solver.state.backend.to_numpy(solver.state.q),
                     "metadata":np.array(json.dumps(metadata))}
            if auxiliary is not None:
                from .pml_compact import is_compact
                # Layer-compact storage is written in the unchanged dense v2 layout.
                dense=auxiliary.to_dense() if is_compact(auxiliary) else auxiliary
                payload["pml_aux"]=solver.state.backend.to_numpy(dense)
            np.savez_compressed(f,**payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_checkpoint(path,ib=None,backend=None,device=None):
    from .solver import Solver3D
    from .config import CaseConfig3D
    with np.load(path,allow_pickle=False) as data:
        metadata=json.loads(str(data["metadata"]))
        if metadata.get("format") not in ("pycartcaas-core3d-v1","pycartcaas-core3d-v2"):
            raise ValueError("Unsupported checkpoint format")
        clock=float(metadata["time"]);last_dt=float(metadata["last_dt"])
        iteration=metadata["iteration"]
        initial=np.asarray(metadata["initial_integrals"],dtype=np.float64)
        if not np.isfinite(clock) or clock<0 or not np.isfinite(last_dt) or last_dt<0:
            raise ValueError("Checkpoint time and last_dt must be finite and nonnegative")
        if type(iteration) is not int or iteration<0:
            raise ValueError("Checkpoint iteration must be a nonnegative integer")
        if initial.shape!=(5,) or not np.isfinite(initial).all():
            raise ValueError("Checkpoint initial integrals must contain five finite values")
        if not isinstance(metadata.get("last_ib",{}),dict):
            raise ValueError("Checkpoint immersed-boundary diagnostics must be a dictionary")
        cfg=metadata["config"]
        # Historical files did not name their sponge boundary. A changed
        # constructor default must never change the equations of a restart.
        cfg.setdefault("boundary_condition","sponge")
        for key in ("origin","freestream_velocity","periodic_axes","body_force","body_force_bounds","viscous_bounds"):
            if cfg.get(key) is not None:cfg[key]=tuple(cfg[key])
        if backend is not None:cfg["backend"]=backend
        if device is not None:cfg["device"]=device
        solver=Solver3D.initialize(CaseConfig3D.from_dict(cfg),ib=ib)
        if data["q"].shape!=solver.state.q.shape:raise ValueError("Checkpoint shape disagrees with config")
        if data["q"].dtype!=np.float64:raise ValueError("Checkpoint conservative state must be float64")
        solver.state.q=solver.state.backend.asarray(data["q"].copy())
        if solver.state.pml_aux is not None:
            if "pml_aux" not in data:
                raise ValueError("A nonlinear-PML restart requires its stored auxiliary state")
            if data["pml_aux"].shape!=solver.state.pml_aux.shape or data["pml_aux"].dtype!=np.float64:
                raise ValueError("Checkpoint PML auxiliary shape/dtype disagrees with config")
            if metadata.get("pml")!=solver.pml_coefficients.metadata:
                raise ValueError("Checkpoint nonlinear-PML model or coefficients disagree")
            dense=solver.state.backend.asarray(data["pml_aux"].copy())
            if solver.config.compact_pml_aux:
                from .pml_compact import CompactPMLAux
                dense=CompactPMLAux.from_dense(dense,solver.config)
            solver.state.pml_aux=dense
        elif "pml_aux" in data:
            raise ValueError("Checkpoint auxiliaries supplied for a boundary without nonlinear PML")
    solver._validate_coupled(solver.state.q,solver.state.pml_aux)
    solver.state.time=clock
    solver.state.iteration=iteration
    solver.last_dt=last_dt
    solver.last_ib=metadata.get("last_ib",{})
    solver.initial_integrals=initial
    if 'incident_waves' in metadata:
        from .incident import PlaneWaveIncidence
        solver.set_incident_field(PlaneWaveIncidence.restore(solver,metadata['incident_waves']))
    return solver


def save_vtk(solver,path):
    """Legacy structured-points VTK, readable in ParaView without extra packages."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    s=solver.state;c=solver.config
    rho,u,p=primitive(s.q,c.gamma)
    rho=s.backend.to_numpy(rho);u=s.backend.to_numpy(u);p=s.backend.to_numpy(p)
    with path.open("w") as f:
        f.write("# vtk DataFile Version 3.0\npyCartCaaS 3D direct pressure\nASCII\nDATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {c.nx} {c.ny} {c.nz}\nORIGIN {s.x[0]} {s.y[0]} {s.z[0]}\n")
        f.write("SPACING "+" ".join(map(str,c.spacing))+f"\nPOINT_DATA {rho.size}\n")
        for name,field in (("density",rho),("pressure",p),("pressure_perturbation",p-1/c.gamma)):
            f.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
            np.savetxt(f,field.reshape(-1),fmt="%.12e")
        f.write("VECTORS velocity double\n")
        np.savetxt(f,np.moveaxis(u,0,-1).reshape(-1,3),fmt="%.12e")
    return path
