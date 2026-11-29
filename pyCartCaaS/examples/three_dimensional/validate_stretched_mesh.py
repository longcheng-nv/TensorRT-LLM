"""Thesis 3.2.2 stretched mesh in core3d: acoustic return measured where the body sits.

An acoustic packet starts in the uniform block. It crosses the C2 block junction,
the quartic stretched cells and the PML, which continues the same polynomial. The
reference is the same-h uniform grid, extended so that nothing returns within the
window. The pressure difference is evaluated in the uniform block, where both grids
have identical cell centres (no interpolation), and normalized by the incident peak.

The layout follows the rotor mesh design rules: blocks 0.8 D around the rotor
(1.2 D downstream in z), physical size about 4.5 times the blade-passing wavelength,
q0 = 1.008, and a PML of about 1.1 wavelengths. The physics are read from the rotor
configuration ``configs/rotor12_re5000_h16``: energy-stable N-S at Re_ref 5000, Sutherland,
background and ADCF filters, mean flow (0, 0, 0.04), CFL 0.6.

Cases (non-open axes are periodic with 8 uniform cells):
  stretched_z_up / stretched_z_down : rotor z axis at h = 1/128, packet along +z / -z
  uniform_pml160_z_up                : the uniform rotor layout (768 cells, PML 160) for comparison
  stretched_xz_oblique               : x and z stretched (same layout) at h = 1/32, 45-degree packet

Run inside the pytorch-26.05 container on one GPU:
  python examples/three_dimensional/validate_stretched_mesh.py --out DIR [--cases ...] [--device cuda:0]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402
from pycartcaas.core3d.mesh import mesh_axes, mesh_summary  # noqa: E402
from pycartcaas.core3d.solver import Solver3D  # noqa: E402
from pycartcaas.core3d.state import State3D, conservative, primitive  # noqa: E402

PRODUCTION = ROOT / 'examples/three_dimensional/configs/rotor12_re5000_h16/rotor12_ns_re5000_h16_t50_pml160_lowmem_ckpt2.json'
LAYOUT = {"x": {"block": [-1.6, 1.6], "physical": [-4.9087, 4.9087]},
          "z": {"block": [-1.6, 2.4], "physical": [-4.5087, 5.3087]}}
CASES = {
    "stretched_z_up": dict(open_axes="z", h=1 / 128, pml=40, direction=(0., 0., 1.), width=.2),
    "stretched_z_down": dict(open_axes="z", h=1 / 128, pml=40, direction=(0., 0., -1.), width=.2),
    "uniform_pml160_z_up": dict(open_axes="z", h=1 / 128, pml=160, direction=(0., 0., 1.), width=.2, uniform=768),
    "stretched_xz_oblique": dict(open_axes="xz", h=1 / 32, pml=24, direction=(1., 0., 1.), width=.4),
    # Wider packets (dominant wavelength ~ 2 x width) closer to the rotor's blade-passing wavelength 2.18.
    "stretched_z_up_w08": dict(open_axes="z", h=1 / 128, pml=40, direction=(0., 0., 1.), width=.8, end_time=16.),
    "uniform_pml160_z_up_w08": dict(open_axes="z", h=1 / 128, pml=160, direction=(0., 0., 1.), width=.8,
                                    uniform=768, end_time=16.),
    "stretched_z_up_w04": dict(open_axes="z", h=1 / 128, pml=40, direction=(0., 0., 1.), width=.4, end_time=15.),
    "uniform_pml160_z_up_w04": dict(open_axes="z", h=1 / 128, pml=160, direction=(0., 0., 1.), width=.4,
                                    uniform=768, end_time=15.),
}


def physics(device):
    c = json.loads(PRODUCTION.read_text())
    k = c["config"]
    return c["filter_reference_dt"], dict(
        ns_flag=1, reynolds=k["reynolds"], reference_velocity=k["reference_velocity"],
        reference_length=k["reference_length"], viscosity_law=k["viscosity_law"],
        viscous_scheme=k["viscous_scheme"], prandtl=k["prandtl"], filter_sigma=k["filter_sigma"],
        dc_filter_enabled=k["dc_filter_enabled"], dc_filter_threshold=k["dc_filter_threshold"],
        cfl=k["cfl"], freestream_velocity=tuple(k["freestream_velocity"]), mach=0.,
        pml_sigma_max=k["pml_sigma_max"], pml_exponent=k["pml_exponent"], backend="torch", device=device)


def case_config(case, base):
    h = case["h"]
    if "uniform" in case:
        n = case["uniform"]
        sizes = [n if a in case["open_axes"] else 8 for a in "xyz"]
        return CaseConfig3D(nx=sizes[0], ny=sizes[1], nz=sizes[2], length_x=sizes[0] * h, length_y=sizes[1] * h,
                            length_z=sizes[2] * h, periodic_axes=tuple(a for a in "xyz" if a not in case["open_axes"]),
                            boundary_condition="nonlinear_pml", pml_cells=case["pml"], **base)
    spec = {"kind": "thesis_quartic", "h": h, "q0": 1.008}
    for a in "xyz":
        spec[a] = (LAYOUT["z" if a == "z" else "x"] if a in case["open_axes"] else {"periodic_cells": 8})
    return CaseConfig3D.with_mesh(spec, case["pml"], **base)


def reference_config(case, base, end_time, source):
    """Same-h uniform 'farfield' grid on the h lattice, large enough that nothing returns in the window."""
    h = case["h"]
    guard = case["width"] + 1.1 * (1 + .04) * end_time + 12 * h
    half = int(math.ceil(guard / h))
    sizes, origin = [], []
    for j, a in enumerate("xyz"):
        if a in case["open_axes"]:
            offset = int(round(source[j] / h))
            sizes.append(2 * half)
            origin.append((offset - half) * h)
        else:
            sizes.append(8)
            origin.append(-4 * h)
    return CaseConfig3D(nx=sizes[0], ny=sizes[1], nz=sizes[2], length_x=sizes[0] * h, length_y=sizes[1] * h,
                        length_z=sizes[2] * h, origin=tuple(origin),
                        periodic_axes=tuple(a for a in "xyz" if a not in case["open_axes"]),
                        boundary_condition="farfield", **base)


def packet(axes, case, source, velocity, amplitude=1.4e-5, gamma=1.4):
    """Compact isentropic simple-wave acoustic packet: a smooth pressure bump with the simple-wave
    velocity 2 (c - 1)/(gamma - 1) along the packet direction on top of the mean flow."""
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    coords = [x - source[0], y - source[1], z - source[2]]
    radius = np.sqrt(sum(coords["xyz".index(a)] ** 2 for a in case["open_axes"])) / case["width"]
    bump = np.zeros_like(radius)
    inside = radius < 1
    bump[inside] = np.exp(1 - 1 / (1 - radius[inside] ** 2))
    pressure = (1 + amplitude * bump) / gamma
    rho = (gamma * pressure) ** (1 / gamma)
    sound = np.sqrt(gamma * pressure / rho)
    normal = np.asarray(case["direction"]) / np.linalg.norm(case["direction"])
    vel = np.broadcast_to(np.asarray(velocity)[:, None, None, None], (3,) + x.shape).copy()
    vel += normal[:, None, None, None] * (2 * (sound - 1) / (gamma - 1))[None]
    return rho, vel, pressure


def make_solver(config, case, source):
    state = State3D.initialize(config)
    rho, vel, p = packet((state.x, state.y, state.z), case, source, config.velocity, gamma=config.gamma)
    state.q = state.backend.asarray(conservative(rho, vel, p, config.gamma))
    solver = Solver3D(state)
    if getattr(state, "pml_aux", None) is not None:
        state.pml_aux[...] = 0.
    return solver


def comparison_slices(solver, reference, case):
    """Case region (uniform block, or the physical interior of a uniform case) and the coincident reference cells."""
    region, ref_region = [], []
    h = case["h"]
    stretched = mesh_axes(solver.config)
    for j, a in enumerate("xyz"):
        axis = (solver.state.x, solver.state.y, solver.state.z)[j]
        ref = (reference.state.x, reference.state.y, reference.state.z)[j]
        if a not in case["open_axes"]:
            start, stop = 0, len(axis)
        elif stretched is not None:
            start, stop = stretched[j].block
        else:
            start, stop = case["pml"], len(axis) - case["pml"]
        offset = int(round((axis[start] - ref[0]) / h))
        if offset < 0 or offset + stop - start > len(ref) or not np.array_equal(axis[start:stop], ref[offset:offset + stop - start]):
            raise ValueError(f"{a}: case and reference cells do not coincide (interpolation forbidden)")
        region.append(slice(start, stop))
        ref_region.append(slice(offset, offset + stop - start))
    return (slice(None), *region[::-1]), (slice(None), *ref_region[::-1])


def run(name, case, out, device, end_time):
    filter_dt, base = physics(device)
    config = case_config(case, base)
    stretched = mesh_axes(config)
    source = [0., 0., 0.]
    for j, a in enumerate("xyz"):
        if a in case["open_axes"] and stretched is not None:
            lo, hi = stretched[j].faces[stretched[j].block[0]], stretched[j].faces[stretched[j].block[1]]
            source[j] = round(.5 * (lo + hi) / case["h"]) * case["h"]
    ref_config = reference_config(case, base, end_time, source)
    solver, reference = make_solver(config, case, source), make_solver(ref_config, case, source)
    region, ref_region = comparison_slices(solver, reference, case)
    gamma = config.gamma

    def pressure(s, index):
        return primitive(s.state.q[index], gamma)[2] - 1 / gamma

    incident = float(pressure(reference, ref_region).abs().max())
    rows, started = [], time.perf_counter()
    samples = np.arange(0., end_time + 1e-12, .05)
    for target in samples:
        while solver.state.time < target - 1e-12:
            dt = min(solver.estimate_dt(), reference.estimate_dt(), filter_dt, target - solver.state.time)
            for s in (solver, reference):
                s.step(dt, diagnostics=False, filter_scale=dt / filter_dt)
        difference = float((pressure(solver, region) - pressure(reference, ref_region)).abs().max())
        present = float(pressure(reference, ref_region).abs().max())
        rows.append(dict(time=float(solver.state.time), difference=difference, reference_in_region=present))
    seconds = time.perf_counter() - started
    differences = np.array([r["difference"] for r in rows])
    presence = np.array([r["reference_in_region"] for r in rows])
    # After the incident packet has left the region (reference below 1e-3 of its peak), only returns remain.
    gone = np.flatnonzero(presence < 1e-3 * incident)
    late = differences[gone[0]:] if len(gone) else np.array([])
    report = {
        "case": name, "parameters": case, "end_time": end_time, "steps": int(solver.state.iteration),
        "seconds": seconds, "cells": int(np.prod(config.shape)), "reference_cells": int(np.prod(ref_config.shape)),
        "mesh": mesh_summary(config.mesh, config.pml_cells) if config.mesh else "uniform",
        "incident_peak": incident, "max_normalized_difference": float(differences.max() / incident),
        "max_normalized_return_after_packet_left": float(late.max() / incident) if len(late) else None,
        "packet_left_region_at": float(rows[gone[0]]["time"]) if len(gone) else None,
        "history": rows}
    (out / f"{name}.json").write_text(json.dumps(report, indent=1))
    print(f"{name}: cells {report['cells']}, ref {report['reference_cells']}, steps {report['steps']}, "
          f"{seconds:.0f} s; max |dp|/peak {report['max_normalized_difference']:.3e}, after the packet left "
          f"{report['max_normalized_return_after_packet_left']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--end-time", type=float, default=14.)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {name: run(name, CASES[name], out, args.device, CASES[name].get("end_time", args.end_time))
               for name in args.cases}
    (out / "summary.json").write_text(json.dumps(
        {k: {key: v[key] for key in ("max_normalized_difference", "max_normalized_return_after_packet_left",
                                     "packet_left_region_at", "cells", "reference_cells", "steps", "seconds")}
         for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
