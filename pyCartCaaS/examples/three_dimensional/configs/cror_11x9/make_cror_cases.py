"""Write the counter-rotating open rotor (CROR, 11 x 9 blades) multi-body case files.

The two rows are the camber surfaces of examples/three_dimensional/geometry/cror_open_rotor
(front_row.json, rear_row.json; source units metres, axis +x). Each body is placed by the same
transform: scale so the front-row tip radius is 1, rotate the source x axis onto +z, and shift the
pair so the middle between the rows lies at z = 0. The front row turns with +omega about +z, the
rear row with -omega (counter-rotation; the blade stagger of each row fixes its sense), the
freestream is +z. Everything else (stretched thesis mesh, nonlinear PML, exact-density root-GPU IB,
execution options) follows the rotor12 h16 fast configuration.

    python examples/three_dimensional/configs/cror_11x9/make_cror_cases.py
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402

GEOMETRY = ROOT / "examples/three_dimensional/geometry/cror_open_rotor"
TEMPLATE = ROOT / "examples/three_dimensional/configs/rotor12_re5000_h16/rotor12_ns_re5000_h16_t50_thesis_stretched_pml40_lowmem_ckpt2_fast_8gpu.json"
X_TO_Z = [[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]   # proper rotation: source x -> +z, y -> +x, z -> +y
OMEGA = .24                                              # front-row tip speed 0.24 (tip radius 1)
FREESTREAM = .12                                         # advance ratio J = pi U / (omega R) = 1.57


def placement():
    front = json.loads((GEOMETRY / "front_row.json").read_text())
    rear = json.loads((GEOMETRY / "rear_row.json").read_text())
    scale = 1. / front["blade_tip_radius"]
    axial = [a for row in (front, rear) for s in row["stations"] for a in s["axial"]]
    shift = -.5 * (min(axial) + max(axial)) * scale
    return {"scale": round(scale, 9), "rotation": X_TO_Z, "translation": [0., 0., round(shift, 9)]}


def z_slab_planes(cfg, case, world=8, margin_cells=3):
    """Eight z slabs with one rank owning the rows' swept band plus the delta support (it becomes the
    IB root with ib_root=auto, so the root projection needs no support gather); the other planes are
    shared evenly. Execution only: the state does not depend on the decomposition."""
    from pycartcaas.core3d.bodies import build_bodies_mesh, swept_bounds
    from pycartcaas.core3d.mesh import physical_axes
    z = physical_axes(cfg)[2]
    lo, hi = swept_bounds(build_bodies_mesh(dict(case, bodies=[dict(b, geometry=str((HERE / b["geometry"]).resolve()))
                                                             for b in case["bodies"]])))
    pad = (1.5 + margin_cells) * cfg.spacing[2]
    start, stop = int(np.searchsorted(z, lo[2] - pad)), int(np.searchsorted(z, hi[2] + pad))
    below, above = start, cfg.nz - stop
    ranks_below = int(round((world - 1) * below / (below + above)))

    def split(count, parts):
        return [count // parts + (1 if i < count % parts else 0) for i in range(parts)]
    planes = split(below, ranks_below) + [stop - start] + split(above, world - 1 - ranks_below)
    assert sum(planes) == cfg.nz and min(planes) >= 6
    return planes


def z_slab_planes_per_row(cfg, case, ib_planes, world=8, margin_cells=3):
    """Eight z slabs for ``ib_root: per_body``: one rank per row owns that row's swept band plus the delta
    support (it becomes that row's IB root), extended by fluid planes so that its fluid work plus its share
    of the influence solve (``ib_planes`` = estimated solve cost of BOTH rows in fluid-plane units, split
    by marker count) matches the other ranks. Execution only: the state does not depend on it."""
    from pycartcaas.core3d.bodies import build_bodies_mesh, mesh_bodies, swept_box
    from pycartcaas.core3d.mesh import physical_axes
    z = physical_axes(cfg)[2]
    mesh = build_bodies_mesh(dict(case, bodies=[dict(b, geometry=str((HERE / b["geometry"]).resolve())) for b in case["bodies"]]))
    pad = (1.5 + margin_cells) * cfg.spacing[2]
    entries = mesh_bodies(mesh)
    bands, markers = [], []
    for e in entries:
        lo, hi = swept_box(mesh.vertices[e["vertex_start"]:e["vertex_stop"]], e["omega"], e["rotation_center"])
        bands.append((int(np.searchsorted(z, lo[2] - pad)), int(np.searchsorted(z, hi[2] + pad))))
        markers.append(e["vertex_stop"] - e["vertex_start"])
    (f0, f1), (r0, r1) = bands
    assert f1 <= r0, "the rows' support bands overlap in z"
    share = [ib_planes * m / sum(markers) for m in markers]
    nz, minimum = cfg.nz, 6

    def layout(load):
        """Slab boundaries with every rank's planes (+ IB share on the two roots) <= load, or None."""
        for k in range(1, world - 2):                    # ranks 0..k-1 below, k front root, k+1 rear root
            above = world - k - 2
            for middle in range(f1, r0 + 1):             # boundary between the two root slabs
                lo_k = max(minimum * k, middle - (load - share[0]))
                hi_k = min(f0, k * load, middle - minimum)
                lo_r = max(r1, nz - above * load, middle + minimum)
                hi_r = min(nz - minimum * above, middle + (load - share[1]))
                if lo_k <= hi_k and lo_r <= hi_r:
                    b_k, b_r = int(math.floor(hi_k)), int(math.ceil(lo_r))
                    if not (lo_k <= b_k and b_r <= hi_r):
                        continue
                    return k, b_k, middle, b_r
        return None

    lo_load, hi_load = (nz + ib_planes) / world, float(nz)
    for _ in range(60):                                 # bisection on the largest per-rank load
        mid = .5 * (lo_load + hi_load)
        lo_load, hi_load = (lo_load, mid) if layout(mid) else (mid, hi_load)
    k, b_k, middle, b_r = layout(hi_load)

    def split(count, parts):
        return [count // parts + (1 if i < count % parts else 0) for i in range(parts)]
    planes = split(b_k, k) + [middle - b_k, b_r - middle] + split(nz - b_r, world - k - 2)
    assert sum(planes) == nz and min(planes) >= minimum and b_k <= f0 and middle >= f1 and middle <= r0 and b_r >= r1
    return planes


def make_case(name, h, end_time, *, frames, purpose, per_body_roots=False, ib_planes=0.):
    template = json.loads(TEMPLATE.read_text())
    base = template["config"]
    mesh = dict(base["mesh"], h=h)
    keep = ("gamma", "ns_flag", "prandtl", "viscosity_law", "viscous_scheme", "temperature_ref", "sutherland_temperature",
            "cfl", "pml_sigma_max", "pml_exponent", "pml_formulation", "sponge_cells", "sponge_strength", "filter_sigma",
            "dc_filter_enabled", "dc_filter_threshold", "dc_filter_scale", "compile_rhs", "low_memory_rk", "overlap_halo",
            "streamed_energy_rhs", "persistent_rk_buffers", "compact_pml_aux", "fused_energy_kernels",
            "energy_kernel_backend", "dc_filter_backend", "filter_backend")
    values = {key: base[key] for key in keep if key in base}
    values.update(mach=0., freestream_velocity=(0., 0., FREESTREAM), reynolds=5000., reference_velocity=OMEGA,
                  reference_length=.2, backend="torch", device="cuda:0")
    cfg = CaseConfig3D.with_mesh(mesh, base["pml_cells"], **values)
    config = {key: (list(value) if isinstance(value, tuple) else value) for key, value in asdict(cfg).items()}
    transform = placement()
    edge = 1.15 * h
    bodies = [{"name": "front_row", "geometry": "../../geometry/cror_open_rotor/front_row.json",
               "omega": [0., 0., OMEGA], "rotation_center": [0., 0., 0.], "transform": transform},
              {"name": "rear_row", "geometry": "../../geometry/cror_open_rotor/rear_row.json",
               "omega": [0., 0., -OMEGA], "rotation_center": [0., 0., 0.], "transform": transform}]
    case = {"schema": "pycartcaas.core3d.case.v1", "case": "cror_ns", "preset": name, "purpose": purpose,
            "config": config, "bodies": bodies, "surface_edge": edge, "end_time": end_time,
            "probe_points": template["probe_points"], "sample_every": 10,
            "ib_density_mode": "exact", "ib_distribution_flag": 3, "ib_linear_solver": "root_gpu", "ib_tolerance": 1e-9,
            "ib_root_gpu_dense_limit": 2048, "ib_root_gpu_block_size": 256, "ib_root_gpu_graph_batch_size": 8,
            "ib_root_gpu_coalesced_blocks": True, "ib_geometry_prefetch": True, "ib_gpu_projection": True,
            "ib_root": "auto", "ib_dc_overlap": True, "seed_wake": False,
            "animation_interval": frames, "checkpoint_interval": 10. if end_time > 10 else 0.,
            "capture_mode": "long3d", "visualization_max_axis": 640, "vortex_bounds": [[-1.4, 1.4], [-1.4, 1.4], [-1.2, 2.0]],
            "vortex_isovalue": template["vortex_isovalue"], "vortex_max_axis": 192,
            "geometry_notes": {
                "rows": "front 11 blades (+omega about +z, upstream), rear 9 blades (-omega, downstream); zero-thickness mean camber surfaces",
                "source": "Zenodo 10.5281/zenodo.15189973 CROR.stl (CC BY 4.0), see the README beside front_row.json",
                "placement": "x' = R (s x) + t, front-row tip radius 1", "advance_ratio_J": math.pi * FREESTREAM / OMEGA,
                "rotation_period": 2 * math.pi / OMEGA}}
    if per_body_roots:
        case["ib_root"] = "per_body"
        case["z_slab_planes"] = z_slab_planes_per_row(cfg, case, ib_planes)
    else:
        case["z_slab_planes"] = z_slab_planes(cfg, case)
    path = HERE / f"{name}.json"
    path.write_text(json.dumps(case, indent=1) + "\n")
    print(f"{path.name}: {cfg.nx}x{cfg.ny}x{cfg.nz} = {cfg.nx * cfg.ny * cfg.nz / 1e6:.1f} M cells, h={h}, "
          f"surface edge {edge:.5f}, z slabs {case['z_slab_planes']}")


def main():
    make_case("cror_11x9_ns_h64_smoke", 1 / 64, 1., frames=0.,
              purpose="Short multi-body GPU check (two counter-rotating rows): few hundred steps, no frames.")
    make_case("cror_11x9_ns_h64_t30_8gpu", 1 / 64, 30., frames=.5,
              purpose="CROR demonstration, h=1/64, about 1.15 front-row revolutions; flow, loads and animations.")
    make_case("cror_11x9_ns_h128_t30_8gpu", 1 / 128, 30., frames=.5,
              purpose="CROR at the rotor12 h16 resolution (h=1/128), about 1.15 front-row revolutions.")
    # One IB root per row (ib_root: per_body): the rows' influence systems are independent and solved
    # concurrently; ib_planes estimates both rows' root solve in fluid-plane units (from the rotor12 h16
    # balance, scaled by marker count x PCG iterations; execution only).
    make_case("cror_11x9_ns_h64_smoke_multiroot", 1 / 64, 1., frames=0., per_body_roots=True, ib_planes=70.,
              purpose="Short GPU check of the per-row IB roots (two concurrent influence solves).")
    make_case("cror_11x9_ns_h128_t30_8gpu_multiroot", 1 / 128, 30., frames=.5, per_body_roots=True, ib_planes=125.,
              purpose="CROR h=1/128 with one IB root per row (concurrent influence solves).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
