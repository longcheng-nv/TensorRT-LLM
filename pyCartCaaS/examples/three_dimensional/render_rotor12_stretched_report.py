#!/usr/bin/env python3
"""Render a saved rotor12 Re5000 h16 thesis-stretched run (--production directory) and write an HTML report.

Only saved outputs are read; nothing under runs/ is written and no CFD field is recomputed:
- runs/segNN/frames/frame_*.npz (every 0.5 t.u.): full-resolution xy/xz/yz planes through the rotor
  centre (p - p_inf, |u|, velocity, solid masks) and downsampled 3-D volumes (Q from DRP7 velocity
  gradients, |u|, solid mask) in the vortex box;
- runs/segNN/acoustic_frames/frame_*.npz (every ~0.1 t.u.): 15 planes at stride 4;
- runs/segNN/history.csv and case.json.
Superseded branches are dropped by one rule: when a segment starts at iteration I0, every record
collected so far with iteration >= I0 is discarded (so a segment restarted from an earlier checkpoint
replaces the records it recomputes, and the restart frame each segment repeats is replaced the same way).

Derived quantities made here, for display only: the plane-normal vorticity component on each plane
(omega_z on xy, omega_y on xz, omega_x on yz) by second-order central differences of the saved
in-plane velocity on the stored (nonuniform) axes, and the face colour |u| of the Q isosurface by
trilinear interpolation of the saved |u| volume.

Needs numpy, scipy, matplotlib, scikit-image and imageio-ffmpeg (no torch):
  python render_rotor12_stretched_report.py --production .../production --out .../visualization
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import hashlib
import html
import io
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# plane -> (horizontal axis, vertical axis, normal axis, position key)
PLANES = {"xy": ("x", "y", "z", "xy_z"), "xz": ("x", "z", "y", "xz_y"), "yz": ("y", "z", "x", "yz_x")}
WINDOWS = {"xy": ((-1.6, 1.6), (-1.6, 1.6)), "xz": ((-1.9, 1.9), (-1.0, 2.8)), "yz": ((-1.9, 1.9), (-1.0, 2.8))}
VORTICITY_NAME = {"xy": "omega_z", "xz": "omega_y", "yz": "omega_x"}
SOLID = "#9aa0a6"
MAIN_KEYS = ("time", "iteration", "x", "y", "z", "xy_z", "xz_y", "yz_x",
             "pressure_xy", "pressure_xz", "pressure_yz", "speed_xy", "speed_xz", "speed_yz",
             "velocity_xy", "velocity_xz", "velocity_yz", "solid_mask_xy", "solid_mask_xz", "solid_mask_yz", "vorticity_xy",
             "vortex_x", "vortex_y", "vortex_z", "q_criterion_3d", "speed_3d", "solid_mask_3d")
ACOUSTIC_PLANES = ("xy_02", "xz_02")


# --------------------------------------------------------------------------- data collection

def segments(runs):
    return sorted(p for p in runs.iterdir() if p.is_dir() and p.name.startswith("seg") and p.name[3:].isdigit())


def chain(runs, kind):
    """Surviving-branch records of frames/ or acoustic_frames/, in time order, plus per-segment bookkeeping."""
    kept, book = [], {}
    for seg in segments(runs):
        rows = []
        for path in sorted((seg / kind).glob("frame_*.npz")):
            with np.load(path, allow_pickle=False) as f:
                rows.append({"time": float(f["time"]), "iteration": int(f["iteration"]),
                             "segment": seg.name, "path": str(path)})
        if not rows:
            continue
        start = rows[0]["iteration"]
        for r in kept:
            if r["iteration"] >= start:
                book[r["segment"]]["dropped"] += 1
        kept = [r for r in kept if r["iteration"] < start] + rows
        book[seg.name] = {"saved": len(rows), "dropped": 0, "first_iteration": start}
    times = [r["time"] for r in kept]
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{kind}: surviving frame times are not strictly increasing")
    return kept, book


def history(runs):
    kept = []
    for seg in segments(runs):
        path = seg / "history.csv"
        if not path.is_file():
            continue
        with path.open() as stream:
            rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        if not rows:
            continue
        start = rows[0]["step"]
        kept = [r for r in kept if r["step"] < start] + [dict(r, segment=seg.name) for r in rows]
    return kept


def run_status(production):
    """Chain state for the report: a STOP file in the --production directory means the run was ended there."""
    stop = Path(production) / "STOP"
    if not stop.is_file():
        return {"stopped": False}
    text = stop.read_text().strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = {"reason": text}
    local = None
    if data.get("utc"):
        import datetime
        local = datetime.datetime.fromisoformat(data["utc"]).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    return {"stopped": True, "reason": data.get("reason"), "local_time": local}


def segment_table(runs):
    out = []
    path = runs / "segments.jsonl"
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("action") == "run":
                out.append(row)
    return out


# --------------------------------------------------------------------------- per-frame helpers

def load_npz(path, keys):
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        arrays = {k: f[k] for k in keys if k in f}
    return arrays, digest


def window_slices(f, plane):
    h, v, _, _ = PLANES[plane]
    (h0, h1), (v0, v1) = WINDOWS[plane]
    hx, vx = f[h], f[v]
    ih = np.flatnonzero((hx >= h0) & (hx <= h1))
    iv = np.flatnonzero((vx >= v0) & (vx <= v1))
    return slice(ih[0], ih[-1] + 1), slice(iv[0], iv[-1] + 1)


def plane_vorticity(f, plane):
    """Plane-normal vorticity from the saved in-plane velocity (2nd-order central differences)."""
    u = f[f"velocity_{plane}"]
    x, y, z = f["x"], f["y"], f["z"]
    if plane == "xy":   # omega_z = dv/dx - du/dy, arrays (y, x)
        return np.gradient(u[1], x, axis=1) - np.gradient(u[0], y, axis=0)
    if plane == "xz":   # omega_y = du/dz - dw/dx, arrays (z, x)
        return np.gradient(u[0], z, axis=0) - np.gradient(u[2], x, axis=1)
    return np.gradient(u[2], y, axis=1) - np.gradient(u[1], z, axis=0)   # omega_x = dw/dy - dv/dz, (z, y)


def in_plane_velocity(f, plane):
    u = f[f"velocity_{plane}"]
    return {"xy": (u[0], u[1]), "xz": (u[0], u[2]), "yz": (u[1], u[2])}[plane]


_BODY = {}


def body_mesh(case):
    """Display rotor (same analytic geometry, 2x coarser edge than the CFD surface)."""
    key = json.dumps(case["geometry"], sort_keys=True)
    if key not in _BODY:
        from pycartcaas.geometry3d import generate_surface
        _BODY[key] = generate_surface(case["geometry"], 2.0 * float(case["surface_edge"]))
    return _BODY[key]


def rotor_vertices(case, time_value, sense):
    from pycartcaas.core3d.render_long3d import rigid_pose
    mesh = body_mesh(case)
    omega = sense * np.asarray(case["omega"], float)
    return rigid_pose(mesh.vertices, omega, time_value, np.zeros(3)), mesh.faces


def check_rotation_sense(case, f):
    """Blade pose check by the no-slip condition (the thin blades leave the solid masks empty).

    The immersed boundary makes the fluid at the blade move with it, u_theta = Omega r. For the pose +Omega t and
    -Omega t the display-rotor vertices within 0.004 of the xy plane are rotated by an extra offset over one blade
    pitch and the median of u_theta / (Omega r) of the saved xy-plane velocity (nearest node) is taken on them. The
    right pose gives a ratio near 1 at offset 0. (|omega| does not locate the blade: it is low inside the blade and
    peaks in the boundary layers on both sides.)
    """
    x, y, z0 = f["x"], f["y"], float(f["xy_z"])
    u, v = f["velocity_xy"][0], f["velocity_xy"][1]
    X, Y = np.meshgrid(x, y)
    R = np.hypot(X, Y)
    omega = float(np.linalg.norm(case["omega"]))
    ratio = (-Y * u + X * v) / np.maximum(omega * R * R, 1e-12)   # u_theta / (Omega r)
    pitch = 2 * math.pi / int(case["geometry"]["blades"])
    offsets = np.linspace(-pitch / 2, pitch / 2, 241)
    out = {}
    for sense in (1, -1):
        vb, _ = rotor_vertices(case, float(f["time"]), sense)
        near = np.abs(vb[:, 2] - z0) < 0.004
        r, th = np.hypot(vb[near, 0], vb[near, 1]), np.arctan2(vb[near, 1], vb[near, 0])
        scores = []
        for d in offsets:
            ix = np.clip(np.rint(np.interp(r * np.cos(th + d), x, np.arange(len(x)))).astype(int), 0, len(x) - 1)
            iy = np.clip(np.rint(np.interp(r * np.sin(th + d), y, np.arange(len(y)))).astype(int), 0, len(y) - 1)
            scores.append(float(np.median(ratio[iy, ix])))
        scores = np.array(scores)
        out[sense] = {"noslip_ratio_at_pose": float(scores[len(offsets) // 2]),
                      "best_extra_rotation_deg": float(np.degrees(offsets[int(np.argmax(scores))])),
                      "best_noslip_ratio": float(scores.max()), "vertices": int(near.sum())}
    return out


def choose_sense(check):
    good = [s for s, c in check.items()
            if abs(c["best_extra_rotation_deg"]) <= 1.5 and abs(c["noslip_ratio_at_pose"] - 1.0) <= 0.1]
    if len(good) != 1:
        raise RuntimeError(f"rotor pose check is not conclusive: {check}")
    return good[0]


def q_surface(f, level):
    from skimage.measure import marching_cubes
    from scipy.ndimage import map_coordinates
    q = np.array(f["q_criterion_3d"], dtype=np.float32)
    solid = f["solid_mask_3d"].astype(bool)
    q[solid] = 0.0
    if not float(q.min()) < level < float(q.max()):
        return None
    try:
        idx, faces, _, _ = marching_cubes(q, level=level, mask=~solid, allow_degenerate=False)
    except (RuntimeError, ValueError):
        return None
    vx, vy, vz = f["vortex_x"], f["vortex_y"], f["vortex_z"]
    pts = np.column_stack([np.interp(idx[:, 2], np.arange(len(vx)), vx),
                           np.interp(idx[:, 1], np.arange(len(vy)), vy),
                           np.interp(idx[:, 0], np.arange(len(vz)), vz)])
    speed = map_coordinates(np.asarray(f["speed_3d"], np.float64), idx.T, order=1)
    return pts, faces, speed[faces].mean(axis=1)


# --------------------------------------------------------------------------- figures

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "figure.dpi": 100})
    return plt


def header(f, case, extra=""):
    t = float(f["time"])
    rev = float(np.linalg.norm(case["omega"])) * t / (2 * math.pi)
    return f"t = {t:7.3f}   step {int(f['iteration'])}   rotor revolutions {rev:5.3f}{extra}"


def slice_figure(f, case, mode, limits, dpi, sense, quiver_stride=22):
    """Three orthogonal planes through the rotor centre for mode in pressure|speed|vorticity."""
    plt = _mpl()
    from matplotlib.colors import Normalize
    from matplotlib.collections import LineCollection
    from pycartcaas.core3d.render_long3d import plane_intersections
    body, faces_body = rotor_vertices(case, float(f["time"]), sense)
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.4), dpi=dpi, constrained_layout=True)
    clip = {}
    if mode == "pressure":
        cmap, norm, label = plt.get_cmap("RdBu_r").copy(), Normalize(-limits["pressure"], limits["pressure"]), "p - p_inf"
    elif mode == "speed":
        cmap, norm, label = plt.get_cmap("magma").copy(), Normalize(0.0, limits["speed"]), "|u| (arrows: in-plane velocity)"
    else:
        cmap, norm, label = plt.get_cmap("RdBu_r").copy(), Normalize(-limits["vorticity"], limits["vorticity"]), "plane-normal vorticity"
    cmap.set_bad(SOLID)
    for ax, plane in zip(axes, PLANES):
        h, v, n, pos = PLANES[plane]
        sh, sv = window_slices(f, plane)
        H, V = f[h][sh], f[v][sv]
        solid = f[f"solid_mask_{plane}"][sv, sh]
        if mode == "vorticity":
            full = plane_vorticity(f, plane)
        else:
            full = f[f"{mode}_{plane}"]
        data = np.asarray(full[sv, sh], float)
        ext = data[~solid]
        lo, hi = norm.vmin, norm.vmax
        clip[plane] = float(np.mean((ext < lo) | (ext > hi))) if ext.size else 0.0
        mesh = ax.pcolormesh(H, V, np.ma.array(data, mask=solid), cmap=cmap, norm=norm, shading="nearest", rasterized=True)
        if mode == "speed":
            a, b = in_plane_velocity(f, plane)
            k = quiver_stride
            Hq, Vq = np.meshgrid(H[::k], V[::k])
            aq, bq = a[sv, sh][::k, ::k], b[sv, sh][::k, ::k]
            keep = ~solid[::k, ::k]
            ax.quiver(Hq[keep], Vq[keep], aq[keep], bq[keep], color="#e8f1ff", scale=4.0, scale_units="width",
                      width=0.0022, headwidth=3.5, alpha=0.85)
        axis_index = {"x": 0, "y": 1, "z": 2}
        segments_2d = plane_intersections(body, faces_body, axis_index[h], axis_index[v], axis_index[n], float(f[pos]))
        if len(segments_2d):
            ax.add_collection(LineCollection(segments_2d, colors="#1a1a1a" if mode != "speed" else "#d8d8d8",
                                             linewidths=0.7))
        ax.set_xlim(*WINDOWS[plane][0])
        ax.set_ylim(*WINDOWS[plane][1])
        ax.set_aspect("equal")
        ax.set_xlabel(h)
        ax.set_ylabel(v)
        name = {"pressure": "p - p_inf", "speed": "|u|", "vorticity": VORTICITY_NAME[plane]}[mode]
        ax.set_title(f"{plane.upper()} plane, {n} = {float(f[pos]):+.4f}:  {name}")
    fig.colorbar(mesh, ax=axes, shrink=0.85, extend="both" if mode != "speed" else "max", label=label, pad=0.01)
    fig.suptitle(header(f, case, "   (lines: blade cuts of the display rotor)"), fontsize=12)
    return fig, clip


def vortex_figure(f, case, level, limits, sense, dpi, views=(("oblique", 24, -58), ("side", 0, -90))):
    plt = _mpl()
    from matplotlib.colors import LightSource, Normalize
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    surface = q_surface(f, level)
    body, faces_body = rotor_vertices(case, float(f["time"]), sense)
    vx, vy, vz = f["vortex_x"], f["vortex_y"], f["vortex_z"]
    cmap, norm = plt.get_cmap("turbo"), Normalize(0.0, limits["speed"])
    light = LightSource(azdeg=300, altdeg=50)
    fig = plt.figure(figsize=(15.6, 7.6), dpi=dpi)
    gs = fig.add_gridspec(1, len(views) + 1, width_ratios=[1.3, 0.85, 0.035][:len(views)] + [0.035], wspace=0.0,
                          left=0.0, right=0.95, bottom=0.05, top=0.92)
    for column, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(gs[0, column], projection="3d")
        if surface is not None:
            pts, faces, value = surface
            ax.add_collection3d(Poly3DCollection(pts[faces], facecolors=cmap(norm(value)), linewidths=0,
                                                 shade=True, lightsource=light))
        else:
            ax.text2D(0.05, 0.9, "no surface at this fixed level", transform=ax.transAxes)
        ax.add_collection3d(Poly3DCollection(body[faces_body], facecolors="#b8bcc2", linewidths=0,
                                             shade=True, lightsource=light))
        ax.set(xlim=(vx[0], vx[-1]), ylim=(vy[0], vy[-1]), zlim=(vz[0], vz[-1]), xlabel="x", ylabel="y", zlabel="z")
        ax.set_box_aspect((vx[-1] - vx[0], vy[-1] - vy[0], vz[-1] - vz[0]), zoom=1.0)
        ax.view_init(elev=elev, azim=azim)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
        if name == "side":
            ax.set_proj_type("ortho")
            ax.set_yticks([])
            ax.set_ylabel("")
        ax.set_title(f"{name} view" + (" (orthographic, looking along +y)" if name == "side" else ""), pad=0)
    cax = fig.add_subplot(gs[0, -1])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max", label="|u| on the isosurface")
    n_faces = 0 if surface is None else len(surface[1])
    fig.suptitle(header(f, case, f"   Q = {level:g} isosurface ({n_faces} faces)"), fontsize=12)
    return fig, n_faces


def acoustic_figure(a, case, limit, dpi):
    plt = _mpl()
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    mesh_info = json.loads(case["config"]["mesh"])
    phys = {k: mesh_info[k]["physical"] for k in "xyz"}
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 7.2), dpi=dpi, constrained_layout=True)
    cmap, norm = plt.get_cmap("RdBu_r").copy(), Normalize(-limit, limit)
    cmap.set_bad(SOLID)
    planes = json.loads(str(a["planes_json"]))
    meta = {p["id"]: p for p in planes}
    for ax, pid in zip(axes, ACOUSTIC_PLANES):
        info = meta[pid]
        h, v = a[f"{pid}_horizontal"], a[f"{pid}_vertical"]
        p = np.ma.array(a[f"{pid}_pressure"], mask=a[f"{pid}_solid_mask"])
        m = ax.pcolormesh(h, v, p, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
        hx, vx = info["horizontal_axis"], info["vertical_axis"]
        ax.add_patch(Rectangle((phys[hx][0], phys[vx][0]), phys[hx][1] - phys[hx][0], phys[vx][1] - phys[vx][0],
                               fill=False, ls="--", lw=0.9, ec="#333333"))
        ax.set_aspect("equal")
        ax.set_xlabel(hx)
        ax.set_ylabel(vx)
        ax.set_title(f"{info['orientation'].upper()} plane, {info['normal_axis']} = {info['actual_coordinate']:+.4f}")
    fig.colorbar(m, ax=axes, shrink=0.85, extend="both", label="p - p_inf (instantaneous; dashed: start of PML)")
    t = float(a["time"])
    rev = float(np.linalg.norm(case["omega"])) * t / (2 * math.pi)
    fig.suptitle(f"t = {t:7.3f}   step {int(a['iteration'])}   rotor revolutions {rev:5.3f}   "
                 f"(acoustic planes, stride 4; colour range +-{limit:g})", fontsize=12)
    return fig


def save(fig, path, dpi):
    fig.savefig(path, dpi=dpi)
    import matplotlib.pyplot as plt
    plt.close(fig)


# --------------------------------------------------------------------------- workers

def render_main(task):
    index, record, cfg = task
    f, digest = load_npz(record["path"], MAIN_KEYS)
    case = cfg["case"]
    out = {"index": index, "sha256": digest, "time": float(f["time"]), "iteration": int(f["iteration"]), "clip": {}}
    tmp = Path(cfg["tmp"])
    for mode in ("pressure", "speed", "vorticity"):
        fig, clip = slice_figure(f, case, mode, cfg["limits"], cfg["dpi"], cfg["sense"])
        save(fig, tmp / mode / f"frame_{index:05d}.png", cfg["dpi"])
        out["clip"][mode] = clip
    fig, n_faces = vortex_figure(f, case, cfg["q_level"], cfg["limits"], cfg["sense"], cfg["dpi"])
    save(fig, tmp / "vortex" / f"frame_{index:05d}.png", cfg["dpi"])
    out["q_faces"] = n_faces
    return out


def render_acoustic(task):
    index, record, cfg = task
    keys = ["time", "iteration", "planes_json"] + [f"{p}_{s}" for p in ACOUSTIC_PLANES
                                                    for s in ("horizontal", "vertical", "pressure", "solid_mask")]
    a, digest = load_npz(record["path"], keys)
    fig = acoustic_figure(a, cfg["case"], cfg["limits"]["acoustic"], cfg["dpi"])
    save(fig, Path(cfg["tmp"]) / "acoustic" / f"frame_{index:05d}.png", cfg["dpi"])
    far = {}
    for pid in ACOUSTIC_PLANES:
        p = a[f"{pid}_pressure"]
        far[pid] = float(np.mean(np.abs(p) > cfg["limits"]["acoustic"]))
    return {"index": index, "sha256": digest, "time": float(a["time"]), "iteration": int(a["iteration"]), "clip": far}


def encode(ffmpeg, pattern, fps, movie):
    command = [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", str(pattern),
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "21", "-preset", "medium", "-movflags", "+faststart", "-threads", "4", str(movie)]
    subprocess.run(command, check=True)


# --------------------------------------------------------------------------- static figures

def loads_figure(rows, book, out, dpi):
    plt = _mpl()
    t = np.array([r["time"] for r in rows])
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True, constrained_layout=True)
    axes[0].plot(t, [r["fz_body"] for r in rows], lw=0.8, color="#1f5aa6")
    axes[0].set_ylabel("Fz (body)")
    axes[1].plot(t, [r["tz_body"] for r in rows], lw=0.8, color="#b0412e")
    axes[1].set_ylabel("Tz (body)")
    for key, color in (("fx_body", "#2a7f62"), ("fy_body", "#8a5cc2")):
        axes[2].plot(t, [r[key] for r in rows], lw=0.6, color=color, label=key)
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].set_ylabel("in-plane force")
    axes[2].set_xlabel("t")
    late = t >= 2.0
    for ax, key in ((axes[0], "fz_body"), (axes[1], "tz_body")):
        values = np.array([r[key] for r in rows])
        if late.sum() > 10:
            lo, hi = float(values[late].min()), float(values[late].max())
            pad = 0.25 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
            peak = int(np.argmax(np.abs(values)))
            ax.annotate(f"start-up extreme {values[peak]:+.3f} at t = {t[peak]:.2f} (off scale)", xy=(0.01, 0.92),
                        xycoords="axes fraction", fontsize=9, color="#555555")
    first = {}
    for r in rows:
        first.setdefault(r["segment"], r["time"])
    for ax in axes:
        for seg, time_value in first.items():
            ax.axvline(time_value, color="#999999", lw=0.5, ls=":")
        ax.grid(alpha=0.25)
    # two-time-unit window means of Fz and Tz
    edges = np.arange(0.0, t[-1] + 2.0, 2.0)
    for ax, key in ((axes[0], "fz_body"), (axes[1], "tz_body")):
        values = np.array([r[key] for r in rows])
        for lo in edges[:-1]:
            sel = (t >= lo) & (t < lo + 2.0)
            if sel.sum() > 3:
                ax.hlines(values[sel].mean(), lo, min(lo + 2.0, t[-1]), color="black", lw=1.4)
    axes[0].set_title("Body loads (thin: sampled history; black: 2-t.u. window means; dotted: segment starts)")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    windows = []
    for lo in edges[:-1]:
        sel = (t >= lo) & (t < lo + 2.0)
        if sel.sum() > 3:
            windows.append({"t0": float(lo), "t1": float(min(lo + 2.0, t[-1])), "samples": int(sel.sum()),
                            "fz_mean": float(np.mean([r["fz_body"] for r, s in zip(rows, sel) if s])),
                            "tz_mean": float(np.mean([r["tz_body"] for r, s in zip(rows, sel) if s]))})
    return windows


def evolution_figures(main, picks, cfg, out_dir):
    plt = _mpl()
    from matplotlib.colors import Normalize, LightSource
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    case, limits = cfg["case"], cfg["limits"]
    frames = [load_npz(main[i]["path"], MAIN_KEYS)[0] for i in picks]
    # plane-normal vorticity on the xz plane
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 11.2), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(SOLID)
    norm = Normalize(-limits["vorticity"], limits["vorticity"])
    for ax, f in zip(axes.flat, frames):
        sh, sv = window_slices(f, "xz")
        w = plane_vorticity(f, "xz")[sv, sh]
        m = ax.pcolormesh(f["x"][sh], f["z"][sv], np.ma.array(w, mask=f["solid_mask_xz"][sv, sh]), cmap=cmap, norm=norm,
                          shading="nearest", rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(f"t = {float(f['time']):.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("z")
    fig.colorbar(m, ax=axes, shrink=0.6, extend="both", label="omega_y on the XZ plane (y = -0.0039)")
    fig.savefig(out_dir / "evolution_vorticity_xz.png", dpi=110)
    plt.close(fig)
    # Q isosurfaces
    fig = plt.figure(figsize=(15.0, 9.6))
    fig.subplots_adjust(left=0.0, right=0.88, bottom=0.02, top=0.96, wspace=0.0, hspace=0.06)
    cmap3, norm3 = plt.get_cmap("turbo"), Normalize(0.0, limits["speed"])
    light = LightSource(azdeg=300, altdeg=50)
    for k, f in enumerate(frames):
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        surface = q_surface(f, cfg["q_level"])
        if surface is not None:
            pts, faces, value = surface
            ax.add_collection3d(Poly3DCollection(pts[faces], facecolors=cmap3(norm3(value)), linewidths=0,
                                                 shade=True, lightsource=light))
        body, faces_body = rotor_vertices(case, float(f["time"]), cfg["sense"])
        ax.add_collection3d(Poly3DCollection(body[faces_body], facecolors="#b8bcc2", linewidths=0, shade=True,
                                             lightsource=light))
        vx, vy, vz = f["vortex_x"], f["vortex_y"], f["vortex_z"]
        ax.set(xlim=(vx[0], vx[-1]), ylim=(vy[0], vy[-1]), zlim=(vz[0], vz[-1]))
        ax.set_box_aspect((vx[-1] - vx[0], vy[-1] - vy[0], vz[-1] - vz[0]), zoom=1.25)
        ax.view_init(elev=24, azim=-58)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
        ax.set_title(f"t = {float(f['time']):.2f}", y=0.98)
    cax = fig.add_axes([0.9, 0.25, 0.012, 0.5])
    fig.colorbar(ScalarMappable(norm=norm3, cmap=cmap3), cax=cax, extend="max",
                 label=f"|u| on the Q = {cfg['q_level']:g} isosurface")
    fig.savefig(out_dir / "evolution_vortex_q.png", dpi=100)
    plt.close(fig)


def q_threshold_figure(record, cfg, levels, out):
    plt = _mpl()
    from matplotlib.colors import Normalize, LightSource
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    f = load_npz(record["path"], MAIN_KEYS)[0]
    cmap, norm = plt.get_cmap("turbo"), Normalize(0.0, cfg["limits"]["speed"])
    light = LightSource(azdeg=300, altdeg=50)
    fig = plt.figure(figsize=(18, 6.6))
    fig.subplots_adjust(left=0.0, right=0.92, bottom=0.02, top=0.9, wspace=0.0)
    counts = {}
    for k, level in enumerate(levels):
        ax = fig.add_subplot(1, len(levels), k + 1, projection="3d")
        surface = q_surface(f, level)
        counts[str(level)] = 0 if surface is None else int(len(surface[1]))
        if surface is not None:
            pts, faces, value = surface
            ax.add_collection3d(Poly3DCollection(pts[faces], facecolors=cmap(norm(value)), linewidths=0, shade=True,
                                                 lightsource=light))
        body, faces_body = rotor_vertices(cfg["case"], float(f["time"]), cfg["sense"])
        ax.add_collection3d(Poly3DCollection(body[faces_body], facecolors="#b8bcc2", linewidths=0, shade=True,
                                             lightsource=light))
        vx, vy, vz = f["vortex_x"], f["vortex_y"], f["vortex_z"]
        ax.set(xlim=(vx[0], vx[-1]), ylim=(vy[0], vy[-1]), zlim=(vz[0], vz[-1]))
        ax.set_box_aspect((vx[-1] - vx[0], vy[-1] - vy[0], vz[-1] - vz[0]), zoom=1.1)
        ax.view_init(elev=24, azim=-58)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
        ax.set_title(f"Q = {level:g}  ({counts[str(level)]} faces)")
    cax = fig.add_axes([0.93, 0.2, 0.01, 0.6])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max", label="|u|")
    fig.suptitle(f"Threshold sensitivity at t = {float(f['time']):.3f}", fontsize=12)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return counts


def observations(record, level):
    """Data-based statements for the report: pressure minima in the meridional windows and the Q-surface extent."""
    f = load_npz(record["path"], MAIN_KEYS)[0]
    out = {"time": float(f["time"])}
    for plane in ("xz", "yz"):
        h, v, _, _ = PLANES[plane]
        sh, sv = window_slices(f, plane)
        p = np.asarray(f[f"pressure_{plane}"][sv, sh], float)
        out[f"pressure_min_{plane}"] = []
        for side in (-1, 1):   # one minimum on each side of the axis
            masked = np.where((f[h][sh][None, :] * side) > 0, p, np.inf)
            k = np.unravel_index(int(np.argmin(masked)), p.shape)
            out[f"pressure_min_{plane}"].append({"value": float(p[k]), h: float(f[h][sh][k[1]]), v: float(f[v][sv][k[0]])})
    surface = q_surface(f, level)
    if surface is not None:
        pts = surface[0]
        r = np.hypot(pts[:, 0], pts[:, 1])
        out["q_vertices"] = int(len(pts))
        out["q_z_p1_p99"] = [float(np.percentile(pts[:, 2], 1)), float(np.percentile(pts[:, 2], 99))]
        out["q_r_p1_p99"] = [float(np.percentile(r, 1)), float(np.percentile(r, 99))]
        out["q_box_top_fraction"] = float(np.mean(pts[:, 2] > f["vortex_z"][-1] - 0.05))
        out["q_box_bottom_fraction"] = float(np.mean(pts[:, 2] < f["vortex_z"][0] + 0.05))
        out["q_box_side_fraction"] = float(np.mean((np.abs(pts[:, 0]) > f["vortex_x"][-1] - 0.05) |
                                                   (np.abs(pts[:, 1]) > f["vortex_y"][-1] - 0.05)))
        out["vortex_box"] = [[float(f["vortex_x"][0]), float(f["vortex_x"][-1])],
                             [float(f["vortex_y"][0]), float(f["vortex_y"][-1])],
                             [float(f["vortex_z"][0]), float(f["vortex_z"][-1])]]
    return out


def disk_flow(record):
    """Area mean of the axial velocity over the annulus 0.2 < r < 1.0 on the saved xy plane (z = -0.0039)."""
    f = load_npz(record["path"], ("x", "y", "velocity_xy", "solid_mask_xy", "time"))[0]
    X, Y = np.meshgrid(f["x"], f["y"])
    r = np.hypot(X, Y)
    sel = (r > 0.2) & (r < 1.0) & ~f["solid_mask_xy"]
    w = f["velocity_xy"][2]
    return {"time": float(f["time"]), "mean_w_annulus": float(w[sel].mean()),
            "min_w": float(w[sel].min()), "max_w": float(w[sel].max())}


# --------------------------------------------------------------------------- computational mesh

ZONE_COLORS = ["#b8e0a8", "#eef3fb", "#fbd7a5", "#f2a85c", "#d9772e"]
ZONE_NAMES = ["uniform block (h = 1/128)", "stretched physical region", "PML: 1 direction (faces)",
              "PML: 2 directions (edges)", "PML: 3 directions (corners)"]


def mesh_axes_for(case):
    """The StretchedAxis triple of the run, rebuilt with the solver's own mesh code."""
    from pycartcaas.core3d.mesh import build_mesh
    return build_mesh(case["config"]["mesh"], case["config"]["pml_cells"])


def zone_codes(axes, plane, index):
    """Zone code per cell of a coordinate plane (rows: vertical axis, columns: horizontal axis).

    0 uniform block, 1 stretched physical region, 1 + k for cells inside the PML of k directions.
    """
    names = "xyz"
    h, v, n, _ = PLANES[plane]
    A, B, C = (axes[names.index(k)] for k in (h, v, n))

    def flags(axis, idx):
        idx = np.asarray(idx)
        return (idx >= axis.block[0]) & (idx < axis.block[1]), (idx < axis.physical[0]) | (idx >= axis.physical[1])

    bh, ph = flags(A, np.arange(A.n))
    bv, pv = flags(B, np.arange(B.n))
    bc, pc = flags(C, index)
    pml = ph[None, :].astype(int) + pv[:, None].astype(int) + int(pc)
    block = bh[None, :] & bv[:, None] & bool(bc)
    return np.where(pml > 0, 1 + pml, np.where(block, 0, 1))


def mesh_record(axes, frame, decomposition):
    rec = {"axes": {}, "saved_axes_max_abs_difference": {}}
    for a in axes:
        d = np.diff(a.faces)
        r = d[1:] / d[:-1]
        p0, p1 = a.physical
        rec["axes"][a.name] = dict(a.info, cells=a.n, block_index=list(a.block), physical_index=list(a.physical),
                                   spacing_min=float(d.min()), spacing_max_physical=float(d[p0:p1].max()),
                                   spacing_max=float(d.max()), growth_max=float(r.max()),
                                   growth_max_physical=float(r[p0:p1 - 1].max()))
        rec["saved_axes_max_abs_difference"][a.name] = float(np.abs(a.centers - frame[a.name]).max())
    n = [a.n for a in axes]
    phys = [a.physical[1] - a.physical[0] for a in axes]
    blk = [a.block[1] - a.block[0] for a in axes]
    lay = [ni - pi for ni, pi in zip(n, phys)]
    total, physical, block = int(np.prod(n)), int(np.prod(phys)), int(np.prod(blk))
    one = lay[0] * phys[1] * phys[2] + phys[0] * lay[1] * phys[2] + phys[0] * phys[1] * lay[2]
    two = lay[0] * lay[1] * phys[2] + lay[0] * phys[1] * lay[2] + phys[0] * lay[1] * lay[2]
    three = lay[0] * lay[1] * lay[2]
    if one + two + three != total - physical:
        raise RuntimeError("PML cell bookkeeping is inconsistent")
    rec["cells"] = {"total": total, "physical": physical, "uniform_block": block, "stretched_physical": physical - block,
                    "pml": total - physical, "pml_1": one, "pml_2": two, "pml_3": three}
    ax_, ay_, az_ = axes
    zi = np.arange(az_.n)
    rec["ranks"] = []
    for r in decomposition["ranks"]:
        sel = zi[r["z_start"]:r["z_stop"]]
        zpml = (sel < az_.physical[0]) | (sel >= az_.physical[1])
        zblk = (sel >= az_.block[0]) & (sel < az_.block[1])
        cells = len(sel) * ax_.n * ay_.n
        phys_cells = int((~zpml).sum()) * phys[0] * phys[1]
        blk_cells = int(zblk.sum()) * blk[0] * blk[1]
        rec["ranks"].append({"rank": r["rank"], "z_start": r["z_start"], "z_stop": r["z_stop"], "planes": len(sel),
                             "z_range": [float(az_.faces[r["z_start"]]), float(az_.faces[r["z_stop"]])],
                             "cells": cells, "uniform_block": blk_cells, "stretched_physical": phys_cells - blk_cells,
                             "pml": cells - phys_cells, "pml_planes": int(zpml.sum()), "block_planes": int(zblk.sum()),
                             "halo_width": r["halo_width"], "device": r.get("device")})
    return rec


def _boxes(axes):
    ax_, ay_, az_ = axes
    out = {}
    for key, rng in (("outer", lambda a: (a.faces[0], a.faces[-1])),
                     ("physical", lambda a: (a.faces[a.physical[0]], a.faces[a.physical[1]])),
                     ("block", lambda a: (a.faces[a.block[0]], a.faces[a.block[1]]))):
        out[key] = [tuple(float(v) for v in rng(a)) for a in axes]
    return out


def _zone_panel(ax, axes, plane, position, *, stride=10, window=None, case=None, sense=1, decorate=True):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Rectangle, Circle
    names = "xyz"
    h, v, n, _ = PLANES[plane]
    A, B, C = (axes[names.index(k)] for k in (h, v, n))
    index = int(np.searchsorted(C.faces, position, side="right") - 1)
    codes = zone_codes(axes, plane, index)
    ax.pcolormesh(A.faces, B.faces, codes, cmap=ListedColormap(ZONE_COLORS), norm=BoundaryNorm(np.arange(-0.5, 5.5), 5),
                  shading="flat", rasterized=True)
    if window is None:
        fa, fb = A.faces[::stride], B.faces[::stride]
        (h0, h1), (v0, v1) = (A.faces[0], A.faces[-1]), (B.faces[0], B.faces[-1])
        width = 0.22
    else:
        (h0, h1), (v0, v1) = window
        fa = A.faces[(A.faces >= h0) & (A.faces <= h1)]
        fb = B.faces[(B.faces >= v0) & (B.faces <= v1)]
        width = 0.35
    ax.vlines(fa, v0, v1, colors="#333333", linewidths=width)
    ax.hlines(fb, h0, h1, colors="#333333", linewidths=width)
    c_in_phys = C.physical[0] <= index < C.physical[1]
    c_in_block = C.block[0] <= index < C.block[1]
    if c_in_phys:
        ax.add_patch(Rectangle((A.faces[A.physical[0]], B.faces[B.physical[0]]),
                               A.faces[A.physical[1]] - A.faces[A.physical[0]], B.faces[B.physical[1]] - B.faces[B.physical[0]],
                               fill=False, ec="#c62828", lw=1.2, ls="--"))
    if c_in_block:
        ax.add_patch(Rectangle((A.faces[A.block[0]], B.faces[B.block[0]]),
                               A.faces[A.block[1]] - A.faces[A.block[0]], B.faces[B.block[1]] - B.faces[B.block[0]],
                               fill=False, ec="#1b5e20", lw=1.3))
    if decorate and case is not None:
        geo = case["geometry"]
        if plane == "xy":
            for radius in (geo["root_radius"], geo["tip_radius"]):
                ax.add_patch(Circle((0, 0), radius, fill=False, ec="#111111", lw=0.9, ls=":"))
        else:
            for sgn in (-1, 1):
                ax.plot([sgn * geo["root_radius"], sgn * geo["tip_radius"]], [0, 0], color="#111111", lw=2.0)
        bounds = dict(zip("xyz", ((-1.4, 1.4), (-1.4, 1.4), (-1.8, 1.8))))
        try:
            vb = case.get("vortex_bounds")
            if vb:
                bounds = dict(zip("xyz", [tuple(b) for b in vb]))
        except (TypeError, ValueError):
            pass
        ax.add_patch(Rectangle((bounds[h][0], bounds[v][0]), bounds[h][1] - bounds[h][0], bounds[v][1] - bounds[v][0],
                               fill=False, ec="#6a1b9a", lw=1.0, ls=(0, (2, 2))))
    ax.set_xlim(h0, h1)
    ax.set_ylim(v0, v1)
    ax.set_aspect("equal")
    ax.set_xlabel(h)
    ax.set_ylabel(v)
    return index


def mesh_figures(axes, case, rec, out_dir, sense, dpi=120):
    plt = _mpl()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from pycartcaas.core3d.render_long3d import plane_intersections
    from pycartcaas.geometry3d import generate_surface
    names = "xyz"
    legend = [Patch(fc=c, ec="#777777", label=lbl) for c, lbl in zip(ZONE_COLORS, ZONE_NAMES)] + [
        Line2D([], [], color="#1b5e20", lw=1.3, label="uniform-block boundary"),
        Line2D([], [], color="#c62828", lw=1.2, ls="--", label="physical / PML interface"),
        Line2D([], [], color="#6a1b9a", lw=1.0, ls=(0, (2, 2)), label="saved 3-D vortex volume"),
        Line2D([], [], color="#111111", lw=1.5, label="rotor (root / tip radius)")]
    # 1. full-domain orthogonal slices
    fig, axs = plt.subplots(1, 3, figsize=(19.5, 7.6), constrained_layout=True)
    for ax, plane in zip(axs, PLANES):
        _zone_panel(ax, axes, plane, 0.0, stride=10, case=case, sense=sense)
        A, B = axes[names.index(PLANES[plane][0])], axes[names.index(PLANES[plane][1])]
        ax.set_title(f"{plane.upper()} plane through the rotor centre ({PLANES[plane][2]} = 0)")

        def counts(a):
            p0, p1, b0, b1 = a.physical[0], a.physical[1], a.block[0], a.block[1]
            return f"{a.name}: {p0} PML | {b0 - p0} stretched | {b1 - b0} uniform | {p1 - b1} stretched | {a.n - p1} PML"
        ax.text(0.5, -0.11, counts(A), transform=ax.transAxes, ha="center", fontsize=9)
        ax.text(-0.13, 0.5, counts(B), transform=ax.transAxes, va="center", rotation=90, fontsize=9)
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Computational mesh {axes[0].n} x {axes[1].n} x {axes[2].n} = {rec['cells']['total']/1e6:.1f} M cells "
                 "(every 10th grid line drawn)", fontsize=13)
    fig.savefig(out_dir / "mesh_slices_overview.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    # 2. off-centre XY slices: below the block, in the z-PML (corner cells)
    az_ = axes[2]
    picks = [("in the lower stretched region", float(az_.centers[(az_.physical[0] + az_.block[0]) // 2])),
             ("in the upper z-PML", float(az_.centers[(az_.physical[1] + az_.n) // 2]))]
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 7.0), constrained_layout=True)
    for ax, (label, zc) in zip(axs, picks):
        _zone_panel(ax, axes, "xy", zc, stride=10, case=case, sense=sense, decorate=False)
        ax.set_title(f"XY plane at z = {zc:+.3f} ({label})")
    fig.legend(handles=legend[:6], loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Off-centre XY slices (every 10th grid line drawn)", fontsize=13)
    fig.savefig(out_dir / "mesh_slices_offcentre.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    # 3. zoomed details, every grid line
    fine = generate_surface(case["geometry"], float(case["surface_edge"]))
    from pycartcaas.core3d.render_long3d import rigid_pose
    body0 = rigid_pose(fine.vertices, sense * np.asarray(case["omega"], float), 0.0, np.zeros(3))
    zx, zz = rec["axes"]["x"], rec["axes"]["z"]
    details = [("xy", 0.0, ((0.55, 1.15), (-0.30, 0.30)), "blade tip in the uniform block (blade cut at t = 0)"),
               ("xz", 0.0, ((zx["block_faces"][1] - 0.45, zx["block_faces"][1] + 0.6),
                            (zz["block_faces"][1] - 0.45, zz["block_faces"][1] + 0.6)), "uniform block -> stretched (C2 junction)"),
               ("xz", 0.0, ((zx["physical_faces"][1] - 0.7, zx["physical_faces"][1] + 0.7),
                            (zz["physical_faces"][1] - 0.7, zz["physical_faces"][1] + 0.7)), "physical region -> PML"),
               ("xz", 0.0, ((zx["outer_faces"][1] - 1.15, zx["outer_faces"][1]),
                            (zz["outer_faces"][1] - 1.15, zz["outer_faces"][1])), "outer PML corner")]
    fig, axs = plt.subplots(1, 4, figsize=(21, 5.9), constrained_layout=True)
    for ax, (plane, pos, window, label) in zip(axs, details):
        _zone_panel(ax, axes, plane, pos, window=window, case=case, sense=sense, decorate=False)
        if plane == "xy":
            seg = plane_intersections(body0, fine.faces, 0, 1, 2, float(axes[2].centers[np.searchsorted(axes[2].faces, 0.0) - 1]))
            if len(seg):
                ax.add_collection(LineCollection(seg, colors="#000000", linewidths=1.6))
        A = axes[names.index(PLANES[plane][0])]
        B = axes[names.index(PLANES[plane][1])]
        da = np.diff(A.faces)[(A.centers >= window[0][0]) & (A.centers <= window[0][1])]
        db = np.diff(B.faces)[(B.centers >= window[1][0]) & (B.centers <= window[1][1])]
        ax.set_title(f"{label}\nd{PLANES[plane][0]} {da.min():.4f}-{da.max():.4f}, d{PLANES[plane][1]} {db.min():.4f}-{db.max():.4f}",
                     fontsize=9.5)
    fig.suptitle("Zoomed mesh details (every grid line drawn)", fontsize=13)
    fig.savefig(out_dir / "mesh_details.png", dpi=dpi)
    plt.close(fig)
    # 4. spacing, growth ratio and PML damping profile
    cfg = case["config"]
    fig, axs = plt.subplots(2, 2, figsize=(15.5, 8.6), sharex="col", constrained_layout=True)
    for col, a in enumerate((axes[0], axes[2])):
        d = np.diff(a.faces)
        ratio = d[1:] / d[:-1]
        ratio = np.maximum(ratio, 1.0 / ratio)   # outward growth, >= 1 on both sides of the block
        sigma = float(cfg["pml_sigma_max"]) * a.pml_depth(int(cfg["pml_cells"])) ** float(cfg["pml_exponent"])
        for ax in axs[:, col]:
            for lo, hi, color in ((a.faces[0], a.faces[a.physical[0]], ZONE_COLORS[2]),
                                  (a.faces[a.physical[1]], a.faces[-1], ZONE_COLORS[2]),
                                  (a.faces[a.block[0]], a.faces[a.block[1]], ZONE_COLORS[0])):
                ax.axvspan(lo, hi, color=color, alpha=0.6, lw=0)
            ax.grid(alpha=0.3)
        ax = axs[0, col]
        ax.semilogy(a.centers, d, color="#1f4e8c", lw=1.4, label="cell size")
        ax.axhline(a.h, color="#555555", ls=":", lw=1)
        ax.text(a.centers[a.block[0]], a.h * 1.12, "h = 1/128", fontsize=9)
        ax.set_ylabel(f"cell size d{a.name}")
        ax.set_title(f"{a.name} axis: {a.n} cells; block {a.block[1]-a.block[0]}, stretched {a.block[0]-a.physical[0]}+{a.physical[1]-a.block[1]}, "
                     f"PML {a.physical[0]}+{a.n-a.physical[1]}")
        twin = ax.twinx()
        twin.plot(a.centers, sigma, color="#c0392b", ls="--", lw=1.2, label="PML sigma")
        twin.set_ylabel("PML sigma", color="#c0392b")
        ax2 = axs[1, col]
        ax2.plot(a.faces[1:-1], ratio, color="#1f4e8c", lw=1.2)
        ax2.axhline(float(json.loads(cfg["mesh"])["q0"]), color="#555555", ls=":", lw=1)
        ax2.text(a.faces[1], float(json.loads(cfg["mesh"])["q0"]) + 0.0004, "q0 = 1.008 (design mean ratio)", fontsize=9)
        ax2.set_ylabel("outward growth ratio of adjacent cells")
        ax2.set_xlabel(a.name)
    fig.suptitle("Cell size, growth ratio and PML damping profile (green: uniform block, orange: PML)", fontsize=13)
    fig.savefig(out_dir / "mesh_spacing.png", dpi=dpi)
    plt.close(fig)
    # 5. 3-D multi-angle views: three cut planes (every 16th line) and the nested boxes
    boxes = _boxes(axes)
    X, Y, Z = axes[0].faces, axes[1].faces, axes[2].faces
    k = 20
    lines = ([[(x, Y[0], 0), (x, Y[-1], 0)] for x in X[::k]] + [[(X[0], y, 0), (X[-1], y, 0)] for y in Y[::k]] +
             [[(x, 0, Z[0]), (x, 0, Z[-1])] for x in X[::k]] + [[(X[0], 0, z), (X[-1], 0, z)] for z in Z[::k]] +
             [[(0, y, Z[0]), (0, y, Z[-1])] for y in Y[::k]] + [[(0, Y[0], z), (0, Y[-1], z)] for z in Z[::k]])

    def box_edges(b):
        (x0, x1), (y0, y1), (z0, z1) = b
        c = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        return [[c[i], c[j]] for i in range(8) for j in range(i + 1, 8) if sum(c[i][m] != c[j][m] for m in range(3)) == 1]

    def plane_fills(b_outer, b_phys, b_block):
        polys, colors = [], []
        for fixed in range(3):
            o = [b_outer[m] for m in range(3) if m != fixed]
            p = [b_phys[m] for m in range(3) if m != fixed]
            q = [b_block[m] for m in range(3) if m != fixed]

            def rect(u0, u1, v0, v1):
                pts = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                out = []
                for u, v in pts:
                    xyz = [0.0, 0.0, 0.0]
                    others = [m for m in range(3) if m != fixed]
                    xyz[others[0]], xyz[others[1]] = u, v
                    out.append(tuple(xyz))
                return out
            polys.append(rect(q[0][0], q[0][1], q[1][0], q[1][1])); colors.append((0.45, 0.75, 0.40, 0.55))
            for u0, u1, v0, v1 in ((o[0][0], o[0][1], o[1][0], p[1][0]), (o[0][0], o[0][1], p[1][1], o[1][1]),
                                   (o[0][0], p[0][0], p[1][0], p[1][1]), (p[0][1], o[0][1], p[1][0], p[1][1])):
                polys.append(rect(u0, u1, v0, v1)); colors.append((0.95, 0.62, 0.30, 0.25))
        return polys, colors
    polys, colors = plane_fills(boxes["outer"], boxes["physical"], boxes["block"])
    body, faces_body = rotor_vertices(case, 0.0, sense)
    views = (("oblique", 22, -60), ("from above", 64, -35), ("from below", -20, 35))
    fig = plt.figure(figsize=(20, 7.4))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.08, top=0.9, wspace=0.0)
    for i, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(polys, facecolors=colors, edgecolors="none"))
        ax.add_collection3d(Line3DCollection(lines, colors="#7a7a7a", linewidths=0.25))
        ax.add_collection3d(Line3DCollection(box_edges(boxes["outer"]), colors="#111111", linewidths=1.0))
        ax.add_collection3d(Line3DCollection(box_edges(boxes["physical"]), colors="#c62828", linewidths=1.1, linestyles="--"))
        ax.add_collection3d(Line3DCollection(box_edges(boxes["block"]), colors="#1b5e20", linewidths=1.3))
        ax.add_collection3d(Poly3DCollection(body[faces_body], facecolors="#404040", linewidths=0))
        (x0, x1), (y0, y1), (z0, z1) = boxes["outer"]
        ax.set(xlim=(x0, x1), ylim=(y0, y1), zlim=(z0, z1), xlabel="x", ylabel="y", zlabel="z")
        ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0), zoom=0.95)
        ax.view_init(elev=elev, azim=azim)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
        ax.set_title(f"{name} view", pad=0)
    fig.legend(handles=[Patch(fc=ZONE_COLORS[0], label="uniform block (on the cut planes)"),
                        Patch(fc=ZONE_COLORS[3], label="PML (on the cut planes)"),
                        Line2D([], [], color="#111111", label="outer boundary"),
                        Line2D([], [], color="#c62828", ls="--", label="physical / PML interface"),
                        Line2D([], [], color="#1b5e20", label="uniform block"),
                        Patch(fc="#404040", label="rotor (t = 0)")], loc="lower center", ncol=6, fontsize=9.5)
    fig.suptitle("Mesh in 3-D: cut planes x = 0, y = 0, z = 0 (every 20th grid line) and nested regions", fontsize=13)
    fig.savefig(out_dir / "mesh_3d_views.png", dpi=110)
    plt.close(fig)
    # 6. GPU domain decomposition (z slabs)
    fig = plt.figure(figsize=(16, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05])
    ax = fig.add_subplot(gs[0])
    _zone_panel(ax, axes, "xz", 0.0, stride=20, case=case, sense=sense, decorate=False)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    for r in rec["ranks"]:
        z0r, z1r = r["z_range"]
        ax.axhspan(z0r, z1r, xmin=0.0, xmax=0.035, color=palette[r["rank"] % 8], alpha=0.9, lw=0)
        ax.axhline(z0r, color="#222222", lw=1.0)
        ax.text(X[-1] - 0.15, 0.5 * (z0r + z1r), f"GPU {r['rank']}: k {r['z_start']}-{r['z_stop']-1}", ha="right",
                va="center", fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))
    ax.plot([-1, -0.2], [0, 0], color="black", lw=2.2)
    ax.plot([0.2, 1], [0, 0], color="black", lw=2.2)
    ax.set_title("8 z-slabs on the XZ plane (one GPU each, halo width 6)")
    ax2 = fig.add_subplot(gs[1])
    ranks = [r["rank"] for r in rec["ranks"]]
    left = np.zeros(len(ranks))
    for key, color, label in (("uniform_block", ZONE_COLORS[0], "uniform block"),
                              ("stretched_physical", "#a9c4e6", "stretched physical"), ("pml", ZONE_COLORS[3], "PML")):
        values = np.array([r[key] for r in rec["ranks"]]) / 1e6
        ax2.barh(ranks, values, left=left, color=color, ec="#555555", label=label)
        left += values
    for r, total in zip(ranks, left):
        ax2.text(total + 0.6, r, f"{total:.1f} M", va="center", fontsize=9)
    ax2.set_yticks(ranks)
    ax2.set_yticklabels([f"GPU {r}" for r in ranks])
    ax2.invert_yaxis()
    ax2.set_xlabel("owned cells (millions)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    ax2.set_title("Cells per GPU by region")
    ax2.set_xlim(0, left.max() * 1.15)
    fig.savefig(out_dir / "mesh_decomposition.png", dpi=dpi)
    plt.close(fig)
    return ["mesh_slices_overview.png", "mesh_slices_offcentre.png", "mesh_details.png", "mesh_spacing.png",
            "mesh_3d_views.png", "mesh_decomposition.png"]


def load_obj(path):
    """Vertices and triangles of the solver's stored surface.obj."""
    vertices, faces = [], []
    with open(path) as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("f "):
                faces.append([int(token.split("/")[0]) - 1 for token in line.split()[1:4]])
    return np.asarray(vertices, float), np.asarray(faces, np.int64)


def surface_figures(case, run_dir, axes, out_dir, dpi=120):
    """The immersed-boundary surface actually used by the solver (runs/segNN/surface.obj)."""
    plt = _mpl()
    from matplotlib.collections import PolyCollection, LineCollection
    from matplotlib.colors import LightSource
    from matplotlib.patches import Circle, FancyArrowPatch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from pycartcaas.core3d.render_long3d import plane_intersections
    vertices, faces = load_obj(run_dir / "surface.obj")
    quality = json.loads((run_dir / "mesh_quality.json").read_text())
    geo = case["geometry"]
    blades = int(geo["blades"])
    per = len(vertices) // blades
    owner = faces // per
    if len(vertices) % blades or np.any(owner.min(axis=1) != owner.max(axis=1)):
        raise RuntimeError("surface.obj is not stored blade by blade")
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    v0, f0 = vertices[:per], faces[owner[:, 0] == 0]
    h = axes[0].h
    sections = []
    fig = plt.figure(figsize=(19.5, 12.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.9], hspace=0.22, wspace=0.18,
                          left=0.04, right=0.98, bottom=0.05, top=0.93)
    # (a) top view of all blades, every triangle edge
    ax = fig.add_subplot(gs[0, 0])
    ax.add_collection(PolyCollection(vertices[faces][:, :, :2], facecolors="#dbe3ec", edgecolors="#46535f", linewidths=0.06))
    for radius in (geo["root_radius"], geo["tip_radius"]):
        ax.add_patch(Circle((0, 0), radius, fill=False, ec="#999999", lw=0.8, ls=":"))
    for k in range(blades):
        th = 2 * math.pi * k / blades
        ax.text(1.12 * math.cos(th), 1.12 * math.sin(th), str(k), ha="center", va="center", fontsize=8.5, color="#333333")
    ax.add_patch(FancyArrowPatch((1.22, 0.25), (0.55, 1.12), connectionstyle="arc3,rad=0.32", arrowstyle="-|>",
                                 mutation_scale=16, color="#c62828", lw=1.6))
    ax.text(1.05, 0.95, "Omega", color="#c62828", fontsize=11)
    ax.set(xlim=(-1.25, 1.3), ylim=(-1.25, 1.3), xlabel="x", ylabel="y", aspect="equal")
    ax.set_title(f"(a) top view at t = 0: {blades} blades, {len(faces)} triangles (all edges drawn)")
    # (b) oblique shaded view
    ax = fig.add_subplot(gs[0, 1], projection="3d")
    ax.add_collection3d(Poly3DCollection(vertices[faces], facecolors="#9fb4c9", linewidths=0, shade=True,
                                         lightsource=LightSource(azdeg=300, altdeg=40)))
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-0.3, 0.3), xlabel="x", ylabel="y")
    ax.set_zticks([-0.2, 0.0, 0.2])
    ax.set_box_aspect((2.1, 2.1, 0.6), zoom=1.05)
    ax.view_init(elev=28, azim=-62)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
    ax.set_title("(b) oblique view (to scale; zero-thickness blades, no hub)")
    # (c) sections of blade 0 by the planes x = r
    ax = fig.add_subplot(gs[1, 2])
    colors = {0.3: "#1f77b4", 0.6: "#2ca02c", 0.9: "#d62728"}
    offsets = {0.3: 0.0, 0.6: 0.17, 0.9: 0.34}
    for r0, color in colors.items():
        seg = plane_intersections(v0, f0, 1, 2, 0, r0)
        if not len(seg):
            continue
        off = np.array([0.0, offsets[r0]])
        ax.add_collection(LineCollection(seg + off, colors=color, linewidths=2.4))
        pts = seg.reshape(-1, 2)
        lo, hi = pts[np.argmin(pts[:, 0])], pts[np.argmax(pts[:, 0])]
        pitch = math.degrees(math.atan2(hi[1] - lo[1], hi[0] - lo[0]))
        arc = float(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1).sum())
        sections.append({"x": r0, "chord_line_length": float(np.linalg.norm(hi - lo)), "arc_length": arc,
                         "pitch_degrees_from_endpoints": pitch})
        ax.plot([lo[0], hi[0]], [lo[1] + off[1], hi[1] + off[1]], color=color, lw=0.9, ls="--")
        ax.text(-0.33, off[1] + 0.035, f"x = {r0}: chord {np.linalg.norm(hi - lo):.3f}, pitch {pitch:.1f} deg",
                color=color, fontsize=9.5)
    ax.set(xlim=(-0.34, 0.34), ylim=(-0.12, 0.45), xlabel="y (direction of blade motion at x > 0)",
           ylabel="z (axial; sections offset by 0.17)", aspect="equal")
    ax.grid(alpha=0.3)
    ax.set_title("(c) blade-0 sections (solid: cambered midsurface, dashed: chord)")
    # (d) planform of blade 0, every triangle edge
    ax = fig.add_subplot(gs[1, 0:2])
    ax.add_collection(PolyCollection(v0[f0][:, :, :2], facecolors="#e6ecf3", edgecolors="#34404b", linewidths=0.3))
    ax.set(xlim=(0.17, 1.03), ylim=(-0.24, 0.24), xlabel="x (radial for blade 0)", ylabel="y", aspect="equal")
    ax.set_title(f"(d) blade 0 projected on the xy plane: chord {geo['chord']:g} (root, r = {geo['root_radius']:g}) to "
                 f"{geo['tip_chord']:g} (tip, r = {geo['tip_radius']:g}), {len(f0)} triangles")
    # (e) tip corner with the fluid grid
    ax = fig.add_subplot(gs[0, 2])
    window = ((0.90, 1.015), (-0.235, -0.12))
    ax.add_collection(PolyCollection(v0[f0][:, :, :2], facecolors="#e6ecf3", edgecolors="#1f2a33", linewidths=0.7))
    fx = axes[0].faces[(axes[0].faces >= window[0][0]) & (axes[0].faces <= window[0][1])]
    fy = axes[1].faces[(axes[1].faces >= window[1][0]) & (axes[1].faces <= window[1][1])]
    ax.vlines(fx, *window[1], colors="#2b7bba", linewidths=0.6, linestyles=":")
    ax.hlines(fy, *window[0], colors="#2b7bba", linewidths=0.6, linestyles=":")
    ax.set(xlim=window[0], ylim=window[1], xlabel="x", ylabel="y", aspect="equal")
    ax.set_title(f"(e) tip corner: surface edges (black) vs fluid grid h = {h:.4f} (blue)")
    # inset: edge-length histogram
    inset = ax.inset_axes([0.58, 0.06, 0.4, 0.3])
    inset.hist(lengths, bins=50, color="#7f8c99")
    inset.axvline(case["surface_edge"], color="#c62828", lw=1)
    inset.axvline(h, color="#2b7bba", lw=1, ls=":")
    inset.set_yticks([])
    inset.tick_params(labelsize=7)
    inset.set_title("edge length", fontsize=8)
    fig.suptitle(f"Rotor surface used by the immersed boundary (surface.obj): {len(vertices)} vertices, {len(faces)} triangles, "
                 f"target edge {case['surface_edge']:.5f} = {case['surface_edge']/h:.2f} h", fontsize=13)
    fig.savefig(out_dir / "rotor_surface_mesh.png", dpi=dpi)
    plt.close(fig)
    return {"vertices": int(len(vertices)), "triangles": int(len(faces)), "blades": blades,
            "vertices_per_blade": int(per), "triangles_per_blade": int(len(f0)), "edges": int(len(edges)),
            "edge_min": float(lengths.min()), "edge_mean": float(lengths.mean()), "edge_max": float(lengths.max()),
            "target_edge": float(case["surface_edge"]), "target_edge_over_h": float(case["surface_edge"] / h),
            "sections": sections, "quality": quality, "figure": "rotor_surface_mesh.png"}


def schematic_figure(case, axes, run_dir, acoustic_path, out_dir, sense, dpi=120):
    """Problem set-up: side view to scale, top view of the rotor region and a 3-D sketch."""
    plt = _mpl()
    from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, Patch
    from matplotlib.lines import Line2D
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    vertices, faces = load_obj(run_dir / "surface.obj")
    geo, cfg = case["geometry"], case["config"]
    boxes = _boxes(axes)
    (xo, yo, zo), (xp, yp, zp), (xb, yb, zb) = boxes["outer"], boxes["physical"], boxes["block"]
    with np.load(acoustic_path, allow_pickle=False) as a:
        planes = json.loads(str(a["planes_json"]))
    probes = np.asarray(case.get("probe_points", []), float)
    vb = case.get("vortex_bounds") or [[-1.4, 1.4], [-1.4, 1.4], [-1.8, 1.8]]
    w_inf = float(cfg["freestream_velocity"][2])
    omega = float(np.linalg.norm(case["omega"]))
    fig = plt.figure(figsize=(21, 9.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.95, 1.0], wspace=0.12, left=0.03, right=0.99, bottom=0.12, top=0.9)
    # (a) side view XZ (y = 0), to scale
    ax = fig.add_subplot(gs[0])
    ax.add_patch(Rectangle((xo[0], zo[0]), xo[1] - xo[0], zo[1] - zo[0], fc=ZONE_COLORS[2], ec="black", lw=1.4,
                           hatch="//", alpha=0.55))
    ax.add_patch(Rectangle((xp[0], zp[0]), xp[1] - xp[0], zp[1] - zp[0], fc=ZONE_COLORS[1], ec="#c62828", lw=1.2, ls="--"))
    ax.add_patch(Rectangle((xb[0], zb[0]), xb[1] - xb[0], zb[1] - zb[0], fc=ZONE_COLORS[0], ec="#1b5e20", lw=1.3))
    ax.add_patch(Rectangle((vb[0][0], vb[2][0]), vb[0][1] - vb[0][0], vb[2][1] - vb[2][0], fill=False, ec="#6a1b9a",
                           lw=1.0, ls=(0, (2, 2))))
    for p in planes:
        if p["orientation"] == "xy":
            ax.plot(xp, [p["actual_coordinate"]] * 2, color="#5c6b7a", lw=0.7, ls=(0, (5, 4)))
        elif p["orientation"] == "yz":
            ax.plot([p["actual_coordinate"]] * 2, zp, color="#5c6b7a", lw=0.7, ls=(0, (5, 4)))
    for sgn in (-1, 1):
        ax.plot([sgn * geo["root_radius"], sgn * geo["tip_radius"]], [0, 0], color="black", lw=3.2, solid_capstyle="butt")
    for x in (-3.0, -1.8, 1.8, 3.0):
        ax.add_patch(FancyArrowPatch((x, -3.6), (x, -2.5), arrowstyle="-|>", mutation_scale=16, color="#1565c0", lw=1.6))
    ax.text(0, -3.8, f"axial inflow w_inf = +{w_inf:g} (+z)", ha="center", va="top", color="#1565c0", fontsize=10)
    ax.add_patch(FancyArrowPatch((-0.9, -0.28), (0.9, -0.28), connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                                 mutation_scale=14, color="#c62828", lw=1.5))
    ax.text(0, -0.75, f"Omega = {omega:g} about +z", ha="center", color="#c62828", fontsize=10)
    for i, p in enumerate(probes):
        if abs(p[1]) < 1e-12:
            ax.plot(p[0], p[2], marker="o", ms=6, mfc="#ffd54f", mec="black")
            ax.text(p[0] + 0.12, p[2] + 0.12, f"P{i+1}", fontsize=8.5)
    ax.annotate("", xy=(xo[1], zo[1] + 0.35), xytext=(xp[1], zo[1] + 0.35), arrowprops=dict(arrowstyle="<->", lw=1))
    ax.text(0.5 * (xo[1] + xp[1]), zo[1] + 0.5, f"PML {xo[1]-xp[1]:.2f}\n({cfg['pml_cells']} cells)", ha="center",
            va="bottom", fontsize=9)
    ax.annotate("", xy=(xp[0], zo[1] + 0.35), xytext=(xp[1], zo[1] + 0.35), arrowprops=dict(arrowstyle="<->", lw=1))
    ax.text(0, zo[1] + 0.5, f"physical region {xp[1]-xp[0]:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set(xlim=(xo[0] - 0.3, xo[1] + 0.3), ylim=(zo[0] - 0.3, zo[1] + 1.6), xlabel="x", ylabel="z", aspect="equal")
    ax.set_title("(a) side view, plane y = 0 (to scale)")
    # (b) top view of the rotor region
    ax = fig.add_subplot(gs[1])
    ax.add_patch(Rectangle((xb[0], yb[0]), xb[1] - xb[0], yb[1] - yb[0], fc=ZONE_COLORS[0], ec="#1b5e20", lw=1.3, alpha=0.7))
    ax.add_patch(Rectangle((vb[0][0], vb[1][0]), vb[0][1] - vb[0][0], vb[1][1] - vb[1][0], fill=False, ec="#6a1b9a",
                           lw=1.0, ls=(0, (2, 2))))
    for p in planes:
        if p["orientation"] == "yz":
            ax.axvline(p["actual_coordinate"], color="#5c6b7a", lw=0.7, ls=(0, (5, 4)))
        elif p["orientation"] == "xz":
            ax.axhline(p["actual_coordinate"], color="#5c6b7a", lw=0.7, ls=(0, (5, 4)))
    ax.add_collection(PolyCollection(vertices[faces][:, :, :2], facecolors="#55687c", edgecolors="none"))
    for radius in (geo["root_radius"], geo["tip_radius"]):
        ax.add_patch(Circle((0, 0), radius, fill=False, ec="black", lw=0.8, ls=":"))
    ax.add_patch(FancyArrowPatch((1.35, -0.35), (0.35, 1.35), connectionstyle="arc3,rad=0.38", arrowstyle="-|>",
                                 mutation_scale=18, color="#c62828", lw=1.8))
    ax.text(1.7, 1.75, f"Omega = {omega:g}\n(counter-clockwise\nseen from +z)", color="#c62828", fontsize=9.5)
    for i, p in enumerate(probes):
        if abs(p[2] - 0.2) < 1e-12:
            ax.plot(p[0], p[1], marker="o", ms=6, mfc="#ffd54f", mec="black")
            ax.text(p[0] + 0.1, p[1] + 0.1, f"P{i+1}", fontsize=8.5)
    ax.text(-3.75, -3.75, f"R_tip = {geo['tip_radius']:g}, R_root = {geo['root_radius']:g}", fontsize=9.5)
    ax.set(xlim=(-3.9, 3.9), ylim=(-3.9, 3.9), xlabel="x", ylabel="y", aspect="equal")
    ax.set_title("(b) top view of the rotor region (probes P at z = 0.2)")
    # (c) 3-D sketch
    ax = fig.add_subplot(gs[2], projection="3d")
    ax.add_collection3d(Poly3DCollection(vertices[faces], facecolors="#8fa5bb", linewidths=0, shade=True,
                                         lightsource=LightSource(azdeg=300, altdeg=40)))

    def box(b, color, style="-"):
        (x0, x1), (y0, y1), (z0, z1) = b
        c = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        segs = [[c[i], c[j]] for i in range(8) for j in range(i + 1, 8) if sum(c[i][m] != c[j][m] for m in range(3)) == 1]
        ax.add_collection3d(Line3DCollection(segs, colors=color, linewidths=1.1, linestyles=style))
    box(boxes["block"], "#1b5e20")
    box(vb, "#6a1b9a", ":")
    gx, gy = np.meshgrid(np.linspace(-0.9, 0.9, 4), np.linspace(-0.9, 0.9, 4))
    ax.quiver(gx.ravel(), gy.ravel(), np.full(gx.size, -1.45), 0, 0, 0.55, color="#1565c0", arrow_length_ratio=0.35, lw=1.2)
    th = np.linspace(0.2, 1.75 * math.pi, 80)
    ax.plot(1.3 * np.cos(th), 1.3 * np.sin(th), np.full_like(th, 0.25), color="#c62828", lw=1.8)
    ax.quiver(1.3 * math.cos(th[-1]), 1.3 * math.sin(th[-1]), 0.25, -math.sin(th[-1]) * 0.35, math.cos(th[-1]) * 0.35, 0,
              color="#c62828", arrow_length_ratio=0.6, lw=1.8)
    ax.text(1.0, -1.4, 0.45, "Omega", color="#c62828")
    ax.text(0.0, 0.0, -1.95, f"w_inf = +{w_inf:g}", color="#1565c0", ha="center")
    ax.set(xlim=xb, ylim=yb, zlim=zb, xlabel="x", ylabel="y", zlabel="z")
    ax.set_box_aspect((xb[1] - xb[0], yb[1] - yb[0], zb[1] - zb[0]), zoom=0.95)
    ax.view_init(elev=22, azim=-58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
    ax.set_title("(c) 3-D sketch inside the uniform block")
    handles = [Patch(fc=ZONE_COLORS[2], ec="black", hatch="//", label=f"nonlinear PML, {cfg['pml_cells']} cells"),
               Patch(fc=ZONE_COLORS[1], ec="#c62828", ls="--", label="stretched physical region"),
               Patch(fc=ZONE_COLORS[0], ec="#1b5e20", label="uniform block h = 1/128"),
               Line2D([], [], color="#6a1b9a", ls=(0, (2, 2)), label="saved 3-D vortex volume"),
               Line2D([], [], color="#5c6b7a", ls=(0, (5, 4)), label="acoustic sampling planes"),
               Line2D([], [], marker="o", ls="", mfc="#ffd54f", mec="black", label="pressure probes P1-P10"),
               Line2D([], [], color="black", lw=3, label=f"rotor: {geo['blades']} zero-thickness blades, R = {geo['tip_radius']:g}")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Problem set-up: {geo['blades']}-blade rotor, Re = {cfg['reynolds']:g}, tip Mach {omega*geo['tip_radius']:.2f}, "
                 f"axial inflow {w_inf:g}, nonlinear PML on all six faces", fontsize=13.5)
    fig.savefig(out_dir / "problem_schematic.png", dpi=dpi)
    plt.close(fig)
    return {"figure": "problem_schematic.png", "probes": probes.tolist(),
            "acoustic_planes": [{k: p[k] for k in ("id", "orientation", "actual_coordinate")} for p in planes]}


def build_mesh_section(case, frame, decomposition, out_dir, sense, run_dir=None, acoustic_path=None):
    axes = mesh_axes_for(case)
    rec = mesh_record(axes, frame, decomposition)
    if max(rec["saved_axes_max_abs_difference"].values()) > 1e-12:
        raise RuntimeError(f"rebuilt mesh differs from the saved frame axes: {rec['saved_axes_max_abs_difference']}")
    rec["figures"] = mesh_figures(axes, case, rec, out_dir / "figures", sense)
    if run_dir is not None:
        rec["surface"] = surface_figures(case, Path(run_dir), axes, out_dir / "figures")
        if acoustic_path is not None:
            rec["schematic"] = schematic_figure(case, axes, Path(run_dir), acoustic_path, out_dir / "figures", sense)
    return rec


def mesh_html(meta, figure, esc):
    rec = meta.get("mesh")
    if not rec:
        return ""
    cfg = meta["case"]["config"]
    c = rec["cells"]
    rows = ""
    for name in "xyz":
        a = rec["axes"][name]
        rows += (f'<tr><td>{name}</td><td>{a["cells"]}</td><td>{a["pml_cells"]} + {a["stretched_cells"][0]} + {a["block_cells"]} + '
                 f'{a["stretched_cells"][1]} + {a["pml_cells"]}</td>'
                 f'<td>[{a["block_faces"][0]:.4f}, {a["block_faces"][1]:.4f}]</td>'
                 f'<td>[{a["physical_faces"][0]:.3f}, {a["physical_faces"][1]:.3f}]</td>'
                 f'<td>[{a["outer_faces"][0]:.3f}, {a["outer_faces"][1]:.3f}]</td>'
                 f'<td>{a["pml_thickness"][0]:.3f}</td><td>{a["spacing_max_physical"]:.4f}</td><td>{a["outer_cell"][0]:.4f}</td>'
                 f'<td>{a["growth_max"]:.4f}</td><td>{a["metric_max"]:.2f}</td></tr>')
    rank_rows = "".join(
        f'<tr><td>GPU {r["rank"]}</td><td>{r["z_start"]}–{r["z_stop"]-1}（{r["planes"]} 层）</td>'
        f'<td>[{r["z_range"][0]:+.3f}, {r["z_range"][1]:+.3f}]</td><td>{r["cells"]/1e6:.1f} M</td>'
        f'<td>{r["uniform_block"]/1e6:.1f} M</td><td>{r["stretched_physical"]/1e6:.1f} M</td><td>{r["pml"]/1e6:.1f} M</td></tr>'
        for r in rec["ranks"])
    pct = lambda v: f'{v/1e6:.1f} M（{100*v/c["total"]:.1f}%）'
    diff = max(rec["saved_axes_max_abs_difference"].values())
    h = json.loads(cfg["mesh"])["h"]
    case = meta["case"]
    geo = case["geometry"]
    omega = float(np.linalg.norm(case["omega"]))
    w_inf = float(cfg["freestream_velocity"][2])
    t_end = meta["main_frames"][-1]["time"]
    stopped = (meta.get("run_status") or {}).get("stopped")
    setup = ""
    if rec.get("schematic"):
        params = [
            ("几何", f'{geo["blades"]} 片零厚度弯曲叶片（中弧面，无桨毂和轴）；桨尖半径 {geo["tip_radius"]:g}，根部半径 {geo["root_radius"]:g}；'
                     f'弦长由根部 {geo["chord"]:g} 线性增至桨尖 {geo["tip_chord"]:g}；桨距角 {geo["pitch_degrees"]:g}°（沿展向不变）；'
                     f'弯度 {100*geo["camber"]:g}% 弦长，最大弯度位于 {100*geo.get("camber_position", 0.4):g}% 弦长'),
            ("运动", f'绕 +z 轴匀速旋转，Ω = {omega:g}；桨尖速度 ΩR = {omega*geo["tip_radius"]:g}（桨尖马赫数 {omega*geo["tip_radius"]:.2f}）；'
                     f'旋转周期 {2*math.pi/omega:.2f}，叶片通过周期 {2*math.pi/omega/geo["blades"]:.2f}'),
            ("来流", f'轴向来流 w∞ = {w_inf:+g}（沿 +z），w∞/ΩR = {w_inf/(omega*geo["tip_radius"]):.3f}'),
            ("流体", f'理想气体 γ = {cfg["gamma"]:g}，Pr = {cfg["prandtl"]:g}，Sutherland 粘性（T_ref = {cfg["temperature_ref"]:g} K，'
                     f'S = {cfg["sutherland_temperature"]:g} K）；Re = {cfg["reynolds"]:g}（基于 ΩR = {cfg["reference_velocity"]:g} 与桨尖弦长 {cfg["reference_length"]:g}）'),
            ("数值方法", f'可压缩 N-S 方程，FP64；空间导数 DRP7，粘性项为能量稳定格式；SSPRK3 时间推进，CFL = {cfg["cfl"]:g}；'
                         f'背景滤波 σ = {cfg["filter_sigma"]:g}，自适应间断捕捉滤波阈值 {cfg["dc_filter_threshold"]:g}；'
                         f'浸入边界无滑移（root GPU 精确影响矩阵求解）'),
            ("边界", f'六个面均为非线性 PML（论文附录 D，层内为 Euler 形式），{cfg["pml_cells"]} 层，σ = {cfg["pml_sigma_max"]:g}·depth^{cfg["pml_exponent"]:g}；'
                     f'拉伸多项式延续到 PML 内'),
            ("网格与并行", f'{c["total"]/1e6:.1f} M 网格（见第 2 节）；8×B200，沿 z 方向分 8 块'),
            ("输出", f'流场帧每 {case.get("animation_interval", 0.5):g} 时间单位（三正交切面 + 降采样三维体数据）；'
                     f'声学平面帧约每 0.1；{len(rec["schematic"]["probes"])} 个压力探针与载荷每 {case.get("sample_every", 10)} 步采样；'
                     f'checkpoint 每 {case.get("checkpoint_interval", 2):g} 时间单位'),
            ("时间", f't = 0–{t_end:.3f}（原计划 {case["end_time"]:g}' + ('，按用户决定停止）' if stopped else '，计算仍在进行）'))]
        table = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in params)
        setup = f'''
<h2>1. 问题设置（示意图）</h2>
{figure(rec["schematic"]["figure"], "仿真问题示意图", "左：y = 0 平面侧视图，按实际比例画出计算域、PML（斜线）、拉伸物理区、均匀块（绿色）、保存三维涡量数据的范围（紫色虚线）、声学采样平面（灰色虚线）、压力探针 P1–P10 和转子；蓝色箭头为轴向来流，红色箭头示意旋转方向。中：转子附近的俯视图（z = 0.2 平面上的探针）。右：均匀块内的三维示意，转子为 t = 0 时的实际表面网格。")}
<div class="scroll"><table>{table}</table></div>
'''
    surface = ""
    s = rec.get("surface")
    if s:
        q = s["quality"]
        sec = "；".join(f'x = {r["x"]:g}：弦线长 {r["chord_line_length"]:.3f}，桨距 {r["pitch_degrees_from_endpoints"]:.2f}°'
                       for r in s["sections"])
        surface = f'''
<h3>转子表面网格（浸入边界）</h3>
{figure(s["figure"], "转子表面网格", f'求解器实际使用的表面（runs/segNN/surface.obj）：{s["vertices"]} 个顶点、{s["triangles"]} 个三角形，{s["blades"]} 片叶片各为一个开放曲面（零厚度，每片 {s["vertices_per_blade"]} 个顶点、{s["triangles_per_blade"]} 个三角形）。(a) 全部叶片俯视，画出全部三角形边；(b) 斜视；(c) 叶片 0 在 x = 0.3/0.6/0.9 处的截面，可见弯度与 {geo["pitch_degrees"]:g}° 桨距；(d) 叶片 0 在 xy 面上的投影，弦长由根部 {geo["chord"]:g} 增至桨尖 {geo["tip_chord"]:g}；(e) 桨尖角处表面三角形与流体网格（蓝色虚线，h = 1/128）的对比，插图为边长分布（红线为目标边长，蓝线为 h）。')}
<div class="scroll"><table>
<tr><th>顶点 / 三角形 / 边</th><td>{s["vertices"]} / {s["triangles"]} / {s["edges"]}；{q.get("components")} 个连通分量；边界边 {q.get("boundary_edges")}；无非流形边</td></tr>
<tr><th>边长</th><td>最小 {s["edge_min"]:.4f}，平均 {s["edge_mean"]:.4f}，最大 {s["edge_max"]:.4f}；5%–95% 分位 {q.get("edge_p05", float("nan")):.5f}–{q.get("edge_p95", float("nan")):.5f}；目标 {s["target_edge"]:.6f} = {s["target_edge_over_h"]:.2f} h</td></tr>
<tr><th>三角形质量</th><td>质量系数最小 {q.get("triangle_quality_min", float("nan")):.3f}、平均 {q.get("triangle_quality_mean", float("nan")):.3f}；最小内角 {q.get("minimum_angle_degrees", float("nan")):.1f}°</td></tr>
<tr><th>面积（单面）</th><td>{q.get("surface_area", float("nan")):.4f}</td></tr>
<tr><th>叶片截面（由网格量出）</th><td>{sec}</td></tr>
</table></div>
'''
    return setup + f'''
<h2>2. 计算网格</h2>
<p>论文 3.2.2 光滑拉伸网格：每个方向独立设计，中间为均匀块（h = 1/128 = {h:g}），两侧用四次多项式 x = x1 + ξ + a1 ξ⁴ 拉伸到物理区边界（与均匀块 C2 连接），
同一多项式继续延伸穿过 {cfg["pml_cells"]} 层 PML（物理区/PML 交界处 x″ 跳跃为 0）。PML 吸收系数 σ = {cfg["pml_sigma_max"]:g}·depth^{cfg["pml_exponent"]:g}。
求解器把解存放在单元中心；用求解器自己的网格代码（<code>pycartcaas.core3d.mesh.build_mesh</code>）重建的单元中心与帧文件中保存的坐标最大相差 {diff:.1e}，因此下列图就是实际计算网格。</p>
<div class="kpi">
<div><b>{c["total"]/1e6:.1f} M</b><span>总网格 {rec["axes"]["x"]["cells"]}×{rec["axes"]["y"]["cells"]}×{rec["axes"]["z"]["cells"]}</span></div>
<div><b>{pct(c["uniform_block"])}</b><span>均匀块</span></div>
<div><b>{pct(c["stretched_physical"])}</b><span>物理区内的拉伸部分</span></div>
<div><b>{pct(c["pml"])}</b><span>PML（面 {c["pml_1"]/1e6:.1f} M、棱 {c["pml_2"]/1e6:.1f} M、角 {c["pml_3"]/1e6:.2f} M）</span></div>
</div>
<div class="scroll"><table><tr><th>轴</th><th>单元数</th><th>PML + 拉伸 + 均匀块 + 拉伸 + PML</th><th>均匀块</th><th>物理区</th><th>计算域（含 PML）</th><th>PML 厚度</th><th>物理区最大单元</th><th>最外层单元</th><th>最大增长比</th><th>最大度量 dx/dξ</th></tr>{rows}</table></div>
{figure("mesh_slices_overview.png", "三正交切面上的网格分区（全计算域）", "过转子中心的 XY、XZ、YZ 面，每 10 条网格线画 1 条。绿色为均匀块，浅蓝为物理区内的拉伸区，橙色为 PML（颜色越深，叠加的 PML 方向越多：面、棱）；红色虚线为物理区与 PML 交界，紫色虚线为保存三维涡量体数据的范围，黑色为转子（XY 面上为根部与桨尖半径）。")}
{figure("mesh_slices_offcentre.png", "偏离中心的 XY 切面", "左：均匀块下方拉伸区内的 XY 面；右：上方 z 向 PML 内的 XY 面，可以看到三方向 PML 叠加的角区。")}
{figure("mesh_details.png", "网格局部放大（画出全部网格线）", "从左到右：均匀块内的桨尖（黑线为 t = 0 时叶片与盘面的交线，求解用表面网格面元 ≈ 0.009）；均匀块到拉伸区的过渡（C2 连接）；物理区到 PML 的过渡；PML 外角。标题给出窗口内的单元尺寸范围。")}
{figure("mesh_spacing.png", "单元尺寸、增长比与 PML 吸收系数", "上：单元尺寸（对数坐标）与 PML σ 分布（红色虚线，右轴）；下：相邻单元向外的尺寸增长比，均匀块内为 1，块边缘按 C2 连接从 1 平滑增大，峰值约 1.015，进入 PML 后略降。y 轴与 x 轴相同。")}
{figure("mesh_3d_views.png", "三维多角度视图", "x = 0、y = 0、z = 0 三个切面（每 20 条网格线画 1 条，绿色为均匀块、橙色为 PML）以及计算域外边界、物理区边界和均匀块的线框；中心深灰为 t = 0 时的转子。从左到右：斜视、俯视、仰视。")}
{figure("mesh_decomposition.png", "8 GPU 区域分解", "沿 z 方向切成 8 个厚度 117–118 层的 slab，每卡一个，halo 宽 6 层。右图为各卡拥有的网格按区域的分布：两端的 GPU 0 和 GPU 7 各含 40 层 z 向 PML。")}
<div class="scroll"><table><tr><th>GPU</th><th>z 索引</th><th>z 范围</th><th>网格数</th><th>均匀块</th><th>拉伸物理区</th><th>PML</th></tr>{rank_rows}</table></div>
{surface}'''


# --------------------------------------------------------------------------- report

def write_html(out_dir, meta):
    esc = html.escape
    case, cfg = meta["case"], meta["case"]["config"]
    geo = case["geometry"]
    t_end = meta["main_frames"][-1]["time"]
    omega = float(np.linalg.norm(case["omega"]))
    period = 2 * math.pi / omega
    lim = meta["limits"]

    def video(name, title, text):
        product = meta["movies"][name]
        return (f'<section><h3>{esc(title)}</h3><video controls loop muted preload="metadata" poster="media/{esc(product["poster"])}">'
                f'<source src="media/{esc(product["movie"])}" type="video/mp4"></video>'
                f'<p class="cap">{text} · {product["frames"]} 个实际保存时刻，t = {product["t0"]:.2f}–{product["t1"]:.2f}，'
                f'{product["fps"]:g} 帧/秒 · <a href="media/{esc(product["movie"])}">MP4</a></p></section>')

    def figure(name, title, text):
        return (f'<figure><a href="figures/{esc(name)}"><img src="figures/{esc(name)}" alt="{esc(title)}" loading="lazy"></a>'
                f'<figcaption><b>{esc(title)}</b> — {text}</figcaption></figure>')

    status_text = {"incomplete": "正常结束（完成本段步数，未到终点）", "passed": "到达终点", "failed": "失败",
                   "stopped by signal": "被信号中止，无 checkpoint"}
    seg_rows = ""
    for r in meta["segments"]:
        steps = "" if r.get("steps") is None else str(r["steps"])
        t_seg = "" if r.get("time") is None else f'{r["time"]:.3f}'
        rate = "" if r.get("ms_per_step") is None else f'{r["ms_per_step"] / 1000:.3f}'
        status = r.get("status") or (r.get("note") or "")
        status = status_text.get(status, status)
        seg_rows += (f'<tr><td>{esc(r.get("segment") or "")}</td><td>{esc(str(r.get("job")))}</td><td>{esc(str(status))}</td>'
                     f'<td>{steps}</td><td>{t_seg}</td><td>{rate}</td>'
                     f'<td>{esc(meta["segment_use"].get(r.get("segment") or "", ""))}</td></tr>')
    rot = meta["rotation_check"]
    used = str(meta["rotation_sense_used"])
    other = "-1" if used == "1" else "1"
    main_dt = np.diff([r["time"] for r in meta["main_frames"]])
    acoustic_dt = np.diff([r["time"] for r in meta["acoustic_frames"]])
    obs = meta["observations"]
    disk = meta["disk_flow"]
    lw = meta["load_windows"]
    status = meta.get("run_status") or {}
    if status.get("stopped"):
        title_suffix = f"（计算止于 t = {t_end:.2f}）"
        coverage = (f"原计划到 t = {case['end_time']:g}；按用户决定于 {esc(status.get('local_time') or '')} 停止，"
                    f"STOP 文件在 production/ 下")
        lead = "计算已按用户决定停止，本报告为最终版，使用全部有效段"
        tail = "如需恢复计算：删除 production/STOP，按 docs/REPRODUCE_ROTOR12.md 从 t = " + f"{t_end:.3f} 的 checkpoint 续算。"
    else:
        title_suffix = "（中期）"
        coverage = f"目标 t = {case['end_time']:g}，计算仍在进行"
        lead = "计算仍在进行：本报告只用已完成段"
        tail = f"算到 T = {case['end_time']:g} 后重跑同一脚本即可更新本报告。"
    early = next((w for w in lw if w["t0"] >= 10.0), lw[0])
    last = lw[-1]

    def pmin(plane):
        h = PLANES[plane][0]
        return "、".join(f'{h} = {m[h]:+.2f}, z = {m["z"]:+.2f} 处 {m["value"]:+.4f}' for m in obs[f"pressure_min_{plane}"])

    observation_items = [
        f'<li>载荷：Fz 的 2 时间单位窗口平均从 t = {early["t0"]:.0f}–{early["t1"]:.0f} 的 {early["fz_mean"]:.4f} 降到 t = {last["t0"]:.0f}–{last["t1"]:.1f} 的 {last["fz_mean"]:.4f}，'
        f'Tz 从 {early["tz_mean"]:+.4f} 变到 {last["tz_mean"]:+.4f}，仍在缓慢变化，尚未平稳。</li>',
        f'<li>盘面入流：t = {disk["time"]:.2f} 时 XY 面 0.2 &lt; r &lt; 1.0 环带上的平均轴向速度为 {disk["mean_w_annulus"]:+.4f}，与 w∞ = {cfg["freestream_velocity"][2]:+g} 方向相反。</li>',
        f'<li>压力低压核（t = {obs["time"]:.2f}，显示窗口内每侧的最小值）：XZ 面 {pmin("xz")}；YZ 面 {pmin("yz")}。它们位于桨尖外侧，对应速度图中盘面上方的回流涡。</li>']
    if "q_z_p1_p99" in obs:
        observation_items.append(
            f'<li>涡面范围：Q = {meta["q_level"]:g} 等值面 98% 的顶点位于 z ∈ [{obs["q_z_p1_p99"][0]:+.2f}, {obs["q_z_p1_p99"][1]:+.2f}]、'
            f'r ∈ [{obs["q_r_p1_p99"][0]:.2f}, {obs["q_r_p1_p99"][1]:.2f}]。<b>体数据只覆盖 x, y ∈ [{obs["vortex_box"][0][0]:.2f}, {obs["vortex_box"][0][1]:.2f}]</b>，'
            f'涡环外缘在 x/y 侧边界处被截断：距侧边界 0.05 以内的顶点占 {100*obs["q_box_side_fraction"]:.1f}%（上、下边界 {100*obs["q_box_top_fraction"]:.1f}% / {100*obs["q_box_bottom_fraction"]:.1f}%）。'
            f'切面图（窗口到 ±1.9）不受此限制。</li>')
    observations_html = "<ul>" + "".join(observation_items) + "</ul>"
    windows = "".join(f'<tr><td>{w["t0"]:.0f}–{w["t1"]:.2f}</td><td>{w["fz_mean"]:.5f}</td><td>{w["tz_mean"]:.5f}</td></tr>'
                      for w in meta["load_windows"])
    clip = meta["clip_summary"]
    disk = meta["disk_flow"]
    page = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rotor12 流场可视化</title>
<style>
:root{{--bg:#f5f6f8;--fg:#1f2a33;--muted:#5b6770;--card:#ffffff;--line:#d9dee3;--accent:#1d5fa8;--note:#fff4dc;--noteline:#c9902b}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#15191d;--fg:#e3e8ec;--muted:#9aa5ae;--card:#1e2429;--line:#333c44;--accent:#7fb2ec;--note:#2e2716;--noteline:#a8823d}}}}
:root[data-theme="dark"]{{--bg:#15191d;--fg:#e3e8ec;--muted:#9aa5ae;--card:#1e2429;--line:#333c44;--accent:#7fb2ec;--note:#2e2716;--noteline:#a8823d}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}}
main{{max-width:1240px;margin:0 auto;padding:28px 16px 60px}}
h1{{font-size:28px;margin:0 0 6px}} h2{{font-size:21px;margin:38px 0 12px;padding-top:8px;border-top:1px solid var(--line)}} h3{{font-size:17px;margin:0 0 8px}}
p{{margin:8px 0}} a{{color:var(--accent)}} .muted,.cap,figcaption{{color:var(--muted);font-size:14px}}
section,figure{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin:16px 0}}
img,video{{width:100%;height:auto;display:block;border-radius:4px;background:#fff}}
.note{{background:var(--note);border-left:4px solid var(--noteline);padding:10px 14px;border-radius:4px;margin:14px 0}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:14px 0}}
.kpi div{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}}
.kpi b{{display:block;font-size:20px}} .kpi span{{color:var(--muted);font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:14px;background:var(--card)}} td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}}
.scroll{{overflow-x:auto}} code{{font-size:13px}} ul{{padding-left:22px}}
</style></head><body><main>
<h1>Rotor12 · Re = 5000 · h = 1/128 论文光滑拉伸网格 · 8×B200 — 流场可视化{title_suffix}</h1>
<p class="muted">生成于 {esc(meta["generated_local"])} · 覆盖 t = 0–{t_end:.3f}（{coverage}）· 脚本 <code>{esc(meta["script"])}</code></p>
<div class="kpi">
<div><b>{t_end:.2f} / {case["end_time"]:g}</b><span>已完成物理时间 / 原计划（{100*t_end/case["end_time"]:.1f}%）</span></div>
<div><b>{omega*t_end/(2*math.pi):.2f} 圈</b><span>转子已转圈数（Ω = {omega:g}，周期 {period:.2f}）</span></div>
<div><b>{cfg["nx"]}×{cfg["ny"]}×{cfg["nz"]}</b><span>{cfg["nx"]*cfg["ny"]*cfg["nz"]/1e6:.1f} M 网格，均匀块 h = 1/128</span></div>
<div><b>{len(meta["main_frames"])} / {len(meta["acoustic_frames"])}</b><span>流场帧 / 声学帧（实际保存时刻）</span></div>
</div>
<p>算例：{geo["blades"]} 片桨叶转子，根半径 {geo["root_radius"]:g}、尖半径 {geo["tip_radius"]:g}、桨距角 {geo["pitch_degrees"]:g}°；
Re = {cfg["reynolds"]:g}（参考速度 {cfg["reference_velocity"]:g} = 桨尖速度 ΩR，参考长度 {cfg["reference_length"]:g}），桨尖马赫数 {omega*geo["tip_radius"]:.2f}；
轴向来流 w∞ = {cfg["freestream_velocity"][2]:+g}（沿 +z）；Sutherland 粘性，能量稳定 N-S 格式，非线性 PML {cfg["pml_cells"]} 层，FP64。
物理区 x, y ∈ ±4.91，z ∈ [−4.51, 5.31]，之外为 PML。叶片通过周期 {period/geo["blades"]:.2f}。</p>
<p class="note">{lead}（seg01–seg06、seg08–seg11）的实际保存数据，t = 0–{t_end:.3f}。
seg07 在一台异常缓慢的节点上运行，在没有 checkpoint 的情况下被中止，由 seg08 从 t = 34.71 重新计算，其数据全部不使用。
{tail}</p>
<h3>主要观察（均由保存数据计算）</h3>
{observations_html}
{mesh_html(meta, figure, esc)}
<h2>3. 载荷历史</h2>
{figure("loads_history.png", "桨叶合力与扭矩", "来自各段 history.csv（每 10 步采样一次），黑线为每 2 个时间单位的窗口平均，虚线为各段起点。")}
<div class="scroll"><table><tr><th>t 窗口</th><th>Fz 平均</th><th>Tz 平均</th></tr>{windows}</table></div>

<h2>4. 云图（t = {t_end:.3f}，最新保存时刻）</h2>
<p>三个正交切面都过转子中心：XY 面为转子盘面（z = −0.0039），XZ 面 y = −0.0039，YZ 面 x = −0.0039。细线为转子与切面的交线。显示窗口：XY 面 x, y ∈ [−1.6, 1.6]；XZ、YZ 面水平 ∈ [−1.9, 1.9]、z ∈ [−1.0, 2.8]。</p>
{figure("final_pressure.png", "压力 p − p∞", f"瞬时静压减背景压力 p∞ = 1/γ，包含水动力与声学成分；固定色标 ±{lim['pressure']:g}，超出部分饱和显示。本帧各窗口的饱和比例 {', '.join(f'{k} {100*v:.1f}%' for k, v in meta['main_frames'][-1]['clip']['pressure'].items())}；全部帧中最大 {100*clip['pressure']:.1f}%（t = {meta['clip_max_time']['pressure']:.2f}）。声学量级的压力见下面的声学平面图。")}
{figure("final_speed.png", "速度模 |u| 与面内速度矢量", f"色标 0–{lim['speed']:g}（桨尖速度 ΩR = {omega*geo['tip_radius']:.2f}），箭头为面内速度分量，每 22 个网格取一个。")}
{figure("final_vorticity.png", "法向涡量", f"XY 面 ω_z、XZ 面 ω_y、YZ 面 ω_x，由保存的面内速度用二阶中心差分在实际（非均匀）坐标上求得；固定色标 ±{lim['vorticity']:g}（饱和比例最大 {100*clip['vorticity']:.2f}%）。")}
{figure("final_vortex.png", "三维涡面（Q 准则等值面）", f"Q = {meta['q_level']:g} 等值面（约 {meta['q_level']/(cfg['reference_velocity']/cfg['reference_length'])**2:.1f} (U_ref/L_ref)²），按 |u| 着色；灰色为按 Ωt 旋转的转子。Q 来自求解器在原网格上的 DRP7 速度梯度，再按 (2, 2, 3) 步长降采样到 x, y ∈ [−1.4, 1.4]、z ∈ [−1.8, 1.8] 的体数据。")}
{figure("q_threshold_comparison.png", "涡面阈值敏感性", "同一时刻 Q = " + ", ".join(f"{k}（{v} 个面）" for k, v in meta["q_threshold_faces"].items()) + f"。算例默认的 vortex_isovalue = {case.get('vortex_isovalue', float('nan')):.4f} 在 t = {t_end:.1f} 时超过阈值的体积约占 10%，等值面成团，因此动画采用 Q = {meta['q_level']:g}。")}
{figure("final_acoustic.png", "声学平面压力", f"声学帧（步长 4 降采样，覆盖全计算域含 PML），色标 ±{lim['acoustic']:g}；近场水动力压力远超此范围、显示为饱和。虚线框为物理区与 PML 的分界。")}

<h2>5. 时间演化</h2>
{figure("evolution_vorticity_xz.png", "XZ 面法向涡量 ω_y 的演化", "6 个实际保存时刻，色标同上。")}
{figure("evolution_vortex_q.png", f"Q = {meta['q_level']:g} 涡面的演化", "同一视角、同一阈值、同一着色范围。")}
<p>盘面（z = −0.0039 的 XY 面，0.2 &lt; r &lt; 1.0 环带）上轴向速度的面积平均：t = {disk["time"]:.2f} 时为 {disk["mean_w_annulus"]:+.4f}（来流 w∞ = {cfg["freestream_velocity"][2]:+g}；环带内最小 {disk["min_w"]:+.3f}、最大 {disk["max_w"]:+.3f}）。</p>

<h2>6. 动画</h2>
<p>所有动画的每一帧都是实际保存的 CFD 状态，没有做时间插值；色标与涡面阈值在整段动画中固定，播放速度恒定。流场帧间隔为 {main_dt.min():.2f}–{main_dt.max():.2f} 个时间单位（段内 0.5，段末较短），声学帧间隔中位数 {np.median(acoustic_dt):.3f}（{acoustic_dt.min():.3f}–{acoustic_dt.max():.3f}）。</p>
{video("pressure", "压力 p − p∞：三正交切面", f"固定色标 ±{lim['pressure']:g}")}
{video("speed", "速度：|u| 与面内速度矢量", f"色标 0–{lim['speed']:g}")}
{video("vorticity", "法向涡量：三正交切面", f"固定色标 ±{lim['vorticity']:g}")}
{video("vortex", "三维涡面：Q 等值面（斜视 + 侧视）", f"Q = {meta['q_level']:g}，按 |u| 着色，转子位姿 = Ωt")}
{video("acoustic", "声学压力：XY（盘面）与 XZ 平面，全计算域", f"色标 ±{lim['acoustic']:g}，约 0.1 时间单位一帧")}

<h2>7. 数据来源与处理说明</h2>
<ul>
<li>流场帧：<code>runs/segNN/frames/frame_*.npz</code>，共 {len(meta["main_frames"])} 个；声学帧：<code>runs/segNN/acoustic_frames/frame_*.npz</code>，共 {len(meta["acoustic_frames"])} 个。每个文件的 SHA-256 记录在 <a href="visualization.json">visualization.json</a>。</li>
<li>拼接规则：某段从迭代步 I0 开始时，丢弃之前收集到的所有迭代步 ≥ I0 的记录。这样去掉了每段重复的起始帧，也去掉了被取代的 seg07。</li>
<li>压力为瞬时静压减 p∞ = 1/γ，未分离声学与水动力成分；速度为保存的真实速度。</li>
<li>法向涡量由本脚本对保存的面内速度做二阶中心差分（<code>numpy.gradient</code>，按实际坐标）得到，仅用于显示；求解器本身使用 DRP7 格式。XY 面另存有求解器的 |ω|，本报告未使用。</li>
<li>Q 准则 = 0.5(‖Ω‖² − ‖S‖²)，由求解器在原网格上用 DRP7 梯度计算后按 (2, 2, 3) 步长取样（float32）；实体体素置零并排除出 marching cubes（scikit-image）；表面颜色为 |u| 体数据的三线性插值。体数据范围（x, y ∈ [−1.4, 1.4]，z ∈ [−1.8, 1.8]，由求解器的 vortex_bounds 决定）之外的涡结构不在图中；后期涡环外缘超出 x/y 侧边界，见“主要观察”。</li>
<li>转子显示网格由同一解析几何以 2 倍面元尺寸重新生成（{meta["body_faces"]} 个面），按 {"+" if used == "1" else "−"}Ωt 旋转；切面上的细线是它与切面的交线。叶片很薄，求解器保存的 solid mask 在所有平面和体数据中都是空的，因此切面上没有灰色实体区。
位姿用无滑移条件核对：浸入边界使叶片处流体随叶片运动，u_θ = Ωr。在最新帧的盘面上取叶片顶点处 u_θ/(Ωr) 的中位数，采用的位姿下为 {rot[used]["noslip_ratio_at_pose"]:.3f}，在一个叶距内附加转动的最佳角度为 {rot[used]["best_extra_rotation_deg"]:+.2f}°；相反旋转方向的位姿下只有 {rot[other]["noslip_ratio_at_pose"]:.3f}。</li>
<li>本报告只是可视化，不构成网格收敛、统计平稳或远场噪声精度的验证；t = {t_end:.1f} 时转子仅转了 {omega*t_end/(2*math.pi):.2f} 圈。</li>
</ul>
<h3>计算段</h3>
<div class="scroll"><table><tr><th>段</th><th>作业</th><th>状态</th><th>步数</th><th>结束 t</th><th>s/步</th><th>本报告使用</th></tr>{seg_rows}</table></div>
<p class="muted">文件：<a href="visualization.json">visualization.json</a>（帧列表、哈希、色标、饱和比例、涡面面数）· media/ 下为 MP4 与封面 · figures/ 下为静态图。</p>
</main></body></html>
'''
    (out_dir / "index.html").write_text(page)


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--q-level", type=float, default=4.0)
    parser.add_argument("--pressure-limit", type=float, default=1e-2)
    parser.add_argument("--speed-limit", type=float, default=0.25)
    parser.add_argument("--vorticity-limit", type=float, default=4.0)
    parser.add_argument("--acoustic-limit", type=float, default=3e-4)
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--acoustic-fps", type=float, default=20.0)
    parser.add_argument("--max-frames", type=int, default=None, help="test runs only: evenly spaced subset")
    parser.add_argument("--keep-png", action="store_true")
    parser.add_argument("--html-only", action="store_true", help="rebuild index.html from an existing visualization.json")
    parser.add_argument("--mesh-only", action="store_true", help="(re)draw the mesh section, then rebuild index.html")
    args = parser.parse_args()
    started = time.time()
    runs = args.production.resolve() / "runs"
    out = args.out.resolve()
    if args.html_only or args.mesh_only:
        meta = json.loads((out / "visualization.json").read_text())
        meta["observations"] = observations(meta["main_frames"][-1], meta["q_level"])
        meta["run_status"] = run_status(args.production.resolve())
        if args.mesh_only:
            frame = load_npz(meta["main_frames"][-1]["path"], ("x", "y", "z"))[0]
            decomposition = json.loads((segments(runs)[-1] / "decomposition.json").read_text())
            meta["mesh"] = build_mesh_section(meta["case"], frame, decomposition, out, int(meta["rotation_sense_used"]),
                                              run_dir=segments(runs)[-1], acoustic_path=meta["acoustic_frames"][-1]["path"])
        (out / "visualization.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
        write_html(out, meta)
        print(f"rebuilt {out / 'index.html'} ({time.time() - started:.0f} s)")
        return
    (out / "media").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tmp = out / "_png"
    for sub in ("pressure", "speed", "vorticity", "vortex", "acoustic"):
        shutil.rmtree(tmp / sub, ignore_errors=True)
        (tmp / sub).mkdir(parents=True)

    main_frames, main_book = chain(runs, "frames")
    acoustic_frames, acoustic_book = chain(runs, "acoustic_frames")
    if args.max_frames:
        pick = lambda seq: [seq[i] for i in np.unique(np.linspace(0, len(seq) - 1, args.max_frames).astype(int))]
        main_frames, acoustic_frames = pick(main_frames), pick(acoustic_frames)
    last_seg = segments(runs)[-1]
    case = json.loads((last_seg / "case.json").read_text())
    limits = {"pressure": args.pressure_limit, "speed": args.speed_limit, "vorticity": args.vorticity_limit,
              "acoustic": args.acoustic_limit}
    final = load_npz(main_frames[-1]["path"], MAIN_KEYS)[0]
    rotation = check_rotation_sense(case, final)
    sense = choose_sense(rotation)
    cfg = {"case": case, "limits": limits, "dpi": args.dpi, "q_level": args.q_level, "tmp": str(tmp), "sense": sense}
    print(f"frames {len(main_frames)}, acoustic {len(acoustic_frames)}, rotation sense {sense:+d}, check {rotation}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        main_results = list(pool.map(render_main, [(i, r, cfg) for i, r in enumerate(main_frames)], chunksize=1))
        print(f"main frames rendered ({time.time()-started:.0f} s)", flush=True)
        acoustic_results = list(pool.map(render_acoustic, [(i, r, cfg) for i, r in enumerate(acoustic_frames)], chunksize=2))
        print(f"acoustic frames rendered ({time.time()-started:.0f} s)", flush=True)

    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    movies = {}
    for name, fps, frames in (("pressure", args.fps, main_frames), ("speed", args.fps, main_frames),
                              ("vorticity", args.fps, main_frames), ("vortex", args.fps, main_frames),
                              ("acoustic", args.acoustic_fps, acoustic_frames)):
        movie = out / "media" / f"{name}.mp4"
        encode(ffmpeg, tmp / name / "frame_%05d.png", fps, movie)
        poster = out / "media" / f"{name}_poster.png"
        shutil.copyfile(tmp / name / f"frame_{len(frames)-1:05d}.png", poster)
        movies[name] = {"movie": movie.name, "poster": poster.name, "frames": len(frames), "fps": fps,
                        "t0": frames[0]["time"], "t1": frames[-1]["time"], "bytes": movie.stat().st_size}
    print(f"movies encoded ({time.time()-started:.0f} s)", flush=True)

    # static figures at the latest saved time (higher resolution)
    figdpi = 130
    for mode in ("pressure", "speed", "vorticity"):
        fig, _ = slice_figure(final, case, mode, limits, figdpi, sense)
        save(fig, out / "figures" / f"final_{mode}.png", figdpi)
    fig, _ = vortex_figure(final, case, args.q_level, limits, sense, figdpi)
    save(fig, out / "figures" / "final_vortex.png", figdpi)
    last_acoustic = load_npz(acoustic_frames[-1]["path"], ["time", "iteration", "planes_json"] +
                             [f"{p}_{s}" for p in ACOUSTIC_PLANES for s in ("horizontal", "vertical", "pressure", "solid_mask")])[0]
    save(acoustic_figure(last_acoustic, case, limits["acoustic"], figdpi), out / "figures" / "final_acoustic.png", figdpi)
    q_faces = q_threshold_figure(main_frames[-1], cfg, (1.0, 2.0, 4.0), out / "figures" / "q_threshold_comparison.png")
    targets = (2.0, 5.0, 10.0, 20.0, 30.0, main_frames[-1]["time"])
    times = np.array([r["time"] for r in main_frames])
    picks = [int(np.argmin(abs(times - t))) for t in targets]
    evolution_figures(main_frames, picks, cfg, out / "figures")
    rows = history(runs)
    load_windows = loads_figure(rows, main_book, out / "figures" / "loads_history.png", 110)
    disk = disk_flow(main_frames[-1])
    observed = observations(main_frames[-1], args.q_level)
    mesh = build_mesh_section(case, final, json.loads((last_seg / "decomposition.json").read_text()), out, sense,
                              run_dir=last_seg, acoustic_path=acoustic_frames[-1]["path"])
    print(f"static figures done ({time.time()-started:.0f} s)", flush=True)

    clip_summary = {mode: max(max(r["clip"][mode].values()) for r in main_results) for mode in ("pressure", "speed", "vorticity")}
    clip_summary["acoustic"] = max(max(r["clip"].values()) for r in acoustic_results)
    clip_max_time = {mode: max(main_results, key=lambda r: max(r["clip"][mode].values()))["time"]
                     for mode in ("pressure", "speed", "vorticity")}
    clip_max_time["acoustic"] = max(acoustic_results, key=lambda r: max(r["clip"].values()))["time"]
    seg_use = {}
    for name, info in main_book.items():
        if info["dropped"] >= info["saved"]:
            seg_use[name] = "否（被后续段取代）"
        else:
            seg_use[name] = "是"
    import datetime
    meta = {"schema": "pycartcaas.rotor12-stretched-visualization.v1", "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "generated_local": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
            "production": str(args.production.resolve()), "case": case, "limits": limits, "q_level": args.q_level,
            "rotation_check": {str(k): v for k, v in rotation.items()}, "rotation_sense_used": sense,
            "solid_mask_cells_final_frame": {k: int(final[k].sum()) for k in ("solid_mask_xy", "solid_mask_xz", "solid_mask_yz", "solid_mask_3d")},
            "body_faces": int(len(body_mesh(case).faces)), "movies": movies, "clip_summary": clip_summary,
            "clip_max_time": clip_max_time,
            "q_threshold_faces": q_faces, "load_windows": load_windows, "disk_flow": disk, "observations": observed,
            "mesh": mesh, "run_status": run_status(args.production.resolve()),
            "segments": segment_table(runs), "segment_use": seg_use,
            "frame_bookkeeping": {"main": main_book, "acoustic": acoustic_book},
            "main_frames": [dict(r, **{k: v for k, v in res.items() if k != "index"}) for r, res in zip(main_frames, main_results)],
            "acoustic_frames": [dict(r, **{k: v for k, v in res.items() if k != "index"}) for r, res in zip(acoustic_frames, acoustic_results)],
            "evolution_frames": [main_frames[i]["time"] for i in picks],
            "elapsed_seconds": time.time() - started}
    (out / "visualization.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    write_html(out, meta)
    if not args.keep_png:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"out": str(out), "elapsed_s": round(time.time() - started), "movies": {k: v["bytes"] for k, v in movies.items()},
                      "clip": clip_summary, "rotation": rotation}, indent=1), flush=True)


if __name__ == "__main__":
    main()
