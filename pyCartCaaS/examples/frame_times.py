"""Physical time of every saved frame of a cylinder run directory.

Frame k is the k-th capture of ``run_ns_cylinder_re{1000,200,150}_ma03.py`` (frame 0 = the
initial state at iteration 0). The scripts capture on ``step % save_every == 0 or step ==
total_steps``, so when ``total_steps`` is not a multiple of ``save_every`` the final frame is
OFF the frame grid, and a run resumed after such a capture with a larger ``--total-time`` has
every later frame at ``(k-1)*save_every*dt``. Example (Re=1000 defaults, dt = 0.0015/1.3,
save_every = 433): a run stopped at t = 420 and resumed to t = 700 has frame 841 = iteration
364000 = t 420.000, frame 842 = 364153 = t 420.177, ..., frame 1403 = 606667 = t 700.0004,
whereas the same run made in one launch has frames 1..1401 on the grid and only its final frame
1402 = 606667 = t 700.0004 off it. Stamping the frames as ``t_k = k*frame_dt`` would put every
frame after an off-grid capture one frame interval late (12.4 deg of phase at f_St in the
Re=1000 example).

Sources of the (frame index, iteration, time) table, in order; the first EXACT one wins:

1. the sidecar ``<dir>/fields/frame_times.npz`` or ``<dir>/frame_times.npz`` (keys
   ``frame_index``, ``iteration``, ``time``, ``dt``; written at every capture by the run scripts);
2. ``<dir>/diagnostics_reconstructed.npy`` (per-frame records rebuilt from a run log);
3. ``<dir>/diagnostics.npy`` (one record per captured frame; record i <-> frame i+1 when
   complete from the first capture).

A record list covers the LAST ``len(records)`` frames on disk (a record file may hold only the
records of the final segment of a resumed run). Frames before the first known row are
completed on the grid ``k*save_every*dt``; that completion is provably exact when the first
known row sits on the grid at its own frame index (``iteration == frame_index*save_every``: no
off-grid capture can have preceded it) and only ASSUMED otherwise.

4. Otherwise ``k*frame_dt`` for every frame (the nominal grid; ``frame_dt`` =
   ``round(0.5/dt)*dt`` from ``history.npz``), with a :class:`FrameTimeWarning`.

Times are the recorded capture times (sidecar ``time``, i.e. the solver clock) or
``iteration*dt`` (records); the two agree to ~1e-9 (accumulated round-off of the solver clock),
which is why :func:`frames_in_window` admits a tolerance of ``WINDOW_TOL`` at the bounds.

Window selection (:func:`frames_in_window`): the bounds are INCLUSIVE within ``WINDOW_TOL``, so a
frame exactly at ``t0`` or ``t1`` is always selected. A selection by nominal stamps
(``t0 <= k*frame_dt <= t1`` with ``frame_dt`` taken from the solver clock) would decide that
frame by floating-point round-off: ``360*0.4999999999999838 = 179.99999999999417 < 180`` drops
the frame at t = 180.0 and ``2000*0.5000000000000092 > 1000`` the frame at t = 1000.0, while an
exact ``frame_dt = 0.5`` keeps both. A caller who wants a bound frame excluded must move the bound
explicitly (e.g. ``t0 + 1e-3``).

    from frame_times import frames_in_window, frame_time_source
    ks, tk = frames_in_window(run_dir, 180.0, 420.0)        # inclusive bounds, exact times
    print(frame_time_source(run_dir))                        # provenance for the output JSON
"""
from __future__ import annotations

import glob
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NOMINAL_FRAME_DT = 0.5   # the run scripts' FRAME_DT: save_every = round(0.5 / dt)
WINDOW_TOL = 1e-6        # window-bound tolerance: >> solver-clock round-off (1e-9), << any dt (>= 5e-4)

_LAYOUTS = (("fields", "p_step_*.npy"),                   # run_ns_cylinder_re1000_ma03.py (p, u, v)
            ("pressure_fields", "pressure_step_*.npy"),   # run_ns_cylinder_re200_ma03.py / re150
            ("velocity_fields", "vmag_step_*.npy"))


class FrameTimeWarning(UserWarning):
    """Frame times had to be assumed on the grid k*frame_dt for at least one frame."""


@dataclass(frozen=True)
class FrameTable:
    index: np.ndarray      # int64, sorted frame indices present on disk
    iteration: np.ndarray  # int64, solver iteration of each frame
    time: np.ndarray       # float64, physical time of each frame
    dt: float              # time step (NaN when unknown)
    source: str            # provenance, e.g. "fields/frame_times.npz" or "diagnostics.npy (complete)"
    exact: bool            # False when the time of at least one frame is assumed
    layout: str            # "fields" or "pressure_fields"

    @property
    def frame_dt(self) -> float:
        """save_every*dt as the median frame spacing (robust to the one or two off-grid frames)."""
        return float(np.median(np.diff(self.time))) if self.time.size >= 2 else float("nan")

    def dense_times(self) -> np.ndarray:
        """Array ``t`` with ``t[k]`` = time of frame k (NaN where frame k is not on disk)."""
        if self.index.size == 0:
            return np.zeros(0)
        t = np.full(int(self.index.max()) + 1, np.nan)
        t[self.index] = self.time
        return t


def frame_files(d: Path, require: tuple[str, ...] = ("p",)) -> tuple[str, list[int]]:
    """(layout, sorted frame indices) of the frames on disk.

    For the ``fields`` layout a frame counts only when every variable in ``require`` is present
    (a running job writes p, u and v one after the other).
    """
    d = Path(d)
    for sub, pat in _LAYOUTS:
        files = glob.glob(str(d / sub / pat))
        if files:
            ks = sorted(int(re.search(r"_step_(\d+)\.npy$", f).group(1)) for f in files)
            extra = tuple(v for v in require if v != "p")
            if sub == "fields" and extra:
                ks = [k for k in ks if all((d / sub / f"{v}_step_{k:05d}.npy").exists() for v in extra)]
            return sub, ks
    return "fields", []


def _history_dt(d: Path) -> float:
    path = d / "history.npz"
    if path.exists():
        try:
            with np.load(path) as z:
                if "dt" in z.files:
                    return float(z["dt"])
        except Exception:        # half-written while the run checkpoints
            pass
    return float("nan")


def _load_records(path: Path) -> tuple[np.ndarray, np.ndarray]:
    recs = np.load(path, allow_pickle=True)
    its = np.array([int(round(float(r["iteration"]))) for r in recs], dtype=np.int64)
    ts = np.array([float(r["time"]) for r in recs], dtype=np.float64)
    return its, ts


def _complete(idx: np.ndarray, known: dict[int, tuple[int, float]], dt: float):
    """Fill the frames of ``idx`` without a known (iteration, time) on the grid k*save_every*dt.

    Returns (iteration, time, dt, exact, note). ``exact`` is True when nothing had to be filled or
    when the filled frames form a head whose first known successor is on the grid at its own index.
    """
    kn = np.array(sorted(known), dtype=np.int64)
    it = np.zeros(idx.size, dtype=np.int64)
    t = np.zeros(idx.size, dtype=np.float64)
    unknown = []
    for j, k in enumerate(idx):
        if int(k) in known:
            it[j], t[j] = known[int(k)]
        else:
            unknown.append(j)
    if not unknown:
        return it, t, dt, True, ""
    if len(unknown) == 1 and int(idx[unknown[0]]) == 0:
        return it, t, dt, True, ""          # frame 0 is the initial state at iteration 0, t = 0 by construction
    kit = np.array([known[int(k)][0] for k in kn], dtype=np.int64)
    ktm = np.array([known[int(k)][1] for k in kn], dtype=np.float64)
    if not np.isfinite(dt):
        pos = kit > 0
        dt = float(np.median(ktm[pos] / kit[pos])) if pos.any() else float("nan")
    if kn.size >= 2:
        save_every = int(round(float(np.median(np.diff(kit) / np.diff(kn)))))
    elif np.isfinite(dt) and dt > 0:
        save_every = int(round(NOMINAL_FRAME_DT / dt))
    else:
        save_every = 0
    if save_every <= 0 or not np.isfinite(dt):
        return it, t, dt, False, "no grid information"
    for j in unknown:
        it[j] = int(idx[j]) * save_every
        t[j] = int(idx[j]) * save_every * dt
    head_only = int(idx[unknown].max()) < int(kn.min())
    anchored = head_only and int(known[int(kn.min())][0]) == int(kn.min()) * save_every
    note = f"frames < {int(kn.min())} completed on the grid {save_every}*dt"
    if not head_only:
        note = f"{len(unknown)} frame(s) without a record ASSUMED on the grid {save_every}*dt"
    elif not anchored:
        note += " (ASSUMED: the first record is off the grid, an earlier off-grid capture is possible)"
    return it, t, dt, anchored, note


def frame_table(d: Path, diagnostics_path: Path | None = None, require: tuple[str, ...] = ("p",),
                use_sidecar: bool = True) -> FrameTable:
    """Timing table of the frames on disk (see the module docstring for the sources and their order).

    ``diagnostics_path`` replaces the two record files; ``use_sidecar=False`` skips the sidecar
    (e.g. to rebuild it from the records). Never warns: check ``.exact`` (``frame_times`` and
    ``frames_in_window`` warn for the caller).
    """
    d = Path(d)
    layout, ks = frame_files(d, require)
    idx = np.array(ks, dtype=np.int64)
    dt = _history_dt(d)
    if idx.size == 0:
        return FrameTable(idx, idx.copy(), np.zeros(0), dt, "no frames on disk", True, layout)
    on_disk = set(ks)
    fallbacks: list[FrameTable] = []

    def finish(known, label):
        it, t, dt_eff, exact, note = _complete(idx, known, dt)
        if note == "no grid information":
            return None
        src = f"{label} ({note})" if note else label
        return FrameTable(idx, it, t, dt_eff, src, exact, layout)

    if use_sidecar:
        sidecars = [d / "fields" / "frame_times.npz", d / "frame_times.npz"]
        if layout != "fields":
            sidecars.reverse()
        for side in sidecars:
            if not side.exists():
                continue
            try:
                with np.load(side) as z:
                    fi = z["frame_index"].astype(np.int64)
                    it = z["iteration"].astype(np.int64)
                    tm = z["time"].astype(np.float64)
                    if not np.isfinite(dt) and "dt" in z.files:
                        dt = float(z["dt"])
            except Exception:    # half-written by a running job
                continue
            known = {int(k): (int(i), float(t)) for k, i, t in zip(fi, it, tm) if int(k) in on_disk}
            if not known:
                continue
            tab = finish(known, str(side.relative_to(d)))
            if tab is None:
                continue
            if tab.exact:
                return tab
            fallbacks.append(tab)

    rec_paths = [Path(diagnostics_path)] if diagnostics_path else [d / "diagnostics_reconstructed.npy", d / "diagnostics.npy"]
    for rp in rec_paths:
        if not rp.exists():
            continue
        try:
            its, ts = _load_records(rp)
        except Exception:
            continue
        if its.size == 0 or its.size > idx.size or np.any(np.diff(its) <= 0):
            continue
        tail = idx[idx.size - its.size:]
        times = its * dt if np.isfinite(dt) else ts
        known = {int(k): (int(i), float(t)) for k, i, t in zip(tail, its, times)}
        n_expected = idx.size - (1 if int(idx[0]) == 0 else 0)
        label = f"{rp.name} ({'complete' if its.size == n_expected else f'tail of {its.size} records'})"
        tab = finish(known, label)
        if tab is None:
            continue
        if tab.exact:
            return tab
        fallbacks.append(tab)

    if fallbacks:
        return fallbacks[0]
    if np.isfinite(dt) and dt > 0:
        save_every = int(round(NOMINAL_FRAME_DT / dt))
        return FrameTable(idx, idx * save_every, idx * save_every * dt, dt,
                          f"ASSUMED k*{save_every}*dt = k*{save_every * dt:.6f} (no frame record)", False, layout)
    raise FileNotFoundError(f"{d}: no frame_times.npz, diagnostics record or history.npz to time the frames")


def _warn_if_assumed(d: Path, tab: FrameTable) -> None:
    if not tab.exact:
        warnings.warn(f"{d}: frame times partly assumed on the grid [{tab.source}]; frames past an off-grid "
                      "capture of a resumed run may be mis-stamped by one frame interval", FrameTimeWarning, stacklevel=3)


def frame_times(d: Path, **kw) -> np.ndarray:
    """``t[k]`` = physical time of frame k for every frame on disk (NaN where frame k is missing).

    Warns with :class:`FrameTimeWarning` when the times had to be assumed (source 4 above).
    """
    tab = frame_table(d, **kw)
    _warn_if_assumed(Path(d), tab)
    return tab.dense_times()


def frames_in_window(d: Path, t0: float, t1: float, tol: float = WINDOW_TOL, **kw) -> tuple[list[int], np.ndarray]:
    """Indices and times of the frames on disk with ``t0 - tol <= t <= t1 + tol``.

    Inclusive bounds: a frame exactly at ``t0`` or ``t1`` and an off-grid frame inside the window
    are both selected (a ``k*frame_dt`` selection would keep or drop the bound frame of a complete
    on-grid run by round-off, see the module docstring).
    """
    tab = frame_table(d, **kw)
    _warn_if_assumed(Path(d), tab)
    m = (tab.time >= t0 - tol) & (tab.time <= t1 + tol)
    return [int(k) for k in tab.index[m]], tab.time[m]


def frame_time_source(d: Path, **kw) -> str:
    """Provenance string of the frame times (for output JSONs); 'ASSUMED ...' marks source 4."""
    return frame_table(d, **kw).source


def frame_spacing(d: Path, **kw) -> float:
    """save_every*dt of the run (median frame spacing); NaN with fewer than two frames."""
    return frame_table(d, **kw).frame_dt
