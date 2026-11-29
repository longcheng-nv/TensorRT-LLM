# Reproducing the rotor12 Re = 5000 case on the thesis stretched mesh

This note describes how to run the 3-D case "rotor12, Re = 5000, h = 1/128, thesis smooth stretched
mesh, 8 GPUs" with the code in this repository, and how to build its visualization report. Run
products (checkpoints, frames, report) are not part of the repository.

## Case

| Item | Value |
|---|---|
| Geometry | 12 zero-thickness cambered blades (mid-surfaces; no hub or shaft), tip radius 1, root radius 0.2, chord 0.06 (root) to 0.45 (tip), pitch 20 deg, camber 2.5 % chord at 40 % chord |
| Motion | rigid rotation about +z, Omega = 0.24 (tip speed and tip Mach number 0.24), rotation period 26.18, blade-passing period 2.18 |
| Inflow | axial, w_inf = +0.04 along +z |
| Fluid | ideal gas gamma = 1.4, Pr = 0.7, Sutherland viscosity (T_ref 288 K, S 124 K), Re = 5000 on U_ref = 0.24 and L_ref = 0.45 |
| Numerics | compressible Navier-Stokes in FP64, DRP7 first derivatives, energy-stable viscous operator, SSPRK3 at CFL 0.6, background filter sigma 0.01, adaptive discontinuity-capturing filter (threshold 1e-5), no-slip immersed boundary with the exact influence-matrix solve on the root GPU |
| Mesh | 860 x 860 x 939 = 694.5 M cells; uniform block h = 1/128 on x, y in [-1.6016, 1.6016], z in [-1.6016, 2.4062]; quartic stretching (thesis 3.2.2, q0 = 1.008, C2 junction) to the physical faces x, y = +-4.916, z in [-4.524, 5.329]; the same polynomial continues through a 40-cell nonlinear PML (sigma = 20 depth^4) |
| Decomposition | 8 z-slabs, one per GPU, halo width 6 |
| Output | flow frames every 0.5 time units (three planes through the rotor centre plus a down-sampled 3-D vortex box), acoustic planes about every 0.1, 10 pressure probes and loads every 10 steps, checkpoints every 2 time units |

Case file:
`examples/three_dimensional/configs/rotor12_re5000_h16/rotor12_ns_re5000_h16_t50_thesis_stretched_pml40_lowmem_ckpt2.json`
(end time 50). Its design and the validation of the stretched mesh are in
[STRETCHED_MESH_3D.md](STRETCHED_MESH_3D.md); the memory schedules it uses in
[PERFORMANCE_OPTIONS_3D.md](PERFORMANCE_OPTIONS_3D.md).

The reference run of this case was computed to t = 39.894 (iteration 43796, 1.52 rotor revolutions);
its visualization report covers t = 0-39.894.

## Requirements

- 8 NVIDIA GPUs in one node with NCCL. The reference run used 8x B200; the memory planner of the
  harness estimates about 54 GB per rank for this case and refuses to start if a rank does not fit.
- Software used for the reference run: Python 3.12.3, PyTorch 2.12.0a0 (NVIDIA PyTorch 26.05
  container build) with Triton 3.7.0, CuPy (CUDA 13) 14.2.0, NumPy 2.3.5, SciPy 1.17.1.
  nvidia-cutlass-dsl 4.6.2 is needed only for the optional CuTe DSL kernels.
- Disk: every segment keeps its checkpoint; late checkpoints are tens of GB each.

## Running

The run is a chain of segments. Each segment is one harness invocation in a fresh output directory;
the first one starts from t = 0, every later one restarts from the newest complete checkpoint.
`--steps` caps a segment at a whole number of steps and the harness then writes a final checkpoint,
so the time-step sequence equals that of an uninterrupted run. From the `pyCartCaaS` directory:

```bash
export PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_CUDAGRAPHS=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# export NCCL_NVLS_ENABLE=0       # if NCCL NVLS initialization fails (e.g. inside some containers)
CASE=examples/three_dimensional/configs/rotor12_re5000_h16/rotor12_ns_re5000_h16_t50_thesis_stretched_pml40_lowmem_ckpt2.json
RUN=/path/to/rotor12_run          # needs runs/segNN below it for the report script

# segment 1 (fresh start)
python -m torch.distributed.run --standalone --nproc_per_node=8 -m pycartcaas.core3d.distributed_harness \
  --config $CASE --output $RUN/runs/seg01 --collective-timeout-seconds 1800 --trim-cuda-cache-for-output \
  --no-render --steps 5000

# segment k (restart from the previous segment's final checkpoint; a restart needs a new output directory)
python -m torch.distributed.run --standalone --nproc_per_node=8 -m pycartcaas.core3d.distributed_harness \
  --config $CASE --output $RUN/runs/seg02 --restart $RUN/runs/seg01/checkpoint \
  --collective-timeout-seconds 1800 --trim-cuda-cache-for-output --no-render --steps 5000
```

Without `--steps` a single invocation runs to the case's end time. On 8x B200 the default
configuration takes about 1.5 s per step including output (43796 steps to t = 39.894). The opt-in
performance options of [PERFORMANCE_OPTIONS_3D.md](PERFORMANCE_OPTIONS_3D.md) bring a step to about
0.17 s on the same hardware; the companion case file
`rotor12_ns_re5000_h16_t50_thesis_stretched_pml40_lowmem_ckpt2_fast_8gpu.json` carries their case
keys, the environment variables are listed in that note.

## Agreement with the reference run

- The default configuration of this code reproduces the reference run's numerics: restarted from its
  final checkpoint for 12 steps on 8x B200, it wrote a `history.csv` byte-identical to that of the
  code version that computed the reference run, with identical probe data.
- The performance options are bit-identical to the default path except the three CuTe DSL
  backends (`energy_kernel_backend`, `dc_filter_backend`, `filter_backend` = `cute_dsl`), which
  change results at round-off level (IB force relative difference about 1e-13); see
  [PERFORMANCE_OPTIONS_3D.md](PERFORMANCE_OPTIONS_3D.md).
- A complete re-run from t = 0 with this code has not been made.

## Visualization report

```bash
python -m pip install -r requirements-3d-render.txt
python examples/three_dimensional/render_rotor12_stretched_report.py --production $RUN \
  --out $RUN/visualization --workers 16
```

The script needs NumPy, SciPy, matplotlib, scikit-image and imageio-ffmpeg (no torch). It reads
`$RUN/runs/segNN/` (the harness output directories: `frames/`, `acoustic_frames/`, `history.csv`,
`case.json`, `decomposition.json`, `surface.obj`, `mesh_quality.json`), concatenates the segments
(a segment starting at iteration I0 discards earlier records with iteration >= I0, which drops
repeated restart frames and superseded segments) and writes `index.html`, `visualization.json`,
`figures/` and `media/` (MP4). An optional `$RUN/STOP` file marks a chain that was stopped on
purpose (the report then states the final time reached). `--html-only` rebuilds the page from an existing `visualization.json`.
