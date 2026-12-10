# Coupled 11+9 counter-rotating rotor benchmark

`benchmark_rotor_cartesian_step.py` advances the compressible Navier–Stokes flow, WALE model and nonlinear PML with adaptive CFL and three wall projections per accepted step. `--case full` uses the stretched R/256 domain. `--case crop` uses a shorter uniform domain around the same two moving blade rows. Both modes use the same prepared quadrature and surface geometry. For a small benchmark that generates its own input, use `benchmark_cartesian_pulse.py`.

## Prepare the input manifest

Supply the following external files on a filesystem visible to every rank. The repository includes the parent mesh configuration. The original prepared case, skin and marker arrays, STL parts and mature solver checkpoints are separate data products.

* The prepared case JSON supplies the flow configuration, wall model, tolerance, and ordered bodies. Its first two bodies are the front and rear rows, with `name`, `omega` and `rotation_center`.
* Each blade row needs a marker NPZ containing `points[N,3]`, oriented `normals[N,3]` and positive `areas[N]`. The SHA-256 digest covers the complete NPZ file.
* Each row needs a prepared skin NPZ with `vertices[V,3]` and integer `faces[F,3]`, plus its matching binary STL part. The driver takes the blade triangle count from the STL header and the corresponding initial faces from the prepared skin. Keep the original face order and row association. The parent case records the geometry source. [Parent case](configs/cror_11x9/cror_11x9_ns_h128_t30_8gpu_les_wale.json)

Save the following example as `rotor-inputs.json` beside the prepared files. Paths resolve relative to the manifest, and absolute paths also work. The bounds, dimensions and marker digests below describe the original prepared case. The optional `parent_case` field can point to another copy of the parent JSON containing `config.mesh`.

```json
{
  "case": "case.json",
  "shape_xyz": [1128, 1128, 1013],
  "swept_bounds_R": {
    "x": [[-1.0, 1.0], [-0.9016665651386461, 0.9016665651386461]],
    "y": [[-1.0, 1.0], [-0.9016665651386461, 0.9016665651386461]],
    "z": [[-0.31290580226616205, -0.135580054253265], [0.12198848787167801, 0.315557939580764]]
  },
  "rows": {
    "front": {
      "markers": "markers/front.npz",
      "markers_sha256": "89f254e9c722f6055b271a862268e1d8159a9cf544caf43459fdae9139341084",
      "skin": "skin/front.npz",
      "stl": "parts/rotor.stl"
    },
    "rear": {
      "markers": "markers/rear.npz",
      "markers_sha256": "14763f7c939a33ecdcbb17f74ad3f07077259b8c32862e7b56b5883fdc6421da",
      "skin": "skin/rear.npz",
      "stl": "parts/stator.stl"
    }
  }
}
```

## Validate and run

From the pyCartCaaS project directory, verify the grid dimensions, marker counts and digests on CPU before allocating GPUs.

```bash
runner=examples/three_dimensional/benchmark_rotor_cartesian_step.py
inputs=/path/to/rotor-inputs.json
python "$runner" --inputs "$inputs" --case full --check-inputs
python "$runner" --inputs "$inputs" --case crop --check-inputs
```

Timed runs use CUDA, NCCL and the GPU wall solver. Install the matching GPU dependencies and the CuTe DSL version required by the prepared case. The following single-host example uses two GPUs, the cropped domain and a Y decomposition. Supply enough GPU memory for both the solver and the requested checkpoint operations. [CuTe requirements](../../requirements-3d-cute.txt)

```bash
torchrun --standalone --nproc-per-node=2 "$runner" \
  --inputs "$inputs" --case crop --grid 1 2 1 --auto-node-block \
  --warmup 8 --steps 20 --hash-state \
  --write-reference runs/rotor-crop/checkpoint --output runs/rotor-crop/timing.json
torchrun --standalone --nproc-per-node=2 "$runner" \
  --inputs "$inputs" --case crop --grid 1 2 1 --auto-node-block \
  --restart runs/rotor-crop/checkpoint --warmup 0 --steps 4 \
  --output runs/rotor-crop/continued.json
```

For a full-domain run use `--case full` and a process grid whose product equals the launched rank count. A run from a specific physical step requires its matching sharded checkpoint. Warmup advances the physical clock. `--check-reference` compares Q and compact PML against a checkpoint at the same final iteration and time. For cross-node runs, use the launcher's multi-node rendezvous and make the manifest, data and output paths visible under the same names.

The timing JSON records the measured per-step maximum across ranks, the elapsed time per step, dynamic time steps, loads, torque, wall residuals and actual rank ownership. Setup, warmup and checkpoint I/O are outside the timed loop. Use the reported case, process grid, hardware and warmup when comparing runs.
