# pyCartCaaS

pyCartCaaS is a Python/GPU high-order finite-difference solver for computational aeroacoustics and
compressible flow on Cartesian grids: DRP7 spatial differencing, low-dissipation Runge-Kutta time
marching, PML absorbing boundaries, high-order and discontinuity-capturing filters, and
immersed-boundary bodies. This branch records the 3-D Hopper solver optimizations through 2026-12-09.

## Contents

- `pycartcaas/core2d/` - 2-D solver (entry points `CaseConfig2D`, `Solver2D`): explicit
  conservative variables, fluxes and PML auxiliary fields, LDDRK 5/6-stage marching, background and
  adaptive discontinuity-capturing filters, influence-matrix immersed boundary with prescribed body
  motion and optional body-force models, Euler and Navier-Stokes branches, uniform, segmented and
  analytic quartic stretched meshes. NumPy or PyTorch (CPU/CUDA); fused stage and viscous kernels
  in Triton and CuTe DSL; CUDA-graph capture of whole steps.
- `pycartcaas/core3d/`, `pycartcaas/geometry3d/` - 3-D compressible Euler / Navier-Stokes solver:
  surface meshing of analytic, OBJ and STL geometry, influence-matrix immersed boundaries for moving
  rigid bodies, nonlinear PML, smooth stretched meshes, z-slab and Cartesian multi-GPU decomposition,
  checkpoint / restart, pressure probes, acoustic planes and rendering.
- top-level `pycartcaas/*.py` - small reference utilities (backend abstraction, DRP7, LDDRK, halo,
  a minimal Euler solver `CartCaaSSolver` with `CaseConfig`) kept as teaching examples.
- `examples/` - 2-D cases (acoustic scattering, Euler and Navier-Stokes cylinders, oscillating
  bodies, vortex and point-force radiation benchmarks) with their post-processing;
  `examples/three_dimensional/` - 3-D case files, launchers and the rotor12 report;
  `examples/thesis_ch3/` - 2-D benchmark drivers in the thesis configuration.
- `tests/` - unit and regression tests (CUDA and CuTe DSL tests skip without a GPU).
- `native/pcc_libm/` - optional libm helper of the immersed-boundary pose builder.

## Install

Tested with Python 3.12, NumPy 2.3, SciPy 1.17 and, for CUDA, PyTorch 2.12 (Triton 3.7), CuPy 14.2
and nvidia-cutlass-dsl 4.6.

```bash
python -m pip install -e ".[gpu,render,test]"     # add "cute" for the CuTe DSL kernels
```

or the `requirements-3d*.txt` files. Scripts and tests also run from a source checkout without
installation: they put the project directory on `sys.path` themselves.

## Quick start

```bash
python -m pytest tests                              # CPU; GPU-only tests are skipped
python examples/run_core2d_strict_scattering.py     # 2-D acoustic scattering, writes output/
python examples/three_dimensional/verify.py --output output/three_dimensional/verification
python examples/run_3d_cases.py suite --preset smoke --output output/three_dimensional/smoke
```

## 2-D solver

```python
from pycartcaas.core2d import CaseConfig2D, Solver2D

solver = Solver2D.initialize(CaseConfig2D(mach=0.3, ns_flag=1, reynolds=150.0, total_steps=100))
diagnostics = solver.run()          # total_steps steps
print(solver.cl, solver.cd, diagnostics)
```

Per step the solver advances the body, updates the conservative variables and the PML / damping
sources, adds the viscous terms, marches the LDDRK stages (with in-stage coupled forcing and
filtering when enabled), refreshes the primitive variables, applies the immersed-boundary forcing
and the post-step filter, and records forces and diagnostics. `backend="torch"` with
`device="cuda"` moves the state to the GPU; `stage_kernel` selects the fused Triton / CuTe DSL
kernels and `use_cuda_graphs=True` captures whole steps. The scripts in `examples/` set up complete
cases, e.g. `run_ns_cylinder_re1000_ma03.py` (Re = 1000 cylinder on a stretched mesh with an
outflow sponge) or `run_flow_over_cylinder_mach03.py` (Euler, Ma 0.3).

## 3-D solver

- Single process: `python examples/run_3d_cases.py run|suite|config ...` (sphere, car and rotor
  cases; `--preset smoke|demo|research`, `--backend numpy|torch`, `--restart`) plus the `mesh` and
  `analyze` sub-commands; surface meshes alone with
  `python -m pycartcaas.geometry3d geometry.json --target-edge 0.1 -o mesh.obj`.
- Multi-GPU, one z-slab per GPU:

  ```bash
  python -m torch.distributed.run --standalone --nproc_per_node=8 -m pycartcaas.core3d.distributed_harness \
    --config CASE.json --output RUN_DIR [--steps N] [--restart CHECKPOINT_DIR] [--no-render]
  ```

  or `python examples/run_3d_multigpu.py --gpus N --config CASE.json --output RUN_DIR`. A memory
  planner checks every rank before allocation; checkpoints are written per rank and can be
  restarted on a different GPU count. `examples/three_dimensional/wait_gpu_run.py` starts a command
  once the selected GPUs are idle.
- Case files: `examples/three_dimensional/configs/`; geometries: `examples/three_dimensional/geometries/`.

## Hopper rotor optimization

The distributed solver supports Cartesian halo exchange, split interior/boundary execution, and warm-started immersed-boundary solves. The full-domain run with the lowest measured mean used 32 H200 GPUs and took 320.839 ms per accepted step. The 144-GPU estimate has been evaluated at three sampled flow states. An end-to-end measurement on 144 GPUs is still outstanding. [Measured results and timing assumptions](docs/ROTOR_H200_MIXED_49MS.html) · [Solver options](docs/PERFORMANCE_OPTIONS_3D.md)

Run the [standalone Cartesian pressure-pulse example](examples/three_dimensional/benchmark_cartesian_pulse.py) for a small checkpoint/restart test. The [coupled rotor benchmark guide](examples/three_dimensional/ROTOR_CARTESIAN.md) lists the external mesh and marker inputs needed to run the full 11 + 9 case.

## Documentation

- [TUTORIAL.md](TUTORIAL.md) - 2-D components and API; [architecture_diagram.md](architecture_diagram.md).
- [docs/PYCARTCAAS_USER_GUIDE.html](docs/PYCARTCAAS_USER_GUIDE.html) - 3-D user guide (English / Chinese);
  [docs/THREE_DIMENSIONAL.md](docs/THREE_DIMENSIONAL.md) (Chinese), [docs/NONLINEAR_PML_3D.md](docs/NONLINEAR_PML_3D.md),
  [docs/STRETCHED_MESH_3D.md](docs/STRETCHED_MESH_3D.md).
- [docs/REPRODUCE_ROTOR12.md](docs/REPRODUCE_ROTOR12.md) - running the rotor12 Re = 5000
  stretched-mesh case on 8 GPUs and rebuilding its visualization report.
- [docs/PERFORMANCE_OPTIONS_3D.md](docs/PERFORMANCE_OPTIONS_3D.md) - memory schedules and opt-in
  performance options of the distributed 3-D solver.

## Not included

- Simulation products (`output/`: checkpoints, frames, figures, HTML reports); paths under `output/`
  in the documents refer to locally generated run products.
- Thesis text, thesis reference values and digitised thesis figures, and third-party papers.

## License

The solver code uses the [Apache License 2.0](LICENSE). The derived 11 + 9 rotor geometry uses CC BY 4.0. [Geometry source, attribution and modifications](examples/three_dimensional/geometry/cror_open_rotor/README.md)
