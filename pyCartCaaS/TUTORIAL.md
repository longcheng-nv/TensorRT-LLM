# pyCartCaaS Tutorial

This tutorial introduces the 2D `pyCartCaaS` solver layout, the main numerical
components, the algorithm flow, and the runnable test cases. The 3D solver
(`pycartcaas/core3d/`) is described in
[`docs/THREE_DIMENSIONAL.md`](docs/THREE_DIMENSIONAL.md).

`pyCartCaaS` has two 2D solver paths:

- **Strict Core2D path**: the recommended path for physics experiments. It
  implements the single-rank 2D algorithm with explicit `Q/F/G` fluxes, PML
  auxiliary variables, LDDRK marching, high-order filtering, and
  immersed-boundary forcing.
- **MVP/reference path**: smaller validation utilities used to test DRP,
  LDDRK, backend abstraction, halo exchange, and simple scalar/Euler examples.

## Directory Layout

```text
pyCartCaaS/
  README.md
  TUTORIAL.md
  pycartcaas/
    backend.py
    stencil.py
    lddrk.py
    halo.py
    io.py
    baseline.py
    config.py
    state.py
    operators.py
    euler.py
    solver.py
    ibm.py
    core2d/
      config.py
      state.py
      mesh.py
      fluxes.py
      pml.py
      lddrk.py
      filter.py
      dc_filter.py
      viscous.py
      ib.py
      body_moving.py
      stage_kernels.py
      viscous_kernels.py
      cuda_graph.py
      solver.py
    core3d/
  examples/
    run_acoustic_scattering_cpu.py
    run_core2d_strict_scattering.py
    thesis_ch3/
  tests/
```

The `pycartcaas/core2d/` package is deliberately separate from the MVP
solver so that simplified experiments cannot be confused with the full strict
algorithm. A strict case is configured directly with `CaseConfig2D` keyword
arguments (see the API examples at the end of this tutorial).

## Core Numerical Pieces

### DRP Spatial Differentiation

`pycartcaas/stencil.py` implements the seven-point dispersion-relation-preserving
(DRP7) derivative: the optimized central stencil in the interior and the
optimized one-sided stencils near the boundaries.

This derivative is shared by both the MVP examples and the strict `core2d`
path.

### LDDRK Time Marching

`pycartcaas/lddrk.py` stores the 5-stage and 6-stage low-storage LDDRK
coefficients.

The generic MVP form advances a dictionary of fields:

```python
state = lddrk_step(state, rhs, dt, stages=5)
```

The strict Core2D path uses `pycartcaas/core2d/lddrk.py`. By default it
alternates the two schemes from step to step (6 stages on odd steps, 5 on even
steps, `lddrk_alternate=True`); `lddrk_alternate=False` keeps `lddrk_stages`
fixed. Each stage of `lddrk_step_2d()`:

1. Scales the residual buffers `K` and `KAu`.
2. Accumulates the x-direction `F` derivatives into `K` and `KAu1*`.
3. Accumulates the y-direction `G` derivatives into `K` and `KAu2*`.
4. Subtracts the source terms `S` and `SAu` and updates `Q` and `Au`.
5. On every stage but the last: applies the in-stage immersed-boundary forcing
   (`coupled_flag=1`) and filter (`coupled_filter_enabled=True`) when enabled,
   rebuilds the fluxes with `update_fluxes()`, re-evaluates the PML source terms
   with `evaluate_stage_sources()`, and adds the viscous fluxes
   (`viscosity_stress_term()`, N-S only).

### Mesh And Metrics

`pycartcaas/core2d/mesh.py` builds the single-rank 2D mesh:

- `get_mesh_size_2d()` computes the segment layout (`start_end`, `cut_points`)
  and the computational spacing `delta_xyz` of the segmented mesh.
- `mesh_axis_2d()` builds the segmented x/y stretching and the PML extension.
- `transform_coordinate_2d()` computes the metrics `jacobian`, `xi_x`, and
  `eta_y` from DRP7 derivatives of the node coordinates.
- Mesh smoothing basis flags 1/2/3/4 are available for 2D x/y axes through
  `mesh_smoothing_enabled=True` and `mesh_smoothing_basis_flag`.

The default case uses a uniform Cartesian mesh. Set
`CaseConfig2D(mesh_mode="stretched")` to build a segmented mesh from `q0`,
`l_ref`, `uniform_grid_ratio`, and `solid_relative_position`. Add
`mesh_smoothing_enabled=True` to apply the smoothing basis. The Re=150, 200
and 1000 N-S example scripts build their meshes with
`build_block_stretched_axis` (uniform block, geometric stretching, PML frame)
and `block_stretched_mesh_2d`.

### Conservative Variables And Fluxes

`pycartcaas/core2d/fluxes.py` implements the 2D conservative variables and
inviscid fluxes:

- `update_conservative_variables()` builds `Q1..Q5` and fluxes from the
  primitive variables `u, v, w, p, rho`.
- `update_fluxes()` converts `Q` into `F/G` flux arrays.
- `update_primitive_variables()` reconstructs `u, v, w, p, rho` from `Q`.

`Mesh2D` stores the node coordinates `x`, `y` (also available as
`state.mesh_x`, `state.mesh_y`), the cell spacings, and the metrics `jacobian`,
`xi_x`, and `eta_y`. `Q/F/G` and the primitive reconstruction use these metric
fields on every mesh, uniform or stretched.

### PML Source Terms

`pycartcaas/core2d/pml.py` implements the PML:

- `absorbing_coefficients()`: polynomial profiles
  `sigma0 * (d/D)**pml_alpha` for `sigma_x` and `sigma_y` (defaults
  `sigma0=20`, `pml_alpha=4`).
- Split auxiliary variables `au11..au25` (`state.au`).
- `pml_source()`: source terms `S` of the five conservative equations
  (`state.s`) and `SAu` of the ten auxiliary equations (`state.sau`).
- The `pml_beta` correction against the inlet-reference fluxes on the x-faces.

At the PML outer boundary the LDDRK flux derivative uses the plain one-sided
DRP7 closures on the frozen outer rim of `na` cells. Measured reflection of the
default layers: -44 dB (corners) for `npml=24` at `dx=0.04`; size the PML by
`int sigma dx >= 9`.

### High-Order Filtering

`pycartcaas/core2d/filter.py` implements the high-order selective filter of the
conservative variables: optimized one-sided boundary stencils and a 7-, 9-
(default, `filter_stencil_flag=2`) or 11-point central stencil. The strict case
filters `Q1..Q5` in the x and y directions every `filter_interval` steps
(default 2), after `revise_conservative_variables()` has rebuilt `Q` from the
primitive variables. Setting `coupled_filter_enabled=True` also filters inside
LDDRK (stages 1..n-1, at the end-of-step time). `filter_metric_consistent=True`
(default) filters `Q/J` instead of the Jacobian-weighted `Q` so that stretched
meshes do not generate spurious sources at metric kinks. The damping is
`filter_sigma` until `filter_start_time` and then decays (ramp) or steps
(`filter_schedule="step"`) to `filter_sigma_floor`. Any `filter_sigma` in [0,1]
gives a stable filter (the filter is a contraction).

The thesis (chapter 3) filters the Jacobian-weighted `J*Q` after every step
with a constant sigma: `filter_metric_consistent=False`, `filter_interval=1`,
`filter_schedule="step"` with `filter_start_time` beyond the run. Its adaptive
discontinuity-capturing filter (`pycartcaas/core2d/dc_filter.py`) is switched
on with `dc_filter_flag=1` (`dc_sensor_flag` 0 = pressure detector,
`dc_stencil_flag=2` = the thesis 4-point stencil, `dc_threshold` 1e-5) and runs
right after each background-filter application; the demo is
`examples/thesis_ch3/run_adcf_plate.py`. The thesis analytic quartic stretched
mesh is built with `mesh.build_analytic_stretched_axis` (end slope
`k2_mode="revised"` by default, `"geometric"` for the thesis-text estimate) +
`mesh.analytic_mesh_2d` and injected through
`Solver2D.initialize(CaseConfig2D(..., delta_override=dx), mesh=mesh)` (see
`examples/thesis_ch3/run_thesis_cylinder.py`).

### Immersed Boundary Forcing

`pycartcaas/core2d/ib.py` implements the single-rank 2D immersed-boundary
chain:

- `distribution()` evaluates the discrete delta functions.
- `get_effect_matrix()` builds the local effect matrix `A`.
- `get_normal_du_dt()` (Euler) and `get_ns_du_dt()` (N-S) interpolate the
  Eulerian momentum to the Lagrangian points and form the right-hand side.
- `forcing_solver()` solves the force system and spreads the force back to the
  Eulerian grid.

`ib.py` also offers the opt-in windowed sparse operators
(`IBData.operator_mode="sparse"`, needed for moving bodies on fine meshes), the
thesis wall-boundary-condition error `wall_velocity_error(ib, state)`, per-point
step forces (`step_force_x/y`), open zero-thickness shapes
(`CaseConfig2D.shape_closed=False`), `lagrangian_count(perimeter, dx, 0.95)` and
the body-force models `CaseConfig2D.body_force_model="feedback" | "direct" |
"penalization"` (thesis 3.4.3; the IMM stays the default). The thesis-mode
benchmark drivers (`examples/thesis_ch3/`) show how they are combined.

The interpolation, the linear solve for the Lagrangian forces
(`numpy.linalg.solve`, or a cached LU factorization on the torch backend), and
the spreading are local matrix operations.

Geometry can come from the built-in circular cylinder or from a shape file. Set
`CaseConfig2D(shape_file="path/to/shapes.dat")` to read external body points
(`ib.read_shapes_file`; `ib.write_shapes_file` writes the same layout). The file
holds the number of bodies on the first line, the number of points of each body
on the second line, followed by one coordinate row per point. `ib.models_2d`
then applies the `aoa_degrees` rotation and the `centre` translation, builds
the normal vectors, and computes the surface-segment lengths `cell_s`.

2D body motion is available through `body_moving_flag`. `body_moving_flag=1`
applies a forced transverse oscillation of amplitude `aratio` and angular
frequency `2*pi*fratio*f0`, starting at `body_start_time`. `body_moving_flag=2`
applies the single-rank reduced two-degree-of-freedom free-oscillation update
(`ux_reduced`/`uy_reduced`, `cx_sigma`/`cy_sigma`, `m_ratio`) driven by the
force coefficients.

## Strict Core2D Algorithm Flow

The main strict driver is `pycartcaas/core2d/solver.py`.

```text
CaseConfig2D
  -> Solver2D.initialize(config[, mesh=...])
       State2D.allocate()
       initial source + update_conservative_variables()
       build_cylinder_ib()
  -> loop (Solver2D.step):
       body motion at the end-of-step time
       apply source
       update_conservative_variables()
       evaluate_stage_sources()
       viscosity_stress_term()
       lddrk_step_2d()
       update_primitive_variables()
       forcing_solver()
       post-step filter
       diagnostics/output
```

### Backends And GPU Execution

The strict path runs on NumPy (default) or PyTorch arrays:
`CaseConfig2D(backend="torch", device="cuda")` keeps the fields on the GPU. On
CUDA, `stage_kernel="auto"` (default) selects the fused DRP7+residual Triton
kernel (`"cute_dsl"` selects the CuTe DSL version, `"reference"` the stacked
array operations), and `use_cuda_graphs=True` captures whole steps as CUDA
graphs for stationary bodies.

### Strict Scattering Example

The strict output example is:

```bash
python pyCartCaaS/examples/run_core2d_strict_scattering.py
```

Add `--backend torch --device cuda --cuda-graphs` to run it on a GPU and
`--output DIR` to choose the output directory.

Default case:

- Dissertation section 4.4.1 initial-pulse cylinder scattering setup
- `Ma=0`, `CFL=0.5`, `A1=1e-5`, `A2=-25 ln 2`, source center `(4, 0)`
- Physical domain: `[-6, 6] x [-6, 6]`
- Grid spacing: `dx=0.01` in the uniform block `[-5, 5] x [-2, 2]`, stretched
  with `q0=1.001` outside it (`mesh_mode="stretched"`, smoothing basis 2), with
  cylinder boundary points estimated by `dx / ds = 1`
- PML thickness: `50` cells
- Immersed-boundary forcing inside every LDDRK sub-stage (`coupled_flag=1`;
  `--no-coupled` selects once-per-step forcing), metric-consistent filter, no
  interior solid damping (`solid_damping_flag=0`; `--damping` switches it on)
- Output directory: `pyCartCaaS/output/core2d_strict_scattering/`
- Exact-solution check: `python examples/compare_scattering_with_exact.py --plot`
  (uses `examples/exact_cylinder_scattering.py`; expected max probe errors at
  the probes A / B / C (r = 5, 90 / 135 / 180 deg): 0.75 / 0.33 / 0.97 % of the
  exact peak with the default settings, 0.75 / 0.32 / 0.88 % with `--damping`)

The GIF uses one fixed color range for all frames: the largest per-frame
99.8th percentile of `abs(p - p0)` over the saved frames, which improves
visibility of the wave peaks while keeping all frames comparable. The exact
range is written to `color_limits.txt`. The rendered domain includes the PML
region, a black rectangle marks the physical-zone/PML interface, and a black
circle marks the cylinder. The contour GIF suppresses near-zero contour lines so
the propagating wave fronts remain visually dominant.

Generated files:

```text
pressure_fields/pressure_step_*.npy
pressure_timeseries.npy
diagnostics.npy
probe_pressure_history.csv
probe_pressure_history.png
color_limits.txt
pressure_scattering.gif
pressure_scattering_contours.gif
```

The colorbar shows the same `+max / 0 / -max` labels in every frame.

## MVP And Reference Utilities

The MVP path is useful for lightweight checks and backend experiments:

- `pycartcaas/baseline.py`: scalar advection baseline.
- `pycartcaas/solver.py`: simple conservative Euler MVP.
- `pycartcaas/operators.py`: operator registry with NumPy/Torch defaults and
  placeholders for Triton/CuTe DSL kernels.
- `examples/run_acoustic_scattering_cpu.py`: a linear-acoustic visualization
  demo. It does not use the strict Core2D algorithm.

Example:

```bash
python - <<'PY'
import sys
sys.path.insert(0, "pyCartCaaS")

from pycartcaas import BaselineConfig, run_baseline

print(run_baseline(BaselineConfig(nx=64, steps=10)))
PY
```

## Running Tests

From the workspace root:

```bash
python -m unittest discover -s pyCartCaaS/tests
```

The 2D tests cover:

- DRP7 derivative accuracy on a sinusoid.
- LDDRK coefficient availability.
- Periodic halo fill.
- Conservative/primitive round trips.
- MVP solver smoke tests.
- Strict Core2D `distribution`, PML coefficients, PML source, solver smoke,
  output writing, checkpoint/restart, and the path without an immersed body.
- Numerical fingerprints of the strict path and backend parity
  (`tests/test_core2d_equivalence.py`), and the fused GPU kernels against the
  reference operators (`tests/test_stage_kernels.py`,
  `tests/test_operator_golden.py`).
- The thesis chapter-3 features: analytic mesh, adaptive
  discontinuity-capturing filter, IB operators, and body-force models.

## Minimal Python API Examples

### Strict Core2D Solver

```python
import sys
sys.path.insert(0, "pyCartCaaS")

from pycartcaas.core2d import CaseConfig2D, Solver2D

config = CaseConfig2D(total_steps=100, save_every=10)
solver = Solver2D.initialize(config)
diagnostics = solver.run()
print(diagnostics)
```

### MVP Euler Solver

```python
import sys
sys.path.insert(0, "pyCartCaaS")

from pycartcaas import CartCaaSSolver, CaseConfig, GridConfig, RuntimeConfig

config = CaseConfig(
    grid=GridConfig(nx=48, ny=1, nz=1, periodic_axes=("x",)),
    runtime=RuntimeConfig(backend="numpy", kernel_backend="numpy", steps=3),
)
solver = CartCaaSSolver.initialize(config)
print(solver.run())
```

## Scope Of The 2D Strict Path

Implemented:

- Single-rank 2D strict path on NumPy (default) or PyTorch (CPU or CUDA)
  arrays.
- DRP7, alternating 5/6-stage LDDRK, 2D `Q/F/G`, PML auxiliary source terms,
  high-order and adaptive discontinuity-capturing filters.
- Euler and viscous Navier-Stokes branches (`ns_flag`).
- 2D immersed-boundary forcing (influence-matrix method and the alternative
  body-force models), forced oscillation and the reduced two-degree-of-freedom
  free-oscillation model.
- Uniform, segmented stretched, and analytic stretched meshes.
- Fused Triton / CuTe DSL kernels and CUDA-graph step capture on CUDA.
- Checkpoint/restart (`Solver2D.save_state` / `Solver2D.load_state`),
  pressure-field output, and GIF visualization.

Not implemented in the 2D path:

- MPI domain decomposition.
- Periodic y boundaries (`bc_flag=1`).
- The Neumann wall-temperature condition (`wall_temp_bc_flag=1` with
  `ib_heat_flag=1`).

The strict path is the right place to extend numerical fidelity. The MVP path is
the right place to prototype backend abstractions and small numerical kernels.
