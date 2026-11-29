# Thesis-configuration benchmark drivers (2-D)

Drivers that run the 2-D free-space benchmark cases of the author's PhD thesis (chapter 3) with the
`core2d` solver in the thesis configuration (CFL 0.8, Peskin kernel, dx/ds 0.95, J*Q filter every
step, analytic quartic stretched mesh, no interior damping):

- `run_thesis_cylinder.py` - stationary / oscillating cylinder, oscillating square, body-force models;
- `postprocess_thesis_cylinder.py` - window statistics of one run (forces, Strouhal number, far-field
  pressure, wall-condition error, interior Mach number);
- `run_adcf_plate.py` - inviscid flat plate with and without the adaptive discontinuity-capturing filter;
- `shapes.py` - Lagrangian shape files for the drivers.

Thesis text and thesis reference data are not part of this repository.
