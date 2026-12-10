# Counter-rotating open rotor (CROR), 11 x 9 blades: camber surfaces

`front_row.json` and `rear_row.json` are the mean camber (mid) surfaces of the two blade rows of a
public counter-rotating open rotor, stored as camber tables (`"type": "camber_row"`). The solver
meshes them at the case's surface edge (`pycartcaas.geometry3d.camber.camber_row_surface`), so the
same files serve every grid resolution.

## Source and licence

The rows are derived from `CROR.stl` of the dataset

> Suffa, P., Kemmler, S., Koestler, H., Ruede, U. (2025). *Large-Scale Simulations of Fully Resolved
> Complex Moving Geometries with Partially Saturated Cells* [dataset]. Zenodo.
> https://doi.org/10.5281/zenodo.15189973

published under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). The
accompanying article is Phys. Fluids 37 (2025), doi:10.1063/5.0268021 (preprint arXiv:2502.20049).
Neither the dataset nor the article states where the rotor design comes from, so the geometry is
used here as a representative CROR without associated test data. Changes made: the mean camber
surface of one blade per row was extracted and the row rebuilt by rotation; hub, spinner and
nacelle were omitted. When using these files, cite the dataset above.

## Geometry (source frame: metres, rotation axis +x)

| row | STL solid | blades | root - tip radius | chord | max t/c |
|---|---|---:|---|---|---|
| front (upstream) | `rotor` | 11 | 0.106 - 0.309 m | 0.022 - 0.065 m | 0.115 (root) |
| rear (downstream) | `stator` | 9 | 0.103 - 0.278 m | 0.025 - 0.074 m | 0.104 (root) |

Despite its name, the `stator` solid is the second, counter-rotating row. The blade stagger fixes
the senses: with the flow along +x the front row turns with +omega about +x and the rear row with
-omega. The rear row is clipped to about 90 % of the front-row diameter. The stations stop at
0.99 x the tip radius; the last centimetre of the rounded tip is not represented.

## Rebuilding

```bash
python examples/three_dimensional/geometry/cror_open_rotor/build_camber_rows.py --download
```

downloads `CROR.stl` (300 MB) to `output/three_dimensional/geometry/cror_zenodo/` if needed,
verifies its MD5 checksum, checks that the blades of each row are congruent and equally spaced,
and rewrites both JSON files. Method: each blade is cut by cylinders `r = const` about the axis,
every cut is chained into one closed section in the developed `(axial, r*theta)` plane, the
leading/trailing edges are the two farthest section points, and the camber line is the mean of
the two sides at equal chord fractions (`pycartcaas.geometry3d.camber.extract_camber_table`).
Each station also records its chord, maximum thickness and camber ratios and its stagger angle.

## Hub, spinner and nacelle (stored for later studies, not used by the current cases)

The current cases simulate the two blade rows only. The complete geometry is kept locally so a
hub/nacelle study can start from it:

* `output/three_dimensional/geometry/cror_zenodo/CROR.stl` - the published STL (MD5 checked);
  `.../cror_zenodo/record/` - the rest of the Zenodo record, unchanged and checksum-verified: the
  authors' waLBerla case scripts `CROR_scaling.py`, `CROR_scaling_GPU.py`, the movie `CROR.mp4`,
  their output tables and the waLBerla source snapshot `walberla-master(1).zip`.
* `output/three_dimensional/geometry/cror_zenodo/parts/*.stl` - every named solid as its own binary
  STL (metres, axis +x), written by `export_hub_parts.py`.
* `hub_parts.json` (this folder) - per solid: triangle and vertex counts, open edges, connected
  pieces with their axial/radial extent, the radius profile `r(x)` of every hub/nacelle piece and
  the rigid motion it would follow.

| solid | pieces (x in m, radius in m) | closed | would move with |
|---|---|---|---|
| `engine` | spinner x -0.762 to -0.169, r 0 to 0.118; hub piece between the rows x -0.103 to -0.034, r 0.104-0.106; aft nacelle x 0.039 to 0.670, r 0.103 to 0.136; flat cap at x = 17.01 | no (pieces meet the rings and the tail) | spinner: front row; middle piece and nacelle: stationary (or a row, by choice) |
| `base_rotor` | hub ring under the front blades, x -0.169 to -0.103, r 0.106-0.109 | no (blade-root openings) | front row (+omega) |
| `base_stator` | hub ring under the rear blades, x -0.034 to 0.040, r 0.103-0.104 | no | rear row (-omega) |
| `engine_rear` | tail from x 0.670 (r 0.136), widening to r 0.214, cylinder to x 17.01 | no | stationary |

All hub and nacelle pieces are surfaces of revolution: the azimuthal spread of the outer radius is
1-5 micrometres on the rings, the middle piece and the nacelle; the 2-3 mm reported for the
spinner and the widening tail is the radius change within one axial bin. In the case frame
(scale 3.2415, x -> z, shift 0.2156) the spinner tip lies at z = -2.25, outside the current
uniform block (z from -1.6), and the tail reaches z = 55. A hub study therefore needs a longer
uniform block upstream, a truncated and closed (or tapered) tail inside the block, small gaps between
rotating and stationary pieces, and the blades merged with their rotating ring into one body. The
nacelle adds a large closed surface (on the h = 1/128 grid roughly 10^5 markers more than the
blades), so the root influence solve grows accordingly. The camber tables already start just
outside the hub rings (first station r = 0.110 m over the front ring r <= 0.109 m; 0.107 m over the
rear ring r <= 0.104 m), so they can be reused.

## Use in a case

The case files in `examples/three_dimensional/configs/cror_11x9/` (written by
`make_cror_cases.py`) place both rows with the same transform: scale so the front-row tip radius
is 1, rotate the source x axis onto +z, and shift the middle between the rows to z = 0. See
`docs/MULTI_BODY_3D.md` for the `bodies` case format.
