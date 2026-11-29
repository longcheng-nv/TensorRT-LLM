"""Lagrangian shape files for the thesis chapter-3 benchmarks.

Thin, stable front end over the generators and the writer that live in the
library (``pycartcaas.core2d.ib``: ``square_points``, ``flat_plate_points``,
``cylinder_points``, ``lagrangian_count``, ``write_shapes_file``), so that the
tests depend only on the package while benchmark scripts keep these names.

Writers produce the shape-file layout read by
``pycartcaas.core2d.ib.read_shapes_file``:

    n_bodies
    points_per_body(1) points_per_body(2) ...
    x y z            (one row per Lagrangian point, bodies concatenated)

All shapes are centred at the origin; ``CaseConfig2D.centre`` / ``aoa_degrees``
place and rotate them (``models_2d``). Closed shapes are listed
counter-clockwise so the ``(edge_y, -edge_x)`` normal convention of
``surface_geometry`` points outward (the built-in cylinder uses the same
orientation). Open shapes (flat plates) need ``CaseConfig2D(shape_closed=False)``.

Thesis convention (3.4): Lagrangian spacing ``ds = dx / 0.95`` in every DNC
case (``dx/ds = 0.95``; 0.8 / 1.0 / 1.2 in Fig. 39), see ``lagrangian_count``.

Usage from a script that prepends the project root to ``sys.path``::

    from examples.thesis_ch3.shapes import write_square_shape
    write_square_shape("square.dat", side=1.0, n_per_side=45)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pycartcaas.core2d.ib import (  # noqa: F401  (re-exported names)
    cylinder_points,
    flat_plate_points,
    lagrangian_count,
    square_points,
    write_shapes_file,
)

__all__ = [
    "cylinder_points",
    "flat_plate_points",
    "lagrangian_count",
    "square_points",
    "write_shapes_file",
    "write_square_shape",
    "write_flat_plate_shape",
    "write_cylinder_shape",
    "write_multi_body_shape",
]


def write_square_shape(path: str | Path, side: float = 1.0, n_per_side: int = 40) -> Path:
    """Closed CCW square (thesis case D3: side 1, oscillating square cylinder)."""

    return write_shapes_file(path, [square_points(side, n_per_side)])


def write_flat_plate_shape(path: str | Path, chord: float = 1.0, n_points: int = 200) -> Path:
    """Open zero-thickness plate (thesis Fig. 31 ADCF demo, cascade plates)."""

    return write_shapes_file(path, [flat_plate_points(chord, n_points)])


def write_cylinder_shape(path: str | Path, radius: float = 0.5, n: int = 180) -> Path:
    return write_shapes_file(path, [cylinder_points(radius, n)])


def write_multi_body_shape(path: str | Path, bodies: list[np.ndarray]) -> Path:
    """Several bodies (e.g. a cascade of plates) in one file."""

    return write_shapes_file(path, [np.asarray(b, dtype=float) for b in bodies])
