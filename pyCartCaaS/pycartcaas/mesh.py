"""Mesh and field layout utilities of the reference (MVP) solver path."""

from __future__ import annotations

from dataclasses import dataclass

from .backend import Backend, get_backend


@dataclass(frozen=True)
class FieldLayout:
    """Structured-grid field shape including ghost cells.

    Each axis holds ``n`` interior cells and ``na`` ghost cells on either side
    (logical 1-based indices ``-(na-1) .. n+na``); the data are stored in
    zero-based arrays with explicit interior slices.
    """

    nx: int
    ny: int
    nz: int
    na: int = 4

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nz + 2 * self.na, self.ny + 2 * self.na, self.nx + 2 * self.na)

    @property
    def interior(self) -> tuple[slice, slice, slice]:
        return (
            slice(self.na, self.na + self.nz),
            slice(self.na, self.na + self.ny),
            slice(self.na, self.na + self.nx),
        )

    def axis_interior(self, axis: int) -> slice:
        size = (self.nz, self.ny, self.nx)[axis]
        return slice(self.na, self.na + size)


@dataclass(frozen=True)
class Mesh:
    x: object
    y: object
    z: object
    dx: float
    dy: float
    dz: float
    layout: FieldLayout


def uniform_mesh_with_pml(
    nx: int,
    ny: int,
    nz: int = 1,
    *,
    length: tuple[float, float, float] = (1.0, 1.0, 1.0),
    na: int = 4,
    npml: int = 20,
    backend: Backend | None = None,
) -> Mesh:
    """Build a uniform mesh with extra coordinate support for ghost/PML cells.

    This is the baseline uniform mesh of the reference path, without stretching
    or smoothing (the stretched meshes live in :mod:`pycartcaas.core2d.mesh`).
    """

    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError("mesh dimensions must be positive")
    if na < 3:
        raise ValueError("DRP7 needs at least three ghost/support points")
    if npml < 0:
        raise ValueError("npml must be non-negative")

    backend = backend or get_backend()
    lx, ly, lz = length
    dx = lx / nx
    dy = ly / ny
    dz = lz / max(nz, 1)
    support = max(na, npml)

    x = backend.asarray([(i - support + 0.5) * dx for i in range(nx + 2 * support)])
    y = backend.asarray([(j - support + 0.5) * dy for j in range(ny + 2 * support)])
    z = backend.asarray([(k - support + 0.5) * dz for k in range(nz + 2 * support)])

    return Mesh(x=x, y=y, z=z, dx=dx, dy=dy, dz=dz, layout=FieldLayout(nx, ny, nz, na))
