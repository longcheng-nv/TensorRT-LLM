"""Cartesian ownership boundaries selected independently of the physical grid."""

from dataclasses import dataclass, field
import os
from numbers import Integral

from .brick_halo import BrickLayout


@dataclass(frozen=True)
class ExplicitBrickLayout(BrickLayout):
    """The regular rank topology with user-selected exclusive cut indices."""

    cuts_xyz: tuple = field(kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        try:
            axes = tuple(tuple(axis) for axis in self.cuts_xyz)
        except TypeError as exc:
            raise ValueError(
                "Expected three sequences of Cartesian cut indices"
            ) from exc
        if len(axes) != 3:
            raise ValueError("Expected three sequences of Cartesian cut indices")
        for axis, n, p in zip(axes, self.shape_xyz, self.partitions):
            if len(axis) != p + 1 or any(
                isinstance(i, bool) or not isinstance(i, Integral) for i in axis
            ):
                raise ValueError(
                    "Each axis needs one integer boundary more than its number of partitions"
                )
            if axis[0] != 0 or axis[-1] != n:
                raise ValueError("Cartesian cuts must span the complete physical axis")
            if p > 1 and any(int(b) - int(a) < 6 for a, b in zip(axis, axis[1:])):
                raise ValueError(
                    "Every split Cartesian block must own at least six cells"
                )
        object.__setattr__(
            self, "cuts_xyz", tuple(tuple(int(i) for i in axis) for axis in axes)
        )

        if type(self) is ExplicitBrickLayout and os.getenv("PCC_BRICK_GEOMETRY_CACHE") == "1":
            self._prepare_geometry()

    def cuts(self, j):
        return self.cuts_xyz[j]
