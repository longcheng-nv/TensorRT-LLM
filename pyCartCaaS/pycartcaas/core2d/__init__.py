"""Strict single-rank 2D solver path (entry points ``CaseConfig2D`` and ``Solver2D``).

Explicit conservative variables, fluxes and PML auxiliary fields, LDDRK time
marching, high-order filtering and immersed-boundary forcing on Cartesian
(optionally stretched) meshes.
"""

from .config import CaseConfig2D
from .ib import IBData, distribution
from .mesh import Mesh2D
from .solver import Solver2D
from .state import State2D

__all__ = [
    "CaseConfig2D",
    "Solver2D",
    "State2D",
    "Mesh2D",
    "IBData",
    "distribution",
]
