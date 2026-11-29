"""pyCartCaaS: high-order finite-difference CFD / computational aeroacoustics solver.

The strict 2D solver lives in ``core2d`` (``CaseConfig2D``, ``Solver2D``) and the
3D solver in ``core3d`` (``CaseConfig3D``, ``Solver3D``). The top-level modules are
small, validated reference pieces for the mesh layout, DRP stencils, LDDRK
stepping, halo exchange, baseline cases and the minimal Euler solver
``CartCaaSSolver``.
"""

from .backend import Backend, get_backend
from .baseline import BaselineConfig, run_baseline
from .config import CaseConfig, GridConfig, PhysicsConfig, RuntimeConfig
from .core2d import CaseConfig2D, Solver2D
from .core3d import CaseConfig3D, Solver3D
from .lddrk import lddrk_step
from .mesh import FieldLayout, uniform_mesh_with_pml
from .solver import CartCaaSSolver
from .state import FlowState
from .stencil import drp7

__all__ = [
    "Backend",
    "BaselineConfig",
    "CartCaaSSolver",
    "CaseConfig",
    "FieldLayout",
    "FlowState",
    "CaseConfig2D",
    "Solver2D",
    "CaseConfig3D",
    "Solver3D",
    "GridConfig",
    "PhysicsConfig",
    "RuntimeConfig",
    "drp7",
    "get_backend",
    "lddrk_step",
    "run_baseline",
    "uniform_mesh_with_pml",
]
