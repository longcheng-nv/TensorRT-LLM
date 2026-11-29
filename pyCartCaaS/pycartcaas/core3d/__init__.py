"""3D compressible direct-noise reference solver; independent of strict Core2D."""
from .config import CaseConfig3D
from .state import State3D, conservative, primitive
from .solver import Solver3D

__all__=["CaseConfig3D","State3D","Solver3D","conservative","primitive"]


def __getattr__(name):
    # Keep Torch optional for the existing NumPy-only solver imports.
    if name in ('DistributedSolver3D','DistributedState3D','SlabLayout'):
        from . import distributed
        return getattr(distributed,name)
    raise AttributeError(name)


__all__ += ['DistributedSolver3D','DistributedState3D','SlabLayout']
