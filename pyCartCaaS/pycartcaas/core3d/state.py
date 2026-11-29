"""Five conservative fields, shared by the NumPy and PyTorch paths."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from ..backend import Backend, get_backend
from .config import CaseConfig3D


def conservative(rho, velocity, pressure, gamma=1.4, backend=None):
    backend=backend or get_backend("torch" if type(rho).__module__.startswith("torch") else "numpy")
    xp=backend.xp
    components=[rho]+[rho*velocity[i] for i in range(3)]
    components.append(pressure/(gamma-1)+0.5*rho*sum(velocity[i]**2 for i in range(3)))
    return xp.stack(components,axis=0) if not backend.is_torch else xp.stack(components,dim=0)


def primitive(q,gamma=1.4):
    rho=q[0]
    vel=q[1:4]/rho[None,...]
    pressure=(gamma-1)*(q[4]-0.5*(q[1:4]*vel).sum(axis=0))
    return rho,vel,pressure


@dataclass
class State3D:
    config: CaseConfig3D
    backend: Backend
    q: Any
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    time: float=0.0
    iteration: int=0
    # Direction, conservative component, z, y, x. Only active nonlinear-PML
    # solvers allocate this state; legacy and fully periodic cases keep None.
    pml_aux: Any=field(default=None,repr=False)

    @classmethod
    def initialize(cls,config):
        b=get_backend(config.backend,config.device)
        if getattr(config,"mesh",None) is not None:
            from .mesh import physical_axes
            axes=list(physical_axes(config))
        else:
            origin=config.origin or (-config.length_x/2,-config.length_y/2,-config.length_z/2)
            axes=[o+(np.arange(n)+.5)*h for o,n,h in zip(origin,(config.nx,config.ny,config.nz),config.spacing)]
        rho=b.full(config.shape,1.)
        vel=b.zeros((3,)+config.shape)
        for i,v in enumerate(config.velocity): vel[i]=v
        pressure=b.full(config.shape,1/config.gamma)
        return cls(config,b,conservative(rho,vel,pressure,config.gamma,b),*axes)

    @property
    def shape(self): return self.config.shape
    @property
    def rho(self): return self.q[0]
    @property
    def velocity(self): return self.q[1:4]/self.q[0][None,...]
    @property
    def p(self): return primitive(self.q,self.config.gamma)[2]
    @property
    def u(self): return self.velocity[0]
    @property
    def v(self): return self.velocity[1]
    @property
    def w(self): return self.velocity[2]

