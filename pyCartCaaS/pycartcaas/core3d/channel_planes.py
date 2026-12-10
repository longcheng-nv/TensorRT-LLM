"""Slip-wall extension of Cartesian flux and filter stencils at two cell faces.

The immersed wall model supplies tangential stress. The normal Euler flux uses
odd extensions for mass, tangential momentum and energy, and an even extension
for normal momentum (including pressure). Only stencils crossing a wall change.
"""
from __future__ import annotations

import numpy as np


def reflected_neighbors(n, lower, upper, offset):
    i = np.arange(n)
    inside = (i >= lower) & (i < upper)
    origin = np.where(inside, lower, upper)
    length = np.where(inside, upper-lower, n-upper+lower)
    p = ((i-origin) % n + offset) % (2*length)
    return (origin + np.minimum(p, 2*length-1-p)) % n


def crossing_stencils(n, lower, upper, spacing, coefficients, normal_component):
    if not (0 <= lower < upper <= n and min(upper-lower,n-upper+lower) >= 2*len(coefficients)):
        raise ValueError("Channel and exterior need at least one full stencil between wall faces")
    offsets=np.arange(-len(coefficients),len(coefficients))
    rows=np.unique(np.r_[(lower+offsets)%n,(upper+offsets)%n])
    matrices=np.zeros((5,len(rows),len(rows)))
    for distance, weight in enumerate(coefficients,1):
        for offset, coefficient in ((distance,-weight/spacing),(-distance,weight/spacing)):
            real=(rows+offset) % n
            ghost=reflected_neighbors(n,lower,upper,offset)[rows]
            changed=np.flatnonzero(real!=ghost)
            for eq in range(5):
                parity=1 if eq==normal_component else -1
                matrices[eq,changed,np.searchsorted(rows,ghost[changed])]+=coefficient*parity
                matrices[eq,changed,np.searchsorted(rows,real[changed])]-=coefficient
    return rows,rows.copy(),matrices


class ChannelPlaneClosure:
    def __init__(self, config, axes, direction, lower_face, upper_face):
        from .numerics import DRP
        self.direction=("x","y","z").index(direction)
        self.axis=-1-self.direction
        centers=np.asarray(axes[self.direction],float)
        spacing=np.diff(centers)
        faces=(centers[:-1]+centers[1:])*.5
        lower=int(np.argmin(abs(faces-lower_face)))+1
        upper=int(np.argmin(abs(faces-upper_face)))+1
        h=spacing[lower-1]
        if not (np.isclose(faces[lower-1],lower_face,rtol=0,atol=1e-9*h)
                and np.isclose(faces[upper-1],upper_face,rtol=0,atol=1e-9*h)):
            raise ValueError("The two channel walls must lie at interior Cartesian cell faces")
        for k in (lower,upper):
            if k<3 or k+3>len(centers) or not np.allclose(spacing[k-3:k+2],h,rtol=1e-9,atol=1e-13*h):
                raise ValueError("Each channel wall needs a locally uniform six-point stencil")
        self.n=len(centers)
        self.lower,self.upper=lower,upper
        self.normal=1+self.direction
        self.gamma=config.gamma
        self.sigma=config.filter_sigma
        self.rows,self.cols,self.weights=crossing_stencils(self.n,lower,upper,h,DRP,self.normal)
        self.neighbors=tuple(reflected_neighbors(self.n,lower,upper,j) for j in (-3,-2,-1,1,2,3))
        self.periodic=tuple(k in config.periodic_axes for k in ("x","y","z"))
        if not self.periodic[self.direction]:
            raise ValueError("The channel closure expects periodic padding beyond the two walls")
        self.backend=config.backend
        if self.backend=="torch":
            import torch
            def index(x):
                return torch.as_tensor(x,dtype=torch.long,device=config.device)
            self.rows,self.cols=index(self.rows),index(self.cols)
            self.weights=torch.as_tensor(self.weights,dtype=torch.float64,device=config.device)
            self.neighbors=tuple(index(v) for v in self.neighbors)
        self.compute_correction=self._correction
        self.filter_pass=self._filter_normal
        if self.backend=="torch" and config.compile_rhs:
            import torch
            self.compute_correction=torch.compile(self._correction,fullgraph=True)
            self.filter_pass=torch.compile(self._filter_normal,fullgraph=True)

    def _take(self, q, indices):
        return q.index_select(self.axis,indices) if self.backend=="torch" else np.take(q,indices,axis=self.axis)

    def _correction(self, q):
        s=self._take(q,self.cols)
        rho,mx,my,mz,energy=s
        vel=s[self.normal]/rho
        p=(self.gamma-1)*(energy-.5*(mx*mx+my*my+mz*mz)/rho)
        flux=[s[self.normal],mx*vel,my*vel,mz*vel,(energy+p)*vel]
        flux[self.normal]=flux[self.normal]+p
        if self.backend=="torch":
            import torch
            values=torch.stack(flux).movedim(self.axis,-1)
            return torch.einsum("c...j,ckj->c...k",values,self.weights.to(dtype=values.dtype)).movedim(-1,self.axis)
        values=np.moveaxis(np.stack(flux),self.axis,-1)
        return np.moveaxis(np.einsum("c...j,ckj->c...k",values,self.weights),-1,self.axis)

    def apply_rhs(self, q, dq):
        correction=self.compute_correction(q)
        if self.backend=="torch":
            dq.index_copy_(self.axis,self.rows,self._take(dq,self.rows)+correction)
        else:
            index=[slice(None)]*dq.ndim
            index[self.axis]=self.rows
            dq[tuple(index)]+=correction
        return correction

    def _filter_normal(self,q):
        m3,m2,m1,p1,p2,p3=(self._take(q,j) for j in self.neighbors)
        return q-self.sigma*((20*q-15*(m1+p1)+6*(m2+p2)-(m3+p3))/64)

    def make_filter(self, compiled):
        from .numerics_gpu import filter_axis
        if not self.sigma:
            return lambda q:q
        passes=[]
        for j in range(3):
            if j==self.direction:
                passes.append(self.filter_pass)
            else:
                def one_axis(q,axis=-1-j,periodic=self.periodic[j]):
                    return filter_axis(q,self.sigma,axis,periodic)
                if self.backend=="torch" and compiled:
                    import torch
                    one_axis=torch.compile(one_axis,fullgraph=True)
                passes.append(one_axis)
        def apply(q):
            for operator in passes:
                q=operator(q)
            return q
        return apply
