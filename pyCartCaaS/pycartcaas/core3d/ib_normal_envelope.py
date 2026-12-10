"""Reuse a bounded sparse marker graph while the current normal stencil fits its envelope."""
import numpy as np

from .ib_rigid_pattern import current_pattern


class NormalGraphEnvelope:
    def __init__(self, margin):
        if not np.isfinite(margin) or not 0.<margin<=1.:
            raise ValueError("Normal graph padding must be in (0, 1] fine cells")
        self.margin=margin
        self.box=self.graph=self.material=None
        self.builds=self.reuses=self.fallbacks=0

    @staticmethod
    def contains(cp, outer, actual):
        return bool(cp.all((outer[:,::2]<=actual[:,::2]) & (outer[:,1::2]>=actual[:,1::2])))

    def select(self,cp,material,points,axes,spacing,actual):
        n=len(points)
        if self.material is material and self.contains(cp,self.box,actual):
            self.reuses+=1
            return self.graph,True
        from .wall_route_envelope import _kernels
        find,_,_=_kernels(cp.cuda.Device().id)
        sizes=tuple(map(len,axes))
        limits=cp.asarray([v for size in sizes for v in (size,-1)],dtype=cp.int32)
        box=cp.empty((n,6),cp.int32)
        find(((n+255)//256,),(256,),(np.int32(n),cp.ascontiguousarray(cp.asarray(points,dtype=cp.float64)),
             *(cp.asarray(a,dtype=cp.float64,order="C") for a in axes),*map(np.int32,sizes),
             *map(np.float64,spacing),np.float64(self.margin),box,limits))
        if not self.contains(cp,box,actual):
            self.fallbacks+=1
            return current_pattern(cp,material,{"count":n},actual),False
        self.graph=current_pattern(cp,material,{"count":n},box)
        self.box,self.material=box,material
        self.builds+=1
        return self.graph,True
