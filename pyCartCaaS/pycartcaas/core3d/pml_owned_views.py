"""Flat, field-pitched views of the rank PML intersecting one owned Cartesian tile."""
from dataclasses import dataclass

import torch

from .pml_compact import CompactPMLAux


@dataclass(frozen=True)
class OwnedBox:
    lo: int
    hi: int
    offset: int
    span: int
    pitches: tuple


@dataclass(frozen=True)
class OwnedPMLPlan:
    rows: tuple
    boxes: tuple
    rank_shape: tuple
    words: int
    owned_words: int

    @classmethod
    def build(cls, rank, tile, pairs, xy):
        """Prove that each row covers exactly the required owned stencil-free intersections."""
        xl,xh,yl,yh = xy
        _,nz,ny,nx = tile.owned_shape
        if not (0 <= xl < xh <= nx and 0 <= yl < yh <= ny):
            return None
        owned = ((xl,xh),(yl,yh),(0,nz))
        rows = []
        owned_words = 0
        for d, tile_boxes in enumerate(tile.boxes):
            row = []
            for local_box in tile_boxes:
                lo = max(local_box.lo, owned[d][0])
                hi = min(local_box.hi, owned[d][1])
                matches = [(box,source,local) for box,source,pbox,local in pairs if pbox == local_box]
                if lo >= hi:
                    if matches:
                        return None
                    continue
                if len(matches) != 1:
                    return None
                box, source, local = matches[0]
                if box not in rank.boxes[d] or source[0] != slice(None) or local[0] != slice(None):
                    return None
                local_xyz = tuple(reversed(local[1:]))
                for axis, part in enumerate(local_xyz):
                    origin = local_box.lo if axis == d else 0
                    expected = (lo,hi) if axis == d else owned[axis]
                    if part.step not in (None,1) or (origin+part.start, origin+part.stop) != expected:
                        return None
                dims = tuple(s.stop-s.start for s in source[1:])
                if dims != tuple(s.stop-s.start for s in local[1:]):
                    return None
                _, sz, sy, sx = box.shape
                pf,pz,py = sz*sy*sx,sy*sx,sx
                z,y,x = (s.start for s in source[1:])
                if any(v<0 or v+n>m for v,n,m in zip((z,y,x),dims,(sz,sy,sx))):
                    return None
                offset = box.offset + z*pz + y*py + x
                span = 4*pf + (dims[0]-1)*pz + (dims[1]-1)*py + dims[2]
                if span < 1 or span >= 2**31 or max(pf,pz,py) >= 2**31 or offset+span > rank.data.numel():
                    return None
                owned_words += 5 * dims[0] * dims[1] * dims[2]
                row.append(OwnedBox(lo,hi,offset,span,(pf,pz,py)))
            if len(row)>2:
                return None
            rows.append(tuple(row))
        return cls(tuple(rows),rank.boxes,rank.owned_shape,rank.data.numel(),owned_words)

    def bind(self, current, rollback, target, k, q, out, *protected):
        """Current and its writable/rollback partner must reproduce the rank layout exactly."""
        other = target if k == 1 else rollback
        if k not in (1,2,3) or (k != 1 and target is not current):
            return None
        for state in (current,other):
            if (type(state) is not CompactPMLAux or state.boxes != self.boxes or state.owned_shape != self.rank_shape
                    or state.data.shape != (self.words,) or state.data.dtype not in (torch.float64,torch.float32)
                    or state.data.dtype != current.data.dtype
                    or state.data.device != q.device or not state.data.is_contiguous()):
                return None
        from .energy_triton import _overlap
        if (_overlap(current.data,other.data) or any(_overlap(a.data,b) for a in (current,other) for b in (q,out,*protected) if b is not None)):
            return None
        rows = []
        for row in self.rows:
            def views(state):
                return tuple((box.lo, box.hi, state.data.narrow(0,box.offset,box.span)) for box in row)
            rows.append((views(current), views(other), tuple(box.pitches for box in row)))
        return tuple(rows)

def checked_boxes(row, pitches, d, xy, nz, ny, nx, q):
    """Check every address the directional epilogue can form before launch."""
    xl,xh,yl,yh = xy if xy is not None else (0,nx,0,ny)
    full = ((xl,xh),(yl,yh),(0,nz))
    start, stop = full[d]
    if not isinstance(row,(tuple,list)) or not 1 <= len(row) == len(pitches) <= 2:
        raise ValueError('A strided PML direction needs one or two boxes and their pitches')
    for (lo,hi,tensor), (pf,pz,py) in zip(row,pitches):
        if type(lo) is not int or type(hi) is not int or not start <= lo < hi <= stop:
            raise ValueError('Strided PML intervals must lie inside the owned directional extent')
        start = hi
        dims = [xh-xl,yh-yl,nz]
        dims[d] = hi-lo
        x,y,z = dims
        span = 4*pf + (z-1)*pz + (y-1)*py + x
        if (not all(type(v) is int and 0 < v < 2**31 for v in (pf,pz,py))
                or py < x or pz < (y-1)*py+x or pf < (z-1)*pz+(y-1)*py+x or span >= 2**31
                or not isinstance(tensor,torch.Tensor) or tensor.shape != (span,) or not tensor.is_contiguous()
                or tensor.dtype not in (torch.float64,torch.float32) or tensor.device != q.device):
            raise ValueError('Strided PML pitches must fit the independently owned field span')
    return row
