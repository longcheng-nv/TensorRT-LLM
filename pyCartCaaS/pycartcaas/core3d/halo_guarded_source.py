"""Preserve every FP64 interface word in configured annuli when using a deadband elsewhere."""
from functools import lru_cache
from pathlib import Path
import json
import math
import os

import cupy as cp
import numpy as np

from .halo_exact_prefix import ExactPrefixFace


def guard_geometry(config, layout, filename):
    from .mesh import physical_axes

    if not filename:
        raise ValueError("A guarded RHS face requires a JSON file with swept annuli")
    document = json.loads(Path(filename).read_text())
    annuli = []
    for row in document["annuli"]:
        center_x, center_y = row["center_xy"]
        values = tuple(map(float, (center_x, center_y, row["r_inner"], row["r_outer"],
                                   row["z_min"], row["z_max"])))
        _, _, inner, outer, low, high = values
        if not all(map(math.isfinite, values)) or not (0 <= inner < outer and low < high):
            raise ValueError("Expected finite, ordered coordinates for each protected annulus")
        annuli.append(values)
    if not annuli:
        raise ValueError("At least one protected annulus is required")
    if config.mesh:
        axes = physical_axes(config)
    else:
        origin = config.origin or (-config.length_x/2, -config.length_y/2, -config.length_z/2)
        axes = tuple(o + (np.arange(n)+.5)*h for o,n,h in zip(origin,layout.shape_xyz,config.spacing))
    return axes,tuple(annuli)


def protected_mask(layout, axis, side, geometry, *, receive=False):
    from .rhs_halo import face_regions

    axes,annuli=geometry
    base=layout.padded_bounds(6)
    pieces=[]
    for send,recv in face_regions(layout,axis,side):
        region=recv if receive else send
        coordinates=[]
        for j,s in enumerate(reversed(region)):
            indices=np.arange(base[j][0]+s.start,base[j][0]+s.stop)
            if "xyz"[j] in layout.periodic:
                indices%=layout.shape_xyz[j]
            elif min(indices)<0 or max(indices)>=layout.shape_xyz[j]:
                raise ValueError("A guarded Cartesian face lies outside the physical mesh")
            coordinates.append(axes[j][indices])
        pieces.append(_protected_words(coordinates,annuli))
    return np.concatenate(pieces)


def _protected_words(coordinates,annuli):
    x,y,z=coordinates
    selected=np.zeros((len(z),len(y),len(x)),dtype=bool)
    for cx,cy,inner,outer,low,high in annuli:
        radial=(x[None,:]-cx)**2+(y[:,None]-cy)**2
        selected|=((z>=low)&(z<=high))[:,None,None] & ((radial>=inner**2)&(radial<=outer**2))[None,:,:]
    return np.broadcast_to(selected,(5,*selected.shape)).ravel()


def routed_mask(layout,entries,padding,geometry):
    """Protect each piece by its original owner, including pre-forwarded local strips."""
    axes,annuli=geometry
    parts=[]
    for (dimensions,owner,_,offset),view,_ in entries:
        # These are the owner's physical coordinates even when this rank is a
        # relay, or when periodic twins share the same immediate destination.
        width=6 if dimensions==1 else 3
        coords=[]
        for j,side in enumerate(offset):
            lo,hi=layout.cuts(j)[owner[j]:owner[j]+2]
            if side<0:hi=lo+width
            if side>0:lo=hi-width
            coords.append(axes[j][lo:hi])
        if tuple(view.shape)!=(5,len(coords[2]),len(coords[1]),len(coords[0])):
            raise ValueError("Routed geometry differs from the original owner's compact piece")
        parts.append(_protected_words(coords,annuli))
    parts.append(np.zeros(padding,dtype=np.bool_))
    return np.concatenate(parts)


_KERNEL=r"""
using U=unsigned long long;
extern "C" __global__ void guarded_hold(int n,double tolerance,const unsigned char* keep,
        const U* history,U* staged,U* changed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool held=false;
    if(i<n && !(keep[i>>3]&(1u<<(i&7)))){
        U x=staged[i],h=history[i];
        double current=__longlong_as_double(x),prior=__longlong_as_double(h);
        if(x!=h && isfinite(current) && isfinite(prior) && (current!=0. || prior!=0.)
                && fabs(__dsub_rn(current,prior))<=tolerance){
            staged[i]=h;held=true;
        }
    }
    if(changed){
        unsigned m=__ballot_sync(0xffffffffu,held);
        if(!(threadIdx.x&31)&&m)atomicAdd(changed,(U)__popc(m));
    }
}
"""


@lru_cache(maxsize=16)
def _kernel(device):
    return cp.RawKernel(_KERNEL,"guarded_hold")


class _GuardedSource:
    """Use exact packet recovery after a bounded change to the private sending buffer."""
    def __init__(self,send,receive,workspace,mask):
        super().__init__(send,receive,workspace)
        self.tolerance=float(os.getenv("PCC_RHS_GUARD_ATOL","1e-12"))
        if not math.isfinite(self.tolerance) or self.tolerance<0:
            raise ValueError("The guarded RHS deadband must be finite and nonnegative")
        if mask.ndim!=1 or mask.dtype!=np.bool_ or len(mask)!=send.numel():
            raise ValueError("The protected words must match the packed conservative face")
        self.guard_words=int(np.count_nonzero(mask))
        self.guard_ready=False
        self.guard_calls=0
        with cp.cuda.Device(self.device.index),self._stream():
            self.guard_bits=cp.asarray(np.packbits(mask,bitorder="little")) if self.guard_words<len(mask) else None
            self.guard_kernel=_kernel(self.device.index)
            self.guard_counter=cp.zeros(1,cp.uint64) if os.getenv("PCC_RHS_GUARD_COUNT")=="1" else None

    def measure(self):
        if self.guard_ready and self.guard_bits is not None and self.tolerance:
            with cp.cuda.Device(self.device.index),self._stream():
                counter=np.uint64(0 if self.guard_counter is None else self.guard_counter.data.ptr)
                self.guard_kernel(self.grid,(256,),(np.int32(len(self.source)),np.float64(self.tolerance),
                    self.guard_bits,self.predictor.tx_history,self.source,counter))
            self.guard_calls+=1
        # Face.pack() stages an independent copy of the conservative input,
        # including each preceding axis's forwarded strips. Nothing here can
        # write the owned solver register or a previous predictor epoch.
        super().measure()

    def commit_unpack(self,size):
        super().commit_unpack(size)
        self.guard_ready=True


class GuardedPrefixFace(_GuardedSource,ExactPrefixFace):
    """Hold eligible physical changes before building a chronological exact prefix."""


def make_guarded_face(send,receive,workspace,mask):
    mode=os.getenv("PCC_RHS_GUARD_PACK")
    if mode in ("direct","fused","batched"):
        from .halo_guarded_contiguous import GuardedContiguousFace
        return GuardedContiguousFace(send,receive,workspace,mask,fused=mode in ("fused","batched"))
    return GuardedPrefixFace(send,receive,workspace,mask)
