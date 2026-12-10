"""Reuse the owned copy's exact per-cell certificate for halo-extended Cartesian subtiles."""
from math import prod
import struct
import torch

LIMIT=struct.unpack('=q',struct.pack('=d',1.e-48))[0]


def volume(box):
    return prod(b-a for a,b in box)


def pieces(box,owned):
    """Disjoint intersection and at most six external boxes, all in padded XYZ coordinates."""
    overlap=tuple((max(a,c),min(b,d)) for (a,b),(c,d) in zip(box,owned))
    if any(a>=b for a,b in overlap):
        return None,(box,)
    middle=list(box)
    outside=[]
    for axis,(lo,hi) in enumerate(overlap):
        a,b=middle[axis]
        if a<lo:
            part=middle.copy();part[axis]=(a,lo);outside.append(tuple(part))
        if hi<b:
            part=middle.copy();part[axis]=(hi,b);outside.append(tuple(part))
        middle[axis]=(lo,hi)
    inside=tuple((a-c,b-c) for (a,b),(c,_) in zip(overlap,owned))
    return inside,tuple(outside)


def slices(box):
    return (slice(None),*(slice(a,b) for a,b in reversed(box)))


def allocate(q):
    _,nz,ny,nx=q.shape
    return torch.empty((nz,ny,(nx+31)//32),dtype=torch.int32,device=q.device)


def copy(q,out,words,ref_bits,*,omit=(),exact=False):
    from .quiet_copy_triton import copy_and_mark
    _,nz,ny,nx=q.shape
    assert q.is_cuda and q.dtype==out.dtype==torch.float64 and q.shape==out.shape
    assert q.is_contiguous() and out.stride(-1)==1 and words.is_contiguous()
    assert words.device==out.device==q.device and words.dtype==torch.int32 and words.shape==(nz,ny,(nx+31)//32)
    assert q.untyped_storage().data_ptr()!=out.untyped_storage().data_ptr()
    assert sum((n-1)*s for n,s in zip(out.shape,out.stride()))<2**31
    size=256
    copy_and_mark[(((nx+size-1)//size)*ny*nz,)](
        q.view(torch.int64),out.view(torch.int64),words,ny,nx,q.stride(0),out.stride(1),out.stride(2),
        out.stride(0),*ref_bits,LIMIT,BX=size,OMIT=omit,EXACT=exact)


def scan(quiet,pad,words,partition,flag):
    from .quiet_copy_triton import check_owned_bits
    interior,external=partition
    if interior is not None:
        (x0,x1),(y0,y1),(z0,z1)=interior
        nr=((x1+31)//32-x0//32)*(y1-y0)*(z1-z0)
        check_owned_bits[((nr+255)//256,)](words,flag,words.shape[2],words.shape[1],x0,x1,y0,y1,z0,z1,
                                           BLOCK=256)
    for box in external:
        quiet.scan_to(pad[slices(box)],flag)
