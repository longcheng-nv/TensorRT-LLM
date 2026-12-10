"""Scan an owned retry bitmap and exactly the halo pieces received for one native leaf."""
from functools import lru_cache
from math import prod


@lru_cache(maxsize=256)
def schedule(interior,external):
    """Assign every CTA an owner-bit interval or a received rectangular interval."""
    (x0,x1),(y0,y1),(z0,z1)=interior
    words=((x1+31)//32-x0//32)*(y1-y0)*(z1-z0)
    blocks=(words+255)//256
    owner_blocks=blocks
    descriptors=[]
    for region in external:
        start=tuple(a for a,_ in region)
        shape=tuple(b-a for a,b in region)
        size=prod(shape)
        if size<=0:
            raise ValueError("empty received certificate region")
        descriptors.append((blocks,*start,*shape[:2],size))
        blocks+=(size+255)//256
    return owner_blocks,blocks,tuple(descriptors)


def scan(quiet,pad,words,partition,flag):
    from .quiet_fused_copy_triton import fused_scan
    interior,external=partition
    if interior is None:
        from .quiet_copy_certificate import scan as separate_scan
        return separate_scan(quiet,pad,words,partition,flag)
    owners,blocks,segments=schedule(interior,external)
    fused_scan[(blocks,)](pad,words,flag,*pad.stride()[:3],words.shape[2],words.shape[1],
                          *interior[0],*interior[1],*interior[2],owners,segments,*quiet.ref_bits,BLOCK=256,
                          EXACT=getattr(quiet,"exact_words",False))
