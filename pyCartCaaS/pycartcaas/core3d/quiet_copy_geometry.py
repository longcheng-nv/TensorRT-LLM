"""Disjoint owner rectangles that no native send or ordinary padded RHS tile can read."""
from math import prod


def clip(a,b):
    box=tuple((max(lo,x),min(hi,y)) for (lo,hi),(x,y) in zip(a,b))
    return box if all(x<y for x,y in box) else None


def subtract(box,protected):
    inside=clip(box,protected)
    if inside is None:return [box]
    remaining=list(box);outside=[]
    for axis,(l,h) in enumerate(inside):
        x,y=remaining[axis]
        if x<l:
            r=remaining.copy();r[axis]=(x,l);outside.append(tuple(r))
        if h<y:
            r=remaining.copy();r[axis]=(h,y);outside.append(tuple(r))
        remaining[axis]=(l,h)
    return outside


def _coalesce(boxes):
    pending=list(boxes)
    while True:
        previous=len(pending)
        for axis in range(3):
            groups={}
            for box in pending:
                other=box[:axis]+box[axis+1:]
                groups.setdefault(other,[]).append(box[axis])
            pending=[]
            for other,segments in groups.items():
                merged=[]
                for lo,hi in sorted(segments):
                    if merged and merged[-1][1]==lo:
                        merged[-1]=(merged[-1][0],hi)
                    else:merged.append((lo,hi))
                pending.extend(other[:axis]+(s,)+other[axis:] for s in merged)
        if len(pending)==previous:return pending


def omitted(layout,ordinary_inputs,limit=4):
    """Global XYZ boxes; every remaining cell is copied before any face pack."""
    core=tuple((lo+(6 if layout.peer(axis,-1) is not None else 0),
                hi-(6 if layout.peer(axis,1) is not None else 0))
               for axis,(lo,hi) in enumerate(layout.bounds))
    if any(b<=a for a,b in core):return ()
    result=[core]
    for used in ordinary_inputs:
        result=[candidate for old in result for candidate in subtract(old,used)]
    result=_coalesce(result)
    return tuple(sorted(result,key=lambda v:(-prod(h-l for l,h in v),v))[:limit])
