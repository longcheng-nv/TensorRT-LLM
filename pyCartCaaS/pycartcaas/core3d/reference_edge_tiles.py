"""Subdivide a large local RHS interior to isolate intersections of physical boundary zones."""
from itertools import product


def split_edges(region, shape, layers, cuts, periodic=(), min_piece=12):
    """Keep a rectangle if its complete owned extent has fewer than two absorbing faces."""
    physical=["xyz"[axis] not in periodic and (a<layers or b>n-layers)
              for axis,((a,b),n) in enumerate(zip(region,shape))]
    if sum(physical)<2:
        return (region,)
    def bands(axis):
        lo,hi=region[axis]
        n,w=shape[axis],cuts[axis]
        if not physical[axis]:
            return (((lo,hi),False),)
        points=[lo]
        for edge in sorted({w,n-w}) if 2*w<n else ():
            if edge-points[-1]>=min_piece and hi-edge>=min_piece:
                points.append(edge)
        points.append(hi)
        result=[]
        for a,b in zip(points,points[1:]):
            middle=(a+b)*.5
            result.append(((a,b),middle<w or middle>=n-w))
        return tuple(result)
    bx,by,bz=(bands(i) for i in range(3))
    parts=[]
    for (x,ox),(y,oy) in product(bx,by):
        # When both lateral coordinates are outer, their intersection already
        # has two physical faces. When neither is outer, Z cannot supply two.
        if ox==oy:
            parts.append((x,y,region[2]))
        else:
            parts.extend((x,y,z) for z,_ in bz)
    return tuple(parts)


def partition(regions,shape,layers,setting,periodic=()):
    if setting.startswith('plan='):
        from .reference_partition import selected
        pieces=selected(regions[0],shape,setting[5:])
        return (*((0,r) for r in pieces),*((i,r) for i,r in enumerate(regions[1:],1)))
    cuts=tuple(int(value) for value in setting.split(','))
    if len(cuts)!=3 or any(v<6 for v in cuts):
        raise ValueError('PCC_CARTESIAN_REFERENCE_EDGE_CUTS expects three positive cell distances of at least six')
    deep=split_edges(regions[0],shape,layers,cuts,periodic)
    # All new rectangles inherit the interior's existing direct local-Q read.
    return (*((0,r) for r in deep),*((i,r) for i,r in enumerate(regions[1:],1)))
