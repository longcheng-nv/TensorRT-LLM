"""Read an optional Cartesian RHS partition and validate each disjoint owned output."""
from functools import lru_cache
import json
from math import prod
from pathlib import Path


def _box(raw):
    if (not isinstance(raw,(tuple,list)) or len(raw)!=3 or
            any(not isinstance(pair,(tuple,list)) or len(pair)!=2 or
                any(type(n)!=int for n in pair) or pair[0]>=pair[1] for pair in raw)):
        raise ValueError('A reference partition needs three nonempty integer intervals')
    return tuple(map(tuple,raw))


def _volume(box):
    return prod(b-a for a,b in box)


@lru_cache(maxsize=4)
def _read(name):
    doc=json.loads(Path(name).read_text())
    if doc['schema']!=1:
        raise ValueError('Unsupported Cartesian reference partition schema')
    shape=tuple(doc['shape'])
    checked={}
    for row in doc['rows']:
        parent=_box(row['deep'])
        if parent in checked or any(a<0 or b>n for (a,b),n in zip(parent,shape)):
            raise ValueError('Duplicate or off-grid deep output in reference partition')
        pieces=[]
        for raw in row['parts']:
            part=_box(raw)
            if any(a<l or b>h for (a,b),(l,h) in zip(part,parent)):
                raise ValueError('A reference partition output escapes its owning deep region')
            if any(all(max(a,l)<min(b,h) for (a,b),(l,h) in zip(part,prev)) for prev in pieces):
                raise ValueError('Reference partition outputs overlap')
            pieces.append(part)
        if sum(map(_volume,pieces))!=_volume(parent):
            raise ValueError('Reference partition leaves a hole in its deep output')
        checked[parent]=tuple(pieces)
    return shape,checked


def selected(parent, shape, name):
    expected,regions=_read(name)
    if tuple(shape)!=expected:
        raise ValueError('The reference partition belongs to a different global Cartesian mesh')
    key=_box(parent)
    return regions.get(key,(key,))
