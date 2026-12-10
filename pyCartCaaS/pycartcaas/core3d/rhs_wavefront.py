"""Disjoint output boxes released by the ordered native Cartesian halo sweeps."""
from .cartesian_hosts import crosses_host
from math import prod


def scheme(layout, requested):
    if requested not in ("off", "faces", "z-slab", "auto"):
        raise ValueError("Expected PCC_CARTESIAN_RHS_WAVEFRONT=off, faces, z-slab or auto")
    if requested != "auto":
        return requested
    remote = [any(peer is not None and crosses_host(layout,peer)
                  for peer in (layout.peer(j, -1), layout.peer(j, 1))) for j in range(3)]
    return "z-slab" if remote == [False, False, True] else "faces"


def regions(layout, width, mode):
    """Peel slowest axes first so earlier native sweeps release larger ready strips."""
    from .cartesian import _peel_side
    core = layout.bounds
    strips = []
    for j in ((2,) if mode == "z-slab" else (2, 1, 0)):
        sides = [(j, sign, layout.peer(j, sign)) for sign in (-1, 1)]
        needed = [side for side in sides if side[2] is not None]
        if core[j][1] - core[j][0] - width * len(needed) < 8:
            return None
        for side in needed:
            core, strip = _peel_side(core, width, side)
            strips.append(strip)
    return (core, *reversed(strips)) if strips else None


def native_phase(extent, owned):
    """All of the extended input has arrived after this native X=1,Y=2,Z=3 sweep."""
    return max((j+1 for j, ((a,b),(lo,hi)) in enumerate(zip(extent, owned))
                if a < lo or hi < b), default=0)
