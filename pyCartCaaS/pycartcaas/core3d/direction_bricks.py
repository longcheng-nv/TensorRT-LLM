"""Issue all three native directions over one shared rectangle before moving to the next."""
from math import lcm


def has_empty_auxiliary(aux, stage, owned_aux):
    if owned_aux is not None:
        return not any(current or partner for current, partner, _ in owned_aux)
    partner = stage[2] if stage[0] == 1 else stage[1]
    return partner is not None and not any(aux.boxes) and not any(partner.boxes)


def windows(rect, depth, tiles, kind):
    """Subdivide only at native CTA boundaries, retaining every masked lane at the outer tail."""
    if kind not in ('1x1','1x2','2x1','2x2') or depth<64:
        return ()
    xl,xh,yl,yh=rect
    if min(xh-xl,yh-yl)<48 or (xh-xl)*(yh-yl)*depth>24_000_000:
        return ()
    mx,my=map(int,kind.split('x'))
    sx=mx*lcm(tiles[0][0],tiles[1][1],tiles[2][1])
    sy=my*lcm(tiles[0][1],tiles[1][0])
    if sx>=xh-xl and sy>=yh-yl:
        return ()
    return tuple((x,min(x+sx,xh),y,min(y+sy,yh)) for y in range(yl,yh,sy) for x in range(xl,xh,sx))


def run(energy, q, common, config, output, owned_slice, rect, rk, variant, shared_mode, nvtx_range):
    nz=output.shape[1];xl,xh,yl,yh=rect
    dimensions=(xh-xl,yh-yl,nz)
    tiles=tuple(energy._tile(j,nz,owned_length=dimensions[j],pml=False) for j in range(3))
    blocks=windows(rect,nz,tiles,variant)
    if not blocks:return False
    shared=energy._common_launch(q,common,owned_slice,output,cache_runtime=(shared_mode=='2'))
    k,original,destination,dt,field_stride,plane_stride,row_stride=rk
    for sub in blocks:
        dx,dy=sub[0]-xl,sub[2]-yl
        offset=dy*row_stride+dx
        # The XY index in the unchanged kernel is relative to its export rectangle.
        # All origin offsets are relative to the already checked full-rank rollback views.
        subrk=(k,original[offset:],destination[offset:],dt,field_stride,plane_stride,row_stride)
        for j in range(3):
            with nvtx_range(f"fluid:direction_{'xyz'[j]}"):
                energy.fused_energy_direction(q,common,config,j,owned_slice=owned_slice,out=output,
                        pml=None,check_layout=False,init=(j==0),owned_xy=sub,
                        conservative_rk=subrk if j==2 else None,_shared=shared,_tile_override=tiles[j])
    return True
