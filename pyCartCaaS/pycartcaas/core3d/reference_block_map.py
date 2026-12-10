"""Block certificates for the private CuTe preparation and directional stencil."""
def fits(shape, block):
    nx,ny,nz=shape
    volume=nx*ny*nz
    groups=(volume+31)//32
    slots=1
    for n,b in zip(shape,block):
        slots *= (n+b-1)//b
    # Existing grouped Q words, scout verdict and full-tile reducers live at
    # the beginning of the same otherwise dead kappa plane.
    return volume-slots > groups+3+(groups+1023)//1024


def build_query(direction, length, lines, block):
    import cutlass
    import cutlass.cute as cute
    from .energy_cute import _cta_all, THREADS
    bx,by,bz=block
    width=(length+12,lines,1) if direction==0 else ((lines,length+12,1) if direction==1 else (lines,1,length+12))
    maxima=tuple((n+2*b-2)//b for n,b in zip(width,block))
    count=maxima[0]*maxima[1]*maxima[2]

    @cute.jit
    def covered(flags,nx,ny,nz,x,y,z,tid):
        left=x-6 if cutlass.const_expr(direction==0) else x
        front=y-6 if cutlass.const_expr(direction==1) else y
        bottom=z-6 if cutlass.const_expr(direction==2) else z
        inside=(left>=0)&(front>=0)&(bottom>=0)&(left+width[0]<=nx)&(front+width[1]<=ny)&(bottom+width[2]<=nz)
        result=False
        if inside:
            gx=(nx+bx-1)//bx
            gy=(ny+by-1)//by
            offset=nx*ny*nz-gx*gy*((nz+bz-1)//bz)
            good=tid>=0
            # The complete staged rectangle is covered even for a partial
            # output CTA. A seam or an unproven block uses the native stencil.
            for slot in cutlass.range_constexpr((count+THREADS-1)//THREADS):
                i=tid+THREADS*slot
                ix=left//bx+i%maxima[0]
                iy=front//by+(i//maxima[0])%maxima[1]
                iz=bottom//bz+i//(maxima[0]*maxima[1])
                if (i<count)&(ix<=(left+width[0]-1)//bx)&(iy<=(front+width[1]-1)//by)&(iz<=(bottom+width[2]-1)//bz):
                    good=good & (flags[offset+(iz*gy+iy)*gx+ix]==cutlass.Float64(1.))
            result=_cta_all(good)
        return result
    return covered
