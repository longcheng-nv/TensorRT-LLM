"""Conservative read bounds for the three native pencil kernels on one private RHS tile."""


def native_window(q, owned_xy, owned_z):
    nx,ny,nz=map(int,reversed(q.shape[1:]))
    xlo,xhi,ylo,yhi=owned_xy
    zlo,zhi,step=(owned_z or slice(None)).indices(nz)
    if not (0<=xlo<xhi<=nx and 0<=ylo<yhi<=ny and zlo<zhi and step==1):
        return ()
    # A final 16-byte pair in a y or z pencil clamps its origin to X-2.
    xpos=max(0,min(xlo,nx-2))
    if xpos==ylo==zlo==0 and yhi==ny and zhi==nz:
        return ()
    return xpos,ylo,yhi,zlo,zhi
