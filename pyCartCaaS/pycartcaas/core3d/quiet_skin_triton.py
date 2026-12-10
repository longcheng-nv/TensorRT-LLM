"""Inspect every conservative owner word while copying just the remote peers' six-deep skin."""
import triton
import triton.language as tl


@triton.jit
def certify_and_copy_skin(q,padded,bad,ny:tl.constexpr,nx:tl.constexpr,
                          sf,df,dz,dy,xlo:tl.constexpr,xhi:tl.constexpr,
                          ylo:tl.constexpr,yhi:tl.constexpr,zlo:tl.constexpr,zhi:tl.constexpr,
                          r0:tl.constexpr,r3:tl.constexpr,r4:tl.constexpr,
                          EXACT:tl.constexpr,BX:tl.constexpr):
    pid=tl.program_id(0)
    strips=tl.cdiv(nx,BX)
    row=pid//strips
    x=(pid%strips)*BX+tl.arange(0,BX)
    y=row%ny
    z=row//ny
    valid=x<nx
    src=row*nx+x
    dst=z*dz+y*dy+x
    a=tl.load(q+src,valid,0)
    u=tl.load(q+sf+src,valid,0)
    v=tl.load(q+2*sf+src,valid,0)
    w=tl.load(q+3*sf+src,valid,0)
    e=tl.load(q+4*sf+src,valid,0)
    if EXACT:
        across=(u==0)&(v==0)
    else:
        across=(tl.abs(u.to(tl.float64,bitcast=True))<=1.e-48)&(tl.abs(v.to(tl.float64,bitcast=True))<=1.e-48)
    passed=(a==r0)&(w==r3)&(e==r4)&across
    if tl.max((valid&~passed).to(tl.int32),0):
        tl.atomic_or(bad,1,sem="relaxed")
    skin=(x<xlo)|(x>=xhi)|(y<ylo)|(y>=yhi)|(z<zlo)|(z>=zhi)
    active=valid&skin
    tl.store(padded+dst,a,active)
    tl.store(padded+df+dst,u,active)
    tl.store(padded+2*df+dst,v,active)
    tl.store(padded+3*df+dst,w,active)
    tl.store(padded+4*df+dst,e,active)
