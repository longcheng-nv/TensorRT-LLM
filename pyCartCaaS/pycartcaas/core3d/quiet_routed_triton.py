"""Check precisely the values published by the native energy-stable RHS face exchange."""
import triton
import triton.language as tl


@triton.jit
def certify_published(q,bad,ny:tl.constexpr,nx:tl.constexpr,sf,sz,sy,
                     ox:tl.constexpr,oy:tl.constexpr,oz:tl.constexpr,
                     mx:tl.constexpr,my:tl.constexpr,mz:tl.constexpr,
                     r0:tl.constexpr,r3:tl.constexpr,r4:tl.constexpr,
                     BX:tl.constexpr,BY:tl.constexpr,EXACT:tl.constexpr=False,RECORD:tl.constexpr=False,RECTANGULAR:tl.constexpr=False):
    b=tl.program_id(0)
    z=tl.program_id(1)
    strips=tl.cdiv(nx,BX)
    x=(b%strips)*BX+tl.arange(0,BX)
    y=(b//strips)*BY+tl.arange(0,BY)
    # Maximum one remote coordinate at depth six, or two remote coordinates
    # at depth three, are the published dependencies of D6 gradients/divergences.
    dx=tl.maximum(tl.maximum(-(x+ox),x+ox-mx+1),0)
    dy=tl.maximum(tl.maximum(-(y+oy),y+oy-my+1),0)
    dz=tl.maximum(tl.maximum(-(z+oz),z+oz-mz+1),0)
    count=(dx[None,:]>0).to(tl.int32)+(dy[:,None]>0).to(tl.int32)+(dz>0).to(tl.int32)
    max_depth=tl.maximum(dx[None,:],tl.maximum(dy[:,None],dz))
    support=((count<=1)&(max_depth<=6))|((count==2)&(max_depth<=3))
    mask=(y[:,None]<ny)&(x[None,:]<nx)
    if not RECTANGULAR:
        mask=mask&support
    pos=z*sz+y[:,None]*sy+x[None,:]
    a=tl.load(q+pos,mask,0.).to(tl.int64,bitcast=True)
    u=tl.load(q+sf+pos,mask,0.)
    v=tl.load(q+2*sf+pos,mask,0.)
    w=tl.load(q+3*sf+pos,mask,0.).to(tl.int64,bitcast=True)
    e=tl.load(q+4*sf+pos,mask,0.).to(tl.int64,bitcast=True)
    if EXACT:
        transverse=(u.to(tl.int64,bitcast=True)==0)&(v.to(tl.int64,bitcast=True)==0)
    else:
        transverse=(tl.abs(u)<=1.e-48)&(tl.abs(v)<=1.e-48)
    valid=(a==r0)&(w==r3)&(e==r4)&transverse
    if RECORD:
        failed = mask & ~valid
        if tl.max(tl.max(failed.to(tl.int32), 1), 0):
            site = (z*ny + y[:, None])*nx + x[None, :] + 1
            tl.atomic_max(bad, tl.max(tl.max(tl.where(failed, site, 0), 1), 0), sem='relaxed')
    elif tl.max(tl.max((mask&~valid).to(tl.int32),1),0):
        tl.atomic_or(bad,1,sem='relaxed')
