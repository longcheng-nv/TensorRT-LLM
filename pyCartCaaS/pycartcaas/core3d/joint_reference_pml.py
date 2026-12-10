"""The three pointwise PML contributions at a proved constant conservative state."""
import torch

_ENTRIES = {}


def independent(rows):
    """A pitched tile view may span holes, so overlapping spans conservatively fall back."""
    if rows is None or len(rows) != 3:
        return False
    ranges=[]
    for current,other,pitches in rows:
        if len(current)!=len(other) or len(current)!=len(pitches) or len(current)>2:
            return False
        for lo,hi,view in (*current,*other):
            if (not isinstance(view,torch.Tensor) or view.ndim!=1 or not view.is_contiguous()
                    or view.dtype!=torch.float64):
                return False
            start=view.data_ptr()
            ranges.append((start,start+view.numel()*view.element_size()))
    ranges.sort()
    return bool(ranges) and all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:]))


def _build(rows,betas,stage,rk_stage,cached=False,preserve_zero=False,current_pitches=None,certified_current=False,certified_rollback=False):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from .energy_cute import (C_ZERO,C_ONE,C_HALF,C_TT,C_BETA,C_EREF,C_GM1,
                              C_THREE,C_QUARTER,C_THREE_QUARTERS)
    rn=cute.math.RoundingMode.NEAREST_EVEN
    nt=256

    @cute.jit
    def apply(c,component,spatial,dt,cc,sig,flux,cur,partner,coord,site,stride):
        # Native emit_in_box uses a separate inside mask for the auxiliary
        # and always includes the unmasked contribution in the fluid RHS.
        sigma=sig[coord]
        zero=cc[C_ZERO]
        inside=zero
        if sigma>zero:
            inside=cc[C_ONE]
        av=cur[c*stride+site]
        corr=zero
        if cutlass.const_expr(component):
            corr=cc[C_BETA]*(flux-cc[C_EREF+c])
        contribution=spatial-sigma*(av+corr)
        value=contribution*inside
        loc=c*stride+site
        if cutlass.const_expr(stage==1):
            # The other register may contain a stale value from any prior stage.
            partner[loc]=av+dt*value
        else:
            if cutlass.const_expr(stage==2):
                updated=cc[C_THREE_QUARTERS]*partner[loc]+cc[C_QUARTER]*(av+dt*value)
            else:
                updated=partner[loc]/cc[C_THREE]+cc[C_TT]*(av+dt*value)
            if cutlass.const_expr(preserve_zero):
                # This open-interval owner is the only writer to its register.
                # A matching signed zero is already the computed result.
                same_zero=(updated==zero) & (av==zero) & (
                    cute.math.copysign(cc[C_ONE],updated)==cute.math.copysign(cc[C_ONE],av))
                if not same_zero:
                    cur[loc]=updated
            else:
                cur[loc]=updated
        return contribution

    @cute.kernel
    def kernel(q:cute.Tensor,flags:cute.Tensor,out:cute.Tensor,base:cute.Tensor,dest:cute.Tensor,
               dt:cute.Tensor,table:cute.Tensor,cx:cute.Tensor,cy:cute.Tensor,cz:cute.Tensor,
               sx:cute.Tensor,sy:cute.Tensor,sz:cute.Tensor,
               xa:cute.Tensor,xb:cute.Tensor,xra:cute.Tensor,xrb:cute.Tensor,
               ya:cute.Tensor,yb:cute.Tensor,yra:cute.Tensor,yrb:cute.Tensor,
               za:cute.Tensor,zb:cute.Tensor,zra:cute.Tensor,zrb:cute.Tensor,
               vol:cutlass.Int32,nx:cutlass.Int32,ny:cutlass.Int32,zo:cutlass.Int32,zoff:cutlass.Int32,
               xl:cutlass.Int32,xw:cutlass.Int32,yl:cutlass.Int32,yw:cutlass.Int32,
               of:cutlass.Int32,rf:cutlass.Int32,rz:cutlass.Int32,ry:cutlass.Int32):
        t,_,_=cute.arch.thread_idx()
        b,_,_=cute.arch.block_idx()
        i=b*nt+t
        active = i<xw*yw*zo
        if cutlass.const_expr(current_pitches is None):
            active = (flags[(vol+31)//32+2]==cx[C_ONE]) & active
        if active:
            xi=i%xw
            yi=(i//xw)%yw
            z=i//(yw*xw)
            x=xl+xi
            y=yl+yi
            oi=(z*ny+y)*nx+x
            ri=z*rz+yi*ry+xi
            zero=cx[C_ZERO]
            half=cx[C_HALF]
            if cutlass.const_expr(cached):
                q0,q1,q2,q3,q4=table[0],table[1],table[2],table[3],table[4]
            else:
                q0,q1,q2,q3,q4=q[0],q[vol],q[2*vol],q[3*vol],q[4*vol]
            # Unit density is proven before A can leave velocity unmaterialized.
            qv=cute.math.mul(q2,q2,rounding=rn)
            xy=cute.math.fma(q1,q1,qv)
            moving=cute.math.fma(q3,q3,xy)
            thermal=cute.math.fma(-half,moving,q4)
            pressure=cute.math.mul(cx[C_GM1],thermal,rounding=rn)
            for c in cutlass.range_constexpr(5):
                qref=(q0,q1,q2,q3,q4)[c]
                rhs=cute.math.mul(qref,zero,rounding=rn)
                spatial=-zero if cutlass.const_expr(c==0) else zero
                for d in cutlass.range_constexpr(3):
                    value=spatial
                    cc=(cx,cy,cz)[d]
                    uc=(q1,q2,q3)[d]
                    flux=zero
                    if cutlass.const_expr(cached and betas[d]):
                        flux=table[5+5*d+c]
                    elif cutlass.const_expr(betas[d]):
                        if cutlass.const_expr(c==0):
                            flux=uc
                        elif cutlass.const_expr(c==4):
                            flux=(q4+pressure)*uc
                        elif cutlass.const_expr(c==d+1):
                            flux=qref*uc+pressure
                        else:
                            flux=qref*uc
                    for j in cutlass.range_constexpr(len(rows[d])):
                        lo,hi,f,p,r=rows[d][j]
                        coord=(x,y,z)[d]
                        if coord>=lo and coord<hi:
                            site=z*p+yi*r+xi
                            if cutlass.const_expr(d==0):
                                site=z*p+yi*r+x-lo
                            elif cutlass.const_expr(d==1):
                                site=z*p+(y-lo)*r+xi
                            else:
                                site=(z-lo)*p+yi*r+xi
                            native_pos=(x,y,z+zoff)[d]
                            value=apply(c,cutlass.const_expr(betas[d]),spatial,dt[0],cc,
                                        (sx,sy,sz)[d],flux,((xa,xb),(ya,yb),(za,zb))[d][j],
                                        ((xra,xrb),(yra,yrb),(zra,zrb))[d][j],native_pos,site,f)
                    rhs=cute.math.add(rhs,value,rounding=rn)
                if cutlass.const_expr(rk_stage):
                    current=qref
                    if cutlass.const_expr(current_pitches is not None and (not certified_current or (certified_current != 2 and (c==1 or c==2)))):
                        cf,czs,cys=current_pitches
                        current=q[c*cf+z*czs+yi*cys+xi]
                    updated=cute.math.fma(dt[0],rhs,current)
                    old=qref
                    if cutlass.const_expr(rk_stage>1 and (not certified_rollback or (certified_rollback==3 and (c==1 or c==2)))):
                        old=base[c*rf+ri]
                    if cutlass.const_expr(rk_stage==2):
                        part=cute.math.mul(updated,cx[C_QUARTER],rounding=rn)
                        updated=cute.math.fma(old,cx[C_THREE_QUARTERS],part)
                    elif cutlass.const_expr(rk_stage==3):
                        part=cute.math.mul(updated,cx[C_TT],rounding=rn)
                        updated=cute.math.fma(old,cutlass.Float64(1.0/3.0),part)
                    dest[c*rf+ri]=updated
                else:
                    out[c*of+oi]=rhs

    @cute.jit
    def launch(q:cute.Tensor,flags:cute.Tensor,out:cute.Tensor,base:cute.Tensor,dest:cute.Tensor,
               dt:cute.Tensor,table:cute.Tensor,cx:cute.Tensor,cy:cute.Tensor,cz:cute.Tensor,
               sx:cute.Tensor,sy:cute.Tensor,sz:cute.Tensor,
               xa:cute.Tensor,xb:cute.Tensor,xra:cute.Tensor,xrb:cute.Tensor,
               ya:cute.Tensor,yb:cute.Tensor,yra:cute.Tensor,yrb:cute.Tensor,
               za:cute.Tensor,zb:cute.Tensor,zra:cute.Tensor,zrb:cute.Tensor,
               vol:cutlass.Int32,nx:cutlass.Int32,ny:cutlass.Int32,zo:cutlass.Int32,zoff:cutlass.Int32,
               xl:cutlass.Int32,xw:cutlass.Int32,yl:cutlass.Int32,yw:cutlass.Int32,
               of:cutlass.Int32,rf:cutlass.Int32,rz:cutlass.Int32,ry:cutlass.Int32,stream:driver.CUstream):
        kernel(q,flags,out,base,dest,dt,table,cx,cy,cz,sx,sy,sz,xa,xb,xra,xrb,ya,yb,yra,yrb,
               za,zb,zra,zrb,vol,nx,ny,zo,zoff,xl,xw,yl,yw,of,rf,rz,ry).launch(
                   grid=[(zo*xw*yw+nt-1)//nt,1,1],block=[nt,1,1],stream=stream)
    if current_pitches is None:
        launch._pcc_reference_gate=('joint_pml',1)
    return launch


def run(params,rows,q,out,xy,stage,rk,reference=None,*,spatial_current=None,certified_current=False,certified_rollback=False):
    from cuda.bindings import driver
    from . import cute_launch
    assert len(params)==3
    p=params[0]
    flat=p['flat_out']
    k,_,_,dt=stage
    rs,base,dest,_,rf,rz,ry=rk or (0,flat,flat,None,0,0,0)
    boxes=tuple(tuple((lo,hi,*pitch) for (lo,hi,_),pitch in zip(current,pitches))
                for current,_,pitches in rows)
    betas=tuple(p['beta'] for p in params)
    direct=cute_launch.direct_launch()
    stream=driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    table=None
    if reference is not None:
        from . import reference_pml_flux
        table=reference_pml_flux.get(params,reference,stream,direct)
    source=q
    extra=()
    if spatial_current is not None:
        if table is None or not rs:
            return False
        cf,czs,cys,cxs=spatial_current.stride()
        if cxs!=1 or min(cf,czs,cys)<1:
            return False
        span=1+sum((n-1)*stride for n,stride in zip(spatial_current.shape,spatial_current.stride()))
        if span>=2**31:
            return False
        source=spatial_current.as_strided((span,),(1,))
        extra=((cf,czs,cys), certified_current) if certified_current else ((cf,czs,cys),)
        if certified_rollback:
            if rs not in (2,3) or (certified_rollback != 3 and certified_current != 2):
                return False
            extra=((cf,czs,cys),certified_current,certified_rollback)
    tensors=(source,p['kappa'],flat,base,dest,dt,p['constants'] if table is None else table,*[v['constants'] for v in params],
             *[v['sig'] for v in params],*[v[name] for v in params for name in ('a0','a1','b0','b1')])
    args,aligns=cute_launch.arguments(tensors,direct)
    xl,xh,yl,yh=xy
    nz,ny,nx=q.shape[1:]
    scalars=(nx*ny*nz,nx,ny,p['zo'],p['z_off'],xl,xh-xl,yl,yh-yl,out.stride(0),rf,rz,ry)
    import os
    preserve_zero=table is not None and os.getenv('PCC_CUTE_REFERENCE_ZERO_AUX')=='1'
    key=(q.device,boxes,betas,k,rs,table is not None,preserve_zero,aligns,direct,*extra)
    entry=_ENTRIES.get(key)
    if entry is None:
        spec=(boxes,betas,k,rs,table is not None,preserve_zero,*extra)
        entry=_ENTRIES[key]=cute_launch.compile_launcher(cute_launch.cache_rhs_launcher(
            _build(*spec),'joint_reference_pml',spec),args,aligns,scalars,stream,direct)
    cute_launch.invoke(entry,args,scalars,stream,direct)
    if spatial_current is not None:
        return True
