"""One device launch checks the private owner bits and the disjoint remote pieces of a leaf."""
import triton
import triton.language as tl
from .quiet_copy_triton import check_owned_bits


@triton.jit
def fused_scan(pad,words,bad,sf,sz,sy,words_per_row,ny,
               x0:tl.constexpr,x1:tl.constexpr,y0:tl.constexpr,y1:tl.constexpr,
               z0:tl.constexpr,z1:tl.constexpr,OWNERS:tl.constexpr,SEGMENTS:tl.constexpr,
               r0:tl.constexpr,r3:tl.constexpr,r4:tl.constexpr,BLOCK:tl.constexpr,EXACT:tl.constexpr=False):
    pid=tl.program_id(0)
    if pid<OWNERS:
        check_owned_bits(words,bad,words_per_row,ny,x0,x1,y0,y1,z0,z1,BLOCK)
    else:
        if tl.constexpr(len(SEGMENTS)>0):
            # Each segment starts on a CTA boundary. The entire CTA selects
            # the same region; no sample straddles two face/edge receives.
            first=SEGMENTS[0]
            local=pid-first[0]
            ox,oy,oz=first[1],first[2],first[3]
            width,height,count=first[4],first[5],first[6]
            for j in tl.static_range(1,len(SEGMENTS)):
                item=SEGMENTS[j]
                changed=pid>=item[0]
                local=tl.where(changed,pid-item[0],local)
                ox=tl.where(changed,item[1],ox)
                oy=tl.where(changed,item[2],oy)
                oz=tl.where(changed,item[3],oz)
                width=tl.where(changed,item[4],width)
                height=tl.where(changed,item[5],height)
                count=tl.where(changed,item[6],count)
            i=local*BLOCK+tl.arange(0,BLOCK)
            row=i//width
            offset=(oz+row//height)*sz+(oy+row%height)*sy+ox+i%width
            active=i<count
            density=tl.load(pad+offset,active,0.).to(tl.int64,bitcast=True)
            u=tl.load(pad+sf+offset,active,0.)
            v=tl.load(pad+2*sf+offset,active,0.)
            axial=tl.load(pad+3*sf+offset,active,0.).to(tl.int64,bitcast=True)
            energy=tl.load(pad+4*sf+offset,active,0.).to(tl.int64,bitcast=True)
            if EXACT:
                transverse=(u.to(tl.int64,bitcast=True)==0)&(v.to(tl.int64,bitcast=True)==0)
            else:
                transverse=(tl.abs(u)<=1.e-48)&(tl.abs(v)<=1.e-48)
            passed=(density==r0)&(axial==r3)&(energy==r4)&transverse
            if tl.max((active&~passed).to(tl.int32),0):
                tl.atomic_or(bad,1,sem="relaxed")
