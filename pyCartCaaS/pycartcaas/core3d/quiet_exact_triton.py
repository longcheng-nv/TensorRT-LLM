"""Check all five FP64 words against the native axial reference, including signed zero."""
import triton
import triton.language as tl


@triton.jit
def certify_words(q,bad,n,ny,nx,sf,sz,sy,r0:tl.constexpr,r3:tl.constexpr,r4:tl.constexpr,
                  BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    mask=i<n
    pos=(i//(nx*ny))*sz+(i//nx%ny)*sy+i%nx
    rho=tl.load(q+pos,mask,0)
    u=tl.load(q+sf+pos,mask,0)
    v=tl.load(q+2*sf+pos,mask,0)
    w=tl.load(q+3*sf+pos,mask,0)
    e=tl.load(q+4*sf+pos,mask,0)
    valid=(rho==r0)&(u==0)&(v==0)&(w==r3)&(e==r4)
    if tl.max((mask&~valid).to(tl.int32),0):
        tl.atomic_or(bad,1,sem='relaxed')
