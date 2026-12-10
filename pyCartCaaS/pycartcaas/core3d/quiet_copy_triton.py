"""Bit-exact owned field copy and per-cell transverse-input predicate for axial flow."""
import triton
import triton.language as tl


@triton.jit
def copy_and_mark(src, dst, rejects, ny:tl.constexpr, nx:tl.constexpr,
                  sf, dz, dy, df, r0:tl.constexpr, r3:tl.constexpr, r4:tl.constexpr,
                  limit:tl.constexpr, BX:tl.constexpr, OMIT:tl.constexpr=(), EXACT:tl.constexpr=False):
    pid=tl.program_id(0)
    strips=tl.cdiv(nx,BX)
    row=pid//strips
    x=(pid%strips)*BX+tl.arange(0,BX)
    si=row*nx+x
    di=(row//ny)*dz+(row%ny)*dy+x
    active=x<nx
    a=tl.load(src+si,active,other=0)
    u=tl.load(src+sf+si,active,other=0)
    v=tl.load(src+2*sf+si,active,other=0)
    w=tl.load(src+3*sf+si,active,other=0)
    e=tl.load(src+4*sf+si,active,other=0)
    keep=active
    if tl.constexpr(len(OMIT)>0):
        y=row%ny
        z=row//ny
        for n in tl.static_range(len(OMIT)):
            b=OMIT[n]
            inside=(x>=b[0])&(x<b[1])&(y>=b[2])&(y<b[3])&(z>=b[4])&(z<b[5])
            keep=keep&~inside
    tl.store(dst+di,a,keep)
    tl.store(dst+df+di,u,keep)
    tl.store(dst+2*df+di,v,keep)
    tl.store(dst+3*df+di,w,keep)
    tl.store(dst+4*df+di,e,keep)
    # IEEE sign-magnitude encoding orders finite absolute values below infinity/NaN.
    if EXACT:
        transverse=(u==0)&(v==0)
    else:
        transverse=((u&0x7fffffffffffffff)<=limit)&((v&0x7fffffffffffffff)<=limit)
    good=(a==r0)&(w==r3)&(e==r4)&transverse
    shifts=tl.arange(0,BX)%32
    flags=tl.reshape(((~good)&active).to(tl.uint32)<<shifts,(BX//32,32))
    words=tl.sum(flags,axis=1)
    wi=(pid%strips)*(BX//32)+tl.arange(0,BX//32)
    tl.store(rejects+row*tl.cdiv(nx,32)+wi,words,wi<tl.cdiv(nx,32))


@triton.jit
def check_owned_bits(rejects,bad,words_per_row,ny, x0:tl.constexpr,x1:tl.constexpr,
                     y0:tl.constexpr, y1:tl.constexpr, z0:tl.constexpr, z1:tl.constexpr,
                     BLOCK:tl.constexpr):
    first=x0//32
    stop=tl.cdiv(x1,32)
    width=stop-first
    ny_view=y1-y0
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    word=i%width+first
    row=i//width
    active=row<ny_view*(z1-z0)
    offset=((row//ny_view+z0)*ny+row%ny_view+y0)*words_per_row+word
    invalid=tl.load(rejects+offset,active,other=0).to(tl.uint32,bitcast=True)
    if x0%32:
        invalid=tl.where(word==first,invalid & (0xffffffff ^ ((1<<(x0%32))-1)),invalid)
    if x1%32:
        invalid=tl.where(word==stop-1,invalid & ((1<<(x1%32))-1),invalid)
    if tl.max((invalid!=0).to(tl.int32),0):
        tl.atomic_or(bad,1,sem='relaxed')
