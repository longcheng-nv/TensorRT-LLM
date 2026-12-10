"""GPU certificate and original binary64 SSPRK3 recurrence for private spatial operands."""
import triton
import triton.language as tl


@triton.jit
def _multiply(a, b):
    return tl.inline_asm_elementwise("mul.rn.f64 $0, $1, $2;", constraints="=d,d,d",
        args=[a, b], dtype=tl.float64, is_pure=True, pack=1)


@triton.jit
def certify(q, bad, n, ny, nx, sf, sz, sy, r0:tl.constexpr, r3:tl.constexpr, r4:tl.constexpr,
            BLOCK:tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    pos = (i//(nx*ny))*sz + ((i//nx)%ny)*sy + i%nx
    mask = i < n
    a = tl.load(q+pos, mask, 0.).to(tl.int64,bitcast=True)
    x = tl.load(q+sf+pos, mask, 0.)
    y = tl.load(q+2*sf+pos, mask, 0.)
    d = tl.load(q+3*sf+pos, mask, 0.).to(tl.int64,bitcast=True)
    e = tl.load(q+4*sf+pos, mask, 0.).to(tl.int64,bitcast=True)
    # Below 1e-48 either transverse perturbation rounds to zero in binary32,
    # including gradual underflow. NaNs and infinities fail the predicate.
    valid = ((a==r0) & (d==r3) & (e==r4) &
             (tl.abs(x)<=1.e-48) & (tl.abs(y)<=1.e-48))
    if tl.max((mask & ~valid).to(tl.int32),0):
        tl.atomic_or(bad, 1, sem="relaxed")


@triton.jit
def update(q, rollback, rhs, dest, dt, n, ny, nx, qf, qz, qy, bf, bz, by,
           rf, rz, ry, df, dz, dy, STAGE:tl.constexpr, BLOCK:tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    c = tl.program_id(1)
    z, y, x = i//(nx*ny), (i//nx)%ny, i%nx
    active = i<n
    old = tl.load(q+c*qf+z*qz+y*qy+x, active, 0.)
    spatial = tl.load(rhs+c*rf+z*rz+y*ry+x, active, 0.)
    value = tl.fma(tl.load(dt), spatial, old)
    if STAGE != 1:
        base = tl.load(rollback+c*bf+z*bz+y*by+x, active, 0.)
        if STAGE == 2:
            value = tl.fma(base, .75, _multiply(value, tl.full((BLOCK,), .25, tl.float64)))
        else:
            third = tl.full((BLOCK,), 0x3fd5555555555555, tl.int64).to(tl.float64, bitcast=True)
            two_thirds = tl.full((BLOCK,), 0x3fe5555555555555, tl.int64).to(tl.float64, bitcast=True)
            value = tl.fma(base, third, _multiply(value, two_thirds))
    tl.store(dest+c*df+z*dz+y*dy+x, value, active)


@triton.jit
def certify_rows(q, bad, ny:tl.constexpr, nx:tl.constexpr, sf, sz, sy,
                 r0:tl.constexpr, r3:tl.constexpr, r4:tl.constexpr,
                 BX:tl.constexpr, BY:tl.constexpr):
    # A warp reads one consecutive x segment. Each CTA spans several rows,
    # including domains with cropped, pitched Y/Z/component strides.
    block = tl.program_id(0)
    z = tl.program_id(1)
    strips = tl.cdiv(nx, BX)
    x = (block % strips)*BX + tl.arange(0,BX)
    y = (block // strips)*BY + tl.arange(0,BY)
    pos = z*sz + y[:,None]*sy + x[None,:]
    mask = (y[:,None]<ny) & (x[None,:]<nx)
    a = tl.load(q+pos,mask,0.).to(tl.int64,bitcast=True)
    d = tl.load(q+3*sf+pos,mask,0.).to(tl.int64,bitcast=True)
    e = tl.load(q+4*sf+pos,mask,0.).to(tl.int64,bitcast=True)
    u = tl.load(q+sf+pos,mask,0.)
    v = tl.load(q+2*sf+pos,mask,0.)
    valid = ((a==r0) & (d==r3) & (e==r4) &
             (tl.abs(u)<=1.e-48) & (tl.abs(v)<=1.e-48))
    if tl.max(tl.max((mask & ~valid).to(tl.int32),1),0):
        tl.atomic_or(bad,1,sem="relaxed")
