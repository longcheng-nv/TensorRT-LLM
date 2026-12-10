"""Mark reference words while proving ordinary positive states for the native post-wall check."""
import triton
import triton.language as tl


@triton.jit
def mark_validated_words(q, bitmap, uncertain, ny:tl.constexpr, nx:tl.constexpr, sf,
                         r0:tl.constexpr, r3:tl.constexpr, r4:tl.constexpr, limit:tl.constexpr,
                         EXACT:tl.constexpr, BLOCK:tl.constexpr):
    pid = tl.program_id(0)
    stripes = tl.cdiv(nx, BLOCK)
    row = pid // stripes
    x = (pid % stripes) * BLOCK + tl.arange(0, BLOCK)
    active = x < nx
    i = row * nx + x
    a = tl.load(q + i, active, 0)
    u = tl.load(q + sf + i, active, 0)
    v = tl.load(q + 2 * sf + i, active, 0)
    w = tl.load(q + 3 * sf + i, active, 0)
    e = tl.load(q + 4 * sf + i, active, 0)
    if EXACT:
        transverse = (u == 0) & (v == 0)
    else:
        transverse = ((u & 0x7fffffffffffffff) <= limit) & ((v & 0x7fffffffffffffff) <= limit)
    reference = (a == r0) & (w == r3) & (e == r4) & transverse
    shifts = tl.arange(0,BLOCK) % 32
    packed = tl.sum(tl.reshape((active & ~reference).to(tl.uint32) << shifts, (BLOCK//32,32)), 1)
    word = (pid % stripes) * (BLOCK//32) + tl.arange(0,BLOCK//32)
    tl.store(bitmap + row * tl.cdiv(nx,32) + word, packed, word < tl.cdiv(nx,32))

    # Share the sufficient positivity bound used by WallValidityProof. For
    # uncertain cells the caller executes the complete original local check.
    rho = a.to(tl.float64,bitcast=True)
    en = e.to(tl.float64,bitcast=True)
    mx = u.to(tl.float64,bitcast=True)
    my = v.to(tl.float64,bitcast=True)
    mz = w.to(tl.float64,bitcast=True)
    ordinary = (rho >= 2.**-30) & (rho <= 2.**30) & (en >= 2.**-30) & (en <= 2.**30)
    strong = (2.*rho*en) > (1.+2.**-36)*(mx*mx + my*my + mz*mz)
    if tl.max((active & ~(ordinary & strong)).to(tl.int32), 0):
        tl.atomic_or(uncertain, 1, sem='relaxed')


@triton.jit
def copy_retained(q, target, ny:tl.constexpr, nx:tl.constexpr,
                  sf, df, dz, dy, OMIT:tl.constexpr, BLOCK:tl.constexpr):
    pid = tl.program_id(0)
    stripes = tl.cdiv(nx, BLOCK)
    row = pid // stripes
    x = (pid % stripes) * BLOCK + tl.arange(0,BLOCK)
    y, z = row % ny, row // ny
    keep = x < nx
    for i in tl.static_range(len(OMIT)):
        b = OMIT[i]
        inside = (x >= b[0]) & (x < b[1]) & (y >= b[2]) & (y < b[3]) & (z >= b[4]) & (z < b[5])
        keep = keep & ~inside
    source, dest = row*nx+x, z*dz+y*dy+x
    for k in tl.static_range(5):
        value = tl.load(q + k*sf + source, keep, 0)
        tl.store(target + k*df + dest, value, keep)
