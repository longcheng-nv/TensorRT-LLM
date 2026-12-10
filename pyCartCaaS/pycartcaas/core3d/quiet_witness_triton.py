"""Five current conserved words suffice to reject a previously observed failing spatial operand."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["offset"])
def check_site(q, rejected, offset, sf, r0:tl.constexpr, r3:tl.constexpr, r4:tl.constexpr, EXACT:tl.constexpr):
    a = tl.load(q+offset).to(tl.int64, bitcast=True)
    u = tl.load(q+sf+offset)
    v = tl.load(q+2*sf+offset)
    w = tl.load(q+3*sf+offset).to(tl.int64, bitcast=True)
    e = tl.load(q+4*sf+offset).to(tl.int64, bitcast=True)
    if EXACT:
        transverse = (u.to(tl.int64, bitcast=True) == 0) & (v.to(tl.int64, bitcast=True) == 0)
    else:
        transverse = (tl.abs(u) <= 1.e-48) & (tl.abs(v) <= 1.e-48)
    tl.store(rejected, (~((a==r0) & (w==r3) & (e==r4) & transverse)).to(tl.int32))
