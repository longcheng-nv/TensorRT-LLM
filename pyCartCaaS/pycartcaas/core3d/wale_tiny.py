"""Prove that the original FP64 WALE numerator rounds to zero for a tiny gradient."""


def build():
    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def zero_invariant(gradient, scale):
        # Positive finite scale, including +0. Negative zero and nonfinite
        # values retain the native branch and its original IEEE signs.
        valid = scale.bitcast(cutlass.Uint64) < cutlass.Uint64(0x7ff0000000000000)
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                bits = gradient[i][j].bitcast(cutlass.Uint64)
                exponent = cutlass.Uint32(bits >> 32) & cutlass.Uint32(0x7ff00000)
                valid = valid & (exponent < cutlass.Uint32((1023-192) << 20))
        # max |G| < 2^-192 implies |(G²)ij| < 2^-382, each
        # deviator entry < 2^-379, and Sd:Sd < 2^-754. Even rounding
        # upward at each bound leaves (Sd:Sd)^1.5 below half the least
        # FP64 subnormal. Either native denominator branch gives +0.
        return valid

    return zero_invariant
