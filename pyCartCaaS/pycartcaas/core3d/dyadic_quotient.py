"""Exact cell and face quotients in tiles that cross dyadic and stretched mesh rows."""


def build(fallback, helpers):
    import cutlass
    import cutlass.cute as cute
    from .energy_cute import _keep

    full = helpers[{1: 'full', 4: 'full_fast', 5: 'native_full'}[fallback]]
    rn = cute.math.RoundingMode.NEAREST_EVEN

    @cute.jit
    def divide(x,d,signed_inverse,mixed,zero,tiny,huge,aux):
        reciprocal=cute.math.abs(signed_inverse)
        value=cute.math.mul(x,reciprocal,rounding=rn)
        if mixed!=zero:
            if signed_inverse>zero:
                _keep()
                value=full(x,d,reciprocal,mixed,zero,tiny,huge,aux)
            elif cutlass.const_expr(fallback==4):
                # The original mixed-CTA vote checks even a dyadic lane. Keep
                # its retry flag, including a NaN numerator on that lane.
                ax=cute.math.abs(x)
                if (~((ax>=tiny)&(ax<=huge))) & (x!=zero):
                    _keep()
                    aux[0]=cutlass.Int32(1)
        return value
    return divide
