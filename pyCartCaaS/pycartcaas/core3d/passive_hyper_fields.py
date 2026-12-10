"""Reduced uniform-metric viscosity response when three profiles are constant along a stencil."""
from .hyper_contraction import difference_weights


def build(step, inverse, axial):
    import cutlass
    import cutlass.cute as cute

    active=tuple(component for component in range(3) if component!=axial)
    coefficient=difference_weights(1)
    rn=cute.math.RoundingMode.NEAREST_EVEN

    @cute.jit
    def response(u,v,w,mu,center,zero):
        mu7=[mu[center+(d-3)*step] for d in range(7)]
        fields=(u,v,w)
        result=[zero for _ in range(3)]
        for k in cutlass.range_constexpr(12):
            weight=zero
            for d in cutlass.range_constexpr(7):
                if cutlass.const_expr(coefficient[k][d]!=0.0):
                    weight=cute.math.fma(cutlass.Float64(coefficient[k][d]),mu7[d],weight)
            left=center+(k-6)*step
            for f in cutlass.range_constexpr(2):
                j=active[f]
                delta=fields[j][left+step]-fields[j][left]
                result[j]=cute.math.fma(weight,delta,result[j])
        scale=cutlass.Float64(inverse*inverse)
        for f in cutlass.range_constexpr(2):
            j=active[f]
            result[j]=cute.math.mul(result[j],scale,rounding=rn)
        return result[0],result[1],result[2],zero,zero
    return response
