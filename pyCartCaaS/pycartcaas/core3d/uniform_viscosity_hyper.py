"""Symmetric thirteen-point hyperviscous operator when all seven viscosities are equal."""
from fractions import Fraction
from math import comb

from .energy_viscosity import HYPER_ORDERS, HYPER_WEIGHTS


def symmetric_weights():
    """Six positive spatial offsets of -sum_k w_k D_k^T D_k."""
    return tuple(sum(Fraction.from_float(w)*(-1)**(s+1)*comb(2*k,k-s)
                     for k,w in zip(HYPER_ORDERS,HYPER_WEIGHTS) if s<=k)
                 for s in range(1,7))


def build(step,inverse):
    import cutlass
    import cutlass.cute as cute
    weights=tuple(map(float,symmetric_weights()))
    rounding=cute.math.RoundingMode.NEAREST_EVEN

    @cute.jit
    def uniform(mu,center):
        value=mu[center]
        matches=True
        for k in cutlass.range_constexpr(1,4):
            matches=matches & (mu[center-k*step]==value) & (mu[center+k*step]==value)
        return matches

    @cute.jit
    def response(u,v,w,kinetic,temp,mu,center,den,zero):
        fields=(u,v,w,kinetic,temp)
        values=[field[center] for field in fields]
        delta=[zero for _ in range(5)]
        for k in cutlass.range_constexpr(1,7):
            for f in cutlass.range_constexpr(5):
                a=fields[f][center+k*step]-values[f]
                b=fields[f][center-k*step]-values[f]
                delta[f]=cute.math.fma(cutlass.Float64(weights[k-1]),a+b,delta[f])
        scale=cute.math.mul(mu[center],cutlass.Float64(inverse*inverse),rounding=rounding)
        for f in cutlass.range_constexpr(5):
            delta[f]=cute.math.mul(delta[f],scale,rounding=rounding)
        return (delta[0],delta[1],delta[2],delta[3],delta[4]/den)
    return uniform,response
