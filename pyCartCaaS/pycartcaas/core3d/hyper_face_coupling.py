"""The six symmetric face couplings of the variable-viscosity hyperviscous quadratic form."""
from fractions import Fraction
from math import comb

from .energy_viscosity import HYPER_ORDERS,HYPER_WEIGHTS


def face_weights():
    """Coefficient of mu[i+r] in the off-diagonal (i,i+k), for k=1..6 and r=-3..3."""
    rows=[]
    for distance in range(1,7):
        weights=[Fraction(0) for _ in range(7)]
        for k,w in zip(HYPER_ORDERS,HYPER_WEIGHTS):
            for p in range(k-distance+1):
                coeff=(-1)**(distance+1)*comb(k,p)*comb(k,p+distance)*Fraction.from_float(w)
                shift=3+k//2-p
                if k%2:
                    weights[shift]+=coeff/2
                    weights[shift+1]+=coeff/2
                else:
                    weights[shift]+=coeff
        rows.append(tuple(weights))
    return tuple(rows)


def build(step,inverse):
    import cutlass
    import cutlass.cute as cute
    rows=tuple(tuple(map(float,row)) for row in face_weights())
    rounding=cute.math.RoundingMode.NEAREST_EVEN

    @cute.jit
    def strength(mu,index,distance:cutlass.Constexpr,zero):
        value=zero
        for k in cutlass.range_constexpr(7):
            if cutlass.const_expr(rows[distance-1][k]!=0.0):
                value=cute.math.fma(cutlass.Float64(rows[distance-1][k]),mu[index+(k-3)*step],value)
        return value

    @cute.jit
    def apply(u,v,w,kinetic,temp,mu,s1,s2,s3,s4,center,den,zero):
        M=(s1,s2,s3,s4)
        fields=(u,v,w,kinetic,temp)
        at=[f[center] for f in fields]
        result=[zero for _ in range(5)]
        for dist in cutlass.range_constexpr(1,7):
            left=center-dist*step
            if cutlass.const_expr(dist<=4):
                right_weight=M[dist-1][center]
                left_weight=M[dist-1][left]
            else:
                right_weight=strength(mu,center,dist,zero)
                left_weight=strength(mu,left,dist,zero)
            for f in cutlass.range_constexpr(5):
                result[f]=cute.math.fma(right_weight,fields[f][center+dist*step]-at[f],result[f])
                result[f]=cute.math.fma(left_weight,fields[f][left]-at[f],result[f])
        scale=cutlass.Float64(inverse*inverse)
        for f in cutlass.range_constexpr(5):
            result[f]=cute.math.mul(result[f],scale,rounding=rounding)
        return (result[0],result[1],result[2],result[3],result[4]/den)
    return strength,apply
