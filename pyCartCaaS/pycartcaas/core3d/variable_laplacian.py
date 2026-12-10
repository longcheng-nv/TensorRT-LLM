"""Merged D6 viscous derivative and the order-4/5/6 dissipation on a uniform axis."""


def build(step):
    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def face_weights(mu, e):
        # A pair (i,i+d) has exactly the same coefficient when viewed from either endpoint.
        m2,m1,mc=mu[e-2*step],mu[e-step],mu[e]
        p1,p2,p3=mu[e+step],mu[e+2*step],mu[e+3*step]
        w1=cutlass.Float64(1./120.)*(m2+p3)+cutlass.Float64(7./30.)*(m1+p2)+cutlass.Float64(61./120.)*(mc+p1)
        w2=-cutlass.Float64(1./40.)*(m1+p3)-cutlass.Float64(19./120.)*(mc+p2)+cutlass.Float64(13./60.)*p1
        w3=cutlass.Float64(1./72.)*(mc+p3)-cutlass.Float64(1./120.)*(p1+p2)
        w4=cutlass.Float64(1./240.)*((p1-p2)+(p3-p2))
        return w1,w2,w3,w4

    @cute.jit
    def apply(field,e,positive,negative):
        center=field[e]
        value=cutlass.Float64(0.)
        for d in cutlass.range_constexpr(4):
            value=value+positive[d]*(field[e+(d+1)*step]-center)
            value=value+negative[d]*(field[e-(d+1)*step]-center)
        return value

    return face_weights,apply
