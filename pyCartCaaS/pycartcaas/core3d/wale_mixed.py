"""Optional FP32 evaluation of the local WALE tensor invariant on ordinary gradients."""


def build(normalized):
    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def invariant(g):
        half=cutlass.Float32(.5)
        two=cutlass.Float32(2.)
        m=cutlass.Float32(0.)
        x=[[cutlass.Float32(g[i][j]) for j in range(3)] for i in range(3)]
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                m=max(m,cute.math.abs(x[i][j]))
        good=(m>cutlass.Float32(2.**-85)) & (m<cutlass.Float32(2.**60))
        if cutlass.const_expr(not normalized):
            good=(m>cutlass.Float32(2.**-15)) & (m<cutlass.Float32(2.**15))
        ratio=cutlass.Float64(0.)
        if good:
            if cutlass.const_expr(normalized):
                inverse=cutlass.Float32(1.)/m
                x=[[x[i][j]*inverse for j in range(3)] for i in range(3)]
            a01=half*(x[0][1]+x[1][0])
            a02=half*(x[0][2]+x[2][0])
            a12=half*(x[1][2]+x[2][1])
            ss=((x[0][0]*x[0][0]+x[1][1]*x[1][1])+x[2][2]*x[2][2])+two*((a01*a01+a02*a02)+a12*a12)
            g2=[[(x[i][0]*x[0][j]+x[i][1]*x[1][j])+x[i][2]*x[2][j] for j in range(3)] for i in range(3)]
            tr=((g2[0][0]+g2[1][1])+g2[2][2])/cutlass.Float32(3.)
            d00,d11,d22=g2[0][0]-tr,g2[1][1]-tr,g2[2][2]-tr
            d01,d02,d12=half*(g2[0][1]+g2[1][0]),half*(g2[0][2]+g2[2][0]),half*(g2[1][2]+g2[2][1])
            sd=((d00*d00+d11*d11)+d22*d22)+two*((d01*d01+d02*d02)+d12*d12)
            root=cute.math.sqrt(sd)
            num=sd*root
            den=(ss*ss)*cute.math.sqrt(ss)+sd*cute.math.sqrt(root)
            # Preserve the native FP64 path on degenerate, exceptional or subnormal intermediates.
            good=(den>cutlass.Float32(2.**-100)) & (den<cutlass.Float32(2.**100)) & (num>cutlass.Float32(2.**-100))
            if good:
                ratio=cutlass.Float64(num/den)
                if cutlass.const_expr(normalized):
                    # The invariant is homogeneous of degree one in the gradient.
                    ratio=ratio*cutlass.Float64(m)
        return good,ratio

    return invariant
