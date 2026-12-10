"""Collapse constant-coefficient viscous and high-order terms on a Cartesian line."""
def build(step):
    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def gradient(field, i, a, b, c, inverse):
        value=a*(field[i+step]-field[i-step])
        value=value+b*(field[i+2*step]-field[i-2*step])
        value=value+c*(field[i+3*step]-field[i-3*step])
        return value*inverse

    @cute.jit
    def laplacian(field, i):
        # Paired differences annihilate exactly constant words without a large center coefficient.
        center=field[i]
        first=(field[i+step]-center)+(field[i-step]-center)
        second=(field[i+2*step]-center)+(field[i-2*step]-center)
        third=(field[i+3*step]-center)+(field[i-3*step]-center)
        return cutlass.Float64(1.5)*first-cutlass.Float64(3./20.)*second+cutlass.Float64(1./90.)*third

    return gradient,laplacian
