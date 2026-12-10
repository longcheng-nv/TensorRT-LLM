"""Contract the native fourth-, fifth- and sixth-order terms on uniform or stretched metrics."""
from fractions import Fraction
from functools import lru_cache
from math import comb

from .energy_viscosity import HYPER_ORDERS, HYPER_WEIGHTS


@lru_cache(maxsize=4)
def difference_weights(difference_order=1, stretched=False):
    """Coefficient of mu[i+d] * (f[i+r+1]-f[i+r]) for each r and d."""
    width = 13 if stretched else 7
    coefficients = [[Fraction(0) for _ in range(width)] for _ in range(12)]
    for order, weight in zip(HYPER_ORDERS, HYPER_WEIGHTS):
        c = [(-1)**(order-1-n) * comb(order-1, n) for n in range(order)]
        exact_weight = Fraction.from_float(weight)
        for j in range(order+1):
            adjoint = (c[j-1] if j else 0) - (c[j] if j < order else 0)
            mu_index = 3 + order//2 - j
            for n, forward in enumerate(c):
                row = coefficients[6+n-j]
                value = -exact_weight * adjoint * forward
                if order % 2 and stretched:
                    row[7+mu_index] += value
                elif order % 2:
                    row[mu_index] += value / 2
                    row[mu_index+1] += value / 2
                else:
                    row[mu_index] += value
    if difference_order == 4:
        # L_4 f is [-1, 3, -3, 1] applied to four adjacent first differences.
        # Exact deconvolution leaves nine L_4 values and 21 nonzero weights.
        forward = (-1, 3, -3, 1)
        reduced = [[Fraction(0) for _ in range(width)] for _ in range(9)]
        for r, row in enumerate(coefficients):
            for d, val in enumerate(row):
                previous = sum(forward[n]*reduced[r-n][d] for n in range(1, 4) if 0 <= r-n < len(reduced))
                if r < len(reduced):
                    reduced[r][d] = previous-val
                elif previous != val:
                    raise ValueError('The native hyper term has no common fourth difference')
        coefficients = reduced
    elif difference_order != 1:
        raise ValueError('Expected first or fourth differences')
    return tuple(tuple(map(float, row)) for row in coefficients)


def build_response(step, inverse, fourth, stretched):
    import cutlass
    import cutlass.cute as cute

    coefficients = difference_weights(4 if fourth else 1, stretched)
    width = len(coefficients[0])
    taps = len(coefficients)
    RN = cute.math.RoundingMode.NEAREST_EVEN

    @cute.jit
    def response(u, v, w, kinetic, temp, mu, odd, center, h, den, zero):
        viscosities = [mu[center + (d-3)*step] for d in range(7)]
        if cutlass.const_expr(stretched):
            viscosities += [odd[center + (d-3)*step] for d in range(6)]
        fields = (u, v, w, kinetic, temp)
        totals = [zero for _ in range(5)]
        for r in cutlass.range_constexpr(taps):
            coef = zero
            for d in cutlass.range_constexpr(width):
                if cutlass.const_expr(coefficients[r][d] != 0.0):
                    coef = cute.math.fma(cutlass.Float64(coefficients[r][d]), viscosities[d], coef)
            left = center + (r-6)*step
            if cutlass.const_expr(fourth):
                totals = [cute.math.fma(coef, fields[f][left], totals[f]) for f in range(5)]
            else:
                totals = [cute.math.fma(coef, fields[f][left+step] - fields[f][left], totals[f]) for f in range(5)]
        if cutlass.const_expr(stretched):
            return (totals[0]/h, totals[1]/h, totals[2]/h, totals[3]/h, (totals[4]/h)/den)
        else:
            scale = cutlass.Float64(inverse*inverse)
            return (cute.math.mul(totals[0],scale,rounding=RN), cute.math.mul(totals[1],scale,rounding=RN),
                    cute.math.mul(totals[2],scale,rounding=RN), cute.math.mul(totals[3],scale,rounding=RN),
                    cute.math.mul(totals[4],scale,rounding=RN)/den)

    @cute.jit
    def forward4(field, row):
        a = field[row+step]-field[row]
        b = field[row+2*step]-field[row+step]
        c = field[row+3*step]-field[row+2*step]
        d = field[row+4*step]-field[row+3*step]
        # The ordinary fourth-order forward pass uses these same FP64 products
        # and FMA sequence when the optimized literal coefficients are enabled.
        acc = cute.math.mul(cutlass.Float64(3.0), b, rounding=RN)
        acc = cute.math.fma(cutlass.Float64(-1.0), a, acc)
        acc = cute.math.fma(cutlass.Float64(-3.0), c, acc)
        return cute.math.fma(cutlass.Float64(1.0), d, acc)

    return response, forward4
