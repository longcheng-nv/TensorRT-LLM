/* Element-wise glibc libm calls over float64 arrays for the IB pose builder (core2d/ib.py distribution_1d), the same
   functions CPython's math.pow / math.asin / math.cos call, without the per-element Python frompyfunc overhead.
   Built with -fno-builtin -fno-fast-math -ffp-contract=off so GCC neither folds pow(x, 2) into x*x nor substitutes
   vector (libmvec) variants: every element is one scalar libm call, bit-identical to the math module. */
#include <math.h>
#include <stddef.h>

void pcc_pow_scalar_exponent(const double *x, double y, double *out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = pow(x[i], y);
}

void pcc_asin(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = asin(x[i]);
}

void pcc_cos(const double *x, double *out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = cos(x[i]);
}
