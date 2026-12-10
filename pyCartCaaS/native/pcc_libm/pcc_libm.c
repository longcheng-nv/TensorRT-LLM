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

#include <stdint.h>

/* Nonperiodic three-point delta on a uniform axis or fine plateau. Returning
   zero delegates invalid coordinates/plateau checks to the Python diagnostic. */
int pcc_delta3_axis(const double *xyz, size_t n, int dim, const double *axis,
                    size_t length, double h, int plateau, int64_t *indices, double *weights) {
    if (!(h > 0.) || !isfinite(h)) return 0;
    for (size_t i = 0; i < n; ++i) {
        const double point = xyz[3*i + dim];
        double coord = (point - axis[0]) / h;
        if (plateau) {
            size_t lo = 0, hi = length - 1;
            while (hi-lo > 1) {
                size_t mid = lo + (hi-lo)/2;
                if (point < axis[mid]) hi = mid;
                else lo = mid;
            }
            coord = (double)lo + (point-axis[lo])/h;
        }
        if (!isfinite(coord) || fabs(coord) >= 0x1p62) return 0;
        int64_t first = (int64_t)ceil(coord-1.5);
        for (int j = 0; j < 4; ++j) {
            int64_t k = first+j;
            double r = fabs((double)k-coord), phi = 0.;
            if (r < .5) phi = (1.+sqrt((-3.*r)*r + 1.))/3.;
            else if (r < 1.5) phi = (5.-3.*r-sqrt(-3.*pow(1.-r,2.)+1.))/6.;
            if (phi > 1.e-15) {
                if (k < 0 || (uint64_t)k >= length) return 0;
                if (plateau && fabs(axis[k]-(point+((double)k-coord)*h)) > 1.e-8*h) return 0;
            } else phi = 0.;
            indices[4*i+j] = k;
            weights[4*i+j] = phi;
        }
    }
    return 1;
}
