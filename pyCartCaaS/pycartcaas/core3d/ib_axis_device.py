"""Device FP64 three-point weights for nonperiodic WMLES stencils on a fine plateau."""

from functools import lru_cache
import os

import numpy as np

from .wall_axis_geometry import axis_metadata, device_axes

_SOURCE = r"""
extern "C" __global__ void weights3(int n, const double* pts,
        const double* x, const double* y, const double* z,
        int nx, int ny, int nz, double hx, double hy, double hz, int regular,
        long long* indices, double* weights, int* stats) {
#if PAIRED_POSES
    pts += 3LL*n*blockIdx.y;
    indices += 12LL*n*blockIdx.y;
    weights += 12LL*n*blockIdx.y;
    stats += 7*blockIdx.y;
#endif
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double product = 1.;
    bool bad = false;
    for (int dim = 0; dim < 3; ++dim) {
        const double* axis = dim == 0 ? x : (dim == 1 ? y : z);
        const int size = dim == 0 ? nx : (dim == 1 ? ny : nz);
        const double h = dim == 0 ? hx : (dim == 1 ? hy : hz);
        int lower = size, upper = -1;
        if (i < n) {
            const double point = pts[3LL*i+dim];
            double coord = (point-axis[0])/h;
            if (!(regular & (1 << dim))) {
                int lo = 0, hi = size-1;
                while (hi-lo > 1) {
                    const int mid = lo + (hi-lo)/2;
                    if (point < axis[mid]) hi = mid;
                    else lo = mid;
                }
                coord = lo + (point-axis[lo])/h;
            }
            if (!isfinite(coord) || fabs(coord) >= 0x1p62) {
                bad = true;
                coord = 0.;
            }
            const long long first = (long long)ceil(coord-1.5);
            double sum = 0.;
            for (int j = 0; j < 4; ++j) {
                const long long k = first+j;
                const double r = fabs(k-coord);
                double phi = 0.;
                if (r < .5) phi = (1.+sqrt((-3.*r)*r+1.))/3.;
                else if (r < 1.5) phi = (5.-3.*r-sqrt(-3.*((1.-r)*(1.-r))+1.))/6.;
                if (phi <= 1e-15) phi = 0.;
                if (phi > 0.) {
                    if (k < 0 || k >= size) bad = true;
                    else {
                        if (!(regular & (1 << dim)) && fabs(axis[k]-(point+(k-coord)*h)) > 1e-8*h) bad = true;
                        lower = min(lower,(int)k);
                        upper = max(upper,(int)k);
                    }
                }
                const long long out = ((long long)dim*n+i)*4+j;
                indices[out] = k;
                weights[out] = phi;
                sum += phi;
            }
            product *= sum;
        }
        for (int stride=16; stride>0; stride/=2) {
            lower = min(lower,__shfl_down_sync(0xffffffffu,lower,stride));
            upper = max(upper,__shfl_down_sync(0xffffffffu,upper,stride));
        }
        if (!(threadIdx.x & 31)) {
            atomicMin(stats+2*dim,lower);
            atomicMax(stats+2*dim+1,upper);
        }
    }
    if (__any_sync(0xffffffffu,bad || (i<n && fabs(product-1.) > 1e-10)) && !(threadIdx.x & 31))
        atomicExch(stats+6,1);
}
"""


@lru_cache(maxsize=16)
def _kernel(device,paired=False):
    import cupy as cp

    return cp.RawKernel(_SOURCE, "weights3", options=("--fmad=false",f"-DPAIRED_POSES={int(paired)}"))


def wall_axis_part(cp, points, axes, spacing):
    """Return the inputs to compact_stencil and check support and unit-sum on device."""
    return _axis_parts(cp,points,axes,spacing,paired=False)[0]


def paired_axis_parts(cp,points,axes,spacing):
    """Evaluate both rigid poses with independent bounding boxes and one host check."""
    return _axis_parts(cp,points,axes,spacing,paired=True)


def _axis_parts(cp,points,axes,spacing,paired):
    pts = (cp.asarray(points, dtype=cp.float64, order="C") if hasattr(points,"__cuda_array_interface__")
           else np.asarray(points, dtype=np.float64, order="C"))
    if not paired and (pts.ndim!=2 or pts.shape[1]!=3 or not len(pts)):
        raise ValueError("Wall points must be a nonempty (N,3) array")
    if paired and (pts.ndim!=3 or pts.shape[0]!=2 or pts.shape[2]!=3 or not pts.shape[1]):
        raise ValueError("Two poses must each have the same nonempty (N,3) points")
    n=pts.shape[-2]
    groups=2 if paired else 1
    if len(axes) != 3 or len(spacing) != 3 or n > np.iinfo(np.int32).max:
        raise ValueError(
            "Wall interpolation requires three axes and supported marker counts"
        )
    resident = os.getenv("PCC_WALL_RESIDENT_AXES") == "1"
    if resident:
        shape, regular, device_xyz = device_axes(cp, axes, spacing)
    else:
        shape, regular = axis_metadata(axes, spacing)
        device_xyz = tuple(cp.asarray(axis, dtype=cp.float64, order="C") for axis in axes)
    indices = cp.empty((groups,3,n,4),cp.int64)
    weights = cp.empty((groups,3,n,4),cp.float64)
    stats = cp.asarray([[shape[0],-1,shape[1],-1,shape[2],-1,0]]*groups,dtype=cp.int32)
    _kernel(cp.cuda.Device().id,paired)(
        ((n+127)//128,groups),
        (128,),
        (
            np.int32(n),
            cp.asarray(pts),
            *device_xyz,
            *map(np.int32, shape),
            *map(np.float64, spacing),
            np.int32(regular),
            indices,
            weights,
            stats,
        ),
    )
    limits = stats.get().tolist()
    if any(row[-1] for row in limits):
        raise ValueError(
            "Wall delta support must lie inside its uniform plateau and preserve a constant"
        )
    return [dict(
        count=n,
        width=4,
        shape=shape[::-1],
        xyz=axes,
        device_xyz=device_xyz if resident else None,
        indices=indices[k],
        weights=weights[k],
        periodic=False,
        bounds=tuple((row[i],row[i+1]) for i in (4,2,0)),
    ) for k,row in enumerate(limits)]
