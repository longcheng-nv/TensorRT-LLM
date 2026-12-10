"""Device assembly of compact delta operators from the reference per-axis weights.

For large nonperiodic normal projections the root builds all columns, and participating
nonroots build only columns inside their z slab. The packed bitmap and tensor products
are implemented in ib_stencil_gpu. Full-velocity root projection also supports the
opt-in devpose builder on uniform axes when the root owns the complete support.
Both paths preserve positive entries in marker/z/y/x order. Oversize boxes use the
host builder. Complete normal rows are checked against the constant partition.
"""
from __future__ import annotations

import math

import numpy as np


def axis_part(points, axes, areas, distribution_flag=105, periodic_axes=(), local_spacing=None):
    """Exact host 1-D weights shared with the reference delta builder."""
    from .ib import delta_axis_weights
    xyz, spacing, indices, weights = delta_axis_weights(points, axes, areas, distribution_flag,
                                                         periodic_axes, local_spacing)
    nx, ny, nz = map(len, xyz)
    width = weights[0].shape[1]
    bounds = []
    for axis in (2, 1, 0):
        kept = indices[axis][weights[axis] > 0]
        bounds.append((int(kept.min()), int(kept.max())) if kept.size else (0, 0))
    dvol = float(np.prod(spacing))
    return {"count": len(points), "width": width, "shape": (nz, ny, nx), "xyz": xyz, "spacing": spacing,
            "indices": indices, "weights": weights, "bounds": tuple(bounds), "dvol": dvol,
            "surface_volumes": np.asarray(areas, dtype=np.float64)*np.cbrt(dvol), "periodic": bool(periodic_axes)}


def prepare_pose_part(inputs, time, geometry=None):
    """The root's prefetch builder under IB-10: prepare_pose's rigid motion (same statements) and axis_part."""
    from .ib_geometry_prefetch import pose_geometry
    if not math.isfinite(time):
        raise ValueError("Boundary time must be finite")
    if geometry is None:
        points, normals, velocity = pose_geometry(inputs, time)
    else:
        points, normals, velocity = geometry
    part = axis_part(points, inputs.axes, inputs.areas, distribution_flag=inputs.distribution_flag,
                     periodic_axes=inputs.periodic_axes, local_spacing=inputs.local_spacing)
    return dict(points=points, normals=normals, wall_velocity=velocity, _device_part=part, _pose_time=float(time),
                _root_prepared=None)


def prepare_normal_pose(inputs, time, geometry=None):
    """Keep the global marker order but prepare only influential rows on a nonroot."""
    from .ib_geometry_prefetch import _lite_pose, owned_marker_rows, pose_geometry
    if not math.isfinite(time):
        raise ValueError("Boundary time must be finite")
    points, normals, velocity = pose_geometry(inputs, time) if geometry is None else geometry
    rows = None
    if inputs.local_normal_slab:
        start = inputs.owned_z_start
        rows = owned_marker_rows(points, inputs.axes[2], inputs.distribution_flag, (), inputs.local_spacing,
                                 start, start + inputs.local_shape[0])
        if not len(rows):
            return _lite_pose(inputs, points, normals, velocity)
    selected = slice(None) if rows is None else rows
    part = axis_part(points[selected], inputs.axes, inputs.areas[selected], inputs.distribution_flag,
                     local_spacing=inputs.local_spacing)
    return dict(points=points, normals=normals, wall_velocity=velocity, _device_part=part,
                _normal_rows=rows, _root_prepared=None)


_SOURCE = r'''
extern "C" __global__ void pose_count(const long long n, const int w, const double* __restrict__ wx,
    const double* __restrict__ wy, const double* __restrict__ wz, long long* __restrict__ counts) {
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    long long c = 0;
    for (int a = 0; a < w; ++a) {
        const double za = wz[i * w + a];
        for (int b = 0; b < w; ++b) {
            const double zy = za * wy[i * w + b];
            for (int d = 0; d < w; ++d) {
                const double v = zy * wx[i * w + d];
                if (v > 0.) ++c;
            }
        }
    }
    counts[i] = c;
}

extern "C" __global__ void pose_mark(const long long n, const int w, const double* __restrict__ wx,
    const double* __restrict__ wy, const double* __restrict__ wz, const long long* __restrict__ ix,
    const long long* __restrict__ iy, const long long* __restrict__ iz, const long long z0, const long long y0,
    const long long x0, const long long by, const long long bx, unsigned char* __restrict__ mask) {
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    for (int a = 0; a < w; ++a) {
        const double za = wz[i * w + a];
        const long long lz = iz[i * w + a] - z0;
        for (int b = 0; b < w; ++b) {
            const double zy = za * wy[i * w + b];
            const long long lzy = lz * by + (iy[i * w + b] - y0);
            for (int d = 0; d < w; ++d) {
                const double v = zy * wx[i * w + d];
                if (v > 0.) mask[lzy * bx + (ix[i * w + d] - x0)] = 1;
            }
        }
    }
}

extern "C" __global__ void pose_fill(const long long n, const int w, const double* __restrict__ wx,
    const double* __restrict__ wy, const double* __restrict__ wz, const long long* __restrict__ ix,
    const long long* __restrict__ iy, const long long* __restrict__ iz, const long long z0, const long long y0,
    const long long x0, const long long by, const long long bx, const long long* __restrict__ indptr,
    const long long* __restrict__ rank, double* __restrict__ data, int* __restrict__ columns) {
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    long long p = indptr[i];
    for (int a = 0; a < w; ++a) {
        const double za = wz[i * w + a];
        const long long lz = iz[i * w + a] - z0;
        for (int b = 0; b < w; ++b) {
            const double zy = za * wy[i * w + b];
            const long long lzy = lz * by + (iy[i * w + b] - y0);
            for (int d = 0; d < w; ++d) {
                const double v = zy * wx[i * w + d];
                if (v > 0.) {
                    data[p] = v;
                    columns[p] = (int)(rank[lzy * bx + (ix[i * w + d] - x0)] - 1);
                    ++p;
                }
            }
        }
    }
}

// NumPy's pairwise_sum (loops_utils.h.src) for a contiguous float64 run.
__device__ double numpy_pairwise(const double* a, long long n) {
    if (n < 8) {
        double res = -0.0;
        for (long long i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        long long i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    long long n2 = n / 2;
    n2 -= n2 % 8;
    return numpy_pairwise(a, n2) + numpy_pairwise(a + n2, n - n2);
}

// SciPy's csr.sum(axis=1) = np.add.reduceat(data, indptr[nonempty]): the first entry, plus the pairwise sum of
// the rest (one addition); an empty row sums to 0.
extern "C" __global__ void pose_row_sums(const long long n, const int* __restrict__ indptr,
    const double* __restrict__ data, double* __restrict__ sums) {
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const long long s = indptr[i], e = indptr[i + 1];
    if (e == s) { sums[i] = 0.; return; }
    double first = data[s];
    first += numpy_pairwise(data + s + 1, e - s - 1);
    sums[i] = first;
}
'''

_KERNELS = {}


def _kernels(cp):
    key = (id(cp), cp.cuda.Device().id)
    if key not in _KERNELS:
        # No FMA can form (products and sums are separate expressions); --fmad=false states it.
        module = cp.RawModule(code=_SOURCE, options=('--std=c++11', '--fmad=false'))
        _KERNELS[key] = {name: module.get_function(name) for name in ('pose_count', 'pose_mark', 'pose_fill',
                                                                       'pose_row_sums')}
    return _KERNELS[key]


class DeviceDeltaOperators:
    """ib.DeltaOperators3D for a pose assembled on the root's GPU: cupyx CSR interpolation and transpose,
    device active-cell coordinates, host active-cell indices, host partition error, host volumes."""
    device_resident = True

    def __init__(self, interpolation, transpose, active_indices, active_indices_device, active_coordinates,
                 cell_volume, surface_volumes, shape, partition_error):
        self.interpolation = interpolation
        self._transpose = transpose
        self.active_indices = active_indices
        self.active_indices_device = active_indices_device
        self.active_coordinates = active_coordinates
        self.cell_volume = cell_volume
        self.surface_volumes = surface_volumes
        self.shape = shape
        self.partition_error = partition_error
        self._spreading = None

    @property
    def interpolation_transpose(self):
        return self._transpose

    @property
    def spreading(self):
        """build_delta_operators' spreading (transpose with data * surface_volumes/dvol per row), on the device."""
        if self._spreading is None:
            import cupy as cp
            import cupyx.scipy.sparse as cs
            t = self._transpose
            factor = cp.asarray(self.surface_volumes / self.cell_volume)
            self._spreading = cs.csr_matrix((t.data * factor[t.indices], t.indices.copy(), t.indptr.copy()),
                                            shape=t.shape)
        return self._spreading

    @property
    def gram(self):
        raise NotImplementedError("IB-10 device poses are used with the IB-9 device Gram only")


def assemble(cp, part, *, max_box_bytes=1 << 30):
    """Device operators of one pose from axis_part's output (current CuPy device and stream). None when the pose is
    outside IB-10's scope (the caller then builds the CPU pose)."""
    import cupyx.scipy.sparse as cs
    if part["periodic"]:
        return None
    n, w = part["count"], part["width"]
    nz, ny, nx = part["shape"]
    (z0, z1), (y0, y1), (x0, x1) = part["bounds"]
    bz, by, bx = z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1
    if bz * by * bx > max_box_bytes or n * w ** 3 >= 2 ** 31:
        return None
    k = _kernels(cp)
    ix, iy, iz = (cp.asarray(np.ascontiguousarray(a)) for a in part["indices"])
    wx, wy, wz = (cp.asarray(np.ascontiguousarray(a)) for a in part["weights"])
    grid, block = ((n + 255) // 256,), (256,)
    counts = cp.empty(n, dtype=cp.int64)
    k['pose_count'](grid, block, (np.int64(n), np.int32(w), wx, wy, wz, counts))
    indptr64 = cp.zeros(n + 1, dtype=cp.int64)
    cp.cumsum(counts, out=indptr64[1:])
    mask = cp.zeros(bz * by * bx, dtype=cp.uint8)
    box = (np.int64(z0), np.int64(y0), np.int64(x0), np.int64(by), np.int64(bx))
    k['pose_mark'](grid, block, (np.int64(n), np.int32(w), wx, wy, wz, ix, iy, iz, *box, mask))
    rank = cp.cumsum(mask, dtype=cp.int64)
    cells = cp.flatnonzero(mask)
    sizes = cp.stack([indptr64[-1], rank[-1] if rank.size else cp.zeros((), cp.int64)]).get()   # one host read
    nnz, active_count = int(sizes[0]), int(sizes[1])
    if nnz >= 2 ** 31 or active_count >= 2 ** 31:
        return None
    data = cp.empty(nnz, dtype=cp.float64)
    columns = cp.empty(nnz, dtype=cp.int32)
    k['pose_fill'](grid, block, (np.int64(n), np.int32(w), wx, wy, wz, ix, iy, iz, *box, indptr64, rank, data,
                                 columns))
    indptr = indptr64.astype(cp.int32)
    interpolation = cs.csr_matrix((data, columns, indptr), shape=(n, active_count))
    transpose = interpolation.T.tocsr()
    lz, remainder = cp.divmod(cells, by * bx)
    ly, lx = cp.divmod(remainder, bx)
    gz, gy, gx = lz + z0, ly + y0, lx + x0
    active = (gz * ny + gy) * nx + gx
    xyz = [cp.asarray(axis) for axis in part["xyz"]]
    coordinates = cp.ascontiguousarray(cp.stack((xyz[0][gx], xyz[1][gy], xyz[2][gz]), axis=1))
    sums = cp.empty(n, dtype=cp.float64)
    k['pose_row_sums'](grid, block, (np.int64(n), indptr, data, sums))
    error = cp.max(cp.abs(sums - 1)) if n else cp.zeros((), cp.float64)
    host_error = float(error.get())
    host_active = active.get()
    return DeviceDeltaOperators(interpolation, transpose, host_active, active, coordinates, part["dvol"],
                                part["surface_volumes"], part["shape"], host_error)


def finish_device_pose(cp, prepared, inputs):
    """Complete a prepared pose on the current device, or request the CPU memory fallback."""
    part = prepared["_device_part"]
    if "_normal_rows" in prepared:
        from .ib_stencil_gpu import compact_stencil, coordinates
        rows = prepared["_normal_rows"]
        start, stop = inputs.owned_ranges[inputs.rank]
        compact = compact_stencil(cp, part, (start, stop) if rows is not None else None)
        if compact is None:
            return None
        matrix, ids = compact
        if rows is not None:
            from .ib_geometry_prefetch import LiteOperators, _lite_pose
            import cupyx.scipy.sparse as cs
            pose = _lite_pose(inputs, prepared["points"], prepared["normals"], prepared["wall_velocity"])
            if not ids.size:
                return pose
            # Restore the global marker order expected by the impulse broadcast.
            indptr = cp.zeros(len(inputs.areas) + 1, dtype=cp.int32)
            indptr[cp.asarray(rows + 1)] = cp.diff(matrix.indptr)
            cp.cumsum(indptr, dtype=cp.int32, out=indptr)
            local = cs.csr_matrix((matrix.data, matrix.indices, indptr), shape=(len(inputs.areas), ids.size))
            active = ids.get()
            owned = active - start * inputs.local_shape[1] * inputs.local_shape[2]
            constants = pose["operators"]
            pose.update(operators=LiteOperators(constants.cell_volume, constants.surface_volumes, active),
                        _local_positions=np.arange(len(active), dtype=np.intp), local_interpolation=local,
                        _local_transpose=local.T.tocsr(), local_active_indices=owned,
                        _local_zyx=np.unravel_index(owned, inputs.local_shape))
            return pose
        sums = cp.empty(part["count"], cp.float64)
        _kernels(cp)["pose_row_sums"](((len(sums)+255)//256,), (256,),
                                      (np.int64(len(sums)), matrix.indptr, matrix.data, sums))
        error = float(cp.max(cp.abs(sums - 1)).get())
        operators = DeviceDeltaOperators(matrix, matrix.T.tocsr(), ids.get(), ids, coordinates(cp, ids, part),
                                         part["dvol"], part["surface_volumes"], part["shape"], error)
    else:
        operators = assemble(cp, part)
    if operators is None:
        return None
    if operators.partition_error > 1e-10:
        raise ValueError(f"Delta interpolation does not preserve a constant: error {operators.partition_error:.3e}")
    plane = part["shape"][1] * part["shape"][2]
    rank_positions = []
    for start, stop in inputs.owned_ranges:
        first, last = np.searchsorted(operators.active_indices, (start*plane, stop*plane))
        rank_positions.append(np.arange(first, last, dtype=np.intp))
    positions = rank_positions[inputs.rank]
    local = operators.interpolation
    local_t = operators.interpolation_transpose
    if len(positions) != local.shape[1]:
        if "_normal_rows" not in prepared:
            return None
        first, last = np.searchsorted(operators.active_indices,
            np.asarray(inputs.owned_ranges[inputs.rank], dtype=np.int64) * plane)
        # Slice contiguous active rows of the transpose, including an empty root slab.
        local_t = local_t[int(first):int(last)]
        local = local_t.T.tocsr()
    active = operators.active_indices[positions] - inputs.owned_z_start*plane
    return dict(points=prepared["points"], normals=prepared["normals"], wall_velocity=prepared["wall_velocity"],
                operators=operators, interpolation=operators.interpolation, spreading=None,
                _rank_positions=rank_positions, _local_positions=positions,
                local_interpolation=local, _local_transpose=local_t,
                local_active_indices=active, _local_zyx=np.unravel_index(active, inputs.local_shape),
                _root_prepared=None)


__all__ = ["DeviceDeltaOperators", "axis_part", "assemble", "finish_device_pose", "prepare_pose_part"]
