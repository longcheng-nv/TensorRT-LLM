"""Pressure bounds for an exact no-op in sequential Cartesian DC sweeps."""
from functools import lru_cache
from itertools import product
from sys import float_info


def reference_pressure_band(gamma, safe_ratio):
    band = min(0.125, safe_ratio / 8.0)
    reference = 1.0 / gamma
    low, high = reference * (1 - band), reference * (1 + band)
    if safe_ratio < 64 * float_info.epsilon or not 1e-145 <= low <= high <= 1e145:
        return 1.0, 0.0
    return low, high


def _face_bit(axis, side):
    return 1 << (1 + 2 * axis + int(side > 0))


class SweepDependencies:
    """Rank witnesses for the old pressure entering each X, Y, then Z sweep.

    A Y pencil may have been updated by X at either endpoint. A Z pencil
    can have received both X and Y updates. Expanding the initial witnesses
    in earlier directions covers these dependencies, including process edges.
    Every interval tested here uses the same FP64 reference band.
    """

    def __init__(self, layout):
        def neighbors(coords, direction):
            vals = {coords[direction]}
            n = layout.partitions[direction]
            for delta in (-1, 1):
                pos = coords[direction] + delta
                if 0 <= pos < n or "xyz"[direction] in layout.periodic:
                    vals.add(pos % n)
            return vals

        def witnesses(coords, axis):
            ranges = [neighbors(coords, j) if j < axis else (coords[j],) for j in range(3)]
            return tuple(layout.rank_at(pos) for pos in product(*ranges))

        self.rules = []
        for axis in range(3):
            center = witnesses(layout.coords, axis)
            faces = {}
            for side in (-1, 1):
                if layout.peer(axis, side) is None:
                    continue
                other = list(layout.coords)
                other[axis] = (other[axis] + side) % layout.partitions[axis]
                opposite = witnesses(other, axis)
                faces[side] = (center, _face_bit(axis, side), opposite, _face_bit(axis, -side))
            self.rules.append((center, faces))

    def decide(self, invalid):
        decisions = []
        for ranks, faces in self.rules:
            quiet_faces = frozenset(
                side for side, (here, bit, other, other_bit) in faces.items()
                if all(not invalid[r] & bit for r in here)
                and all(not invalid[r] & other_bit for r in other)
            )
            quiet_axis = len(quiet_faces) == len(faces) and all(not invalid[r] & 1 for r in ranks)
            decisions.append((quiet_axis, quiet_faces))
        return decisions


@lru_cache(maxsize=16)
def initial_pressure_certificate(device):
    import cupy as cp
    from .brick_dc import _SOURCE

    return cp.RawKernel(_SOURCE + r"""
extern "C" __global__ void initial_certificate(const double* q,double* p,Index n,
    double gm,int nx,int ny,int nz,double lo,double hi,int* invalid) {
    int bits=0;
    for(Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x; i<n; i+=Index(gridDim.x)*blockDim.x) {
        double value=pressure(q[i],q[n+i],q[2*n+i],q[3*n+i],q[4*n+i],gm);
        p[i]=value;
        if(!(value>=lo && value<=hi)) {
            int x=i%nx, y=(i/nx)%ny, z=i/(Index(nx)*ny);
            bits |= 1 | ((x<6)<<1) | ((x>=nx-6)<<2) | ((y<6)<<3) |
                    ((y>=ny-6)<<4) | ((z<6)<<5) | ((z>=nz-6)<<6);
        }
    }
    __shared__ int warp_bits[8];
    for(int d=16;d;d/=2)bits |= __shfl_down_sync(0xffffffffu,bits,d);
    if((threadIdx.x&31)==0)warp_bits[threadIdx.x/32]=bits;
    __syncthreads();
    if(threadIdx.x<32) {
        bits=threadIdx.x<8?warp_bits[threadIdx.x]:0;
        for(int d=16;d;d/=2)bits |= __shfl_down_sync(0xffffffffu,bits,d);
        if(threadIdx.x==0 && bits)atomicOr(invalid,bits);
    }
}
""", "initial_certificate", options=("--std=c++11", "--fmad=false"))
