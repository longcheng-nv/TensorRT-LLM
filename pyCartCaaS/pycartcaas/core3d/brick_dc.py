"""Device pressure sensor and sparse conservative DC updates on a Cartesian padded block."""

from functools import lru_cache
import numpy as np

from ..core2d.dc_filter import DC_DETECTOR, DC_STENCILS
from .mesh import is_wall_mesh, mesh_axes

_SOURCE = r"""
typedef long long Index;
__device__ Index at(Index i,int c,int shift,int n,Index stride) {
    int k=c+shift;
    if(k<0)k+=n;
    if(k>=n)k-=n;
    return i+(k-c)*stride;
}
__device__ double pressure(double r,double x,double y,double z,double e,double gm) {
    #if UNIT_DENSITY
    if(r==1.)return gm*(e-.5*((x*x+y*y)+z*z));
    #endif
    return gm*(e-.5*((x*(x/r)+y*(y/r))+z*(z/r)));
}
extern "C" __global__ void initial(const double* q,double* p,Index n,double gm) {
    Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)p[i]=pressure(q[i],q[n+i],q[2*n+i],q[3*n+i],q[4*n+i],gm);
}
extern "C" __global__ void detect(const double* p,double* sigma,Index n,int len,Index stride,
    int first,int global,int periodic,double threshold,double cm,double c0,double cp) {
    Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int c=(i/stride)%len;
    double ll=p[at(i,c,-2,len,stride)], l=p[at(i,c,-1,len,stride)], r=p[at(i,c,1,len,stride)],
           rr=p[at(i,c,2,len,stride)], center=p[i];
    double dp=(cm*l+c0*center)+cp*r;
    double a=dp-((cm*center+c0*r)+cp*rr),b=dp-((cm*ll+c0*l)+cp*center);
    double v=1.-threshold/(.5*(a*a+b*b)/(center*center)+1e-16);
    v=isnan(v)?v:fmin(1.,fmax(0.,v));
    sigma[i]=(periodic || (c+first>=2 && c+first<global-2))?v:v*0.;
}
extern "C" __global__ void proposals(const double* q,const double* s,double* next,unsigned char* active,
    Index n,int len,Index stride,int first,int global,int periodic,const double* metric,int weighted,
    double scale,double w0,double w1,double w2,double w3) {
    Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int c=(i/stride)%len;
    Index l=at(i,c,-1,len,stride),r=at(i,c,1,len,stride);
    int face=c+first,prev=((c+len-1)%len)+first;
    if(!periodic && c==0 && first==0)prev=-1;
    double a=(periodic || (prev>=3 && prev<global-4)) ? .5*(s[l]+s[i])*scale : 0.;
    double b=(periodic || (face>=3 && face<global-4)) ? .5*(s[i]+s[r])*scale : 0.;
    bool change=a!=0. || b!=0.;
    active[i]=change;
    if(!change)return;
    Index ll=at(i,c,-2,len,stride),rr=at(i,c,2,len,stride);
    for(int v=0;v<5;++v) {
        const double* f=q+v*n;
        double fl=((w0*f[ll]+w1*f[l])+w2*f[i])+w3*f[r];
        double fr=((w0*f[l]+w1*f[i])+w2*f[r])+w3*f[rr];
        double updated=f[i]-(b*fr-a*fl);
        next[v*n+i]=weighted ? f[i]+metric[c]*(updated-f[i]) : updated;
    }
}
extern "C" __global__ void commit(double* q,double* p,const double* next,const unsigned char* active,
    Index n,double gm,int update_p) {
    Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n || !active[i])return;
    double a[5];
    #pragma unroll
    for(int v=0;v<5;++v){a[v]=next[v*n+i];q[v*n+i]=a[v];}
    if(update_p)p[i]=pressure(a[0],a[1],a[2],a[3],a[4],gm);
}
"""


@lru_cache(maxsize=16)
def _kernels(device, unit_density=False):
    import cupy as cp

    mod = cp.RawModule(code=_SOURCE, options=("--std=c++11", "--fmad=false", f"-DUNIT_DENSITY={int(unit_density)}"))
    return tuple(
        mod.get_function(k) for k in ("initial", "detect", "proposals", "commit")
    )


class SparseBrickDC:
    def __init__(self, config, ext, shape, device, storage=None):
        import cupy as cp

        self.cp, self.device, self.config = cp, device, config
        self.ext = ext
        self.n = int(np.prod(shape[-3:]))
        self.shape = shape
        self.grid = ((self.n + 255) // 256,)
        if storage is None:
            self.pressure, self.sensor = (
                cp.empty(self.n, dtype=cp.float64) for _ in range(2)
            )
            self.mask = cp.empty(self.n, cp.uint8)
            self.proposed = cp.empty(5 * self.n, cp.float64)
        else:
            if self.n > storage.n:
                raise ValueError("Shared DC storage is too small")
            self.pressure = storage.pressure[: self.n]
            self.sensor = storage.sensor[: self.n]
            self.mask = storage.mask[: self.n]
            self.proposed = storage.proposed[: 5 * self.n]
        self.weighted = is_wall_mesh(config.mesh)
        self.metrics = (
            [
                cp.asarray(axis.metric.min() / axis.metric_slice(a, b - a))
                for axis, (a, b) in zip(mesh_axes(config), ext)
            ]
            if self.weighted
            else [np.uint64(0)] * 3
        )
        self.kernels = _kernels(device.index)

    def __call__(self, field, directions=(0, 1, 2)):
        import torch

        cp = self.cp
        c = self.config
        nz, ny, nx = field.shape[-3:]
        if not field.is_contiguous() or tuple(field.shape) != tuple(self.shape):
            raise ValueError(
                "The sparse DC workspace requires the current contiguous padded shape"
            )
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            q = cp.from_dlpack(field)
            initial, detect, propose, commit = self.kernels
            n = np.int64(self.n)
            gm = np.float64(c.gamma - 1.0)
            initial(self.grid, (256,), (q, self.pressure, n, gm))
            for j in directions:
                length, stride, total = (
                    (nx, ny, nz)[j],
                    (1, nx, nx * ny)[j],
                    (c.nx, c.ny, c.nz)[j],
                )
                common = (
                    n,
                    np.int32(length),
                    np.int64(stride),
                    np.int32(self.ext[j][0]),
                    np.int32(total),
                    np.int32("xyz"[j] in c.periodic_axes),
                )
                detect(
                    self.grid,
                    (256,),
                    (
                        self.pressure,
                        self.sensor,
                        *common,
                        np.float64(c.dc_filter_threshold),
                        *map(np.float64, DC_DETECTOR),
                    ),
                )
                propose(
                    self.grid,
                    (256,),
                    (
                        q,
                        self.sensor,
                        self.proposed,
                        self.mask,
                        *common,
                        self.metrics[j],
                        np.int32(self.weighted),
                        np.float64(c.dc_filter_scale),
                        *map(np.float64, DC_STENCILS[2]),
                    ),
                )
                commit(
                    self.grid,
                    (256,),
                    (
                        q,
                        self.pressure,
                        self.proposed,
                        self.mask,
                        n,
                        gm,
                        np.int32(j != directions[-1]),
                    ),
                )
        return field
