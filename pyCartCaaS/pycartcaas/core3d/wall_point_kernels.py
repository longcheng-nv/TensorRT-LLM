"""FP64 pointwise operations around the original sparse wall operators."""
from functools import lru_cache

import numpy as np


_SOURCE = r"""
extern "C" __global__ void probe(int n,const double* q,const long long* map,double gamma,
                                 double* primitive,unsigned* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const double* cell=q+5*map[i];
    double* row=primitive+5LL*i;
    double density=cell[0],kinetic=0.;
    row[0]=density;
    bool valid=isfinite(density)&&density>0.&&isfinite(cell[4]);
    #pragma unroll
    for(int k=1;k<=3;++k) {
        double mom=cell[k],vel=mom/density;
        valid=valid&&isfinite(mom);
        row[k]=vel;
        kinetic+=mom*vel;
    }
    double e=cell[4]-.5*kinetic,p=(gamma-1.)*e;
    row[4]=gamma*p/density;
    // A nearly cancelling pressure uses the reference reduction and decision.
    if(!valid || !isfinite(kinetic) || !(e>1.e-14*(fabs(cell[4])+.5*fabs(kinetic))) || !(p>0.))
        atomicExch(bad,1u);
}
extern "C" __global__ void shear(int n,double* q,const long long* map,const double* grid,
                                 double volume,double* energy) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double* cell=q+5*map[i];
    double work=0.;
    #pragma unroll
    for(int k=0;k<3;++k) {
        double delta=grid[3LL*i+k]/volume,m=cell[1+k];
        work+=(m+.5*delta)*delta;
        cell[1+k]=m+delta;
    }
    energy[i]=work/cell[0];
    cell[4]+=energy[i];
}
extern "C" __global__ void normal_inputs(int n,const double* q,const long long* map,double* rho,
                                         double* m,double* energy,double* velocity) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const double* cell=q+5*map[i];
    double r=cell[0];
    rho[i]=r;energy[i]=cell[4];
    #pragma unroll
    for(int k=0;k<3;++k) {
        long long v=3LL*i+k;
        m[v]=cell[k+1];velocity[v]=cell[k+1]/r;
    }
}
extern "C" __global__ void normal_update(int n,double* q,const long long* map,const double* rho,
        const double* m,const double* energy,const double* dm,double* de,double* velocity) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double* cell=q+5*map[i];
    double before=0.,after=0.,r=rho[i];
    #pragma unroll
    for(int k=0;k<3;++k) {
        long long v=3LL*i+k;
        double a=m[v],b=a+dm[v];
        before+=a*a;after+=b*b;
        cell[1+k]=b;velocity[v]=b/r;
    }
    de[i]=(after-before)/(2.*r);
    cell[4]=energy[i]+de[i];
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    # The original array operations round their products before the reductions.
    m=cp.RawModule(code=_SOURCE, options=('--fmad=false',))
    return {name:m.get_function(name) for name in ('probe','shear','normal_inputs','normal_update')}


def _run(name,q,indices,*args):
    n=len(indices)
    if n:
        _kernels(q.device.id)[name](((n+255)//256,),(256,),(np.int32(n),q,indices,*args))


def probe_and_status(cp,q,indices,gamma):
    fields=cp.empty((len(indices),5),q.dtype)
    bad=cp.zeros(1,cp.uint32)
    _run('probe',q,indices,np.float64(gamma),fields,bad)
    return fields, bad


def probe_values(cp,q,indices,gamma):
    fields, bad = probe_and_status(cp,q,indices,gamma)
    return None if bool(bad[0]) else fields


@lru_cache(maxsize=16)
def _normal_rhs_kernel(device,warp):
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void normal_rhs(int rows,const int* start,const int* column,
        const double* coeff,const double* grid_velocity,const double* wall_velocity,
        const double* normal,double* rhs) {
        const int thread=blockIdx.x*blockDim.x+threadIdx.x;
        const int lane=WARP ? threadIdx.x%32 : 0,row=WARP ? thread/32 : thread;
        if(row>=rows) return;
        double u=0.,v=0.,w=0.;
        for(int e=start[row]+lane;e<start[row+1];e+=WARP ? 32 : 1) {
            const double* g=grid_velocity+3LL*column[e];
            u+=coeff[e]*g[0];v+=coeff[e]*g[1];w+=coeff[e]*g[2];
        }
        #if WARP
        for(int d=16;d;d/=2){
            u+=__shfl_down_sync(0xffffffff,u,d);
            v+=__shfl_down_sync(0xffffffff,v,d);
            w+=__shfl_down_sync(0xffffffff,w,d);
        }
        #endif
        if(lane==0){
            const double* wall=wall_velocity+3LL*row;
            const double* n=normal+3LL*row;
            rhs[row]=(n[0]*(wall[0]-u)+n[1]*(wall[1]-v))+n[2]*(wall[2]-w);
        }
    }""","normal_rhs",options=("--fmad=false",f"-DWARP={int(warp)}"))


def normal_rhs(cp,interpolation,grid_velocity,wall_velocity,normals,warp):
    """Interpolate three components and contract the projection RHS in one kernel."""
    rows=interpolation.shape[0]
    result=cp.empty(rows,dtype=cp.float64)
    if rows:
        threads=256 if warp else 64
        markers=threads//32 if warp else threads
        _normal_rhs_kernel(cp.cuda.Device().id,warp)(((rows+markers-1)//markers,),(threads,),(
            np.int32(rows),interpolation.indptr,interpolation.indices,interpolation.data,
            cp.ascontiguousarray(grid_velocity),cp.ascontiguousarray(wall_velocity),
            cp.ascontiguousarray(normals),result))
    return result


def shear_energy(cp,q,indices,grid,volume):
    energy=cp.empty(len(indices),q.dtype)
    _run('shear',q,indices,cp.ascontiguousarray(grid),np.float64(volume),energy)
    return energy


def normal_inputs(cp,q,indices):
    n=len(indices)
    rho,energy=cp.empty(n,q.dtype),cp.empty(n,q.dtype)
    momenta,velocity=cp.empty((n,3),q.dtype),cp.empty((n,3),q.dtype)
    _run('normal_inputs',q,indices,rho,momenta,energy,velocity)
    return rho,momenta,energy,velocity


def normal_update(cp,q,indices,rho,m,energy,dm,velocity):
    de=cp.empty(len(indices),q.dtype)
    _run('normal_update',q,indices,rho,m,energy,cp.ascontiguousarray(dm),de,velocity)
    return de
