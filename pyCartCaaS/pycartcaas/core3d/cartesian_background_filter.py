"""A Cartesian owned Fz(Fy(Fx)) sweep with shared xy tiles and a register z window."""
from functools import lru_cache

import numpy as np
import torch

from .mesh import is_wall_mesh, mesh_axes


_SOURCE = r"""
__device__ inline int mapped(int x,int n,int periodic) {
    if((unsigned)x<(unsigned)n)return x;
    if(!periodic)return max(0,min(n-1,x));
    int k=x%n;return k<0?k+n:k;
}
template<int MODE> __device__ inline double pass(double q,double a,double b,double c,double d,double e,double f,
                              bool active,double sigma,const double* metric,int point) {
    if(MODE) {
        double high=0.;
        if(active) {
            double near=__dadd_rn(a,b);
            double h=MODE==1?__fma_rn(-15.,near,__dmul_rn(20.,q)):__fma_rn(20.,q,__dmul_rn(-15.,near));
            high=__dmul_rn(__dsub_rn(__fma_rn(6.,__dadd_rn(c,d),h),__dadd_rn(e,f)),1./64.);
        }
        double filtered=__dsub_rn(q,__dmul_rn(sigma,high));
        return metric?__fma_rn(metric[point],__dsub_rn(filtered,q),q):filtered;
    }
    double high=0.;
    if(active) {
        double h=20.*q-15.*(a+b);
        h+=6.*(c+d);high=(h-(e+f))*(1./64.);
    }
    double filtered=q-sigma*high;
    return metric ? q+metric[point]*(filtered-q) : filtered;
}
__device__ inline bool omit(int x,int y,int z,int nx,int ny,int nz,int bx,int by,int bz,int cuts) {
#if FILTER_REGION
    bool interior=(!(cuts&1)||x>=3) && (!(cuts&2)||min(nx,x+bx)<=nx-3) &&
                  (!(cuts&4)||y>=3) && (!(cuts&8)||min(ny,y+by)<=ny-3) &&
                  (!(cuts&16)||z>=3) && (!(cuts&32)||min(nz,z+bz)<=nz-3);
    return FILTER_REGION==1 ? !interior : interior;
#else
    return false;
#endif
}
#if WARP_X
// A warp covers one x row. Its six outside neighbours are loaded by edge
// lanes and shuffled directly, leaving only x-filtered rows in shared memory.
extern "C" __global__ void stream_filter(const double* q,double* out,long long cs,long long zs,long long ys,long long xs,
        int px,int py,int pz,int nx,int ny,int nz,int fx,int fy,int fz,int periodic,double sigma,
        const double* mx,const double* my,const double* mz,int cuts) {
    constexpr int RY=TY+6;
    __shared__ double filtered[2][RY][32];
    int t=threadIdx.x,lane=t&31,warp=t>>5,bz=blockIdx.z%((nz+TZ-1)/TZ),field=blockIdx.z/((nz+TZ-1)/TZ);
    int xo=blockIdx.x*32,yo=blockIdx.y*TY,zo=bz*TZ,limit=min(TZ,nz-zo);
    if(omit(xo,yo,zo,nx,ny,nz,32,TY,TZ,cuts))return;
    int ox=xo+lane,oy=yo+warp,x=mapped(fx+ox,px,periodic&1),y=mapped(fy+oy,py,periodic&2);
    int xextra=mapped(fx+ox+(lane<3 ? 32 : -32),px,periodic&1);
    double p1=0.,p2=0.,p3=0.,p4=0.,p5=0.,p6=0.;
    for(int k=0;k<limit+6;++k) {
        int zz=mapped(fz+zo+k-3,pz,periodic&4);
        const double* plane=q+(long long)field*cs+zz*zs;
        int buf=k&1;
        #pragma unroll
        for(int j=warp;j<RY;j+=TY) {
            int yy=mapped(fy+yo+j-3,py,periodic&2);
            const double* row=plane+yy*ys;
            double v=row[x*xs],halo=0.;
            if(lane<3||lane>=29)halo=row[xextra*xs];
            double n1=__shfl_sync(0xffffffffu,lane>=31?halo:v,(lane-1)&31);
            double p_1=__shfl_sync(0xffffffffu,lane<1?halo:v,(lane+1)&31);
            double n2=__shfl_sync(0xffffffffu,lane>=30?halo:v,(lane-2)&31);
            double p_2=__shfl_sync(0xffffffffu,lane<2?halo:v,(lane+2)&31);
            double n3=__shfl_sync(0xffffffffu,lane>=29?halo:v,(lane-3)&31);
            double p_3=__shfl_sync(0xffffffffu,lane<3?halo:v,(lane+3)&31);
            filtered[buf][j][lane]=pass<MX>(v,n1,p_1,n2,p_2,n3,p_3,(periodic&1)||(x>=3&&x<px-3),sigma,mx,x);
        }
        __syncthreads();
        const double* v=&filtered[buf][warp+3][lane];
        double val=pass<MY>(v[0],v[-32],v[32],v[-64],v[64],v[-96],v[96],
                        (periodic&2)||(y>=3&&y<py-3),sigma,my,y);
        if(k>=6 && ox<nx && oy<ny) {
            int oz=zo+k-6,z=fz+oz;
            out[(((long long)field*nz+oz)*ny+oy)*nx+ox]=pass<MZ>(p3,p4,p2,p5,p1,p6,val,
                (periodic&4)||(z>=3&&z<pz-3),sigma,mz,z);
        }
        p6=p5;p5=p4;p4=p3;p3=p2;p2=p1;p1=val;
    }
}
#else
extern "C" __global__ void stream_filter(const double* q,double* out,long long cs,long long zs,long long ys,long long xs,
        int px,int py,int pz,int nx,int ny,int nz,int fx,int fy,int fz,int periodic,double sigma,
        const double* mx,const double* my,const double* mz,int cuts) {
    constexpr int RX=TX+6,RY=TY+6,T=TX*TY;
    __shared__ double raw[RY][RX], filtered[RY][TX];
    int t=threadIdx.x, lx=t%TX,ly=t/TX,bz=blockIdx.z%((nz+TZ-1)/TZ),field=blockIdx.z/((nz+TZ-1)/TZ);
    int xo=blockIdx.x*TX,yo=blockIdx.y*TY,zo=bz*TZ,limit=min(TZ,nz-zo);
    if(omit(xo,yo,zo,nx,ny,nz,TX,TY,TZ,cuts))return;
    int ox=xo+lx,oy=yo+ly,x=mapped(fx+ox,px,periodic&1),y=mapped(fy+oy,py,periodic&2);
    double p1=0.,p2=0.,p3=0.,p4=0.,p5=0.,p6=0.;
    for(int k=0;k<limit+6;++k) {
        int zz=mapped(fz+zo+k-3,pz,periodic&4);
        for(int it=t;it<RX*RY;it+=T) {
            int i=it%RX,j=it/RX;
            int xx=mapped(fx+xo+i-3,px,periodic&1),yy=mapped(fy+yo+j-3,py,periodic&2);
            raw[j][i]=q[(long long)field*cs+zz*zs+yy*ys+xx*xs];
        }
        __syncthreads();
        for(int it=t;it<RY*TX;it+=T) {
            int i=it%TX,j=it/TX;
            int xx=mapped(fx+xo+i,px,periodic&1);
            const double* v=&raw[j][i+3];
            filtered[j][i]=pass<MX>(v[0],v[-1],v[1],v[-2],v[2],v[-3],v[3],
                                (periodic&1)||(xx>=3&&xx<px-3),sigma,mx,xx);
        }
        __syncthreads();
        const double* v=&filtered[ly+3][lx];
        double val=pass<MY>(v[0],v[-TX],v[TX],v[-2*TX],v[2*TX],v[-3*TX],v[3*TX],
                        (periodic&2)||(y>=3&&y<py-3),sigma,my,y);
        if(k>=6 && ox<nx && oy<ny) {
            int oz=zo+k-6,z=fz+oz;
            out[(((long long)field*nz+oz)*ny+oy)*nx+ox]=pass<MZ>(p3,p4,p2,p5,p1,p6,val,
                (periodic&4)||(z>=3&&z<pz-3),sigma,mz,z);
        }
        p6=p5;p5=p4;p4=p3;p3=p2;p2=p1;p1=val;
        // The next raw tile is distinct from 'filtered'. Its load barrier
        // also protects this iteration's filtered reads before reuse.
    }
}
#endif
"""


@lru_cache(maxsize=24)
def _kernel(device,tile,contract,warp,rounding,region=0):
    import cupy as cp
    x,y,z=tile
    return cp.RawKernel(_SOURCE,"stream_filter",options=(
        "--std=c++17",f"-DTX={x}",f"-DTY={y}",f"-DTZ={z}",f"-DWARP_X={int(warp)}",
        f"-DFILTER_REGION={region}",
        *(f"-DM{a}={k}" for a,k in zip("XYZ",rounding)),
        "--fmad=true" if contract else "--fmad=false"))


@lru_cache(maxsize=16)
def _rounding_check(device):
    import cupy as cp
    code=_SOURCE.split("#if WARP_X",1)[0]+r"""
    extern "C" __global__ void check(const double* q,const double* reference,long long n,
          int size,long long stride,int periodic,double sigma,const double* metric,int* mismatch) {
        bool ok1=true,ok2=true;
        for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long long)gridDim.x*blockDim.x){
            int j=(i/stride)%size;
            long long origin=i-(long long)j*stride;
            double f[7];
            #pragma unroll
            for(int k=-3;k<=3;k++) f[k+3]=q[origin+(long long)mapped(j+k,size,periodic)*stride];
            bool active=periodic || (j>=3 && j<size-3);
            double u=pass<1>(f[3],f[2],f[4],f[1],f[5],f[0],f[6],active,sigma,metric,j);
            double v=pass<2>(f[3],f[2],f[4],f[1],f[5],f[0],f[6],active,sigma,metric,j);
            long long target=__double_as_longlong(reference[i]);
            ok1=ok1 && __double_as_longlong(u)==target; ok2=ok2 && __double_as_longlong(v)==target;
        }
        if(!__all_sync(0xffffffffu,ok1) && !(threadIdx.x&31)) atomicExch(mismatch,1);
        if(!__all_sync(0xffffffffu,ok2) && !(threadIdx.x&31)) atomicExch(mismatch+1,1);
    }"""
    return cp.RawKernel(code,"check",options=("--std=c++17","--fmad=false"))


class CartesianBackgroundFilter:
    def __init__(self,config,layout,device,tile=(16,8,16),contract=False,warp=False,two_pass=False):
        if warp and tile[0]!=32:raise ValueError("A shuffle tile requires 32 lanes in x")
        self.two_pass=two_pass
        self.rounding=(0,0,0)
        self.warp=warp
        self.tile=tile
        self.contract=contract
        self.sigma=config.filter_sigma
        padded=layout.padded_bounds(3)
        self.padded=tuple(hi-lo for lo,hi in padded)
        self.count=tuple(hi-lo for lo,hi in layout.bounds)
        self.first=tuple(lo-pad[0] for (lo,_),pad in zip(layout.bounds,padded))
        self.periodic=sum(1<<i for i,ch in enumerate("xyz") if ch in config.periodic_axes)
        self.face_mask = sum(1 << (2*i+s) for i in range(3) for s,d in enumerate((-1,1))
                             if layout.peer(i,d) is not None)
        self.interior_stream = None
        self.overlapped_calls = 0
        self.metrics=()
        if is_wall_mesh(config.mesh):
            self.metrics=tuple(torch.as_tensor(axis.metric.min()/axis.metric_slice(lo,hi-lo),
                              dtype=torch.float64,device=device) for axis,(lo,hi) in zip(mesh_axes(config),padded))

    def calibrate(self,scratch,passes):
        """Select FMA order per axis against every word of its compiled operator at this shape."""
        import cupy as cp
        if not scratch.is_contiguous() or scratch.dtype!=torch.float64:
            return False
        gen=torch.Generator(device=scratch.device)
        scratch.normal_(generator=gen.manual_seed(304741))
        selected=[]
        with cp.cuda.Device(scratch.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(scratch.device).cuda_stream):
            for j,op in enumerate(passes):
                reference=op(scratch)
                if not reference.is_contiguous() or reference.shape!=scratch.shape:
                    return False
                mismatch=cp.zeros(2,cp.int32)
                axis=3-j
                metric=self.metrics[j].data_ptr() if self.metrics else 0
                _rounding_check(scratch.device.index)((min(4096,(scratch.numel()+255)//256),),(256,),(
                    np.uint64(scratch.data_ptr()),np.uint64(reference.data_ptr()),np.int64(scratch.numel()),
                    np.int32(scratch.shape[axis]),np.int64(scratch.stride(axis)),np.int32(self.periodic&(1<<j)),
                    np.float64(self.sigma),np.uint64(metric),mismatch))
                bad=mismatch.get().tolist()
                if all(bad):
                    return False
                selected.append(2 if not bad[1] else 1)
                del reference
        self.rounding=tuple(selected)
        return True

    def _launch(self,q,output,region):
        import cupy as cp
        nx,ny,nz=self.count
        tx,ty,tz=self.tile
        grid=((nx+tx-1)//tx,(ny+ty-1)//ty,((nz+tz-1)//tz)*q.shape[0])
        owned=region==1
        shape,first=(self.count,(0,0,0)) if owned else (self.padded,self.first)
        assert q.dtype==torch.float64 and q.is_cuda and q.shape[1:]==shape[::-1]
        metric=tuple(v.data_ptr()+(offset*v.element_size() if owned else 0)
                     for v,offset in zip(self.metrics,self.first)) or (0,0,0)
        with cp.cuda.Device(q.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
            _kernel(q.device.index,self.tile,self.contract,self.warp,self.rounding,region)(grid,(tx*ty,),(
                np.uint64(q.data_ptr()),np.uint64(output.data_ptr()),*map(np.int64,q.stride()),
                *map(np.int32,(*shape,*self.count,*first,self.periodic)),
                np.float64(self.sigma),*map(np.uint64,metric),np.int32(self.face_mask)))

    def __call__(self,q):
        if self.two_pass and q.shape[0]*self.padded[2]<=65535 and (self.count[1]+7)//8<=65535:
            from .cartesian_filter_two_pass import xy_then_z
            return xy_then_z(self,q)
        output=q.new_empty((q.shape[0],*reversed(self.count)))
        self._launch(q,output,0)
        return output

    def during_exchange(self,q,exchange):
        # CTA selection is disjoint. Every deep output's complete 7x7x7
        # dependency cube lies in the owned register or at a physical edge.
        if not self.face_mask:
            return self(exchange())
        main=torch.cuda.current_stream(q.device)
        if self.interior_stream is None:
            self.interior_stream=torch.cuda.Stream(device=q.device)
        output=q.new_empty((q.shape[0],*reversed(self.count)))
        self.interior_stream.wait_stream(main)
        try:
            with torch.cuda.stream(self.interior_stream):
                q.record_stream(self.interior_stream)
                output.record_stream(self.interior_stream)
                self._launch(q,output,1)
            padded=exchange()
            self._launch(padded,output,2)
        finally:
            main.wait_stream(self.interior_stream)
        self.overlapped_calls+=1
        return output
