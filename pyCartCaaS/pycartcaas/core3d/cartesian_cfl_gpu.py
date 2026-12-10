"""FP64 rank-local CFL maxima and tiled D6/WALE diffusivity reduction."""

from functools import lru_cache
from math import prod

import numpy as np
import torch

from .mesh import metric_spacing
from .sgs import model_constant, width_factors


_SOURCE = r"""
constexpr int BX=16,BY=8,BZ=4,R=3,CORE=BX*BY*BZ;
constexpr int XF=2*R*BY*BZ,YF=BX*2*R*BZ,SLOTS=CORE+XF+YF+BX*BY*2*R;
using idx_t=long long;
__device__ double neg_inf(){return __longlong_as_double(-4503599627370496LL);}
__device__ double maximum(double a,double b) {return isnan(a)||isnan(b) ? a+b : fmax(a,b);}
__device__ double block_max(double a){
    __shared__ double warps[8];
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(int off=16;off;off/=2)a=maximum(a,__shfl_down_sync(0xffffffffu,a,off));
    if(!lane)warps[warp]=a;
    __syncthreads();
    a=threadIdx.x<8 ? warps[lane] : neg_inf();
    for(int off=16;off;off/=2)a=maximum(a,__shfl_down_sync(0xffffffffu,a,off));
    __syncthreads();
    return a;
}
__device__ double molecular(double temp,double mu,double t0,double s){
    #if SUTHERLAND
    return (mu*pow(temp,1.5))*(t0+s)/(t0*temp+s);
    #else
    return temp*0.+mu;
    #endif
}
extern "C" __global__ void rates(const double* q,idx_t n,const double* ref,
        double gamma,double mu,double t0,double s,double hx,double hy,double hz,double* partial){
    double peak[4]={neg_inf(),neg_inf(),neg_inf(),neg_inf()};
    for(idx_t i=idx_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=idx_t(blockDim.x)*gridDim.x){
        double r=q[i],mx=q[n+i],my=q[2*n+i],mz=q[3*n+i],e=q[4*n+i],v[4];
        if (r==ref[0] && mx==ref[1] && my==ref[2] && mz==ref[3] && e==ref[4]){
            #pragma unroll
            for(int j=0;j<4;j++)v[j]=ref[j+5];
        } else{
            double u=mx/r,w=my/r,h=mz/r;
            double p=(gamma-1.)*(e-.5*((mx*u+my*w)+mz*h));
            double temp=gamma*p/r,c=sqrt(temp);
            v[0]=(fabs(u)+c)/hx;v[1]=(fabs(w)+c)/hy;v[2]=(fabs(h)+c)/hz;
            v[3]=molecular(temp,mu,t0,s)/r;
        }
        #pragma unroll
        for(int j=0;j<4;j++)peak[j]=maximum(peak[j],v[j]);
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        double out=block_max(peak[j]);
        if(!threadIdx.x)partial[j*gridDim.x+blockIdx.x]=out;
    }
}
__device__ int wrap(int v,int n){return v>=0 && v<n ? v : ((v%n)+n)%n;}
__device__ int slot(int x,int y,int z){
    if(x<0 || x>=BX)return CORE+(z*BY+y)*2*R+(x<0?x+R:R+x-BX);
    if(y<0 || y>=BY)return CORE+XF+(z*2*R+(y<0?y+R:R+y-BY))*BX+x;
    if(z<0 || z>=BZ)return CORE+XF+YF+((z<0?z+R:R+z-BZ)*BY+y)*BX+x;
    return (z*BY+y)*BX+x;
}
__device__ void coordinates(int s,int& x,int& y,int& z){
    if(s<CORE){x=s%BX;y=s/BX%BY;z=s/(BX*BY);return;}
    s-=CORE;
    if(s<XF){x=s%(2*R);x=x<R?x-R:BX+x-R;y=s/(2*R)%BY;z=s/(2*R*BY);return;}
    s-=XF;
    if(s<YF){x=s%BX;y=s/BX%(2*R);y=y<R?y-R:BY+y-R;z=s/(BX*2*R);return;}
    s-=YF;x=s%BX;y=s/BX%BY;z=s/(BX*BY);z=z<R?z-R:BZ+z-R;
}
__device__ double eddy(const double g[3][3],double delta2,double c2){
    double s01=.5*(g[0][1]+g[1][0]),s02=.5*(g[0][2]+g[2][0]),s12=.5*(g[1][2]+g[2][1]);
    double ss=((g[0][0]*g[0][0]+g[1][1]*g[1][1])+g[2][2]*g[2][2])+2.*((s01*s01+s02*s02)+s12*s12);
    double g2[3][3];
    #pragma unroll
    for(int i=0;i<3;i++){
        #pragma unroll
        for(int j=0;j<3;j++)g2[i][j]=(g[i][0]*g[0][j]+g[i][1]*g[1][j])+g[i][2]*g[2][j];
    }
    double tr=((g2[0][0]+g2[1][1])+g2[2][2])/3.;
    double a=g2[0][0]-tr,b=g2[1][1]-tr,c=g2[2][2]-tr;
    double d=.5*(g2[0][1]+g2[1][0]),e=.5*(g2[0][2]+g2[2][0]),f=.5*(g2[1][2]+g2[2][1]);
    double sd=((a*a+b*b)+c*c)+2.*((d*d+e*e)+f*f);
    double root=sqrt(sd),num=sd*root,den=ss*ss*sqrt(ss)+sd*sqrt(root);
    return den>0. ? (c2*delta2)*(num/den) : num*0.;
}
extern "C" __global__ void wale(const double* q,int nx,int ny,int nz,
        int ox,int oy,int oz,int lx,int ly,int lz,int periodic,
        const double* hx,const double* hy,const double* hz,const double* fx,const double* fy,const double* fz,
        double gamma,double mu,double t0,double s,double c2,double ur,double vr,double wr,double* partial
        #if WITH_RATES
        ,double cx,double cy,double cz,const double* ref,int region
        #endif
        ){
    // Only axial neighbors enter a D6 gradient. Never allocate the box's unused edges/corners.
    __shared__ double vel[3][SLOTS];
    int bx=(lx+BX-1)/BX,by=(ly+BY-1)/BY;
    int x0=ox+BX*(blockIdx.x%bx),y0=oy+BY*((blockIdx.x/bx)%by),z0=oz+BZ*(blockIdx.x/(bx*by));
    int qx=nx,qy=ny,qz=nz,sx=0,sy=0,sz=0;
    #if WITH_RATES
    // Region 1 reads the contiguous owned field while the six-cell halo is
    // transferred. Region 2 writes the complementary blocks from the padded field.
    const bool deep=(!ox || x0>=ox+3) && (ox+lx==nx || min(x0+BX,ox+lx)+3<=ox+lx)
                    && (!oy || y0>=oy+3) && (oy+ly==ny || min(y0+BY,oy+ly)+3<=oy+ly)
                    && (!oz || z0>=oz+3) && (oz+lz==nz || min(z0+BZ,oz+lz)+3<=oz+lz);
    if((region==1 && !deep) || (region==2 && deep))return;
    if(region==1){qx=lx;qy=ly;qz=lz;sx=ox;sy=oy;sz=oz;}
    double wave[4]={neg_inf(),neg_inf(),neg_inf(),neg_inf()};
    #endif
    idx_t n=idx_t(qx)*qy*qz;
    bool moving=false;
    for(int k=threadIdx.x;k<SLOTS;k+=blockDim.x){
        int x,y,z;coordinates(k,x,y,z);
        idx_t i=(idx_t(wrap(z0+z-sz,qz))*qy+wrap(y0+y-sy,qy))*qx+wrap(x0+x-sx,qx);
        double r=q[i],u=q[n+i]/r,v=q[2*n+i]/r,w=q[3*n+i]/r;
        vel[0][k]=u;vel[1][k]=v;vel[2][k]=w;
        moving|=u!=ur || v!=vr || w!=wr;
    }
    int active=__syncthreads_or(moving);
    double best=neg_inf();
    for(int k=threadIdx.x;k<CORE;k+=blockDim.x){
        int x=k%BX,y=k/BX%BY,z=k/(BX*BY);
        int xx=x0+x,yy=y0+y,zz=z0+z;
        if(xx>=ox+lx || yy>=oy+ly || zz>=oz+lz)continue;
        idx_t i=(idx_t(zz-sz)*qy+(yy-sy))*qx+(xx-sx);
        double nu_t=0.;
        if(active){
            double grad[3][3];
            #pragma unroll
            for(int j=0;j<3;j++){
                int dx=(j==0),dy=(j==1),dz=(j==2);
                int c=j==0?xx:j==1?yy:zz, size=j==0?nx:j==1?ny:nz;
                bool rim=!(periodic&(1<<j)) && (c<3 || c>=size-3);
                double h=j==0?hx[xx]:j==1?hy[yy]:hz[zz];
                #pragma unroll
                for(int v=0;v<3;v++){
                    const double* a=vel[v];
                    double d1=a[slot(x+dx,y+dy,z+dz)]-a[slot(x-dx,y-dy,z-dz)];
                    double d2=a[slot(x+2*dx,y+2*dy,z+2*dz)]-a[slot(x-2*dx,y-2*dy,z-2*dz)];
                    double d3=a[slot(x+3*dx,y+3*dy,z+3*dz)]-a[slot(x-3*dx,y-3*dy,z-3*dz)];
                    grad[v][j]=rim ? 0. : ((.75*d1-.15*d2)+(1./60.)*d3)/h;
                }
            }
            nu_t=eddy(grad,(fx[xx]*fy[yy])*fz[zz],c2);
        }
        double r=q[i],p=(gamma-1.)*(q[4*n+i]-.5*((q[n+i]*vel[0][k]+q[2*n+i]*vel[1][k])+q[3*n+i]*vel[2][k]));
        double temp=gamma*p/r,visc=molecular(temp,mu,t0,s);
        double value=(visc+r*nu_t)/r;
        #if WITH_RATES
        double rates[4];
        if(r==ref[0] && q[n+i]==ref[1] && q[2*n+i]==ref[2] && q[3*n+i]==ref[3] && q[4*n+i]==ref[4]){
            #pragma unroll
            for(int j=0;j<4;j++)rates[j]=ref[5+j];
        }else{
            double sound=sqrt(temp);
            rates[0]=(fabs(vel[0][k])+sound)/cx;rates[1]=(fabs(vel[1][k])+sound)/cy;
            rates[2]=(fabs(vel[2][k])+sound)/cz;rates[3]=visc/r;
        }
        #pragma unroll
        for(int j=0;j<4;j++)wave[j]=maximum(wave[j],rates[j]);
        #endif
        best=maximum(best,value);
    }
    best=block_max(best);
    #if WITH_RATES
    if(!threadIdx.x)partial[4*gridDim.x+blockIdx.x]=best;
    #pragma unroll
    for(int j=0;j<4;j++){
        double v=block_max(wave[j]);
        if(!threadIdx.x)partial[j*gridDim.x+blockIdx.x]=v;
    }
    #else
    if(!threadIdx.x)partial[blockIdx.x]=best;
    #endif
}
"""


@lru_cache(maxsize=8)
def kernels(device, sutherland, joint=False):
    import cupy as cp

    mod = cp.RawModule(
        code=_SOURCE,
        options=(
            "--std=c++17",
            "--fmad=false",
            f"-DSUTHERLAND={int(sutherland)}",
            f"-DWITH_RATES={int(joint)}",
        ),
    )
    return mod.get_function("rates"), mod.get_function("wale")


class CFLReductions:
    def __init__(self, solver, mode="both"):
        import cupy as cp

        self.cp = cp
        q = solver.state.q
        self.device = q.device
        self.local_fallback = solver._local_cfl
        self.wale_fallback = solver._max_diffusivity
        self.solver = solver
        cfg = solver.config
        self.rate_kernel, self.wale_kernel = kernels(
            q.device.index, cfg.viscosity_law == "sutherland"
        )
        self.constants = tuple(
            map(
                np.float64,
                (
                    cfg.gamma,
                    cfg.viscosity,
                    cfg.temperature_ref,
                    cfg.sutherland_temperature,
                ),
            )
        )
        self.spacing = tuple(map(np.float64, solver._cfl_spacing))
        reference = solver.reference
        self.reference = torch.cat(
            (reference.reshape(5), self.local_fallback(reference))
        )
        self.padded = solver.layout.padded_bounds(6)
        self.offset = tuple(
            a - lo for (a, b), (lo, hi) in zip(solver.layout.bounds, self.padded)
        )
        self.length = tuple(b - a for a, b in solver.layout.bounds)
        self.padded_shape = tuple(b - a for a, b in self.padded)
        local = solver.local_config
        factors = width_factors(local, q)[0]

        def axis_field(v, n):
            if isinstance(v, torch.Tensor):
                return v.reshape(-1).contiguous()
            return q.new_full((n,), v)

        metric = [
            metric_spacing(local, j, q) if local.mesh else local.spacing[j]
            for j in range(3)
        ]
        self.metrics = tuple(
            axis_field(v, n)
            for values in (metric, factors)
            for v, n in zip(values, self.padded_shape)
        )
        self.model_scale = np.float64(model_constant(cfg) ** 2)
        self.background = tuple(map(np.float64, cfg.velocity))
        self.periodic = np.int32(
            sum(1 << j for j in range(3) if "xyz"[j] in local.periodic_axes)
        )
        sms = cp.cuda.Device(q.device.index).attributes["MultiProcessorCount"]
        self.blocks = min((prod(self.length) + 255) // 256, 16 * sms)
        self.rate_workspace = q.new_empty((4, self.blocks))
        nx, ny, nz = self.length
        self.wale_blocks = ((nx + 15) // 16) * ((ny + 7) // 8) * ((nz + 3) // 4)
        self.wale_workspace = q.new_empty(self.wale_blocks)
        self.rate_calls = self.wale_calls = 0
        self.joint_calls = self.overlap_calls = 0
        self.joint_enabled = mode in ("joint", "overlap")
        self.joint_stream = None
        if self.joint_enabled:
            self.joint_kernel = kernels(
                q.device.index, cfg.viscosity_law == "sutherland", True
            )[1]
            self.joint_workspace = q.new_empty((5, self.wale_blocks))
            if mode == "overlap":
                self.joint_stream = torch.cuda.Stream(device=q.device)

    def components(self, q):
        if (
            q.device != self.device
            or q.dtype != torch.float64
            or tuple(q.shape) != (5, *reversed(self.length))
            or not q.is_contiguous()
        ):
            return self.local_fallback(q)
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
            self.rate_kernel(
                (self.blocks,),
                (256,),
                (
                    cp.from_dlpack(q),
                    np.int64(q[0].numel()),
                    cp.from_dlpack(self.reference),
                    *self.constants,
                    *self.spacing,
                    cp.from_dlpack(self.rate_workspace),
                ),
            )
        self.rate_calls += 1
        return self.rate_workspace.amax(dim=1)

    def diffusivity(self, q):
        if (
            q.device != self.device
            or q.dtype != torch.float64
            or tuple(q.shape) != (5, *reversed(self.padded_shape))
            or not q.is_contiguous()
        ):
            return self.wale_fallback(q)
        cp = self.cp
        sizes = tuple(map(np.int32, (*self.padded_shape, *self.offset, *self.length)))
        with cp.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
            self.wale_kernel(
                (self.wale_blocks,),
                (256,),
                (
                    cp.from_dlpack(q),
                    *sizes,
                    self.periodic,
                    *(cp.from_dlpack(v) for v in self.metrics),
                    *self.constants,
                    self.model_scale,
                    *self.background,
                    cp.from_dlpack(self.wale_workspace),
                ),
            )
        self.wale_calls += 1
        return self.wale_workspace.amax()

    def joint_supported(self, q):
        from .brick_halo import BrickExchange
        from .cartesian import CartesianSolver3D
        from .rhs_halo import RhsHaloExchange

        if getattr(
            self.solver._exchange, "__func__", None
        ) is not CartesianSolver3D._exchange or type(self.solver._volume_halo) not in (
            RhsHaloExchange,
            BrickExchange,
        ):
            return False
        return (
            self.joint_enabled
            and q.device == self.device
            and q.dtype == torch.float64
            and tuple(q.shape) == (5, *reversed(self.length))
            and q.is_contiguous()
            and self.solver._local_cfl == self.components
            and self.solver._max_diffusivity == self.diffusivity
        )

    def _joint_launch(self, field, region):
        cp = self.cp
        sizes = tuple(map(np.int32, (*self.padded_shape, *self.offset, *self.length)))
        with cp.cuda.ExternalStream(
            torch.cuda.current_stream(field.device).cuda_stream
        ):
            self.joint_kernel(
                (self.wale_blocks,),
                (256,),
                (
                    cp.from_dlpack(field),
                    *sizes,
                    self.periodic,
                    *(cp.from_dlpack(v) for v in self.metrics),
                    *self.constants,
                    self.model_scale,
                    *self.background,
                    cp.from_dlpack(self.joint_workspace),
                    *self.spacing,
                    cp.from_dlpack(self.reference),
                    np.int32(region),
                ),
            )

    def refresh(self, q):
        # Both kernels write disjoint CTA-indexed maxima. Join before reducing
        # or propagating an exception, so a retry cannot reuse live workspace.
        solver = self.solver
        main = torch.cuda.current_stream(q.device)
        stream = self.joint_stream
        if stream is None:
            padded = solver._exchange(solver._volume_halo, q)
            self._joint_launch(padded, 0)
        else:
            stream.wait_stream(main)
            try:
                with torch.cuda.stream(stream):
                    self._joint_launch(q, 1)
                padded = solver._exchange(solver._volume_halo, q)
                self._joint_launch(padded, 2)
            finally:
                main.wait_stream(stream)
            self.overlap_calls += 1
        self.joint_calls += 1
        return self.joint_workspace.amax(dim=1), padded
