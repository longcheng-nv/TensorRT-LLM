"""Material-order rigid motion and all three moving-wall targets on one CUDA stream."""
from functools import lru_cache

import numpy as np

from .ib import rotation_matrix


@lru_cache(maxsize=16)
def _motion_kernel(device, dot_mode, width_mode, selected=False):
    import cupy as cp
    return cp.RawKernel(r"""
    template<int mode> __device__ double dot3(const double* a,const double* b){
        if(mode==1)return __fma_rn(a[2],b[2],__fma_rn(a[1],b[1],a[0]*b[0]));
        if(mode==2)return __fma_rn(a[0],b[0],__fma_rn(a[1],b[1],a[2]*b[2]));
        return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
    }
    extern "C" __global__ void motion(int n,const double* radius,const double* normals,
        const int* group,const double* parameters,double hx,double hy,double hz,
        double probe,double stress,double* targets,double* direction,double* velocity
        #if SELECTED
        ,const long long* markers,int probe_end,int normal_end,long long material_count
        #endif
        ){
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=n)return;
        #if SELECTED
        long long source=markers[i];
        if(source<0 || source>=material_count){
            for(int j=0;j<3;++j){targets[3LL*i+j]=__longlong_as_double(0x7ff8000000000000ull);direction[3LL*i+j]=0.;}
            return;
        }
        #else
        int source=i;
        #endif
        const double* row=parameters+18LL*group[source];
        const double *omega=row+9,*translation=row+12,*center=row+15;
        double r[3],normal[3],position[3],absn[3],spacing[3]={hx,hy,hz};
        #pragma unroll
        for(int c=0;c<3;++c){
            r[c]=dot3<DOT_MODE>(radius+3LL*source,row+3*c);
            normal[c]=dot3<DOT_MODE>(normals+3LL*source,row+3*c);
            position[c]=r[c]+center[c];absn[c]=fabs(normal[c]);
        }
        double width=stress>=0. ? stress : 1.5*dot3<WIDTH_MODE>(absn,spacing);
        #pragma unroll
        for(int c=0;c<3;++c){
            int a=(c+1)%3,b=(c+2)%3;
            long long j=3LL*i+c;
            #if SELECTED
            targets[j]=i<probe_end ? position[c]+probe*normal[c] :
                (i<normal_end ? position[c] : position[c]+width*normal[c]);
            #else
            targets[j]=position[c];
            targets[3LL*n+j]=position[c]+probe*normal[c];
            targets[6LL*n+j]=position[c]+width*normal[c];
            velocity[j]=(omega[a]*r[b]-omega[b]*r[a])+translation[c];
            #endif
            direction[j]=normal[c];
        }
    }""", "motion", options=("--std=c++17","--fmad=false",f"-DDOT_MODE={dot_mode}",f"-DWIDTH_MODE={width_mode}",
                              f"-DSELECTED={int(selected)}"))


class DeviceRigidPose:
    def __init__(self, cp, points, normals, groups):
        self.cp=cp
        self.groups=[]
        radius=np.empty_like(points)
        owner=np.full(len(points),-1,dtype=np.int32)
        for index,omega,center,translation in groups:
            if len(index):
                radius[index]=points[index]-center
                owner[index]=len(self.groups)
                self.groups.append((omega,center,translation))
        if (owner<0).any():
            raise ValueError("A material marker has no rigid motion group")
        self.radius=cp.asarray(radius,dtype=cp.float64,order="C")
        self.normals=cp.asarray(normals,dtype=cp.float64,order="C")
        self.owner=cp.asarray(owner)
        self.ready=cp.cuda.Event(disable_timing=True)
        self.ready.record()

    def evaluate(self, time, spacing, height, offset, *, dot_mode=1, width_mode=1, markers=None, ends=None):
        cp=self.cp
        cp.cuda.get_current_stream().wait_event(self.ready)
        parameters=np.empty((len(self.groups),18),dtype=np.float64)
        for row,(omega,center,translation) in zip(parameters,self.groups):
            row[:9]=rotation_matrix(omega,time).ravel()
            row[9:12]=omega
            row[12:15]=translation
            row[15:]=center+translation*time
        selected=markers is not None
        n=markers.size if selected else self.owner.size
        targets=cp.empty((n,3) if selected else (3,n,3),dtype=cp.float64)
        normals=cp.empty((n,3),dtype=cp.float64)
        velocity=None if selected else cp.empty_like(normals)
        extra=(cp.ascontiguousarray(markers,dtype=cp.int64),*map(np.int32,ends),
               np.int64(self.owner.size)) if selected else ()
        _motion_kernel(cp.cuda.Device().id,dot_mode,width_mode,selected)(((n+127)//128,), (128,),(
            np.int32(n),self.radius,self.normals,self.owner,cp.asarray(parameters),
            *map(np.float64,spacing),np.float64(height),np.float64(-1. if offset is None else offset),
            targets,normals,np.uint64(0) if selected else velocity,*extra))
        return targets,normals,velocity
