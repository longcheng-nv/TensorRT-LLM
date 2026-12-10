"""Compute both received DC pressure strips and restore their transmitted outer pressures."""
from functools import lru_cache
import numpy as np
from .brick_dc import _SOURCE

@lru_cache(maxsize=16)
def _kernels(device,unit_density):
    import cupy as cp
    source=_SOURCE+r"""
    extern "C" __global__ void face_pair(const double* q0,const double* q1,double* out,
        Index n,double gm) {
        Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
        if(i>=n)return;
        int side=blockIdx.y;
        const double* q=side?q1:q0;
        out[n*side+i]=pressure(q[i],q[n+i],q[2*n+i],q[3*n+i],q[4*n+i],gm);
    }
    extern "C" __global__ void pack_pressures(const double* q0,const double* q1,
        double* dst0,double* dst1,double* out,Index n,int nx,int ny,double gm,
        Index f0,Index z0,Index y0,Index x0,Index f1,Index z1,Index y1,Index x1) {
        Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
        if(i>=n)return;
        const int side=blockIdx.y;
        const double* q=side?q1:q0;
        double* dst=side?dst1:dst0;
        Index at=i, field=n;
        if(dst) {
            // Decode a strided or expanded torch view only on sides needing a copy.
            int x=i%nx, y=(i/nx)%ny;
            Index z=i/(Index(nx)*ny);
            at=x*(side?x1:x0)+y*(side?y1:y0)+z*(side?z1:z0);
            field=side?f1:f0;
        }
        double r=q[at], u=q[at+field], v=q[at+2*field], w=q[at+3*field], e=q[at+4*field];
        if(dst) {
            dst[i]=r; dst[i+n]=u; dst[i+2*n]=v; dst[i+3*n]=w; dst[i+4*n]=e;
        }
        out[n*side+i]=pressure(r,u,v,w,e,gm);
    }
    extern "C" __global__ void restore_pair(double* out,Index n,Index stride,
        const Index* i0,const double* v0,Index n0,int far0,
        const Index* i1,const double* v1,Index n1,int far1) {
        int side=blockIdx.y;
        Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
        if(i>=(side?n1:n0))return;
        Index t=side?i1[i]:i0[i];
        int far=side?far1:far0;
        Index at=(t/stride*3+far)*stride+t%stride;
        out[side*n+at]=side?v1[i]:v0[i];
    }
    """
    mod=cp.RawModule(code=source,options=("--std=c++11","--fmad=false",f"-DUNIT_DENSITY={int(unit_density)}"))
    return tuple(mod.get_function(k) for k in ('face_pair','restore_pair','pack_pressures'))


class FacePressurePair:
    def __init__(self,device,unit_density,pack=False):
        self.pressure,self.restore,self.pack_pressures=_kernels(device,unit_density)
        self.pack=pack

    def arrays(self,operator,axis,ghosts):
        cp=operator.cp
        flow=[np.uint64(0),np.uint64(0)];pressure=flow.copy()
        sides=[s for s in (-1,1) if s in ghosts]
        if not sides:return flow,pressure
        faces=[ghosts[s] for s in sides]
        shape=faces[0].shape[1:]
        # Each member of a face pair has the same two tangential dimensions.
        result=faces[0].new_empty((len(sides),*shape))
        view=cp.from_dlpack(result);n=result[0].numel()
        null=np.uint64(0)
        grid=((n+255)//256,len(sides))
        gm=np.float64(operator.config.gamma-1)
        if self.pack and any(not f.is_contiguous() for f in faces):
            outputs=[f if f.is_contiguous() else f.new_empty(f.shape) for f in faces]
            sources=[np.uint64(f.data_ptr()) for f in faces]
            destinations=[null if f is out else np.uint64(out.data_ptr()) for f,out in zip(faces,outputs)]
            strides=[tuple(map(np.int64,f.stride())) for f in faces]
            if len(faces)==1:
                sources.append(null)
                destinations.append(null)
                strides.append((np.int64(0),)*4)
            self.pack_pressures(grid,(256,),(*sources,*destinations,view,np.int64(n),
                np.int32(shape[-1]),np.int32(shape[-2]),gm,*strides[0],*strides[1]))
            arrays=[cp.from_dlpack(f) for f in outputs]
        else:
            arrays=[cp.from_dlpack(f.contiguous()) for f in faces]
            self.pressure(grid,(256,),(arrays[0],arrays[1] if len(sides)==2 else null,view,np.int64(n),gm))
        updates=[]
        for side in sides:
            if side in operator._far_pressure:
                ids,values=operator._far_pressure[side]
                updates.append((cp.from_dlpack(ids.contiguous()),cp.from_dlpack(values.contiguous()),np.int64(ids.numel()),np.int32(0 if side<0 else 2)))
            else:
                updates.append((null,null,np.int64(0),np.int32(0)))
        maximum=max(x[2] for x in updates)
        if maximum:
            if len(updates)==1:updates.append((null,null,np.int64(0),np.int32(0)))
            stride=int(np.prod(shape[3-axis:],dtype=np.int64))
            self.restore(((int(maximum)+255)//256,len(sides)),(256,),
                         (view,np.int64(n),np.int64(stride),*updates[0],*updates[1]))
        for ordinal,side in enumerate(sides):
            pos=int(side>0);flow[pos]=arrays[ordinal];pressure[pos]=view[ordinal]
            if getattr(operator,'stencil_dc',None) is not None:
                operator.stencil_dc.publish_pressure(axis,side,result[ordinal])
        return flow,pressure
