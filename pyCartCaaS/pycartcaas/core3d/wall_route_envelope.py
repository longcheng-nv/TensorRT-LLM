"""Reuse a verified wall communication schedule across nearby rotor poses."""
from copy import copy
from functools import lru_cache
from math import prod
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    source = r"""
    extern "C" __global__ void boxes(int n,const double* xyz,const double* ax,const double* ay,
        const double* az,int nx,int ny,int nz,double hx,double hy,double hz,double margin,
        int* intervals,int* bounds) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=n)return;
        for(int j=0;j<3;++j) {
            const double* axis=j==0?ax:(j==1?ay:az);
            int size=j==0?nx:(j==1?ny:nz), left=0,right=size-1;
            double p=xyz[3LL*i+j],h=j==0?hx:(j==1?hy:hz);
            while(right-left>1) {
                int mid=left+(right-left)/2;
                if(p<axis[mid])right=mid;else left=mid;
            }
            double v=left+(p-axis[left])/h;
            int lo=max(0,min(size-1,(int)ceil(v-1.5-margin)));
            int hi=max(lo,min(size-1,(int)floor(v+1.5+margin)));
            intervals[6LL*i+2*j]=lo; intervals[6LL*i+2*j+1]=hi;
            atomicMin(bounds+2*j,lo); atomicMax(bounds+2*j+1,hi);
        }
    }
    extern "C" __global__ void mark(int markers,const int* intervals,int x0,int y0,int z0,
        int bx,int by,int words,unsigned* masks) {
        int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid>>5,lane=tid&31;
        if(i>=3*markers)return;
        const int* box=intervals+6LL*i;
        int dx=box[1]-box[0]+1,dy=box[3]-box[2]+1,dz=box[5]-box[4]+1;
        for(int k=lane;k<dx*dy*dz;k+=32) {
            int j=k/dx, cell=((box[4]+j/dy-z0)*by+box[2]+j%dy-y0)*bx+box[0]+k%dx-x0;
            unsigned bit=1u<<(cell&31);
            atomicOr(masks+(cell>>5),bit);
            if(i<markers || i>=2*markers)atomicOr(masks+words+(cell>>5),bit);
        }
    }
    extern "C" __global__ void count(int n,const unsigned* masks,int* prefix) {
        int k=blockIdx.x*blockDim.x+threadIdx.x;
        if(k<2*n)prefix[k/n*(n+1)+k%n+1]=__popc(masks[k]);
    }
    """
    module = cp.RawModule(code=source, options=("--std=c++17","--fmad=false"))
    return tuple(module.get_function(k) for k in ("boxes","mark","count"))


def envelope_keys(cp, targets, axes, spacing, margin, device, *, bitmap_bytes=64 << 20, lookup=None):
    """Build sorted read and writable global cell IDs on the current stream."""
    from .ib_stencil_gpu import _module
    if targets is None:
        empty=torch.empty(0,device=device,dtype=torch.int64)
        return empty,empty
    n=len(targets[0])
    if n>np.iinfo(np.int32).max//3:
        return None
    shapes=tuple(map(len,axes))
    stacked=(targets.reshape(3*n,3) if hasattr(targets,"__cuda_array_interface__") else np.concatenate(targets))
    pts=cp.asarray(stacked,dtype=cp.float64,order="C")
    intervals=cp.empty((3*n,6),cp.int32)
    limits=cp.asarray([x for size in shapes for x in (size,-1)],dtype=cp.int32)
    boxes,mark,count=_kernels(cp.cuda.Device().id)
    boxes(((3*n+255)//256,),(256,),(np.int32(3*n),pts,*(cp.asarray(a,order='C',dtype=cp.float64) for a in axes),
          *map(np.int32,shapes),*map(np.float64,spacing),np.float64(margin),intervals,limits))
    x0,x1,y0,y1,z0,z1=limits.get().tolist()
    bx,by,bz=x1-x0+1,y1-y0+1,z1-z0+1
    cells=prod((bx,by,bz));words=(cells+31)//32
    if cells<=0 or cells>=2**31 or 16*words+8>bitmap_bytes:
        return None
    masks=cp.zeros((2,words),cp.uint32)
    prefix=cp.zeros((2,words+1),cp.int32)
    mark(((3*n+7)//8,),(256,),(np.int32(n),intervals,*map(np.int32,(x0,y0,z0,bx,by,words)),masks))
    count(((2*words+255)//256,),(256,),(np.int32(words),masks,prefix))
    cp.cumsum(prefix,axis=1,dtype=cp.int32,out=prefix)
    lengths=prefix[:,-1].get().tolist()
    expand=_module(cp.cuda.Device().id).get_function('active_ids')
    out=[]
    for i,size in enumerate(lengths):
        ids=cp.empty(size,cp.int64)
        expand(((words+255)//256,),(256,),(np.int32(words),masks[i],prefix[i],
               *map(np.int32,(z0,y0,x0,by,bx,shapes[1],shapes[0])),ids))
        out.append(torch.from_dlpack(ids))
    if lookup is not None:
        lookup.update(masks=masks, prefix=prefix, box=(x0,y0,z0,bx,by,bz), shape=shapes)
    return tuple(out)


def contained(allowed, targets):
    """Return insertion indices and a device scalar for exact set inclusion."""
    positions=torch.searchsorted(allowed,targets)
    if not targets.numel() or not allowed.numel():
        return positions, allowed.new_tensor(targets.numel()==0,dtype=torch.bool)
    return positions,allowed[positions.clamp_max(allowed.numel()-1)].eq(targets).all()


@lru_cache(maxsize=16)
def _membership_kernel(device):
    import cupy as cp
    return cp.RawKernel(r"""
    __device__ long long cell(long long id,int nx,int ny,int x0,int y0,int z0,int bx,int by,int bz){
        if(id<0)return -1;
        int x=id%nx-x0; long long yz=id/nx, y=yz%ny-y0, z=yz/ny-z0;
        if(x<0 || x>=bx || y<0 || y>=by || z<0 || z>=bz)return -1;
        return (z*by+y)*bx+x;
    }
    extern "C" __global__ void locate(const long long* ids,int n,const long long* normal,int nn,
        const long long* stress,int ns,const unsigned* read,const unsigned* write,const int* before,
        int nx,int ny,int x0,int y0,int z0,int bx,int by,int bz,long long* pos,unsigned* invalid){
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=n)return;
        long long s=cell(ids[i],nx,ny,x0,y0,z0,bx,by,bz);
        bool bad=s<0;
        if(!bad){
            unsigned word=read[s>>5],interest=1u<<(s&31);
            bad=(word&interest)==0;
            pos[i]=before[s>>5]+__popc(word&(interest-1));
        }
        for(int role=0;role<2;++role){
            if(i>=(role?ns:nn))continue;
            long long j=role?stress[i]:normal[i];
            long long a=cell(ids[j],nx,ny,x0,y0,z0,bx,by,bz);
            if(a<0 || !(write[a>>5]&(1u<<(a&31))))bad=true;
        }
        if(bad)atomicOr(invalid,1u);
    }""", "locate", options=("--std=c++17",))


def bitmap_membership(cp, pose, ids, lookup):
    n=ids.numel()
    if not n:
        return ids.clone(), ids.new_tensor(True,dtype=torch.bool)
    positions=cp.empty(n,cp.int64)
    invalid=cp.zeros((),cp.uint32)
    masks,prefix=lookup["masks"],lookup["prefix"]
    nx,ny,_=lookup["shape"]
    _membership_kernel(cp.cuda.Device().id)(((n+255)//256,),(256,),(
        cp.from_dlpack(ids.contiguous()),np.int32(n),
        cp.ascontiguousarray(pose.normal,dtype=cp.int64),np.int32(pose.normal.size),
        cp.ascontiguousarray(pose.stress,dtype=cp.int64),np.int32(pose.stress.size),masks[0],masks[1],prefix[0],
        *map(np.int32,(nx,ny,*lookup["box"])),positions,invalid))
    return torch.from_dlpack(positions),torch.from_dlpack(invalid==0)


@lru_cache(maxsize=16)
def _active_finite(device):
    import cupy as cp
    expr=" && ".join(f"isfinite(data[5*j+{k}])" for k in range(5))
    return cp.ReductionKernel("raw float64 data, int64 j","bool finite",expr,"a && b",
                              "finite = a","true","pcc_envelope_active_finite")


def active_finite(cp, q, pose):
    rows=pose.envelope_active_rows
    if not q.flags.c_contiguous:
        return cp.isfinite(q[rows]).all()
    return _active_finite(cp.cuda.Device().id)(q,rows)


class WallRouteEnvelope:
    def __init__(self, margin):
        if not np.isfinite(margin) or not 0. < margin <= 1.:
            raise ValueError("Wall envelope padding must be in (0, 1] fine cells")
        self.margin=margin
        self.keys=self.route=None
        self.use_bitmap=os.getenv("PCC_WALL_ROUTE_ENVELOPE_LOOKUP")=="bitmap"
        self.lookup=None
        self.reuses=self.builds=self.fallbacks=0
        self.prefetched_reuses=0

    def select(self,wall,pose,ids):
        if self.keys is None:
            return self._rebuild(wall,pose,ids)
        pos,ok=self._lookup_positions(wall,pose,ids,self.keys,self.lookup)
        if self._all(wall,ok):
            self.reuses+=1
            return self._bind(pose,pos,direct=self.use_bitmap),self.route
        return self._rebuild(wall,pose,ids)

    @staticmethod
    def _positions(wall,pose,ids,keys):
        pos,ok=contained(keys[0],ids)
        if pose is not None:
            for role in (pose.normal,pose.stress):
                _,valid=contained(keys[1],ids[torch.from_dlpack(role)])
                ok=ok & valid
        return pos,ok

    def _lookup_positions(self,wall,pose,ids,keys,lookup):
        if lookup:
            return bitmap_membership(wall.cp,pose,ids,lookup)
        return self._positions(wall,pose,ids,keys)

    @staticmethod
    def _all(wall,ok):
        v=ok.to(torch.int32)
        dist.all_reduce(v,op=dist.ReduceOp.MIN,group=wall.group)
        return bool(v.item())

    @staticmethod
    def _bind(pose,positions,*,direct=False):
        if pose is None:return None
        bound=copy(pose)
        # All interpolation, spreading and diagnostic arrays keep their original
        # marker and compact-column ordering. Only the fetched field is larger.
        bound.envelope_positions=positions
        if direct:
            import cupy as cp
            compact=cp.from_dlpack(positions)
            bound.envelope_active_rows=compact
            for role in ("normal","probe","stress"):
                setattr(bound,role,compact[getattr(pose,role)])
        return bound

    @staticmethod
    def project(wall,data,pose,dt,time,weight):
        if pose is None or hasattr(pose,"envelope_active_rows"):
            return wall._project(data,pose,dt,time,weight)
        pos=pose.envelope_positions
        value,*diagnostics=wall._project(data.index_select(0,pos).contiguous(),pose,dt,time,weight)
        result=data[:,1:]
        result.index_copy_(0,pos,value)
        return (result,*diagnostics)

    def _rebuild(self,wall,pose,ids):
        targets=None if pose is None else pose.envelope_targets
        lookup={} if self.use_bitmap else None
        keys=wall._checked(lambda:envelope_keys(wall.cp,targets,wall.axes,wall.spacing,
                                               self.margin,wall.device,lookup=lookup),"wall route envelope")
        if keys is not None:
            pos,ok=self._lookup_positions(wall,pose,ids,keys,lookup)
        else:
            pos,ok=None,ids.new_tensor(False,dtype=torch.bool)
        if self._all(wall,ok):
            writable=torch.searchsorted(keys[0],keys[1])
            dummy=SimpleNamespace(normal=writable,stress=writable[:0])
            route=wall._route(keys[0],dummy,envelope=True)
            if route is not None:
                self.keys,self.route,self.lookup=keys,route,lookup
                self.builds+=1
                return self._bind(pose,pos,direct=self.use_bitmap),route
        # The three-point operator is still evaluated for a pose that cannot
        # be covered, including overlapping envelopes of different blade owners.
        self.keys=self.route=self.lookup=None
        self.fallbacks+=1
        return pose,wall._route(ids,pose)
