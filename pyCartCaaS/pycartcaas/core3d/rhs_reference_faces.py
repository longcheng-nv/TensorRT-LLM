"""Skip a bilateral transfer only when the exact current words of all donors are known."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch
import torch.distributed as dist

from .pml import reference_vector


def edge_bit(i,side,j,other):
    if i>j:
        return edge_bit(j,other,i,side)
    return 6+4*{(0,1):0,(0,2):1,(1,2):2}[i,j]+2*int(side>0)+int(other>0)


def witnesses(layout,axis,side):
    # The normal six layers are owned. Each earlier sweep contributes only
    # one distinct 3x3 edge, with no three-way corner in the RHS operator.
    required=[(layout.rank,1<<(2*axis+int(side>0)))]
    for j in range(axis):
        for sign in (-1,1):
            neighbor=layout.peer(j,sign)
            if neighbor is not None:
                required.append((neighbor,1<<edge_bit(j,-sign,axis,side)))
    return required


_SOURCE=r"""
__device__ int edge_bit(const int i,const int side,const int j,const int other){
    const int lo=min(i,j),hi=max(i,j);
    const int base=lo==0 ? hi-1 : 2;
    return 6+4*base+(i<j ? 2*side+other : 2*other+side);
}
extern "C" __global__ void inspect(const unsigned long long* q,const unsigned long long* ref,
        const int nx,const int ny,const int nz,const unsigned active,const long long sc,
        const long long sx,const long long sy,const long long sz,unsigned* result){
    const int face=blockIdx.y,axis=face/2,side=face%2;
    if (!(active&(1u<<face))) return;
    const int n[3]={nx,ny,nz};
    const int lx=axis==0?6:nx,ly=axis==1?6:ny,lz=axis==2?6:nz;
    const long long length=(long long)lx*ly*lz;
    unsigned different=0;
    for(long long e=(long long)blockIdx.x*blockDim.x+threadIdx.x;e<length;e+=(long long)gridDim.x*blockDim.x){
        int pos[3]={int(e%lx),int((e/lx)%ly),int(e/((long long)lx*ly))};
        if(side) pos[axis]+=n[axis]-6;
        const long long site=pos[0]*sx+pos[1]*sy+pos[2]*sz;
        unsigned long long delta=0;
        #pragma unroll
        for(int c=0;c<5;c++) delta|=q[site+c*sc]^ref[c];
        if(delta){
            different|=1u<<face;
            if(side?pos[axis]>=n[axis]-3:pos[axis]<3){
                #pragma unroll
                for(int j=0;j<3;j++) if(j!=axis){
                    if(pos[j]<3) different|=1u<<edge_bit(axis,side,j,0);
                    if(pos[j]>=n[j]-3) different|=1u<<edge_bit(axis,side,j,1);
                }
            }
        }
    }
    __shared__ unsigned warps[8];
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(int off=16;off;off>>=1) different|=__shfl_down_sync(0xffffffffu,different,off);
    if(!lane) warps[warp]=different;
    __syncthreads();
    if(!warp){
        different=lane<8?warps[lane]:0;
        for(int off=16;off;off>>=1) different|=__shfl_down_sync(0xffffffffu,different,off);
        if(!lane && different) atomicOr(result,different);
    }
}
"""


@lru_cache(maxsize=16)
def _inspect(device):
    import cupy as cp
    return cp.RawKernel(_SOURCE,'inspect',options=('--std=c++17',))


def cpu_mask(q,reference,active):
    """Scalar bitwise reference, also used by the Gloo backend."""
    bits=q.view(torch.int64)
    ref=reference.view(torch.int64).reshape(5,1,1,1)
    result=0
    for i in range(3):
        for side in (-1,1):
            face=2*i+int(side>0)
            if not active & (1<<face):continue
            idx=[slice(None)]*4
            idx[3-i]=slice(-6,None) if side>0 else slice(0,6)
            if torch.any(bits[tuple(idx)]!=ref):result|=1<<face
            idx[3-i]=slice(-3,None) if side>0 else slice(0,3)
            for j in range(3):
                if j==i:continue
                for other in (-1,1):
                    idx[3-j]=slice(-3,None) if other>0 else slice(0,3)
                    if torch.any(bits[tuple(idx)]!=ref):
                        result|=1<<edge_bit(i,side,j,other)
                idx[3-j]=slice(None)
    return result


class ReferenceFaces:
    def __init__(self,halo,like,config,include_local=False):
        layout=halo.layout
        self.reference=torch.as_tensor(reference_vector(config),device=like.device,dtype=like.dtype).contiguous().reshape(5,1,1,1)
        self.group=halo.group
        self.rank=layout.rank
        self.active=0
        self.requirements={}
        for axis,(faces,_,_) in enumerate(halo.sweeps):
            for side,face in faces.items():
                self.active|=1<<(2*axis+int(side>0))
                if include_local or face.remote:
                    other=replace(layout,rank=face.peer)
                    self.requirements[axis,side]=witnesses(layout,axis,side)+witnesses(other,axis,-side)
        self.local=like.new_zeros(1,dtype=torch.int32)
        self.gathered=like.new_empty(layout.world_size,dtype=torch.int32)
        self.calls=0
        self.skipped=0
        self.raw_saved=0
        self.stage_q = self.report = self.control = None
        self.reused_verdicts = 0

    def scan(self,q):
        if q.ndim!=4 or q.shape[0]!=5 or q.dtype!=torch.float64:
            raise ValueError('Reference halo certification requires five conservative FP64 components')
        if q.is_cuda:
            import cupy as cp
            self.local.zero_()
            with cp.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
                _inspect(q.device.index)((128,6),(256,),(cp.from_dlpack(q),cp.from_dlpack(self.reference),
                    *map(np.int32,q.shape[:0:-1]),np.uint32(self.active),np.int64(q.stride()[0]),
                    *map(np.int64,q.stride()[:0:-1]),cp.from_dlpack(self.local)))
        else:
            self.local.fill_(cpu_mask(q,self.reference,self.active))
        return self.local

    def control_mask(self,q,*,maximum):
        # Every rank owns one lane of the validity collective. MAX has zero
        # identity for these nonnegative masks, MIN uses the 18-bit upper bound.
        if self.control is None:
            self.control = self.local.new_empty(self.gathered.numel())
        self.control.fill_(0 if maximum else (1<<18)-1)
        self.control[self.rank:self.rank+1].copy_(self.scan(q))
        return self.control

    def remember(self,q,reported):
        self.stage_q, self.report = q, [int(x) for x in reported]

    def clear(self):
        self.stage_q = self.report = None

    def choose(self,q,sweeps):
        if self.report is None:
            dist.all_gather_into_tensor(self.gathered,self.scan(q),group=self.group)
            reported=self.gathered.tolist()
        else:
            # Restricted to adjacent native validation/RHS calls on one
            # private RK register. The worker receives this same Python object.
            if self.stage_q is not q:
                raise RuntimeError("Private RHS register changed after its halo certificate")
            reported=self.report
            self.clear()
            self.reused_verdicts+=1
        omit=[set() for _ in range(3)]
        for (axis,sign),required in self.requirements.items():
            if any(reported[rank]&mask for rank,mask in required):
                continue
            omit[axis].add(sign)
            face=sweeps[axis][0][sign]
            # Restore actual destination words even if a caller reused the
            # returned padded buffer as scratch. Histories at both endpoints
            # advance together on the next live transfer.
            for _,dst,_,_ in face.pieces:
                dst.copy_(self.reference.expand_as(dst))
            self.skipped+=1
            if face.remote:self.raw_saved+=face.send.nbytes
        self.calls+=1
        return omit


def subset(faces,encoded,counts,omit):
    """There are at most two sides. A surviving codec retains its original count view."""
    kept={s:f for s,f in faces.items() if s not in omit}
    chosen=[(i,s,f) for i,(s,f) in enumerate(encoded) if s not in omit]
    if not chosen:return kept,[],None
    if len(chosen)==len(encoded):return kept,encoded,counts
    i,s,f=chosen[0]
    assert len(chosen)==1
    return kept,[(s,f)],counts[2*i:2*i+2]
