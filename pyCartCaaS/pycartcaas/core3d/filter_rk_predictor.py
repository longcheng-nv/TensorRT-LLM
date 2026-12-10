"""Predict a filter face from the change of its shared, already exchanged RK Euler stage."""
from functools import lru_cache

import numpy as np
import torch

from .halo_adaptive import AdaptiveBitpackFace


def face_anchor_geometry(layout,axis,side):
    """Coordinates in the six-halo brick for a staged three-plane filter message (XYZ)."""
    bounds=layout.bounds
    full=layout.padded_bounds(6)
    start=[lo-a for (lo,_),(a,_) in zip(bounds,full)]
    length=[hi-lo for lo,hi in bounds]
    tx=start.copy();rx=start.copy();size=length.copy()
    for j in range(axis):
        left=3 if layout.peer(j,-1) is not None else 0
        right=3 if layout.peer(j,1) is not None else 0
        tx[j]-=left;rx[j]-=left;size[j]+=left+right
    size[axis]=3
    if side<0:rx[axis]-=3
    else:tx[axis]+=length[axis]-3;rx[axis]+=length[axis]
    return tuple(size),tuple(start),tuple(length),tuple(tx),tuple(rx)


@lru_cache(maxsize=16)
def _gather(device):
    import cupy as cp
    return cp.RawKernel(r"""
    using U=unsigned long long; using L=long long;
    __device__ __forceinline__ U ordered(U v){return (v>>63)? ~v : v^(1ull<<63);}
    __device__ __forceinline__ U word(U v){return (v>>63)? v^(1ull<<63) : ~v;}
    extern "C" __global__ void anchor(const U* q,const U* padded,int axis,
        int fx,int fy,int fz,int ox,int oy,int oz,int nx,int ny,int nz,
        int tx,int ty,int tz,int rx,int ry,int rz,L qc,L qz,L qy,L qx,L hc,L hz,L hy,L hx,
        const U* source,const U* target,const U* prev_tx,const U* prev_rx,
        U* next_tx,U* next_rx,U* guess_tx,U* guess_rx,int tx_valid,int rx_valid){
        L cell=(L)blockIdx.x*blockDim.x+threadIdx.x;
        L n=(L)fx*fy*fz;
        if(cell>=n)return;
        bool incoming=blockIdx.y;
        int x=(incoming?rx:tx)+cell%fx,y=(incoming?ry:ty)+cell/fx%fy,z=(incoming?rz:tz)+cell/((L)fx*fy);
        bool xout=x<ox || x>=ox+nx,yout=y<oy || y>=oy+ny,zout=z<oz || z>=oz+nz;
        // The six-plane RHS exposes mixed derivatives on edges only. The
        // doubly extended part of a Z face has no shared three-axis source.
        bool omit=axis==2 && xout && yout;
        bool owned=!xout && !yout && !zout;
        L off=owned?(x-ox)*qx+(y-oy)*qy+(z-oz)*qz:x*hx+y*hy+z*hz;
        const U* v=owned?q:padded;
        U* now=incoming?next_rx:next_tx; U* predicted=incoming?guess_rx:guess_tx;
        const U* prev=incoming?prev_rx:prev_tx; const U* base=incoming?target:source;
        bool valid=incoming?rx_valid:tx_valid;
        #pragma unroll
        for(int j=0;j<5;j++){
            L i=j*n+cell;
            U a=omit?0ull:v[j*(owned?qc:hc)+off];
            now[i]=a;
            predicted[i]=valid?word(ordered(base[i])+ordered(a)-ordered(prev[i])):base[i];
        }
    }""","anchor",options=("--std=c++11",))


class FilterStageFace(AdaptiveBitpackFace):
    def __init__(self,send,recv,workspace,geometry,axis):
        super().__init__(send,recv,workspace)
        self.axis,self.geometry=axis,geometry
        if self.source.size != 5*np.prod(geometry[0]):
            raise ValueError("The filter face must match its RK anchor geometry")
        with self._stream():
            self.banks=[[self.cp.empty_like(self.source) for _ in range(3)] for _ in range(2)]
        self.valid_anchor=[False,False]
        self.ready=[False,False]
        self.sent_anchored=0

    def capture(self,q,padded):
        old,next_,guess=zip(*self.banks)
        shape,start,length,tx,rx=self.geometry
        dims=(*shape,*start,*length,*tx,*rx)
        # Both inputs remain live until the native solver's current stream
        # finishes reading them. Subsequent wall/halo writes are stream ordered.
        with self._stream():
            _gather(self.device.index)(((int(np.prod(shape))+255)//256,2),(256,),(
                np.uint64(q.data_ptr()),np.uint64(padded.data_ptr()),np.int32(self.axis),
                *map(np.int32,dims),*map(np.int64,q.stride()),*map(np.int64,padded.stride()),
                self.predictor.tx_history,self.predictor.rx_history,*old,*next_,*guess,*map(np.int32,self.valid_anchor)))
        self.ready[:]=[True,True]

    def measure(self):
        if not self.ready[0]:
            return super().measure()
        last=self.predictor.tx_history
        self.predictor.tx_history=self.banks[0][2]
        try:return super().measure()
        finally:self.predictor.tx_history=last

    def _advance(self,direction):
        self.valid_anchor[direction]=self.ready[direction]
        if self.ready[direction]:
            b=self.banks[direction];b[0],b[1]=b[1],b[0]
        self.ready[direction]=False

    def pack(self,size):
        wire=super().pack(size)
        self.sent_anchored+=int(self.ready[0] and self.valid_anchor[0])
        self._advance(0)
        return wire

    def unpack(self,size):
        if self.ready[1]:
            # The guarded decoder commits clean absolute words into both the
            # prediction scratch and the receive face. Reuse the prior history
            # as scratch only after the complete packet validates.
            old=self.predictor.rx_history
            self.predictor.rx_history=self.banks[1][2]
            try:super().unpack(size)
            except BaseException:
                self.predictor.rx_history=old
                raise
            self.banks[1][2]=old
        else:super().unpack(size)
        self._advance(1)
