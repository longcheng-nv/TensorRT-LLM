"""Sparse FP32 changes relative to a shared, reconstructed FP64 interface.

Only transport is approximate. The first exchanged frame is a literal FP64
packet. Both ends advance from the same reconstructed value after each local
frame verdict, including after a physical-step retry. No source field is
modified. Lossless modes remain the default.
"""
from functools import lru_cache
import math
import os

import cupy as cp
import numpy as np
import torch


_CUDA = r"""
using U = unsigned;
using I64 = long long;
constexpr U full = 0xffffffffu;
// NVIDIA conversions can flush FP32 subnormals even when the surrounding FP64
// arithmetic retains them. Handle that interval as integer units of 2^-149.
__device__ U binary32(double d){
    if(fabs(d)<1.17549435082228750796873653722224568e-38){
        U mantissa=__double2uint_rn(scalbn(fabs(d),149));
        return mantissa | (U(__double_as_longlong(d)>>63)<<31);
    }
    return __float_as_uint(__double2float_rn(d));
}
__device__ double widen32(U value){
    U mag=value&0x7fffffffu;
    if(mag && mag<0x00800000u){
        double v=scalbn(double(mag),-149);
        return value>>31?-v:v;
    }
    return double(__uint_as_float(value));
}

extern "C" __global__ void measure(int n,double atol,const double* src,const double* history,
                                   float* delta,U* masks,int* lengths,int* literal) {
    int t=threadIdx.x,i=blockIdx.x*256+t,lane=t&31,warp=t>>5;
    __shared__ U live[8];
    bool change=false;
    if(i<n){
        double x=src[i],old=history[i],d=__dsub_rn(x,old);
        U word=fabs(d)<=atol?0u:binary32(d);
        double candidate=__dadd_rn(old,widen32(word));
        if(!isfinite(x)||!isfinite(old)||(word&0x7f800000u)==0x7f800000u||!isfinite(candidate))
            atomicExch(literal,1);
        else {
            change=(old!=candidate);
            delta[i]=__uint_as_float(change?word:0u);
        }
    }
    U mask=__ballot_sync(full,change);
    if(!lane){live[warp]=mask;masks[blockIdx.x*8+warp]=mask;}
    __syncthreads();
    if(!t){
        int words=0;
        #pragma unroll
        for(int w=0;w<8;++w)if(live[w])words+=1+__popc(live[w]);
        lengths[blockIdx.x]=words?1+words:0;
    }
}

extern "C" __global__ void count_words(int n,int blocks,const int* ends,const int* literal,
                                       const int* fresh,I64* count){
    if(threadIdx.x||blockIdx.x)return;
    int payload=ends[blocks-1];I64 frame=(I64(blocks)+payload)*4;
    *count=(*fresh||*literal||frame>=I64(n)*8)?-I64(n)*8:(payload?frame:0);
}

extern "C" __global__ void write_frame(int n,int blocks,const U* masks,const int* ends,
                                        const float* delta,U* wire) {
    int b=blockIdx.x,t=threadIdx.x,i=b*256+t,w=t>>5,l=t&31;
    int start=b?ends[b-1]:0,finish=ends[b];
    if(!t)wire[b]=finish;
    if(finish==start)return;
    U m=masks[b*8+w];U coarse=0;
    int earlier_words=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        U z=masks[b*8+j];coarse|=U(z!=0)<<j;
        if(j<w)earlier_words+=__popc(z);
    }
    U* packet=wire+blocks+start;
    if(!t)packet[0]=coarse;
    if(!m)return;
    if(!l)packet[1+__popc(coarse&((1u<<w)-1))]=m;
    if(i<n && (m&(1u<<l)))
        packet[1+__popc(coarse)+earlier_words+__popc(m&((1u<<l)-1))]=__float_as_uint(delta[i]);
}

extern "C" __global__ void decode(int n,int blocks,int body_words,const U* wire,
                                  const double* history,double* next,I64* valid) {
    int b=blockIdx.x,t=threadIdx.x,i=b*256+t,w=t>>5,l=t&31;
    __shared__ U masks[8];
    __shared__ int first[8],good,start,active_groups;
    if(!t){
        U left=b?wire[b-1]:0,end=wire[b];
        good=left<=end && end<=U(body_words) && (b!=blocks-1||end==U(body_words));
        start=good?int(left):0;active_groups=0;
        for(int g=0;g<8;++g){masks[g]=0;first[g]=0;}
        if(good && end!=left){
            const U* p=wire+blocks+left;U coarse=p[0];int groups=__popc(coarse);
            good=(coarse>0 && coarse<256 && end-left>=U(1+groups));
            int ng=0,nv=0;
            if(good)for(int g=0;g<8;++g) {
                first[g]=nv;
                if(coarse&(1u<<g)){
                    U mask=p[1+ng++];int used=min(32,max(0,n-b*256-32*g));
                    U allowed=used==32?full:((1u<<used)-1);
                    good=good && mask && !(mask&~allowed);
                    masks[g]=mask;nv+=__popc(mask);
                }
            }
            good=good && end-left==U(1+groups+nv);
            active_groups=groups;
        }
        if(!good)atomicExch(reinterpret_cast<unsigned long long*>(valid),0ull);
    }
    __syncthreads();
    if(!good||i>=n)return;
    U m=masks[w];
    double x=history[i];
    if(m&(1u<<l)){
        int at=blocks+start+1+active_groups+first[w]+__popc(m&((1u<<l)-1));
        U word=wire[at];
        x=__dadd_rn(x,widen32(word));
        if(!isfinite(x)||(word&0x7f800000u)==0x7f800000u)
            atomicExch(reinterpret_cast<unsigned long long*>(valid),0ull);
    }
    next[i]=x;
}

extern "C" __global__ void commit(int n,int incoming,const I64* count,const double* src,
                                   const float* delta,const double* wire,const double* next,
                                   double* tx_history,double* rx_history,double* output,int* fresh){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(*count<0)tx_history[i]=src[i];
    else if(*count>0){
        U word=__float_as_uint(delta[i]);
        if(word&0x7fffffffu)tx_history[i]=__dadd_rn(tx_history[i],widen32(word));
    }
    if(incoming){double x=incoming<0?wire[i]:next[i];rx_history[i]=x;output[i]=x;}
    else output[i]=rx_history[i];
    if(!i)*fresh=0;
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    with cp.cuda.Device(device):
        module=cp.RawModule(code=_CUDA,options=('--std=c++11','--ftz=false'))
        return tuple(module.get_function(k) for k in ('measure','count_words','write_frame','decode','commit'))


class CompensatedFace:
    custom_graph_codec = True

    def __init__(self, send, receive, tolerance=None):
        if send.device!=receive.device or not send.is_cuda or send.ndim!=1 or send.shape!=receive.shape:
            raise ValueError('Compensated transport requires equal flat CUDA send and receive arrays')
        if send.dtype!=torch.float64 or receive.dtype!=torch.float64 or not (send.is_contiguous() and receive.is_contiguous()):
            raise ValueError('Compensated transport needs contiguous FP64 interfaces')
        n=send.numel()
        if not 0<n<2**30:
            raise ValueError('The compensated packet must fit its 32-bit word directory')
        if tolerance is None:
            tolerance=float(os.getenv('PCC_RHS_DELTA32_ATOL','0'))
        if not math.isfinite(tolerance) or tolerance<0:
            raise ValueError('PCC_RHS_DELTA32_ATOL must be finite and nonnegative')
        self.tolerance=tolerance
        self.n=n
        self.blocks=(n+255)//256
        self.source,self.target=send,receive
        self.device=send.device
        new=send.new_empty
        self.tx_history=torch.zeros_like(send)
        self.rx_history=torch.zeros_like(receive)
        self.next=torch.empty_like(receive)
        self.delta=new(n,dtype=torch.float32)
        self.masks=new(8*self.blocks,dtype=torch.int32)
        self.lengths=new(self.blocks,dtype=torch.int32)
        self.ends=torch.empty_like(self.lengths)
        self.literal=new(1,dtype=torch.int32)
        self.fresh=torch.ones_like(self.literal)
        self.count=new(1,dtype=torch.int64)
        self.peer_count=torch.empty_like(self.count)
        self.health=torch.empty_like(self.count)
        self.rx=new(8*n,dtype=torch.uint8)
        self.tx=torch.empty_like(self.rx)
        self.raw=send.view(torch.uint8)
        self.send_raw=self.raw
        self._analyze,self._count,self._write,self._decode,self._commit=_kernels(self.device.index)
        self.observed_counts=[0,0,0]

    def share_verdict(self,health):
        self.health=health

    def _launch(self,fn,grid,threads,*args):
        values=tuple(np.uint64(x.data_ptr()) if isinstance(x,torch.Tensor) else x for x in args)
        stream=torch.cuda.current_stream(self.device)
        with cp.cuda.Device(self.device.index),cp.cuda.ExternalStream(stream.cuda_stream):
            fn((grid,),(threads,),values)

    def measure(self):
        self.literal.zero_()
        self._launch(self._analyze,self.blocks,256,np.int32(self.n),np.float64(self.tolerance),
                     self.source,self.tx_history,self.delta,self.masks,self.lengths,self.literal)
        torch.cumsum(self.lengths,0,dtype=torch.int32,out=self.ends)
        self._launch(self._count,1,1,np.int32(self.n),np.int32(self.blocks),self.ends,
                     self.literal,self.fresh,self.count)

    def pack(self,size):
        mode=(size>0)-(size<0)
        self.observed_counts[mode+1]+=1
        if not size:return self.tx[:0]
        if size<0:return self.raw
        self._launch(self._write,self.blocks,256,np.int32(self.n),np.int32(self.blocks),
                     self.masks,self.ends,self.delta,self.tx)
        return self.tx[:size]

    def receive(self,size):
        if size==-self.raw.numel():return self.rx
        if not size:return self.rx[:0]
        if size<4*self.blocks or size>=self.raw.numel() or size%4:
            raise ValueError('Invalid compensated RHS packet size')
        return self.rx[:size]

    def prepare_unpack(self,size):
        self.health.fill_(1)
        if size>0:
            self.receive(size)
            self._launch(self._decode,self.blocks,256,np.int32(self.n),np.int32(self.blocks),
                         np.int32(size//4-self.blocks),self.rx,self.rx_history,self.next,self.health)

    def commit_unpack(self,size):
        self._launch(self._commit,self.blocks,256,np.int32(self.n),np.int32((size>0)-(size<0)),
                     self.count,self.source,self.delta,self.rx,self.next,self.tx_history,self.rx_history,
                     self.target,self.fresh)

    def unpack(self,size):
        self.prepare_unpack(size)
        if not self.health.item():raise ValueError('Invalid compensated RHS packet directory')
        self.commit_unpack(size)


def mixed_face(send,receive,kind,*,background=False,workspace=None):
    if kind=='exact-adaptive':
        from .halo_exact_native import ExactNativeFace
        return ExactNativeFace(send,receive,workspace)
    if kind=='bounded-delta':
        from .halo_bounded import BoundedFace

        tolerance=float(os.environ.get('PCC_FILTER_BOUNDED_ATOL','1e-12')) if background else None
        return BoundedFace(send,receive,tolerance)
    if kind=='compensated-fp32':
        tolerance=float(os.environ.get('PCC_FILTER_DELTA32_ATOL','0')) if background else None
        return CompensatedFace(send,receive,tolerance)
    raise ValueError(f'Unknown mixed interface representation {kind!r}')
