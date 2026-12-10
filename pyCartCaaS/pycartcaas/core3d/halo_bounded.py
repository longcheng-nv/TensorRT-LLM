"""Sparse temporal changes with an explicit absolute bound per FP64 interface word."""
from functools import lru_cache
import math
import os

import cupy as cp
import numpy as np
import torch

from .halo_compensated import CompensatedFace


_CUDA=r"""
using U=unsigned;
using V=unsigned long long;
using S=long long;
constexpr U warp_mask=0xffffffffu;
__device__ V zz(S v){return (V(v)<<1)^V(v>>63);}
__device__ S unzz(V v){return S((v>>1)^(0ull-(v&1)));}
__device__ int bits(V value){return 64-__clzll(value);}
__device__ int nwords(int n,int width){return (n*width+31)>>5;}
__device__ int bit_width_max(int x){
    #pragma unroll
    for(int j=16;j;j>>=1)x=max(x,__shfl_down_sync(warp_mask,x,j));
    return x;
}
__device__ int group_cost(int mode,int width,int n,int live){
    if(mode==5)return 1+2*n;
    int payload=n,overhead=1;
    if(mode==1){payload=live;overhead=2;}
    if(mode==2)overhead=3;
    if(mode==3){payload=n-1;overhead=3;}
    if(mode==4){payload=n-2;overhead=5;}
    return overhead+nwords(payload,width);
}
extern "C" __global__ void measure(int n,int exp,double tolerance,const double* src,const double* hist,
                                   S* integer,U* occupancy,U* descriptor,int* group_lengths,int* lengths){
    int t=threadIdx.x,l=t&31,w=t>>5,i=blockIdx.x*256+t,g=i>>5,used=min(32,max(0,n-(i-l)));
    S k=0;bool raw=false;
    if(i<n){
        double x=src[i],old=hist[i],d=__dsub_rn(x,old),v=scalbn(d,-exp);
        raw=!isfinite(v)||fabs(v)>=1125899906842624.0;
        if(!raw){
            k=__double2ll_rn(v);
            double reconstructed=k?__dadd_rn(old,scalbn(double(k),exp)):old;
            raw=!isfinite(reconstructed)||fabs(__dsub_rn(x,reconstructed))>tolerance;
        }
        integer[i]=k;
    }
    bool literal=__any_sync(warp_mask,raw);
    U mask=__ballot_sync(warp_mask,k!=0);
    int live=__popc(mask);
    S v1=__shfl_up_sync(warp_mask,k,1),v2=__shfl_up_sync(warp_mask,k,2);
    int width=bit_width_max(bits(zz(k)));
    int width1=bit_width_max(l<used&&l>0?bits(zz(k-v1)):0);
    int width2=bit_width_max(l<used&&l>1?bits(zz(k-2*v1+v2)):0);
    S lower=l<used?k:S(0x7fffffffffffffffULL),upper=l<used?k:S(0x8000000000000000ULL);
    #pragma unroll
    for(int s=16;s;s>>=1){
        S a=__shfl_down_sync(warp_mask,lower,s),b=__shfl_down_sync(warp_mask,upper,s);
        lower=lower<a?lower:a;upper=upper>b?upper:b;
    }
    __shared__ int group_words[8];
    if(!l){
        int mode=0,total=0,best_width=width;
        if(literal){mode=5;best_width=0;total=1+2*used;}
        else if(live){
            total=group_cost(0,width,used,live);
            int a=group_cost(1,width,used,live);
            if(a<total){total=a;mode=1;}
            int level=bits(V(upper-lower));a=group_cost(2,level,used,live);
            if(a<total){total=a;mode=2;best_width=level;}
            a=group_cost(3,width1,used,live);
            if(a<total){total=a;mode=3;best_width=width1;}
            if(used>=2){
                a=group_cost(4,width2,used,live);
                if(a<total){total=a;mode=4;best_width=width2;}
            }
        }
        occupancy[g]=mask;descriptor[g]=U(best_width)|(U(mode)<<7)|(U(live)<<10);
        group_words[w]=total;group_lengths[g]=total;
    }
    __syncthreads();
    if(!t){int sum=0;for(int j=0;j<8;++j)sum+=group_words[j];lengths[blockIdx.x]=sum?sum+1:0;}
}
__device__ void put64(U* p,V v){p[0]=U(v);p[1]=U(v>>32);}
__device__ V get64(const U* p){return V(p[0])|(V(p[1])<<32);}
__device__ U low32(int n){return n==32?warp_mask:((1u<<n)-1);}
extern "C" __global__ void write_frame(int n,int blocks,const double* src,const S* integer,
                                        const U* occupancy,const U* descriptors,const int* group_lengths,
                                        const int* ends,U* wire){
    int b=blockIdx.x,t=threadIdx.x,w=t>>5,l=t&31,i=b*256+t,g=b*8+w,used=min(32,max(0,n-(i-l)));
    int start=b?ends[b-1]:0,end=ends[b];
    if(!t)wire[b]=end;
    if(end==start)return;
    U coarse=0;int prefix=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        int words=group_lengths[b*8+j];coarse|=U(words!=0)<<j;
        if(j<w && words)prefix+=words-1;
    }
    U* packet=wire+blocks+start;
    if(!t)packet[0]=coarse;
    if(!(coarse&(1u<<w)))return;
    int groups=__popc(coarse);U desc=descriptors[g],mask=occupancy[g];
    int mode=(desc>>7)&7,width=desc&127,live=__popc(mask);
    if(!l)packet[1+__popc(coarse&((1u<<w)-1))]=desc;
    U* p=packet+1+groups+prefix;
    if(mode==5){if(l<used)put64(p+2*l,__double_as_longlong(src[i]));return;}
    S k=l<used?integer[i]:0,prev=__shfl_up_sync(warp_mask,k,1),prev2=__shfl_up_sync(warp_mask,k,2);
    __shared__ V buf[256];
    V* values=buf+32*w;
    int count=used;
    if(mode==0){values[l]=zz(k);}
    if(mode==1){
        if(!l)*p=mask;++p;count=live;
        if(mask&(1u<<l))values[__popc(mask&((1u<<l)-1))]=zz(k);
    }
    if(mode==2){
        S base=l<used?k:S(0x7fffffffffffffffULL);
        for(int j=16;j;j>>=1){S other=__shfl_down_sync(warp_mask,base,j);base=base<other?base:other;}
        base=__shfl_sync(warp_mask,base,0);
        if(!l)put64(p,base);p+=2;
        values[l]=V(k-base);
    }
    if(mode==3){
        if(!l)put64(p,k);p+=2;count-=1;
        if(l>0&&l<used)values[l-1]=zz(k-prev);
    }
    if(mode==4){
        if(l<=1)put64(p+2*l,k);p+=4;count-=2;
        if(l>=2&&l<used)values[l-2]=zz(k-2*prev+prev2);
    }
    __syncwarp();
    for(int word=l;word<nwords(count,width);word+=32){
        int at=word*32,j=at/width,shift=at%width,fill=0;U out=0;
        while(fill<32 && j<count){
            int take=min(32-fill,width-shift);
            out|=U((values[j]>>shift)&V(low32(take)))<<fill;
            fill+=take;++j;shift=0;
        }
        p[word]=out;
    }
}
__device__ V extract(const U* p,int index,int width){
    if(!width)return 0;
    int pos=index*width,word=pos>>5,shift=pos&31;
    V value=V(p[word])>>shift;
    if(shift+width>32)value|=V(p[word+1])<<(32-shift);
    if(shift+width>64)value|=V(p[word+2])<<(64-shift);
    return value&((1ull<<width)-1);
}
__device__ V prefix_sum(V x,int lane){
    #pragma unroll
    for(int j=1;j<32;j*=2){V a=__shfl_up_sync(warp_mask,x,j);if(lane>=j)x+=a;}
    return x;
}
extern "C" __global__ void decode(int n,int blocks,int body,int exp,const U* wire,const double* hist,
                                  double* next,S* health){
    int b=blockIdx.x,t=threadIdx.x,w=t>>5,l=t&31,i=b*256+t;
    __shared__ int valid,start,offset[8],dsc[8],ng;
    if(!t){
        U lower=b?wire[b-1]:0,upper=wire[b];
        valid=(lower<=upper && upper<=U(body) && (b!=blocks-1 || upper==U(body)));
        start=valid?int(lower):0;ng=0;
        for(int j=0;j<8;++j){dsc[j]=-1;offset[j]=0;}
        if(valid && upper>lower){
            const U* q=wire+blocks+lower;U coarse=q[0];ng=__popc(coarse);
            valid=(coarse>0 && coarse<256 && upper-lower>=U(1+ng));
            int pos=1+ng,k=0;
            if(valid)for(int j=0;j<8;++j){
                if(!(coarse&(1u<<j)))continue;
                U desc=q[1+k++];int mode=(desc>>7)&7,width=desc&127,live=desc>>10;
                int size=min(32,max(0,n-b*256-32*j));
                if(!size || mode>5 || width>54 || live>size || (mode==4&&size<2)||
                   (mode!=5 && !live) || (mode==5 && width!=0)){valid=0;break;}
                int words=group_cost(mode,width,size,live)-1;
                if(pos+words>int(upper-lower)){valid=0;break;}
                if(mode==1){
                    U mask=q[pos],allowed=size==32?warp_mask:((1u<<size)-1);
                    if(!mask||(mask&~allowed)||__popc(mask)!=live){valid=0;break;}
                }
                dsc[j]=int(desc);offset[j]=pos;pos+=words;
            }
            valid=valid && pos==int(upper-lower);
        }
        if(!valid)atomicExch(reinterpret_cast<V*>(health),0ull);
    }
    __syncthreads();if(!valid)return;
    int desc=dsc[w];
    if(desc<0){if(i<n)next[i]=hist[i];return;}
    int mode=(desc>>7)&7,width=desc&127;const U* p=wire+blocks+start+offset[w];
    if(mode==5){if(i<n)next[i]=__longlong_as_double(get64(p+2*l));return;}
    V k=0;
    if(mode==0 && i<n)k=V(unzz(extract(p,l,width)));
    if(mode==1 && i<n){U mask=p[0];if(mask&(1u<<l))k=V(unzz(extract(p+1,__popc(mask&((1u<<l)-1)),width)));}
    if(mode==2 && i<n)k=get64(p)+extract(p+2,l,width);
    if(mode==3){
        V diff=(l>0&&i<n)?V(unzz(extract(p+2,l-1,width))):0;
        k=get64(p)+prefix_sum(diff,l);
    }
    if(mode==4){
        V a=get64(p),b1=get64(p+2);
        V second=l==1?b1-a:(l>=2&&i<n?V(unzz(extract(p+4,l-2,width))):0);
        k=a+prefix_sum(prefix_sum(second,l),l);
    }
    if(i<n){
        S v=S(k);double x=v?__dadd_rn(hist[i],scalbn(double(v),exp)):hist[i];
        if(v<=-S(1ull<<50)||v>=S(1ull<<50)||!isfinite(x))
            atomicExch(reinterpret_cast<V*>(health),0ull);
        next[i]=x;
    }
}
extern "C" __global__ void commit(int n,int incoming,int exp,const S* count,const double* src,
                                  const S* integer,const U* dsc,const double* wire,const double* next,
                                  double* tx_hist,double* rx_hist,double* output,int* fresh){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(*count<0 || (*count>0&&((dsc[i>>5]>>7)&7)==5))tx_hist[i]=src[i];
    else if(*count>0 && integer[i])tx_hist[i]=__dadd_rn(tx_hist[i],scalbn(double(integer[i]),exp));
    if(incoming){double x=incoming<0?wire[i]:next[i];rx_hist[i]=x;output[i]=x;}
    else output[i]=rx_hist[i];
    if(!i)*fresh=0;
}
"""


@lru_cache(maxsize=16)
def _bounded_kernels(device):
    with cp.cuda.Device(device):
        mod=cp.RawModule(code=_CUDA,options=('--std=c++11','--ftz=false'))
        return tuple(mod.get_function(name) for name in ('measure','write_frame','decode','commit'))


class BoundedFace(CompensatedFace):
    def __init__(self,send,receive,tolerance=None):
        if tolerance is None:
            tolerance=float(os.environ.get('PCC_RHS_BOUNDED_ATOL','1e-12'))
        if not math.isfinite(tolerance) or tolerance<=0:
            raise ValueError('The absolute halo error budget must be positive and finite')
        super().__init__(send,receive,tolerance)
        del self.delta
        self.exp=min(math.frexp(tolerance)[1],1023)
        self.integer=torch.empty_like(send,dtype=torch.int64)
        self.descriptor=torch.empty_like(self.masks)
        self.group_lengths=torch.empty_like(self.masks)
        self._analyze,self._write,self._decode,self._commit=_bounded_kernels(self.device.index)

    def measure(self):
        self.literal.zero_()
        self._launch(self._analyze,self.blocks,256,np.int32(self.n),np.int32(self.exp),np.float64(self.tolerance),
                     self.source,self.tx_history,self.integer,self.masks,self.descriptor,self.group_lengths,self.lengths)
        torch.cumsum(self.lengths,0,dtype=torch.int32,out=self.ends)
        self._launch(self._count,1,1,np.int32(self.n),np.int32(self.blocks),self.ends,self.literal,self.fresh,self.count)

    def pack(self,size):
        mode=(size>0)-(size<0)
        self.observed_counts[mode+1]+=1
        if not size:return self.tx[:0]
        if size<0:return self.raw
        self._launch(self._write,self.blocks,256,np.int32(self.n),np.int32(self.blocks),self.source,self.integer,
                     self.masks,self.descriptor,self.group_lengths,self.ends,self.tx)
        return self.tx[:size]

    def prepare_unpack(self,size):
        self.health.fill_(1)
        if size>0:
            self.receive(size)
            self._launch(self._decode,self.blocks,256,np.int32(self.n),np.int32(self.blocks),
                         np.int32(size//4-self.blocks),np.int32(self.exp),self.rx,self.rx_history,self.next,self.health)

    def commit_unpack(self,size):
        self._launch(self._commit,self.blocks,256,np.int32(self.n),np.int32((size>0)-(size<0)),np.int32(self.exp),
                     self.count,self.source,self.integer,self.descriptor,self.rx,self.next,
                     self.tx_history,self.rx_history,self.target,self.fresh)
