"""Classify predicted and missing native DC reads, retaining the protocol's stable column order."""
from functools import lru_cache

import numpy as np
import torch


_COLUMN_PREDICATES = r"""
using Index=long long;
using Word=unsigned long long;
using Byte=unsigned char;
constexpr unsigned all_lanes=0xffffffffu;

__device__ int find_slot(const Index* ordered,int size,Index key){
    int lo=0,hi=size;
    while(lo<hi){
        int mid=lo+(hi-lo)/2;
        if(ordered[mid]<key)lo=mid+1;
        else hi=mid;
    }
    return lo<size && ordered[lo]==key?lo:-1;
}

__device__ void needs(const double* own,const double* peer,int count,int pos,
                      bool own_far,bool peer_far,int side,double threshold,bool* result){
    const double* left=side>0?own:peer;
    const double* right=side>0?peer:own;
    double p[8],d[6];
    bool active[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        p[k]=left[Index(3-k)*count+pos];
        p[4+k]=right[Index(k)*count+pos];
    }
    #pragma unroll
    for(int k=0;k<6;k++)d[k]=(-.25*p[k]+.5*p[k+1])-.25*p[k+2];
    #pragma unroll
    for(int k=0;k<4;k++){
        double a=d[k+1]-d[k+2],b=d[k+1]-d[k];
        double ratio=.5*(a*a+b*b)/(p[k+2]*p[k+2])+1.e-16;
        active[k]=!(ratio<threshold);
    }
    bool left_both=active[0]||active[1]||active[2];
    bool right_both=active[1]||active[2]||active[3];
    result[1]=side>0?right_both:left_both;
    result[3]=side>0?left_both:right_both;
    // The original sender's outside vote participates in the receiver's near-layer proof.
    result[0]=result[1]||peer_far;
    result[2]=result[3]||own_far;
}

"""
_SOURCE = _COLUMN_PREDICATES + r"""
extern "C" __global__ void classify(const Index* ids,int n,const Index* forecast,int count,
    const double* local,const Byte* local_vote,const Byte* body,const Byte* tx0,const Byte* tx1,
    const Byte* rx0,const Byte* rx1,const Index* near_slots,int nnear,const Index* far_slots,int nfar,
    int width,int side,double threshold,Word* ghost,Byte* need,Byte* choices,int* location,
    int groups,int* totals){
    int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31,g=i>>5;
    unsigned choice=0;
    if(i<n){
        Index column=ids[i];
        int pos=find_slot(forecast,count,column);
        location[i]=pos;
        bool required[4]={true,true,true,true};
        if(pos<0)choice=1u;
        else{
            choice=2u;
            const double* remote=reinterpret_cast<const double*>(body);
            const Byte* packed_votes=body+32*Index(count);
            bool peer_far=(packed_votes[pos>>3]>>(pos&7))&1;
            needs(local,remote,count,pos,local_vote[pos]!=0,peer_far,side,threshold,required);
            const Byte* old[4]={tx0,tx1,rx0,rx1};
            #pragma unroll
            for(int k=0;k<4;k++)if(required[k]&&!old[k][column])choice|=1u<<(2+k);
            Index posq=(32*Index(count)+(Index(count)+7)/8+7)&~7ll;
            const Word* q=reinterpret_cast<const Word*>(body+posq);
            #pragma unroll
            for(int depth=0;depth<2;depth++){
                int size=depth?nfar:nnear;
                if(old[2+depth][column]){
                    int index=find_slot(depth?far_slots:near_slots,size,pos);
                    if(index>=0){
                        int plane=side<0?2-depth:depth;
                        #pragma unroll
                        for(int c=0;c<5;c++)
                            ghost[(Index(3*c+plane))*width+column]=q[Index(c)*size+index];
                    }
                }
                if(!depth)q+=5*Index(nnear);
            }
        }
        choices[i]=Byte(choice);
        #pragma unroll
        for(int k=0;k<4;k++)need[Index(k)*n+i]=Byte(required[k]);
    }
    #pragma unroll
    for(int k=0;k<6;k++){
        unsigned ballot=__ballot_sync(all_lanes,(choice&(1u<<k))!=0);
        if(!lane&&g<groups)totals[Index(k)*groups+g]=__popc(ballot);
    }
}

extern "C" __global__ void publish(const Index* ids,int n,const Byte* choices,const int* location,
    const int* inclusive,int groups,const Word* body,int count,Index* slots,Word* pressure,int common_n){
    int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31,g=i>>5;
    unsigned choice=i<n?choices[i]:0,lower=(1u<<lane)-1u;
    int common=0;
    #pragma unroll
    for(int k=0;k<6;k++){
        bool keep=(choice&(1u<<k))!=0;
        unsigned ballot=__ballot_sync(all_lanes,keep);
        if(keep){
            int offset=(g?inclusive[Index(k)*groups+g-1]:0)+__popc(ballot&lower);
            slots[Index(k)*n+offset]=k<2?ids[i]:Index(common);
            if(k==1){
                common=offset;
                #pragma unroll
                for(int r=0;r<4;r++)pressure[Index(r)*common_n+offset]=body[Index(r)*count+location[i]];
            }
        }
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module=cp.RawModule(code=_SOURCE,options=('--std=c++11','--fmad=false'))
    return module.get_function('classify'),module.get_function('publish')


class StencilReceiver:
    def __init__(self):
        self.calls=0
        self.covered=0
        self.repaired=0

    def receive(self,ghost,ids,previous,body,side,threshold):
        import cupy as cp
        predicted,pressure,vote,_,rx,prior=previous
        n=ids.numel();count=predicted.numel();groups=(n+31)//32
        if (not n or not count or max(ghost.shape[-1],n,count)>=2**31-128
                or not all(t.is_contiguous() for t in (ids,predicted,ghost,pressure,vote,body,*rx,*prior.tx,*prior.rx))
                or body.data_ptr()%8):
            return None
        needed=ids.new_empty((4,n),dtype=torch.bool)
        choices=ids.new_empty(n,dtype=torch.uint8)
        locations=ids.new_empty(n,dtype=torch.int32)
        totals=ids.new_empty((6,groups),dtype=torch.int32)
        slots=ids.new_empty((6,n))
        ptr=lambda tensor:np.uint64(tensor.data_ptr())
        grid=((n+127)//128,)
        with cp.cuda.Device(ids.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(ids.device).cuda_stream):
            classify,publish=_kernels(ids.device.index)
            classify(grid,(128,),(ptr(ids),np.int32(n),ptr(predicted),np.int32(count),ptr(pressure),ptr(vote),
                ptr(body),*map(ptr,(*prior.tx,*prior.rx)),ptr(rx[0]),np.int32(rx[0].numel()),ptr(rx[1]),np.int32(rx[1].numel()),
                np.int32(ghost.shape[-1]),np.int32(side),np.float64(threshold),ptr(ghost),ptr(needed),ptr(choices),ptr(locations),
                np.int32(groups),ptr(totals)))
            inclusive=torch.cumsum(totals,dim=1,dtype=torch.int32)
            counts=inclusive[:,-1].tolist()
            exact=ghost.new_empty((4,counts[1]))
            publish(grid,(128,),(ptr(ids),np.int32(n),ptr(choices),ptr(locations),ptr(inclusive),np.int32(groups),ptr(body),
                np.int32(count),ptr(slots),ptr(exact),np.int32(counts[1])))
        self.calls+=1
        repair=bool(counts[0] or any(counts[2:]))
        self.repaired+=int(repair);self.covered+=int(not repair)
        values=tuple(row[:size] for row,size in zip(slots,counts))
        return values[0],values[1],exact if counts[1] else None,values[2:4],values[4:6],tuple(needed[:2]),tuple(needed[2:])
