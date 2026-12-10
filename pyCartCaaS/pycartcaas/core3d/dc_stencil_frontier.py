"""Select pressure columns and restore RHS-owned DC packets with one CPU count transfer."""
from functools import lru_cache

import numpy as np
import torch

from .dc_stencil_receive import _COLUMN_PREDICATES


_SOURCE = _COLUMN_PREDICATES + r"""
// bits 0..7 count selected columns, new columns, common columns, four repairs, and active tiles.
__device__ Byte active_columns(const Byte* a,const Byte* b,int g,int groups,double ratio){
    const float* p=reinterpret_cast<const float*>(a);
    const float* q=reinterpret_cast<const float*>(b);
    double pl=p[g],ql=q[g],ph=p[groups+g],qh=q[groups+g];
    double lo=fmin(pl,ql),hi=fmax(ph,qh);
    bool quiet=ratio>=1.4210854715202004e-14 && !isnan(pl) && !isnan(ql) && !isnan(ph) && !isnan(qh)
        && lo>=1.e-145 && hi<=1.e145 && __dsub_rn(hi,lo)<__dmul_rn(lo,ratio);
    return quiet?0:Byte(~(a[8*groups+g]&b[8*groups+g]));
}
extern "C" __global__ void classify_all(const Byte* a,const Byte* b,int width,double ratio,
    const Index* forecast,int count,const double* local,const Byte* vote,const Byte* body,
    const Byte* tx0,const Byte* tx1,const Byte* rx0,const Byte* rx1,int side,double threshold,
    Byte* choices,Byte* need,int* location,int groups,int* totals){
    int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31,g=i>>3,warp=i>>5,tile=(width+7)>>3;
    unsigned char option=0,required_bits=15;
    unsigned bits=lane%8==0 && g<tile?active_columns(a,b,g,tile,ratio):0;
    bits=__shfl_sync(all_lanes,bits,lane&24);
    if(i<width && (bits&(1u<<(i&7)))){
        option=1;
        int pos=find_slot(forecast,count,i);
        location[i]=pos;
        if(pos<0)option|=2;
        else{
            option|=4;
            bool peer_far=(body[32ll*count+(pos>>3)]>>(pos&7))&1;
            bool required[4];
            needs(local,reinterpret_cast<const double*>(body),count,pos,vote[pos]!=0,peer_far,side,threshold,required);
            const Byte* old[4]={tx0,tx1,rx0,rx1};
            required_bits=0;
            #pragma unroll
            for(int k=0;k<4;k++){
                if(required[k])required_bits|=Byte(1u<<k);
                if(required[k] && !old[k][i])option|=Byte(1u<<(k+3));
            }
        }
        need[i]=required_bits;
    }
    if(!(i&7) && i<width && bits)option|=128;
    if(i<width)choices[i]=option;
    #pragma unroll
    for(int k=0;k<8;k++){
        unsigned ballot=__ballot_sync(all_lanes,(option&(1u<<k))!=0);
        if(!lane && warp<groups)totals[Index(k)*groups+warp]=__popc(ballot);
    }
}
extern "C" __global__ void materialize(const Byte* choices,const Byte* need,const int* locations,
    const int* inclusive,int width,int groups,const Byte* body,int count,const Byte* old_rx0,
    const Byte* old_rx1,const Index* near_slots,int nnear,const Index* far_slots,int nfar,int side,
    Index* ids,int selected,Index* unknown,Index* common,int ncommon,Index* tx0,Index* tx1,
    Index* rx0,Index* rx1,Byte* needed,Word* pressure,Word* ghost){
    int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31,warp=i>>5;
    unsigned opt=i<width?choices[i]:0,below=(1u<<lane)-1;
    Index* slots[7]={ids,unknown,common,tx0,tx1,rx0,rx1};
    int cid=0;
    #pragma unroll
    for(int k=0;k<7;k++){
        bool set=(opt&(1u<<k))!=0;
        unsigned ballot=__ballot_sync(all_lanes,set);
        if(set){
            int index=(warp?inclusive[Index(k)*groups+warp-1]:0)+__popc(ballot&below);
            slots[k][index]=k<=2?i:cid;
            if(k==0){
                #pragma unroll
                for(int j=0;j<4;j++)needed[Index(j)*selected+index]=(need[i]>>j)&1;
            }
            if(k==2)cid=index;
        }
    }
    if(!(opt&4))return;
    int where=locations[i];
    const Word* ps=reinterpret_cast<const Word*>(body);
    #pragma unroll
    for(int k=0;k<4;k++)pressure[Index(k)*ncommon+cid]=ps[Index(k)*count+where];
    Index start=(32ll*count+(Index(count)+7)/8+7)&~7ll;
    const Word* q=reinterpret_cast<const Word*>(body+start);
    #pragma unroll
    for(int depth=0;depth<2;depth++){
        int size=depth?nfar:nnear;
        if((depth?old_rx1:old_rx0)[i]){
            int slot=find_slot(depth?far_slots:near_slots,size,where);
            if(slot>=0){
                int row=side<0?2-depth:depth;
                #pragma unroll
                for(int c=0;c<5;c++)ghost[Index(3*c+row)*width+i]=q[Index(c)*size+slot];
            }
        }
        if(!depth)q+=5ll*nnear;
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(index):
    import cupy as cp
    module=cp.RawModule(code=_SOURCE,options=('--std=c++11','--fmad=false'))
    return module.get_function('classify_all'),module.get_function('materialize')


def restore_selected(own,other,previous,body,side,ratio,threshold,width,make_ghost):
    """Return compact inputs in native sorted order, or None for an unsupported view."""
    import cupy as cp
    predicted,local,vote,_,rx,prior=previous
    ng=(width+7)//8
    count=predicted.numel()
    if not (0<min(count,width) and max(count,width)<2**31-128 and own.numel()==other.numel()==9*ng
            and own.data_ptr()%4==other.data_ptr()%4==body.data_ptr()%8==0
            and all(t.is_contiguous() for t in (own,other,predicted,local,vote,body,*rx,*prior.tx,*prior.rx))):
        return None
    groups=(width+31)//32
    choices=predicted.new_empty(width,dtype=torch.uint8)
    needs=torch.empty_like(choices)
    locations=predicted.new_empty(width,dtype=torch.int32)
    counts=locations.new_empty((8,groups))
    ptr=lambda t:np.uint64(t.data_ptr())
    grid=((width+127)//128,)
    with cp.cuda.Device(own.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(own.device).cuda_stream):
        classify,publish=_kernels(own.device.index)
        classify(grid,(128,),(ptr(own),ptr(other),np.int32(width),np.float64(ratio),ptr(predicted),np.int32(count),
            ptr(local),ptr(vote),ptr(body),*map(ptr,(*prior.tx,*prior.rx)),np.int32(side),np.float64(threshold),
            ptr(choices),ptr(needs),ptr(locations),np.int32(groups),ptr(counts)))
        inclusive=torch.cumsum(counts,dim=1,dtype=torch.int32)
        n,unknown,common,*rest=inclusive[:,-1].tolist()
        misses=rest[:4];active_tiles=rest[4]
        ids=predicted.new_empty(n)
        if not n:
            return ids,None,None,active_tiles
        first_seen=predicted.new_empty(unknown)
        known=predicted.new_empty(common)
        slots=predicted.new_empty(sum(misses)).split(misses)
        flags=predicted.new_empty((4,n),dtype=torch.bool)
        pressures=local.new_empty((4,common))
        ghost=make_ghost()
        publish(grid,(128,),(ptr(choices),ptr(needs),ptr(locations),ptr(inclusive),np.int32(width),
            np.int32(groups),ptr(body),np.int32(count),ptr(prior.rx[0]),ptr(prior.rx[1]),ptr(rx[0]),np.int32(rx[0].numel()),
            ptr(rx[1]),np.int32(rx[1].numel()),np.int32(side),ptr(ids),np.int32(n),ptr(first_seen),ptr(known),
            np.int32(common),*map(ptr,slots),ptr(flags),ptr(pressures),ptr(ghost)))
    return ids,ghost,(first_seen,known,pressures if common else None,slots[:2],slots[2:],tuple(flags[:2]),tuple(flags[2:])),active_tiles
