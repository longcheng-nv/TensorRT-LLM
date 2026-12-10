"""Compact a fully covered DC first packet and its next forecast on the GPU."""
from functools import lru_cache
from sys import float_info

import numpy as np
import torch


_SOURCE = r"""
using Byte = unsigned char;
using Word = unsigned long long;
using Index = long long;
__device__ float read_f32(const Byte* p) {
    unsigned w=unsigned(p[0]) | (unsigned(p[1])<<8) | (unsigned(p[2])<<16) | (unsigned(p[3])<<24);
    return __uint_as_float(w);
}

// One lane per group. Received limits are unaligned when the number of groups
// is odd. The comparison is the original FP64 ratio on outward-rounded limits.
extern "C" __global__ void classify(const Byte* own,const Byte* remote,const int* slots,
                                    const Byte* old_columns,int groups,int width,int covered,
                                    double ratio,Byte* unsafe,Byte* active,int* missed) {
    int g=blockIdx.x*blockDim.x+threadIdx.x;
    if(g>=groups)return;
    Byte unsafe_columns=Byte(~(own[8*groups+g]&remote[g]));
    unsafe[g]=unsafe_columns!=0;
    int slot=slots[g];
    if(unsafe_columns && slot<0) {
        atomicExch(missed,1);
        active[g]=0;
        return;
    }
    if(!unsafe_columns){active[g]=0;return;}
    float a=reinterpret_cast<const float*>(own)[g], b=read_f32(remote+groups+4*slot);
    float c=reinterpret_cast<const float*>(own)[groups+g], d=read_f32(remote+groups+4*(covered+slot));
    // The native summary normalizes every nonfinite pressure to [-inf,+inf].
    // Explicit finite-range checks preserve the torch minimum/maximum NaN rule
    // if a caller supplies an exceptional summary rather than a pressure field.
    double lo=fmin(double(a),double(b)),hi=fmax(double(c),double(d));
    bool quiet=!isnan(a)&&!isnan(b)&&!isnan(c)&&!isnan(d)&&ratio>0.
        && lo>=1.e-145 && hi<=1.e145 && __dsub_rn(hi,lo)<__dmul_rn(lo,ratio);
    if(quiet){active[g]=0;return;}
    unsigned bits=unsigned(unsafe_columns)&((1u<<min(8,width-8*g))-1u);
    active[g]=Byte(bits);
    for(int l=0;l<8 && 8*g+l<width;++l){
        if((bits&(1u<<l)) && !old_columns[8*g+l]){atomicExch(missed,1);return;}
    }
}

// Use the original 2D taxicab dilation on the real tangent coordinates.
// Groups spanning two rows retain their original flat eight-column ordering.
extern "C" __global__ void forecast(const Byte* unsafe,const Byte* active,int width,int row,int radius,
    int groups,Byte* group_bits,Byte* columns,Byte* column_masks,int* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,g=i>>3;
    bool u=false,c=false;
    if(i<width){
        int y=i/row,x=i%row,height=width/row;
        for(int dy=-2;dy<=2;++dy){
            int yy=y+dy;if(yy<0 || yy>=height)continue;
            for(int dx=abs(dy)-2;dx<=2-abs(dy);++dx){
                int xx=x+dx;if(xx<0 || xx>=row)continue;
                int j=yy*row+xx;
                u|=unsafe[j>>3]!=0;
                if(abs(dx)+abs(dy)<=radius)c|=(active[j>>3]>>(j&7))&1;
            }
        }
        columns[i]=c;
    }
    unsigned um=__ballot_sync(0xffffffff,u),cm=__ballot_sync(0xffffffff,c);
    if((threadIdx.x&7) || i>=width)return;
    int shift=threadIdx.x&24;
    bool next_g=((um>>shift)&255u) || (g>0&&unsafe[g-1]) || (g+1<groups&&unsafe[g+1]);
    Byte next_c=Byte(cm>>shift);group_bits[g]=next_g;column_masks[g]=next_c;
    counts[g]=__popc(unsigned(active[g]));
    counts[groups+g]=next_g;
    counts[2*groups+g]=__popc(unsigned(next_c));
    counts[3*groups+g]=active[g]!=0;
}

extern "C" __global__ void publish(const Byte* active,const Byte* next_columns,const Byte* group_bits,
    const int* prefix,const int* old_slot,const Word* body,int width,int groups,int old_n,int n_active,
    Index* ids,Word* values,Index* new_groups,Index* new_cols,int* group_slot,int* column_slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
    int g=i>>3,l=i&7;
    unsigned a=active[g],c=next_columns[g],before=(1u<<l)-1u;
    if(a&(1u<<l)){
        int dest=(g?prefix[g-1]:0)+__popc(a&before);
        int src=old_slot[i];ids[dest]=i;
        for(int v=0;v<11;++v)values[Index(v)*n_active+dest]=body[Index(v)*old_n+src];
    }
    if(!l){
        int dest=group_bits[g]?prefix[groups+g]-1:-1;group_slot[g]=dest;
        if(dest>=0)new_groups[dest]=g;
    }
    int dest=-1;
    if(c&(1u<<l)){
        dest=(g?prefix[2*groups+g-1]:0)+__popc(c&before);
        new_cols[dest]=i;
    }
    column_slot[i]=dest;
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module=cp.RawModule(code=_SOURCE,options=('--std=c++11','--fmad=false'))
    return tuple(module.get_function(k) for k in ('classify','forecast','publish'))


def _ptr(tensor):
    return np.uint64(tensor.data_ptr())


def _slots(indices,bits,existing):
    if existing is not None:
        return existing
    slots=bits.new_full((bits.numel(),),-1,dtype=torch.int32)
    slots.index_copy_(0,indices,torch.arange(indices.numel(),device=indices.device,dtype=torch.int32))
    return slots


class CoveredDC:
    """Return only bilateral hits. Other faces retain the normal repair protocol."""
    def __init__(self):
        self.attempts=self.hits=self.host_reads=0

    def finish(self,op,field,shape,plans,first,bounds,radius):
        import cupy as cp
        from .dc_foreground import Foreground
        if not plans:
            return {}
        width=shape[0]*shape[1];groups=(width+7)//8
        if width>2**31-128:
            return {}
        dev=field.device
        prepared={}
        choose,forecast,publish=_kernels(dev.index)
        with cp.cuda.Device(dev.index),cp.cuda.ExternalStream(torch.cuda.current_stream(dev).cuda_stream):
            for side,old in plans.items():
                own=bounds[side];remote=first[side][2]
                old.group_slot=_slots(old.groups,old.group_bits,old.group_slot)
                old.column_slot=_slots(old.columns,old.column_bits,old.column_slot)
                unsafe=own.new_empty(groups);active=own.new_empty(groups)
                missed=own.new_zeros(1,dtype=torch.int32)
                tol=op.safe_ratio if op.safe_ratio>=64*float_info.epsilon else 0.
                choose(((groups+127)//128,),(128,),(
                    _ptr(own),_ptr(remote),_ptr(old.group_slot),_ptr(old.column_bits),
                    np.int32(groups),np.int32(width),np.int32(old.groups.numel()),np.float64(tol),
                    _ptr(unsafe),_ptr(active),_ptr(missed)))
                group_bits=own.new_empty(groups,dtype=torch.bool)
                column_bits=own.new_empty(width,dtype=torch.bool)
                column_masks=own.new_empty(groups)
                counts=own.new_empty((4,groups),dtype=torch.int32)
                forecast(((width+127)//128,),(128,),(
                    _ptr(unsafe),_ptr(active),np.int32(width),np.int32(shape[1]),np.int32(radius),
                    np.int32(groups),_ptr(group_bits),_ptr(column_bits),_ptr(column_masks),_ptr(counts)))
                prefix=torch.cumsum(counts,dim=1,dtype=torch.int32)
                prepared[side]=(active,column_masks,group_bits,column_bits,prefix,missed)
            # One device-to-host transfer fences both signs on this axis. A failed
            # forecast has made no writes to ghosts or accepted face histories.
            totals=torch.stack([torch.cat((v[4][:,-1],v[5])) for v in prepared.values()]).tolist()
            self.host_reads+=1
            self.attempts+=len(plans)
            result={}
            for (side,(active,masks,group_bits,column_bits,prefix,_)),summary in zip(prepared.items(),totals):
                n,ng,nc,active_groups,miss=summary
                if miss:continue
                old=plans[side]
                remote=first[side][2]
                start=(groups+8*old.groups.numel()+7)&~7
                # Zero selected columns never dereference the body. Such a packet
                # can end immediately after the (possibly unaligned) bounds.
                body=np.uint64(remote.data_ptr()+start) if n else np.uint64(0)
                ids=old.columns.new_empty(n)
                values=field.new_empty((11,n))
                following=Foreground(old.groups.new_empty(ng),group_bits,old.columns.new_empty(nc),column_bits,
                                     old.group_slot.new_empty(groups),old.column_slot.new_empty(width))
                publish(((width+127)//128,),(128,),(
                    _ptr(active),_ptr(masks),_ptr(group_bits),_ptr(prefix),_ptr(old.column_slot),body,
                    np.int32(width),np.int32(groups),np.int32(old.columns.numel()),np.int32(n),
                    _ptr(ids),_ptr(values),_ptr(following.groups),_ptr(following.columns),
                    _ptr(following.group_slot),_ptr(following.column_slot)))
                result[side]=(ids,values if n else None,following,active_groups)
                self.hits+=1
            return result
