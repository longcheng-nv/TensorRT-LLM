"""Exchange one byte on a forecasted quiet DC face, with exact full-summary repair."""
from functools import lru_cache

import numpy as np
import torch

from .brick_halo import exchange_faces

_FLAGS=r"""
using U=unsigned long long;
extern "C" __global__ void flags(const unsigned char* left,int nl,const unsigned char* right,int nr,
                                 unsigned char* output,unsigned selection){
    int i=blockIdx.x;
    if(!(selection&(1u<<i)))return;
    const unsigned char* data=i?right:left;
    int n=i?nr:nl;
    bool good=true;
    for(int j=threadIdx.x;j<n;j+=blockDim.x)good=good&&data[j]==255;
    int quiet=__syncthreads_and(good);
    if(!threadIdx.x)output[i]=quiet;
}
"""
@lru_cache(maxsize=16)
def _kernel(device):
    import cupy as cp
    return cp.RawKernel(_FLAGS,'flags')


class DCPairCertificate:
    def __init__(self,like,*,learn_selected=False):
        self.device=like.device
        self.learn_selected=learn_selected
        self.empty=like.new_empty(0,dtype=torch.long)
        self.expected={}
        self.bits=like.new_zeros((2,2),dtype=torch.uint8)
        self.side_flags=[[(self.bits[row,col:col+1]) for col in range(2)] for row in range(2)]
        self.attempted=self.proven=self.misses=0
        self.summary_bytes=self.sent_bytes=0

    def _flags(self,source,target):
        if not source:return
        if self.device.type!='cuda':
            for side,x in source.items():
                g=x.numel()//9
                target[int(side>0)]=torch.all(x[8*g:]==255)
            return
        import cupy as cp
        args=[]
        for side in (-1,1):
            v=source.get(side)
            if v is None:args.extend((np.uint64(0),np.int32(0)));continue
            g=v.numel()//9
            args.extend((np.uint64(v.data_ptr()+8*g),np.int32(g)))
        selected=sum(1<<int(side>0) for side in source)
        with cp.cuda.Device(self.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            _kernel(self.device.index)((2,),(128,),(*args,np.uint64(target.data_ptr()),np.uint32(selected)))

    def exchange(self,axis,bounds,packets,group):
        if not bounds:
            exchange_faces(packets,group)
            return {}, {}
        first=dict(packets)
        compact={side for side in bounds if self.expected.get((axis,side),not self.learn_selected)}
        own={side:a for side,(_,a,_) in bounds.items()}
        if any(v.dtype!=torch.uint8 or v.numel()%9 or not v.numel() for v in own.values()):
            raise ValueError("Paired certificates require an original nine-byte pressure group")
        self._flags({s:own[s] for s in compact} if self.learn_selected else own,self.bits[0])
        for side in compact:
            peer,_,_=bounds[side];i=int(side>0)
            first[side]=(peer,self.side_flags[0][i],self.side_flags[1][i])
        exchange_faces(first,group)
        # Unforecasted peers sent full summaries and can still prove their
        # entire current band for use now and as the next symmetric forecast.
        if self.learn_selected:
            quiet=dict.fromkeys(bounds,False)
            if compact:
                local,other=self.bits.tolist()
                quiet.update({s:bool(local[int(s>0)] and other[int(s>0)]) for s in compact})
        else:
            self._flags({side:b for side,(_,_,b) in bounds.items() if side not in compact},self.bits[1])
            local,other=self.bits.tolist()
            quiet={side:bool(local[int(side>0)] and other[int(side>0)]) for side in bounds}
        repair={side:bounds[side] for side in compact if not quiet[side]}
        if repair:exchange_faces(repair,group)
        wire={side:(1+own[side].nbytes*(side in repair) if side in compact else own[side].nbytes) for side in bounds}
        return quiet,wire

    def commit(self,axis,quiet,wire,bounds,columns=None):
        compact={side for side in quiet if self.expected.get((axis,side),not self.learn_selected)}
        self.attempted+=len(compact)
        self.proven+=sum(q for q in quiet.values())
        self.misses+=sum(not quiet[side] for side in compact)
        self.summary_bytes+=sum(v.nbytes for _,v,_ in bounds.values())
        self.sent_bytes+=sum(wire.values())
        self.learn(axis,quiet,compact,columns)

    def learn(self,axis,quiet,compact,columns):
        # A full, unforecasted summary made the native selection on both
        # endpoints. No separate pressure flag or device-to-host read is needed.
        for side,proven in quiet.items():
            forecast=proven
            if self.learn_selected and side not in compact:
                forecast=columns[side].numel()==0
            self.expected[axis,side]=forecast
