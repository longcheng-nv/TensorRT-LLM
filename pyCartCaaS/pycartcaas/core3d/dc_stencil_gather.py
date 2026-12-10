"""Write the original DC summary, four pressure rows, local vote and predicted Q directly into one frame."""
from functools import lru_cache

import numpy as np
import torch


_SOURCE = r"""
using Word=unsigned long long;
using Index=long long;
using Byte=unsigned char;
__device__ double pressure(const double* q,Index stride,double gm) {
    double r=q[0],x=q[stride],y=q[2*stride],z=q[3*stride],e=q[4*stride];
    #if UNIT_DENSITY
    if(r==1.)return gm*(e-.5*((x*x+y*y)+z*z));
    #endif
    return gm*(e-.5*((x*(x/r)+y*(y/r))+z*(z/r)));
}
extern "C" __global__ void first_frame(const double* q,Index cs,Index ds,Index ws,
    const Index* ids,int n,const Index* near_positions,int near_n,const Index* far_positions,int far_n,
    int side,double gm,double threshold,const Byte* summary,Index summary_n,Index head,
    Index q_offset,Byte* frame,Byte* local_vote) {
    Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<head)frame[i]=i<summary_n?summary[i]:0;
    Byte* material=frame+head;
    double* p=reinterpret_cast<double*>(material);
    bool vote=false;
    if(i<n){
        Index lane=ids[i]*ws;
        double v[5];
        #pragma unroll
        for(int k=0;k<5;k++) {
            int pos=side>0?k+1:k;
            v[k]=pressure(q+pos*ds+lane,cs,gm);
        }
        #pragma unroll
        for(int k=0;k<4;k++)p[Index(k)*n+i]=v[side>0?4-k:k];
        double a=(-.25*v[0]+.5*v[1])-.25*v[2];
        double b=(-.25*v[1]+.5*v[2])-.25*v[3];
        double c=(-.25*v[2]+.5*v[3])-.25*v[4];
        double delta1=b-c,delta2=b-a;
        double ratio=.5*(delta1*delta1+delta2*delta2)/(v[2]*v[2])+1.e-16;
        vote=!(ratio<threshold);
        local_vote[i]=Byte(vote);
    }
    unsigned votes=__ballot_sync(0xffffffffu,vote);
    if(!(i&7)&&i<n)material[32*Index(n)+(i>>3)]=Byte(votes>>(i&24));
    Index end_votes=32*Index(n)+(Index(n)+7)/8;
    if(i<q_offset-end_votes)material[end_votes+i]=0;
    Word* dst=reinterpret_cast<Word*>(material+q_offset);
    const Word* words=reinterpret_cast<const Word*>(q);
    if(i<near_n){
        Index src=ids[near_positions[i]]*ws+(side>0?5:0)*ds;
        #pragma unroll
        for(int c=0;c<5;c++)dst[Index(c)*near_n+i]=words[Index(c)*cs+src];
    }
    if(i<far_n){
        Index src=ids[far_positions[i]]*ws+(side>0?4:1)*ds;
        #pragma unroll
        for(int c=0;c<5;c++)dst[5*Index(near_n)+Index(c)*far_n+i]=words[Index(c)*cs+src];
    }
}
"""


@lru_cache(maxsize=16)
def _kernel(device,unit_density):
    import cupy as cp
    return cp.RawKernel(_SOURCE,'first_frame',options=('--std=c++11','--fmad=false',f'-DUNIT_DENSITY={int(unit_density)}'))


class DirectStencilGather:
    """Identical packet and local proof as the staged PyTorch packing path."""
    def __init__(self,unit_density):
        self.unit_density=unit_density;self.calls=0;self.wire_B=0

    def pack(self,op,strip,ids,tx,side,summary):
        import cupy as cp
        n=ids.numel();start=(summary.numel()+7)&~7
        nn,nf=(v.numel() for v in tx)
        qoff=32*n+(n+7)//8
        if nn or nf:qoff=(qoff+7)&~7
        packet=summary.new_empty(start+qoff+40*(nn+nf))
        votes=ids.new_empty(n,dtype=torch.bool)
        body=packet[start:start+32*n].view(torch.float64).reshape(4,n)
        p=lambda a:np.uint64(a.data_ptr())
        threads=max(n,start)
        with cp.cuda.Device(strip.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(strip.device).cuda_stream):
            _kernel(strip.device.index,self.unit_density)(((threads+127)//128,),(128,),(
                p(strip),*map(np.int64,strip.stride()),p(ids),np.int32(n),p(tx[0]),np.int32(nn),p(tx[1]),np.int32(nf),
                np.int32(side),np.float64(op.config.gamma-1),np.float64(op.config.dc_filter_threshold),
                p(summary),np.int64(summary.numel()),np.int64(start),np.int64(qoff),p(packet),p(votes)))
        self.calls+=1;self.wire_B+=packet.numel()
        return packet,body,votes
