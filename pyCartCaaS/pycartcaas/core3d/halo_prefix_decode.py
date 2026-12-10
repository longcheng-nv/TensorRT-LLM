"""Decode a complete leading frame before copying its signed sizes and verdict to the host."""
from functools import lru_cache

import cupy as cp
import numpy as np
import torch


_SOURCE=r"""
using U=unsigned long long;
using S=long long;
constexpr unsigned warp_mask=0xffffffffu;

extern "C" __global__ void prefix_directory(int chunks,int alignment,U max_chunk,int header,
        int raw,int capacity,const S* received,const unsigned char* body,U* sizes,
        U* pointers,int* status,S* allow){
    int lane=threadIdx.x;
    S n=received[0];
    // The first packet ends after capacity bytes; even its directory may not
    // be present. Never address it before checking the signed on-wire bound.
    if(n<=header||n>=raw||n>capacity){
        if(!lane)*allow=0;
        return;
    }
    const unsigned* directory=reinterpret_cast<const unsigned*>(body);
    U offset=header;bool bad=false;
    for(int first=0;first<chunks;first+=32){
        int i=first+lane;U size=i<chunks?directory[i]:0;
        bool bounded=i>=chunks||(size>0&&size<=max_chunk);
        bad|=__any_sync(warp_mask,!bounded);
        U padded=bounded?(size+alignment-1)/alignment*alignment:0;
        U prefix=padded;
        #pragma unroll
        for(int shift=1;shift<32;shift*=2){
            U prior=__shfl_up_sync(warp_mask,prefix,shift);
            if(lane>=shift)prefix+=prior;
        }
        if(i<chunks){
            sizes[i]=size;status[i]=0;
            pointers[i]=reinterpret_cast<U>(body)+offset+prefix-padded;
        }
        offset+=__shfl_sync(warp_mask,prefix,31);
    }
    if(!lane)*allow=!bad&&offset==U(n);
}

extern "C" __global__ void report_prefix(int chunks,int header,int raw,int capacity,
        const S* sent,const S* received,const int* status,S* valid,S* report){
    S n=*received;
    bool legal=(n==0||n==-S(raw)||(n>header&&n<raw));
    bool complete=legal&&(n>=0?n<=capacity:n>=-S(capacity));
    bool good=complete;
    if(complete&&n>0){
        good=(*valid!=0);
        for(int i=threadIdx.x;i<chunks;i+=32)good=good&&status[i]==0;
    }
    good=__all_sync(warp_mask,good);
    if(!threadIdx.x){
        report[0]=*sent;report[1]=n;
        report[2]=!legal?-1:(!complete?0:(good?1:-1));
        *valid=good;
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    module=cp.RawModule(code=_SOURCE,options=('--std=c++11',))
    return tuple(module.get_function(k) for k in ('prefix_directory','report_prefix'))


def prepare_prefix(codec, report):
    """Populate decoder scratch and write one host-readable (tx, rx, verdict) row."""
    c=codec
    with cp.cuda.Device(c.device.index),c._stream():
        directory,finish=_kernels(c.device.index)
        header=np.int32(c.header)
        capacity=np.int32(c.rx_limit)
        raw=np.int32(c.recv_raw.numel())
        chunks=np.int32(c.chunks)
        received=np.uint64(c.frames[1].data_ptr())
        directory((1,),(32,),(chunks,np.int32(c.alignment),np.uint64(c.capacity),header,raw,capacity,
             received,c.wires[1],c.sizes,c.pointers,c.status,c.valid))
        # The original GPU decoder's first instruction checks the directory
        # verdict. A tail, raw buffer, zero frame, or malformed layout never
        # enters any branch that follows a chunk pointer.
        c.blocks.decode(((c.blocks.words+127)//128,),(128,),
            (np.int32(c.blocks.words),c.pointers,c.sizes,c.predictor.rx_history,c.blocks.residual,c.status,c.valid))
        finish((1,),(32,),(chunks,header,raw,capacity,np.uint64(c.count.data_ptr()),received,c.status,c.valid,
                             np.uint64(report.data_ptr())))


def collect_prefixes(halo,axis,encoded,counts):
    reports=getattr(halo,'_prefix_status_reports',None)
    if reports is None:
        reports=halo._prefix_status_reports={}
    key=(axis,len(encoded))
    if key not in reports:
        reports[key]=counts.new_empty((len(encoded),3))
    result=reports[key]
    for i,(_,face) in enumerate(encoded):
        codec=face.codec
        codec.peer_count.copy_(codec.frames[1][:8].view(torch.int64))
        prepare_prefix(codec,result[i])
    rows=result.tolist()
    if any(status<0 for _,_,status in rows):
        raise ValueError('Invalid directory or residual group in a received RHS prefix')
    for (_,face),row in zip(encoded,rows,strict=True):
        face.codec.ready_prefixes+=int(row[2]>0)
        face.codec.incomplete_prefixes+=int(row[2]==0)
    return [n for tx,rx,_ in rows for n in (tx,rx)],[bool(row[2]) for row in rows]


def finish_prefixes(encoded,sizes,complete):
    pending=[]
    for (_,face),size,done in zip(encoded,sizes,complete,strict=True):
        if not done:
            c=face.codec
            c.prepare_unpack(size)
            pending.append(torch.from_dlpack(c.valid))
    if pending and not all(torch.cat(pending).tolist()):
        raise ValueError('Invalid directory or residual group in a received RHS tail')
    for (_,face),size in zip(encoded,sizes,strict=True):
        face.codec.commit_unpack(size)
