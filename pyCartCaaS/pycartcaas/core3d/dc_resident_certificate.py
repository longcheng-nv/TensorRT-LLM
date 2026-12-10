"""Use the already-current pressure strip to defer full DC face materialization."""
from functools import lru_cache
from math import prod

import numpy as np
import torch

from .brick_halo import exchange_faces
from .dc_certificate import reference_pressure_band
from .dc_pair_certificate import DCPairCertificate


# A block walks one strip in contiguous ownership order; for the x face its
# six consecutive x elements are adjacent in each row even on a pitched field.
_SOURCE = r"""
extern "C" __global__ void stripe(const double* p, unsigned char* votes,
    int blocks, int nx, int ny, int nz, int axis, unsigned sides, double low, double high) {
    const int side=blockIdx.y;
    if(!(sides & (1u<<side)))return;
    const int size[3]={nx,ny,nz};
    const long long stride[3]={1,nx,(long long)nx*ny};
    const long long pitch=stride[axis], len=size[axis], width=(long long)nx*ny*nz/len;
    const long long offset=side ? (len-6)*pitch : 0;
    bool good=true;
    for(long long k=(long long)blockIdx.x*blockDim.x+threadIdx.x; k<6*width;
        k+=(long long)gridDim.x*blockDim.x) {
        const long long outer=k/(6*pitch), in=k%(6*pitch);
        double x=p[offset+outer*(len*pitch)+in];
        good=good && x>=low && x<=high;
    }
    int all=__syncthreads_and(good);
    if(!threadIdx.x)votes[side*blocks+blockIdx.x]=all;
}
extern "C" __global__ void finish(const unsigned char* votes, int blocks, unsigned sides,
                                   unsigned char* result) {
    const int side=blockIdx.x;
    if(!(sides & (1u<<side)))return;
    bool good=true;
    for(int k=threadIdx.x;k<blocks;k+=blockDim.x)good=good&&votes[side*blocks+k]!=0;
    int all=__syncthreads_and(good);
    if(!threadIdx.x)result[side]=all;
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module=cp.RawModule(code=_SOURCE,options=('--std=c++11','--fmad=false'))
    return module.get_function('stripe'),module.get_function('finish')


class ResidentDCPair(DCPairCertificate):
    def __init__(self,like,gamma,safe_ratio,*,learn_selected=False):
        super().__init__(like,learn_selected=learn_selected)
        self.band=reference_pressure_band(gamma,safe_ratio)
        self.blocks=192
        self.votes=like.new_empty((2,self.blocks),dtype=torch.uint8)
        self.resident_sides=self.deferred_summaries=0

    def pressure_flags(self,pressure,axis,sides):
        if not sides:
            return
        nz,ny,nx=pressure.shape
        if not pressure.is_contiguous() or pressure.dtype!=torch.float64:
            raise ValueError('The resident DC pressure must be a contiguous FP64 volume')
        if pressure.device.type=='cpu':
            for side in sides:
                dim=2-axis
                strip=pressure.narrow(dim,0 if side<0 else pressure.shape[dim]-6,6)
                self.bits[0,int(side>0)]=torch.all((strip>=self.band[0]) & (strip<=self.band[1]))
            return
        import cupy as cp
        ptr=lambda v:np.uint64(v.data_ptr())
        selection=np.uint32(sum(1<<int(side>0) for side in sides))
        with cp.cuda.Device(pressure.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(pressure.device).cuda_stream):
            scan,finish=_kernels(pressure.device.index)
            scan((self.blocks,2),(256,),(ptr(pressure),ptr(self.votes),np.int32(self.blocks),
                np.int32(nx),np.int32(ny),np.int32(nz),np.int32(axis),selection,*map(np.float64,self.band)))
            finish((2,),(256,),(ptr(self.votes),np.int32(self.blocks),selection,ptr(self.bits[0])))

    def ghosts(self,op,field,axis,quiet_sides):
        dimension=3-axis
        length=field.shape[dimension]
        tangents=[n for j,n in enumerate(field.shape[1:]) if j!=dimension-1]
        width=prod(tangents)
        nominal=9*((width+7)//8)
        local_faces,first,peers,strips,bounds={},{},{},{},{}

        def nearest(side):
            face=field.narrow(dimension,0 if side<0 else length-1,1)
            shape=list(face.shape)
            shape[dimension]=3
            return face.expand(shape)

        def make_summary(side):
            strip=field.narrow(dimension,0 if side<0 else length-6,6)
            strip=strip.movedim(dimension,1).reshape(5,6,-1)
            own=op._summary(strip)
            if own.dtype!=torch.uint8 or own.nbytes!=nominal:
                raise ValueError('Resident pressure framing requires a detailed native nine-byte summary')
            strips[side]=strip
            bounds[side]=(peers[side],own,torch.empty_like(own))
            return bounds[side]

        for side,(peer,cross_host) in op.peers[axis].items():
            if side in quiet_sides:
                local_faces[side]=nearest(side)
            elif cross_host:
                peers[side]=peer
            else:
                original=field.narrow(dimension,0 if side<0 else length-3,3).contiguous()
                receive=torch.empty_like(original)
                first[side]=peer,original,receive
                local_faces[side]=receive
        if not peers:
            exchange_faces(first,op.group)
            return local_faces

        compact={s for s in peers if self.expected.get((axis,s),not self.learn_selected)}
        scanned=compact if self.learn_selected else peers
        self.pressure_flags(op.pressure,axis,scanned)
        for side,peer in peers.items():
            i=int(side>0)
            first[side]=(peer,self.side_flags[0][i],self.side_flags[1][i]) if side in compact else make_summary(side)
        exchange_faces(first,op.group)
        if self.learn_selected:
            quiet=dict.fromkeys(peers,False)
            if compact:
                own,remote=self.bits.tolist()
                quiet.update({s:bool(own[int(s>0)] and remote[int(s>0)]) for s in compact})
        else:
            self._flags({s:b for s,(_,_,b) in bounds.items()},self.bits[1])
            own,remote=self.bits.tolist()
            quiet={s:bool(own[int(s>0)] and remote[int(s>0)]) for s in peers}
        repairs={s:make_summary(s) for s in compact if not quiet[s]}
        if repairs:
            exchange_faces(repairs,op.group)

        payloads,columns={},{}
        for side,peer in peers.items():
            if quiet[side]:
                op.network_tiles+=(width+7)//8
                local_faces[side]=nearest(side)
                continue
            _,own,remote=bounds[side]
            indices=op._select(own,remote,width)
            columns[side]=indices
            if indices.numel():
                face=strips[side].narrow(1,0 if side<0 else 3,3)
                msg=op._payload(face,indices,side)
                payloads[side]=(peer,msg,torch.empty_like(msg))
        exchange_faces(payloads,op.group)
        for side,indices in columns.items():
            if side not in payloads:
                local_faces[side]=nearest(side)
                continue
            strip=strips[side]
            base=strip[:,:1] if side<0 else strip[:,-1:]
            ghost=base.expand(-1,3,-1).contiguous()
            op._restore(ghost,indices,payloads[side][2],side)
            local_faces[side]=ghost.reshape(5,3,*tangents).movedim(1,dimension)

        sent=len(compact)+nominal*(len(peers)-len(compact)+len(repairs))
        self.attempted+=len(compact)
        self.proven+=sum(quiet.values())
        self.misses+=len(repairs)
        self.resident_sides+=len(scanned)
        self.deferred_summaries+=len(compact)-len(repairs)
        self.summary_bytes+=nominal*len(peers)
        self.sent_bytes+=sent
        op.wire_bytes+=sent+sum(v.nbytes for _,v,_ in payloads.values())
        op.raw_network_bytes+=5*3*8*width*len(peers)
        self.learn(axis,quiet,compact,columns)
        return local_faces
