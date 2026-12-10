"""Reversible warp bit planes of wall values relative to a shared FP64 predictor."""
from .cartesian_hosts import peer_is_remote
from functools import lru_cache
import os

import numpy as np
import torch

_SOURCE = r"""
typedef unsigned long long U;
#define FULL 0xffffffffu
__device__ U key(U x) { return x>>63 ? ~x : x^(1ULL<<63); }
__device__ U unkey(U x) { return x>>63 ? x^(1ULL<<63) : ~x; }
__device__ U residual(U word,U base) {
    U d=key(word)-key(base);
    return (d<<1)^(0ULL-(d>>63));
}
// Lane i initially holds row i. Five butterfly swaps transpose its 32 bits.
// The operation is its own inverse and does not interpret the FP64 payload.
__device__ unsigned transpose(unsigned x,int lane) {
    #pragma unroll
    for(int s=1;s<=16;s*=2) {
        unsigned mask=s==1 ? 0xaaaaaaaaU : s==2 ? 0xccccccccU : s==4 ? 0xf0f0f0f0U :
                      s==8 ? 0xff00ff00U : 0xffff0000U;
        unsigned y=__shfl_xor_sync(FULL,x,s);
        x=lane&s ? (x&mask)|((y&mask)>>s) : (x&~mask)|((y&~mask)<<s);
    }
    return x;
}
extern "C" __global__ void widths(int n,int fields,const U* x,const U* base,unsigned char* sizes) {
    int group=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    int groups=(n+31)/32;
    if(group>=fields*groups) return;
    int row=32*(group%groups)+lane;
    long long address=(long long)row*fields+group/groups;
    U value=row<n ? residual(x[address],base[address]) : 0;
    int bits=64-__clzll(value);
    for(int d=16;d;d/=2) bits=max(bits,__shfl_xor_sync(FULL,bits,d));
    if(!lane) sizes[group]=(unsigned char)bits;
}
extern "C" __global__ void pack(int n,int fields,const U* x,const U* base,const int* end,
                                const unsigned char* sizes,unsigned* payload, unsigned char* header,
                                const long long* mode,U* raw) {
    int group=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31,groups=(n+31)/32;
    if(group>=fields*groups) return;
    int row=32*(group%groups)+lane, bits=sizes[group], pos=end[group]-bits;
    long long address=(long long)row*fields+group/groups;
    if(mode && *mode<0) {
        if(row<n) raw[address]=x[address];
        return;
    }
    if (!lane && header) header[group]=(unsigned char)bits;
    U value=row<n ? residual(x[address],base[address]) : 0;
    unsigned lo=transpose((unsigned)value,lane);
    if(lane<bits) payload[pos+lane]=lo;
    if(bits>32) {
        unsigned hi=transpose((unsigned)(value>>32),lane);
        if(32+lane<bits) payload[pos+32+lane]=hi;
    }
}
extern "C" __global__ void blank_tail(unsigned char* packet,const long long* count,int cap) {
    long long n=*count;
    for(long long i=(n>=0?n:-n)+blockIdx.x*blockDim.x+threadIdx.x;i<cap;i+=blockDim.x*gridDim.x)
        packet[i]=0;
}
extern "C" __global__ void wire_size(int groups,int header,long long raw,const int* end,long long* count) {
    long long n=header+4LL*end[groups-1];
    *count=n<raw ? n : -raw;
}
extern "C" __global__ void unpack(int n,int fields,const unsigned char* sizes,const int* end,
                                const unsigned* payload,int nwords,const U* base,U* x,int* bad) {
    int group=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31,groups=(n+31)/32;
    if(group>=fields*groups) return;
    int bits=sizes[group],last=end[group],pos=last-bits;
    if(bits>64 || pos<0 || last>nwords || (group==fields*groups-1 && last!=nwords)) {
        if(!lane) atomicExch(bad,1);
        return;
    }
    unsigned lo=transpose(lane<bits ? payload[pos+lane] : 0,lane),hi=0;
    if(bits>32) hi=transpose(32+lane<bits ? payload[pos+32+lane] : 0,lane);
    int row=32*(group%groups)+lane;
    long long address=(long long)row*fields+group/groups;
    U zig=((U)hi<<32)|lo,delta=(zig>>1)^(0ULL-(zig&1));
    if(row<n) x[address]=unkey(key(base[address])+delta);
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    mod = cp.RawModule(code=_SOURCE, options=('--std=c++11',))
    return tuple(mod.get_function(n) for n in ('widths','pack','unpack','wire_size','blank_tail'))


def _layout(a):
    if a.ndim != 2 or not a.is_cuda or a.dtype != torch.float64 or not a.is_contiguous():
        raise ValueError("Expected a contiguous CUDA FP64 wall packet of shape (rows, fields)")
    rows, fields = a.shape
    groups = ((rows+31)//32)*fields
    if not groups or groups*64 >= 2**31:
        raise ValueError("Wall packet has unsupported size")
    return groups, (groups+3)//4*4, ((groups+3)//4,)


class WallValueFrame:
    def __init__(self, values, predictor):
        import cupy as cp
        self.groups, self.header, self.grid = _layout(values)
        if predictor.shape != values.shape or predictor.device != values.device or predictor.dtype != values.dtype:
            raise ValueError("A wall predictor must match its FP64 packet")
        self.values, self.predictor = values, predictor.contiguous()
        self.args = tuple(np.int32(d) for d in values.shape)
        self.kernels = _kernels(values.device.index)
        with cp.cuda.ExternalStream(torch.cuda.current_stream(values.device).cuda_stream):
            self.widths = cp.empty(self.groups, cp.uint8)
            self.kernels[0](self.grid,(128,),(*self.args,cp.from_dlpack(values),cp.from_dlpack(self.predictor),self.widths))
            self.ends = cp.cumsum(self.widths,dtype=cp.int32)
            size = self.header + self.ends[-1:].astype(cp.int64)*4
            self.count = torch.from_dlpack(cp.where(size < values.numel()*8, size, -values.numel()*8))

    def pack(self, size):
        import cupy as cp
        if size < 0:
            return self.values.view(torch.uint8).reshape(-1)
        out = torch.zeros(size,dtype=torch.uint8,device=self.values.device)
        with cp.cuda.ExternalStream(torch.cuda.current_stream(out.device).cuda_stream):
            packet = cp.from_dlpack(out)
            packet[:self.groups] = self.widths
            self.kernels[1](self.grid,(128,),(*self.args,cp.from_dlpack(self.values),cp.from_dlpack(self.predictor),
                                               self.ends,self.widths,packet[self.header:].view(cp.uint32),np.uint64(0),np.uint64(0),np.uint64(0)))
        return out


@lru_cache(maxsize=32)
def _stream(device, address):
    import cupy as cp
    return cp.cuda.ExternalStream(address, device_id=device)


def _active_stream(tensor):
    stream=torch.cuda.current_stream(tensor.device)
    return _stream(tensor.device.index, stream.cuda_stream)


def _ptr(tensor):
    return np.uint64(tensor.data_ptr())


class NativeWallValueFrame:
    """Launch on Torch's stream using the tensors' native device addresses."""
    def __init__(self, values, predictor):
        groups, self.header, self.grid = _layout(values)
        if predictor.shape!=values.shape or predictor.device!=values.device or predictor.dtype!=values.dtype:
            raise ValueError("A wall predictor must match its FP64 packet")
        self.values,self.predictor=values,predictor.contiguous()
        self.args=tuple(np.int32(d) for d in values.shape)
        self.kernels=_kernels(values.device.index)
        self.widths=torch.empty(groups,dtype=torch.uint8,device=values.device)
        self.stream=_active_stream(values)
        self.kernels[0](self.grid,(128,),(*self.args,_ptr(values),_ptr(self.predictor),_ptr(self.widths)),stream=self.stream)
        self.ends=torch.cumsum(self.widths,0,dtype=torch.int32)
        self.count=torch.empty(1,dtype=torch.int64,device=values.device)
        self.kernels[3]((1,),(1,),(np.int32(groups),np.int32(self.header),np.int64(values.numel()*8),
                                   _ptr(self.ends),_ptr(self.count)),stream=self.stream)

    def pack(self,size):
        if size<0:return self.values.view(torch.uint8).reshape(-1)
        out=torch.empty(size,device=self.values.device,dtype=torch.uint8)
        if self.widths.numel()!=self.header:
            out[self.widths.numel():self.header].zero_()
        self.kernels[1](self.grid,(128,),(*self.args,_ptr(self.values),_ptr(self.predictor),_ptr(self.ends),
                                        _ptr(self.widths),np.uint64(out.data_ptr()+self.header),_ptr(out),np.uint64(0),np.uint64(0)),stream=self.stream)
        return out

    def prefix(self,capacity):
        # The header and the first part of the body enter the same transfer.
        # Poorly compressible packets select their raw words on device.
        out=torch.empty(8+self.values.numel()*8,dtype=torch.uint8,device=self.values.device)
        out[:8].view(torch.int64).copy_(self.count)
        body=out[8:]
        if self.widths.numel()!=self.header:
            body[self.widths.numel():self.header].zero_()
        self.kernels[1](self.grid,(128,),(*self.args,_ptr(self.values),_ptr(self.predictor),_ptr(self.ends),
            _ptr(self.widths),np.uint64(body.data_ptr()+self.header),_ptr(body),_ptr(self.count),_ptr(body)),stream=self.stream)
        self.kernels[4]((16,),(128,),(_ptr(body),_ptr(self.count),np.int32(capacity)),stream=self.stream)
        return out


def native_unpack(packet, predictor, groups, header, grid):
    widths=packet[:groups]
    ends=torch.cumsum(widths,0,dtype=torch.int32)
    bad=torch.zeros(1,dtype=torch.int32,device=predictor.device)
    x=torch.empty_like(predictor)
    stream=_active_stream(x)
    _kernels(x.device.index)[2](grid,(128,),(*map(np.int32,x.shape),_ptr(widths),_ptr(ends),
        np.uint64(packet.data_ptr()+header),np.int32((len(packet)-header)//4),_ptr(predictor),_ptr(x),_ptr(bad)),stream=stream)
    return x,bad


def decode_wall_value(packet, size, predictor, *, native=False):
    """Return private output plus a device error bit; callers validate before publication."""
    import cupy as cp
    predictor = predictor.contiguous()
    groups, header, grid = _layout(predictor)
    if not packet.is_contiguous() or packet.ndim!=1 or packet.dtype!=torch.uint8 or packet.device!=predictor.device or packet.numel()!=abs(size):
        raise ValueError("Inconsistent wall packet storage or length")
    if size < 0:
        if -size != predictor.numel()*8:
            raise ValueError("Incorrect raw wall packet length")
        return packet.view(torch.float64).view_as(predictor), None
    if size<header or (size-header)%4 or size>=predictor.numel()*8:
        raise ValueError("Incorrect packed wall packet length")
    if native:
        return native_unpack(packet,predictor,groups,header,grid)
    x = torch.empty_like(predictor)
    with cp.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream):
        raw=cp.from_dlpack(packet)
        widths=raw[:groups]
        ends=cp.cumsum(widths,dtype=cp.int32)
        bad=cp.zeros(1,cp.int32)
        _kernels(x.device.index)[2](grid,(128,),(*map(np.int32,x.shape),widths,ends,raw[header:].view(cp.uint32),
                                                np.int32((size-header)//4),cp.from_dlpack(predictor),cp.from_dlpack(x),bad))
    return x, torch.from_dlpack(bad)


def exchange_wall_values(peers, values, send_base, receive_base, rank_block, rank, *, host_ids=None):
    """Exchange headers alongside uncompressed neighbours, then variable-size bodies."""
    import torch.distributed as dist
    values=values.contiguous()
    result=values.new_empty((peers.rows, values.shape[1]))
    if peers.self_source.stop>peers.self_source.start:
        result[peers.self_target].copy_(values[peers.self_source])
    frames={};incoming={};counts=[];first=[];raw_B=wire_B=0
    prefix=os.getenv("PCC_WALL_CODEC_PREFIX")=="1"
    native=prefix or os.getenv("PCC_WALL_CODEC_NATIVE")=="1"
    frame_class=NativeWallValueFrame if native else WallValueFrame

    def operation(ops, sender, data, peer):
        ops.append(dist.P2POp(dist.isend if sender else dist.irecv, data, peer, peers.group))

    def finish(ops):
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    for peer, tx, rx in peers.packets:
        cross = peer_is_remote(peers.local_ranks[peer],rank,rank_block,host_ids)
        if tx is not None:
            batch=values[tx]
            raw=batch.numel()*8
            if cross:raw_B+=raw
            if cross and raw>=65536:
                frame=frame_class(batch,send_base[tx])
                # Identical capacity at both ends, based only on the agreed shape.
                cap=(raw*(79 if batch.shape[1]==5 else 76)//800)*8 if prefix else 0
                whole=frame.prefix(cap) if prefix else None
                frames[peer]=(frame,len(counts),cap,whole)
                counts.append(frame.count)
                operation(first,True,whole[:8+cap] if prefix else frame.count,peer)
            else:
                operation(first,True,batch,peer)
                if cross:wire_B+=raw
        if rx is not None:
            view=result[rx]
            if cross and view.numel()*8>=65536:
                cap=(view.numel()*8*(79 if view.shape[1]==5 else 76)//800)*8 if prefix else 0
                whole=values.new_empty(8+view.numel()*8,dtype=torch.uint8) if prefix else None
                n=whole[:8].view(torch.int64) if prefix else values.new_empty(1,dtype=torch.int64)
                incoming[peer]=[rx,len(counts),whole,cap]
                counts.append(n)
                operation(first,False,whole[:8+cap] if prefix else n,peer)
            else:
                operation(first,False,view,peer)
    finish(first)
    if not counts:return result,None,raw_B,wire_B
    lengths=torch.cat(counts).tolist()
    second=[]
    # Launch order remains monotonic in global peer rank for both waves.
    for peer, _, _ in peers.packets:
        if peer in frames:
            frame,slot,cap,whole=frames[peer]
            n=lengths[slot]
            if prefix:
                if abs(n)>cap:operation(second,True,whole[8+cap:8+abs(n)],peer)
            else:
                operation(second,True,frame.pack(n),peer)
            wire_B+=8+max(abs(n),cap)
        if peer in incoming:
            rx,slot,whole,cap=incoming[peer]
            n=lengths[slot]
            if prefix:
                buf=whole[8:8+abs(n)]
                if abs(n)>cap:operation(second,False,buf[cap:],peer)
            else:
                buf=(result[rx].view(torch.uint8).reshape(-1) if n<0 else
                     values.new_empty(abs(n),dtype=torch.uint8))
                operation(second,False,buf,peer)
            incoming[peer][2]=buf
    finish(second)
    failures=[]
    for rx,slot,packet,_ in incoming.values():
        n=lengths[slot]
        if n>0:
            decoded,bad=decode_wall_value(packet,n,receive_base[rx],native=native)
            result[rx].copy_(decoded)
            failures.append(bad)
        elif prefix:
            result[rx].copy_(packet.view(torch.float64).view_as(result[rx]))
    error = 'Invalid lossless wall packet' if failures and bool(torch.cat(failures).any()) else None
    return result,error,raw_B,wire_B


@lru_cache(maxsize=16)
def _lookup_kernel(device):
    import cupy as cp
    return cp.RawKernel(r'''
    extern "C" __global__ void lookup(int n,int m,int fields,const long long* keys,
        const long long* old,const unsigned long long* values,unsigned long long* out) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=n) return;
        long long key=keys[i];
        int lo=0,hi=m;
        while(lo<hi) {
            int mid=lo+(hi-lo)/2;
            if(old[mid]<key) lo=mid+1;
            else hi=mid;
        }
        bool found=lo<m && old[lo]==key;
        for(int j=0;j<fields;++j)
            out[(long long)i*fields+j]=found ? values[(long long)lo*fields+j] : 0;
    }''','lookup')


class WallReadHistory:
    """Previous transmitted predictor in (peer, global cell) order on both endpoints."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sent = self.received = None

    def predict(self, keys, source, fields):
        import cupy as cp
        out=torch.empty((len(keys),fields),device=keys.device,dtype=torch.float64)
        if source is None or not source[0].numel():
            return out.zero_()
        if not keys.numel():
            return out
        old,values=source
        with cp.cuda.ExternalStream(torch.cuda.current_stream(keys.device).cuda_stream):
            _lookup_kernel(keys.device.index)(((len(keys)+127)//128,), (128,),
                (np.int32(len(keys)),np.int32(len(old)),np.int32(fields),cp.from_dlpack(keys),
                 cp.from_dlpack(old),cp.from_dlpack(values),cp.from_dlpack(out)))
        return out
