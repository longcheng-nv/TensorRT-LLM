"""Lossless four-component wall returns using three momenta and kinetic-energy work."""
from .cartesian_hosts import peer_is_remote
from functools import lru_cache

import numpy as np
import torch
import torch.distributed as dist


_SOURCE = r"""
typedef unsigned long long U;
__device__ U energy_guess(const double* base,const double* momentum) {
    double work=0.;
    #pragma unroll
    for(int j=0;j<3;++j) {
        double old=base[j+1],next=momentum[j];
        work+=(next-old)*(.5*next+.5*old);
    }
    double predicted=base[4]+work/base[0];
    return __double_as_longlong(isfinite(predicted) ? predicted : base[4]);
}
extern "C" __global__ void pack(int n,const double* updated,const double* base,U* packet) {
    int row=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
    unsigned tag=0;
    if(row<n) {
        const double* values=updated+4LL*row;
        U correction=__double_as_longlong(values[3])-energy_guess(base+5LL*row,values);
        tag=correction==0 ? 0 : correction==1 ? 1 : correction==~0ULL ? 2 : 3;
        #pragma unroll
        for(int j=0;j<3;++j) packet[1+3LL*row+j]=__double_as_longlong(values[j]);
    }
    unsigned a=__ballot_sync(0xffffffffu,tag&1),b=__ballot_sync(0xffffffffu,tag&2);
    if(!lane && row<n) {
        packet[1+3LL*n+row/32]=((U)b<<32)|a;
        if(a&b) atomicExch(packet,1ULL);
    }
}
extern "C" __global__ void unpack(int n,const U* packet,const double* base,const U* exact,U* result) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n) return;
    const U* values=packet+1+3LL*row;
    #pragma unroll
    for(int j=0;j<3;++j) result[4LL*row+j]=values[j];
    if(exact) { result[4LL*row+3]=exact[row]; return; }
    U tag=packet[1+3LL*n+row/32]>>(row&31);
    U correction=(tag&1)-((tag>>32)&1);
    result[4LL*row+3]=energy_guess(base+5LL*row,(const double*)values)+correction;
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module = cp.RawModule(code=_SOURCE)
    return tuple(module.get_function(name) for name in ("pack","unpack"))


def _empty(rows, like):
    return torch.empty(1+3*rows+(rows+31)//32,dtype=torch.int64,device=like.device)


def pack(values, base):
    import cupy as cp

    n = len(values)
    if n == 0 or values.shape != (n,4) or base.shape != (n,5):
        raise ValueError("Expected corrected momentum and energy with a matching conservative predictor")
    packet = _empty(n,values)
    packet[:1].zero_()
    with cp.cuda.ExternalStream(torch.cuda.current_stream(values.device).cuda_stream):
        _kernels(values.device.index)[0](((n+127)//128,),(128,),
            (np.int32(n),np.uint64(values.data_ptr()),np.uint64(base.data_ptr()),np.uint64(packet.data_ptr())))
    return packet


def unpack(packet, base, result, exact=None):
    import cupy as cp

    n = len(result)
    with cp.cuda.ExternalStream(torch.cuda.current_stream(result.device).cuda_stream):
        _kernels(result.device.index)[1](((n+127)//128,),(128,),
            (np.int32(n),np.uint64(packet.data_ptr()),np.uint64(base.data_ptr()),
             np.uint64(exact.data_ptr() if exact is not None else 0),np.uint64(result.data_ptr())))


def exchange_kinetic_values(peers, values, send_base, receive_base, rank_block, rank, *, host_ids=None):
    """Send one fixed packet. A peer needs the energy sidecar only on an escape."""
    values = values.contiguous()
    result = values.new_empty((peers.rows,4))
    if peers.self_source.stop>peers.self_source.start:
        result[peers.self_target].copy_(values[peers.self_source])
    frames, flags, requests = [], [], []
    raw_bytes = wire_bytes = escapes = 0

    def post(sending, data, peer):
        requests.append(dist.P2POp(dist.isend if sending else dist.irecv,data,peer,peers.group))

    def finish():
        if requests:
            for work in dist.batch_isend_irecv(requests):
                work.wait()
            requests.clear()

    for peer,tx,rx in peers.packets:
        remote = peer_is_remote(peers.local_ranks[peer],rank,rank_block,host_ids)
        for sending,span in ((True,tx),(False,rx)):
            if span is None:
                continue
            view = values[span] if sending else result[span]
            size = view.numel()*8
            if sending and remote:
                raw_bytes += size
            if remote and size>=65536:
                frame = pack(view,send_base[span]) if sending else _empty(len(view),view)
                frames.append((peer,sending,span,frame))
                flags.append(frame[:1])
            else:
                frame = view
            post(sending,frame,peer)
            if sending and remote:
                wire_bytes += frame.numel()*8
    finish()
    if not flags:
        return result,raw_bytes,wire_bytes,escapes

    # Original finite and nonfinite words are representable for every packet.
    # The receiver applies exactly the integer correction computed on the sender.
    exceptional = torch.cat(flags).tolist()
    decoding, sidecars = [], []
    for (peer,sending,span,frame),extra in zip(frames,exceptional):
        exact = None
        if extra:
            exact = values[span,3].contiguous() if sending else result.new_empty(len(result[span]))
            sidecars.append(exact)
            post(sending,exact,peer)
            if sending:
                wire_bytes += exact.numel()*8
                escapes += 1
        if not sending:
            decoding.append((span,frame,exact))
    finish()
    for span,frame,exact in decoding:
        unpack(frame,receive_base[span],result[span],exact)
    return result,raw_bytes,wire_bytes,escapes
