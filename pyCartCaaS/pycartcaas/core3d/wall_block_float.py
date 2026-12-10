"""48-bit shared-exponent residuals for remote wall reads with a checked FP64 escape."""
from functools import lru_cache
import numpy as np
import torch
import torch.distributed as dist

from .cartesian_hosts import peer_is_remote

# A warp encodes 32 rows of one conservative component. Two FP64 header
# values and three planes of 16-bit words occupy exactly 208 bytes.
_SOURCE = r"""
typedef unsigned short U16;
typedef unsigned long long U64;
constexpr int frame_group=208;
extern "C" __global__ void pack(const double* src, unsigned char* packet, int rows, int fields) {
    int group=((long long)blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int field=group%fields, block=group/fields, row=32*block+lane;
    if(block*32>=rows)return;
    unsigned char* frame=packet+8+(long long)group*frame_group;
    const double value=row<rows?src[(long long)row*fields+field]:0.;
    const double reference=__shfl_sync(0xffffffff,value,0);
    const double difference=value-reference;
    double peak=row<rows?fabs(difference):0.;
    for(int d=16;d;d/=2)peak=fmax(peak,__shfl_xor_sync(0xffffffff,peak,d));
    // frexp(peak)'s exponent minus 47 gives a signed 48-bit residual.
    const int exponent=(peak>0. && isfinite(peak))?ilogb(peak)+1-47:0;
    const double scale=ldexp(1.,exponent);
    long long code=0;
    bool bad=!isfinite(value) || !isfinite(reference) || !isfinite(difference) || scale==0.;
    if (!bad && row<rows) {
        double v=ldexp(difference,-exponent);
        v=fmax(-140737488355328.,fmin(140737488355327.,v));
        code=__double2ll_rn(v);
        const double decoded=__fma_rn((double)code,scale,reference);
        bad=(!isfinite(decoded) || fabs(decoded-value)>2.e-14 ||
            (value==0. && __double_as_longlong(value)!=__double_as_longlong(decoded)));
    }
    if (__ballot_sync(0xffffffff,row<rows && bad) && !lane)
        atomicOr((unsigned int*)packet,1u);
    if (!lane) {
        ((double*)frame)[0]=reference;
        ((double*)frame)[1]=scale;
    }
    U16* words=(U16*)(frame+16);
    U64 bits=(U64)code;
    words[lane]=(U16)bits; words[32+lane]=(U16)(bits>>16); words[64+lane]=(U16)(bits>>32);
}
extern "C" __global__ void unpack(const unsigned char* packet, double* dst, int rows, int fields) {
    int group=((long long)blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int field=group%fields, row=32*(group/fields)+lane;
    if(row>=rows)return;
    const unsigned char* frame=packet+8+(long long)group*frame_group;
    const U16* words=(const U16*)(frame+16);
    U64 bits=(U64)words[lane]|((U64)words[32+lane]<<16)|((U64)words[64+lane]<<32);
    long long code=(long long)(bits<<16)>>16;
    dst[(long long)row*fields+field]=__fma_rn((double)code,((const double*)frame)[1],((const double*)frame)[0]);
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    mod=cp.RawModule(code=_SOURCE,options=('--std=c++17',))
    return mod.get_function('pack'),mod.get_function('unpack')


def frame_bytes(array):
    rows,fields=array.shape
    return 8+208*((rows+31)//32)*fields


def _supported(array):
    rows, fields = array.shape
    return (array.is_cuda and array.dtype == torch.float64 and array.is_contiguous()
            and 0 < rows <= 2**31-32 and 0 < fields and ((rows+31)//32)*fields <= 2**31-4)


def _launch(name, values, packet):
    import cupy as cp
    if (not _supported(values) or packet.device!=values.device or packet.dtype!=torch.uint8
            or not packet.is_contiguous() or packet.numel()!=frame_bytes(values)):
        raise ValueError("Expected a packed FP64 wall matrix and its 48-bit frame")
    n,c=values.shape
    count=((n+31)//32)*c
    tensors=(values,packet) if name==0 else (packet,values)
    with cp.cuda.Device(values.device.index), cp.cuda.ExternalStream(torch.cuda.current_stream(values.device).cuda_stream):
        _kernels(values.device.index)[name](((count+3)//4,),(128,),
            (*[np.uint64(v.data_ptr()) for v in tensors],np.int32(n),np.int32(c)))


def encode(values):
    packet=values.new_empty(frame_bytes(values),dtype=torch.uint8)
    packet[:8].zero_()
    _launch(0,values,packet)
    return packet


def _wait(ops):
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()


def exchange(peers, values, rank, hosts):
    """Use one bounded frame per ordinary peer and exact FP64 for any failed frame."""
    values=values.contiguous()
    result=values.new_empty((peers.rows,values.shape[1]))
    if peers.self_source.stop>peers.self_source.start:
        result[peers.self_target].copy_(values[peers.self_source])
    ops=[];frames=[];flags=[]
    raw=wire=escapes=0
    for peer,tx,rx in peers.packets:
        remote=peer_is_remote(peers.local_ranks[peer],rank,1,hosts)
        for sending,span in ((True,tx),(False,rx)):
            if span is None:continue
            matrix=values[span] if sending else result[span]
            size=matrix.nbytes
            message=matrix
            if remote and size>=8192 and _supported(matrix) and frame_bytes(matrix)<size:
                message=encode(matrix) if sending else matrix.new_empty(frame_bytes(matrix),dtype=torch.uint8)
                frames.append((sending,matrix,peer,message))
                flags.append(message[:4].view(torch.int32))
            ops.append(dist.P2POp(dist.isend if sending else dist.irecv,message,peer,peers.group))
            if remote and sending:raw+=size;wire+=message.nbytes
    _wait(ops)
    if frames:
        # Both sides inspect the same delivered flag. At most one extra round
        # carries original FP64 words if a component exceeds the bound.
        required=torch.cat(flags).tolist()
        ops=[]
        for fallback,(sending,matrix,peer,packet) in zip(required,frames):
            if fallback:
                ops.append(dist.P2POp(dist.isend if sending else dist.irecv,matrix,peer,peers.group))
                if sending:wire+=matrix.nbytes;escapes+=1
            elif not sending:
                _launch(1,matrix,packet)
        _wait(ops)
    return result,raw,wire,escapes
