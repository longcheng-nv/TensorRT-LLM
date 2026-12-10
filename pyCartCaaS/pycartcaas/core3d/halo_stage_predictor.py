"""Lossless RHS packet predictor using three successive SSPRK input frames."""
from functools import lru_cache

import cupy as cp
import numpy as np

from .halo_adaptive import AdaptiveBitpackFace
from .halo_identical import _routed_kernels


@lru_cache(maxsize=16)
def _advance(device):
    return cp.RawKernel(r"""
    using U=unsigned long long;
    __device__ inline U ordered(U x){return (x>>63)?~x:(x^(1ull<<63));}
    __device__ inline U original(U x){return (x>>63)?(x^(1ull<<63)):~x;}
    extern "C" __global__ void advance(int n,int phase,int warm,const U* value,U* a,U* b,U* c,U* out) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=n)return;
        U bits=value[i], v=ordered(bits);
        if(phase==0){
            if(warm){U d=v-ordered(a[i]);b[i]=original(ordered(b[i])+d);c[i]=original(ordered(c[i])+d);}
            a[i]=bits;
        }else if(phase==1){
            if(warm){
                U e=v-ordered(b[i]);
                U half=(e>>1)|(e&(1ull<<63));
                c[i]=original(ordered(c[i])+half);
            }
            b[i]=bits;
        }else c[i]=bits;
        if(out)out[i]=bits;
    }""","advance",options=("--std=c++17",))


class _StageBank:
    def __init__(self,initial):
        self.planes=(initial,cp.zeros_like(initial),cp.zeros_like(initial))
        self.count=0
        self.last=initial

    def predicted(self):
        if self.count<3:return self.last
        return self.planes[(1,1,2)[self.count%3]]

    def commit(self,kernel,values,output=None):
        phase=self.count%3
        kernel(((len(values)+255)//256,),(256,),(
            np.int32(len(values)),np.int32(phase),np.int32(self.count>=3),values,*self.planes,
            output if output is not None else np.uint64(0)))
        self.last=self.planes[phase]
        self.count+=1


class StageAdaptiveFace(AdaptiveBitpackFace):
    """Same adaptive residual codes, with a predictor reproducible at each endpoint.

    The outgoing and incoming banks advance on every frame including raw and
    omitted packets. Additional CFL calls and numerical retries can shift the
    phase, but sender and receiver still reconstruct all absolute words.
    """
    def __init__(self,send,recv,workspace=None):
        super().__init__(send,recv,workspace)
        with cp.cuda.Device(self.device.index),self._stream():
            self.sent=_StageBank(self.predictor.tx_history)
            self.received=_StageBank(self.predictor.rx_history)
            self._advance=_advance(self.device.index)
            self._omit=_routed_kernels(self.device.index)[0]

    def measure(self):
        with cp.cuda.Device(self.device.index),self._stream():
            self.predictor.tx_history=self.sent.predicted()
            try:
                super().measure()
                self._omit((1,),(32,),(np.int32(self.chunks),self.sizes,np.uint64(self.count.data_ptr())))
            finally:
                self.predictor.tx_history=self.sent.last

    def pack(self,size):
        with cp.cuda.Device(self.device.index),self._stream():
            self.sent.commit(self._advance,self.source)
            self.predictor.tx_history=self.sent.last
            if size<0:return self.send_raw
            if size:
                self.gather((self.chunks,),(256,),(self.slots,np.uint64(self.stride),self.sizes,
                            self.offsets,self.wires[0][self.header:]))
            return self.tx[:size]

    def receive(self,size):
        if not size:return self.rx[:0]
        if size==-len(self.recv_raw):return self.rx
        return super().receive(size)

    def prepare_unpack(self,size):
        with cp.cuda.Device(self.device.index),self._stream():
            self.predictor.rx_history=self.received.predicted()
            try:
                if size:super().prepare_unpack(size)
                else:self.valid.fill(1)
            finally:self.predictor.rx_history=self.received.last

    def commit_unpack(self,size):
        with cp.cuda.Device(self.device.index),self._stream():
            predicted=self.received.predicted()
            values=(self.wires[1].view(cp.uint64) if size<0 else self.blocks.residual if size else predicted)
            self.received.commit(self._advance,values,self.target)
            self.predictor.rx_history=self.received.last

    def unpack(self,size):
        self.prepare_unpack(size)
        if not self.valid.item():raise ValueError("Invalid directory or residual group in a staged RHS face")
        self.commit_unpack(size)
