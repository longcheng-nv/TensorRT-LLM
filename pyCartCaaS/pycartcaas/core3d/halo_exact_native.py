"""Transactional, word-exact sparse adaptive payloads for staged Cartesian faces."""
import cupy as cp
import numpy as np

from .halo_identical import IdenticalAdaptiveFace


class ExactNativeFace(IdenticalAdaptiveFace):
    """Keep both endpoint predictors unchanged until the local decode verdict."""

    custom_graph_codec=True
    tolerance=0.0
    def __init__(self,send,recv,workspace=None,*,compact_metadata=False):
        super().__init__(send,recv,workspace,compact_metadata=compact_metadata)
        self.observed_counts=[0,0,0]
        self._pending_send=0

    def pack(self,size):
        self.observed_counts[1+(size>0)-(size<0)]+=1
        self._pending_send=size
        if size<0:
            return self.send_raw
        if not size:
            return self.tx[:0]
        with cp.cuda.Device(self.device.index),self._stream():
            self.gather((self.chunks,),(256,),(self.slots,np.uint64(self.stride),self.sizes,self.offsets,
                                              self.wires[0][self.header:]))
        return self.tx[:size]

    def commit_unpack(self,size):
        super().commit_unpack(size)
        if self._pending_send:
            # Directory scratch has already been reused for the peer's packet.
            # A receiver may select different chunks than this sender.
            with cp.cuda.Device(self.device.index),self._stream():
                self.predictor.tx_history[:]=self.source
        self._pending_send=0
