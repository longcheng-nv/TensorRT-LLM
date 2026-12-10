"""Produce the exact indexed RHS frame directly into its final contiguous wire allocation."""
from functools import lru_cache

import cupy as cp
import numpy as np

from .halo_adaptive import _SRC
from .halo_sparse_groups import GroupSparseFace


@lru_cache(maxsize=16)
def _writer(device, commit):
    defines = '#define PCC_FINAL_RHS_WIRE\n#define PCC_IDENTICAL_RHS_GROUPS\n'
    if commit:
        defines += '#define PCC_COMMIT_FINAL_WIRE\n'
    return cp.RawModule(code=defines+_SRC, options=('--std=c++11',)).get_function('write_groups')


class FinalWireFace(GroupSparseFace):
    def __init__(self, send, recv, workspace=None, *, private_receive=False,
                 after_counts=False, fuse_commit=False):
        if fuse_commit and not after_counts:
            raise ValueError("Fused send history publication requires an accepted positive count")
        super().__init__(send, recv, workspace, private_receive=private_receive, compact_metadata=True)
        self.after_counts = after_counts
        self.fuse_commit = fuse_commit
        self.external_wire_stream = False
        self._wire_grid = ((len(self.source)+127)//128,)
        with cp.cuda.Device(self.device.index), self._stream():
            self._encode_wire = _writer(self.device.index, False)
            self._encode_commit = _writer(self.device.index, True) if fuse_commit else None

    def measure(self, cartesian_source=None):
        self.blocks.measure(cartesian_source=cartesian_source, write_slots=False)
        with cp.cuda.Device(self.device.index), self._stream():
            self._omit((1,), (32,), (np.int32(self.chunks), self.sizes, np.uint64(self.count.data_ptr())))
        if not self.after_counts:
            self.write_wire()

    def write_wire(self, *, commit=False):
        with cp.cuda.Device(self.device.index), self._stream():
            args = (np.int32(len(self.source)), np.int32(self.stride), self.blocks.residual,
                    self.blocks.codes, self.blocks.maxima, self.slots, self.wires[0][self.header:],
                    self.offsets, self.sizes, np.uint64(self.count.data_ptr()))
            if commit:
                self._encode_commit(self._wire_grid, (128,), (*args, self.source, self.predictor.tx_history))
            else:
                self._encode_wire(self._wire_grid, (128,), args)

    def pack(self, size):
        if not size:
            return self.tx[:0]
        write = size > 0 and self.after_counts and not self.external_wire_stream
        commit = write and self.fuse_commit and not self.rotating_send
        if write:
            self.write_wire(commit=commit)
        if not self.rotating_send and not commit:
            with cp.cuda.Device(self.device.index), self._stream():
                self._advance_sender()
        return self.send_raw if size < 0 else self.tx[:size]
