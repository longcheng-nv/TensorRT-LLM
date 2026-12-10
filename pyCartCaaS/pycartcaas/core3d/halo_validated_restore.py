"""Validate every peer's encoded structure before decoding directly to its final destinations."""
from functools import lru_cache
import os
import numpy as np
from .halo_cartesian_source import _ADDRESS,cartesian_source_rows


@lru_cache(maxsize=16)
def _pair(device,aligned,shared):
    import cupy as cp
    from .halo_adaptive import _SRC
    common='#define PCC_ALIGNED_WIDTH_READS\n' if aligned else ''
    first=common+'#define PCC_VALIDATE_RHS_ONLY\n#define PCC_IDENTICAL_RHS_CHUNKS\n#define PCC_IDENTICAL_RHS_GROUPS\n'
    second=common+'#define PCC_DIRECT_GHOST_RESTORE\n'
    if shared:second+='#define PCC_PRIVATE_RX_HISTORY\n'
    validator=cp.RawModule(code=first+_SRC,options=('--std=c++11',)).get_function('restore_groups')
    publish=cp.RawModule(code=second+_SRC+_ADDRESS,options=('--std=c++11',)).get_function('restore_groups')
    return validator,publish


class DirectGhostRestore:
    def __init__(self,codec,receive,parts):
        import cupy as cp
        rows,index=cartesian_source_rows(receive,parts)
        aligned=(os.getenv('PCC_RHS_ALIGNED_READS')=='1' and codec.alignment%8==0 and codec.header%8==0
                 and codec.wires[1].data.ptr%8==0)
        self.parts=tuple(parts)
        self.words=np.int32(receive.numel())
        self.grid=((receive.numel()+127)//128,)
        with cp.cuda.Device(codec.device.index),codec._stream():
            self.rows=cp.asarray(rows)
            self.index=cp.asarray(index)
            codec.blocks.decode,self.publish=_pair(codec.device.index,aligned,codec.private_receive)

    def __call__(self,c):
        self.publish(self.grid,(128,),(self.words,c.pointers,c.sizes,c.predictor.rx_history,c.target,
                      c.status,c.valid,self.rows,self.index,np.int32(c.target_ready)))
