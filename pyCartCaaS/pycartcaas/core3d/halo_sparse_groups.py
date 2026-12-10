"""Skip intermediate stores and persistent updates for unchanged 32-word groups."""
from functools import lru_cache
import os
import cupy as cp
import numpy as np
from .halo_adaptive import _SRC
from .halo_identical import IdenticalAdaptiveFace


_GROUP_KERNELS=r"""
extern "C" __global__ void advance_groups(int n,const UC* codes,const U* source,U* history) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && codes[i>>5])history[i]=source[i];
}
extern "C" __global__ void commit_groups(int n,const U* pointers,const U* staged,U* history,U* output,int init) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int chunk=i>>13,group=(i>>5)&255;
    const UC* slot=reinterpret_cast<const UC*>(pointers[chunk]);
    int mode=slot[0];
    bool changed=mode==1;
    if(mode==2){
        const unsigned short* ends=reinterpret_cast<const unsigned short*>(slot+8);
        changed=ends[group]!=(group?ends[group-1]:0);
    }
    if(changed){
        U value=staged[i];history[i]=value;
#ifndef PCC_PRIVATE_RX_HISTORY
        output[i]=value;
#endif
    }
    else if(!init)output[i]=history[i];
}
"""


@lru_cache(maxsize=16)
def _group_kernels(device,warp_widths,aligned_reads,private_receive=False):
    defines='#define PCC_IDENTICAL_RHS_CHUNKS\n#define PCC_IDENTICAL_RHS_GROUPS\n'
    if private_receive:defines+='#define PCC_PRIVATE_RX_HISTORY\n'
    if warp_widths:defines+='#define PCC_WARP_WIDTH_COUNTS\n'
    if aligned_reads:defines+='#define PCC_ALIGNED_WIDTH_READS\n'
    module=cp.RawModule(code=defines+_SRC+_GROUP_KERNELS,
                        options=('--std=c++11',))
    return tuple(module.get_function(name) for name in
                 ('analyze','write_groups','restore_groups','advance_groups','commit_groups'))


class GroupSparseFace(IdenticalAdaptiveFace):
    def __init__(self,send,recv,workspace=None,*,private_receive=False,compact_metadata=False):
        super().__init__(send,recv,workspace,private_receive=private_receive,compact_metadata=compact_metadata)
        with cp.cuda.Device(self.device.index),self._stream():
            aligned=(os.getenv('PCC_RHS_ALIGNED_READS')=='1' and self.alignment%8==0
                     and self.header%8==0 and self.wires[1].data.ptr%8==0)
            (self.blocks.analysis,self.blocks.encode,self.blocks.decode,
             self._advance,self._changed)=_group_kernels(self.device.index,os.getenv('PCC_RHS_WARP_WIDTHS')=='1',
                                                       aligned,private_receive)

    def _advance_sender(self):
        self._advance(self.grid,(256,),(np.int32(len(self.source)),self.blocks.codes,self.source,self.predictor.tx_history))

    def _commit_changed(self,n,history):
        # All peers' frame directories and group payloads passed their device
        # verdict before this kernel can dereference the immutable wire data.
        self._changed(self.grid,(256,),(n,self.pointers,self.blocks.residual,history,self.target,
                                       np.int32(self.target_ready)))
