"""Write an exact predictive prefix directly into its final contiguous send allocation."""
from functools import lru_cache

import cupy as cp
import numpy as np

from .halo_adaptive import _SRC
from .halo_exact_native import ExactNativeFace
from .halo_exact_prefix import ExactFrameMixin


_DIRECTORY = r"""
#ifdef PCC_RAGGED_PREFIX_GROUP
extern "C" __global__ void batch_directory(const PacketView* packets){
    const PacketView& v=packets[blockIdx.x];
    const int chunks=int(v.chunks),alignment=int(v.alignment),header=int(v.header),raw_bytes=int(8*v.words);
    U maximum=v.maximum;UC* frame=v.frame;const U* sizes=v.sizes;const int* status=v.status;
    U* offsets=v.offsets;long long* count=v.count;
#else
extern "C" __global__ void prefix_plan(int chunks, int alignment, U maximum, int header,
        int raw_bytes, UC* frame, const U* sizes, const int* status, U* offsets,
        long long* count){
#endif
    const int lane=threadIdx.x;
    unsigned* directory=reinterpret_cast<unsigned*>(frame+16);
    U base=0;
    bool bad=false, changed=false;
    for(int first=0;first<chunks;first+=32){
        const int i=first+lane;
        U n=i<chunks?sizes[i]:0;
        bool good=i>=chunks||(n>0&&n<=maximum&&status[i]==0);
        bad|=__any_sync(wm,!good);
        changed|=__any_sync(wm,i<chunks&&n!=1);
        U padded=good?(n+alignment-1)/alignment*alignment:0;
        U inclusive=padded;
        #pragma unroll
        for(int shift=1;shift<32;shift*=2){
            U left=__shfl_up_sync(wm,inclusive,shift);
            if(lane>=shift)inclusive+=left;
        }
        if(i<chunks){directory[i]=unsigned(n);offsets[i+1]=base+inclusive;}
        base+=__shfl_sync(wm,inclusive,31);
    }
    if(!lane){
        U total=base+header;
        long long n=bad||total>=U(raw_bytes)?-static_cast<long long>(raw_bytes):
            (changed?static_cast<long long>(total):0);
        *count=n;
        reinterpret_cast<long long*>(frame)[0]=n;
        reinterpret_cast<U*>(frame)[1]=0;
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    flags = "#define PCC_FINAL_RHS_WIRE\n#define PCC_IDENTICAL_RHS_GROUPS\n#define PCC_EXACT_PREFIX_DIRECT\n"
    module = cp.RawModule(code=flags+_SRC+_DIRECTORY,options=("--std=c++11",))
    return module.get_function("prefix_plan"),module.get_function("write_groups")


class ContiguousPrefixFace(ExactFrameMixin, ExactNativeFace):
    """Keep only a tag and group ends per chunk between analysis and writing."""
    def __init__(self,send,recv,workspace=None):
        super().__init__(send,recv,workspace,compact_metadata=True)
        self._setup_frames()
        self.direct_prefixes=0
        with cp.cuda.Device(self.device.index),self._stream():
            self._prefix_plan,self._direct_encode=_kernels(self.device.index)

    def measure(self,*,cartesian_source=None):
        # The count and directory remain available as soon as measure returns,
        # including for callers that inspect lengths before posting a prefix.
        self.blocks.compress_chunks(0,self.chunks,write_slots=False,cartesian_source=cartesian_source)
        with cp.cuda.Device(self.device.index),self._stream():
            self._prefix_plan((1,),(32,),(
                np.int32(self.chunks),np.int32(self.alignment),np.uint64(self.capacity),
                np.int32(self.header),np.int32(len(self.send_raw)),
                np.uint64(self.frames[0].data_ptr()),self.sizes,self.status,self.offsets,
                np.uint64(self.count.data_ptr())))

    def prefix(self):
        self.tx_limit,self.rx_limit=self.frame_limits()
        b=self.blocks
        with cp.cuda.Device(self.device.index),self._stream():
            body=self.wires[0]
            self._direct_encode(((b.words+127)//128,),(128,),(
                np.int32(b.words),np.int32(self.stride),b.residual,b.codes,b.maxima,
                self.slots,body[self.header:],self.offsets,self.sizes,
                np.uint64(self.count.data_ptr()),self.source,body,np.uint32(self.tx_limit)))
        self.direct_prefixes+=1
        return self.frames[0][:16+self.tx_limit],self.frames[1][:16+self.rx_limit]
