"""Set a bounded CUDA grid for local NVLink copies that share the GPU with fluid work."""
from functools import lru_cache


_SOURCE = r"""
using U = unsigned long long;
extern "C" __global__ void limited_rectangles(const U* regions,int total) {
    const U* region=regions;
    int prior=0;
    for(int piece=blockIdx.x;piece<total;piece+=gridDim.x){
        while(piece>=region[0]){prior=region[0];region+=12;}
        int i=(piece-prior)*blockDim.x+threadIdx.x;
        if(i>=region[1])continue;
        int nx=region[2],ny=region[3],row=i/nx,x=i%nx;
        int y=row%ny,z=row/ny;
        const U* source=reinterpret_cast<const U*>(region[4])+z*region[6]+y*region[7]+x;
        U* target=reinterpret_cast<U*>(region[8])+z*region[10]+y*region[11]+x;
        #pragma unroll
        for(int c=0;c<5;++c)target[c*region[9]]=source[c*region[5]];
    }
}
"""


@lru_cache(maxsize=16)
def limited_copy_kernel(device):
    import cupy as cp
    kernel=cp.RawKernel(_SOURCE,'limited_rectangles')
    kernel.compile()
    return kernel
