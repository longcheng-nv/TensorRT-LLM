"""Fuse a ready Cartesian packet gather with its unchanged 32-word codec analysis."""
from functools import lru_cache
import os
import numpy as np
from .halo_ghost_commit import ghost_commit_rows


def cartesian_source_rows(send, parts):
    """Give each packed component its source strides; trailing padding is literal zero."""
    rows=[]
    for _, cells, nx, ny, offset, address, sc, sz, sy, sx in ghost_commit_rows(send,parts):
        if not address:
            rows.append((offset+cells,0,offset,1,1,0,0,0))
            continue
        for c in range(5):
            start=offset+c*cells
            rows.append((start+cells,address+8*c*sc,start,nx,ny,sz,sy,sx))
    if not rows or rows[-1][0]!=send.numel():
        raise ValueError("Incomplete Cartesian send partition")
    ends=np.array([r[0] for r in rows],dtype=np.int64)
    # A warp can cross components or piece boundaries. Its first row is
    # static; only boundary lanes ever advance to a subsequent row.
    index=np.searchsorted(ends,np.arange(0,send.numel(),32,dtype=np.int64),side='right').astype(np.int32)
    return np.asarray(rows,np.int64),index


_ADDRESS = r"""
__device__ U* cartesian_address(const long long* rows,const int* index,int i) {
    const long long* r=rows+8*index[i>>5];
    while(i>=r[0])r+=8;
    U* source=reinterpret_cast<U*>(r[1]);
    if(!source)return 0;
    int cell=i-r[2],nx=r[3],ny=r[4],line=cell/nx;
    return source+(line/ny)*r[5]+(line%ny)*r[6]+(cell%nx)*r[7];
}
"""


_LOAD = _ADDRESS + r"""
__device__ U cartesian_word(const long long* rows,const int* index,int i) {
    U* source=cartesian_address(rows,index,i);
    return source ? *source : 0;
}
"""


@lru_cache(maxsize=16)
def _cartesian_analysis(device,groups,widths):
    import cupy as cp
    from .halo_adaptive import _SRC
    pre='#define PCC_CARTESIAN_RHS_SOURCE\n#define PCC_IDENTICAL_RHS_CHUNKS\n'
    if groups:pre+='#define PCC_IDENTICAL_RHS_GROUPS\n'
    if widths:pre+='#define PCC_WARP_WIDTH_COUNTS\n'
    return cp.RawModule(code=pre+_SRC+_LOAD,options=('--std=c++11',)).get_function('analyze')


class CartesianSource:
    def __init__(self,codec,send,parts):
        import cupy as cp
        from .halo_sparse_groups import GroupSparseFace
        rows,index=cartesian_source_rows(send,parts)
        self.parts=tuple(parts)
        groups=isinstance(codec,GroupSparseFace)
        with cp.cuda.Device(codec.device.index),codec._stream():
            self.rows=cp.asarray(rows)
            self.index=cp.asarray(index)
            self.analysis=_cartesian_analysis(codec.device.index,groups,groups and os.getenv('PCC_RHS_WARP_WIDTHS')=='1')

    def analyze(self,grid,args,offset):
        self.analysis(grid,(128,),(*args,self.rows,self.index,np.int32(offset)))
