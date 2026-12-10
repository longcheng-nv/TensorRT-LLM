"""Stable rank partition of immersed-boundary cell requests on the volume grid."""
from functools import lru_cache
from math import prod

import numpy as np
import torch


def owner_table(layout):
    """Separate the node-blocked geometric rank into three additive axis lookups."""
    block=layout.ranks_per_node_xyz
    topology=layout.node_grid
    axes=[]
    for j,n in enumerate(layout.shape_xyz):
        part=np.searchsorted(layout.cuts(j)[1:-1],np.arange(n),side="right")
        axes.append(part%block[j]*prod(block[:j])+
                    part//block[j]*prod(block)*prod(topology[:j]))
    permutation=layout.brick_rank_map
    axes.append(np.arange(layout.world_size) if permutation is None else np.asarray(permutation))
    return np.concatenate(axes).astype(np.int32)


@lru_cache(maxsize=32)
def _table(layout,device,stream):
    import cupy as cp
    return cp.asarray(owner_table(layout))


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module=cp.RawModule(code=r"""
    extern "C" __global__ void count(const long long* ids,int n,const int* tab,int nx,int ny,int nz,
                                      int world,unsigned char* owners,int* hist) {
        extern __shared__ int s[];
        int lane=threadIdx.x,block=blockIdx.x;
        if(lane<world)s[lane]=0;
        __syncthreads();
        int i=256*block+lane;
        if(i<n){
            long long id=ids[i],yz=id/nx;
            int x=id%nx;
            if(x<0){x+=nx;--yz;}
            long long z=yz/ny;
            int y=yz%ny;
            if(y<0){y+=ny;--z;}
            int iz=(int)max(0LL,min((long long)nz-1,z));
            int g=tab[x]+tab[nx+y]+tab[nx+ny+iz];
            int owner=tab[nx+ny+nz+g];
            owners[i]=owner;
            atomicAdd(s+owner,1);
        }
        __syncthreads();
        if(lane<world)hist[(long long)lane*gridDim.x+block]=s[lane];
    }
    extern "C" __global__ void scatter(const long long* ids,const bool* writable,int n,int world,
             const unsigned char* owners,const int* prefix,const long long* ends,
             long long* order,long long* inverse,long long* query,bool* tx_write) {
        extern __shared__ int warp_count[];
        int lane=threadIdx.x&31,warp=threadIdx.x>>5,block=blockIdx.x,i=256*block+threadIdx.x;
        for(int j=threadIdx.x;j<8*world;j+=256)warp_count[j]=0;
        __syncthreads();
        unsigned live=__ballot_sync(0xffffffffu,i<n);
        int owner=i<n?owners[i]:0;
        unsigned equal=i<n?__match_any_sync(live,owner):0;
        if(i<n && lane==__ffs(equal)-1)warp_count[warp*world+owner]=__popc(equal);
        __syncthreads();
        if(i<n){
            long long pos=owner?ends[owner-1]:0;
            if(block)pos+=prefix[(long long)owner*gridDim.x+block-1];
            for(int w=0;w<warp;++w)pos+=warp_count[w*world+owner];
            pos+=__popc(equal&((1u<<lane)-1));
            order[pos]=i;inverse[i]=pos;
            bool active=!writable || writable[i];
            query[pos]=active?ids[i]:~ids[i];
            if(tx_write)tx_write[pos]=active;
        }
    }
    """,options=("--std=c++17",))
    return module.get_function("count"),module.get_function("scatter")


def partition_requests(cp,layout,ids,writable):
    from .brick_cuts import ExplicitBrickLayout
    from .brick_halo import BrickLayout
    world,n=layout.world_size,ids.numel()
    if (type(layout) not in (BrickLayout,ExplicitBrickLayout) or world>256 or n>np.iinfo(np.int32).max
        or sum(layout.shape_xyz)+world>2**26 or ids.dtype!=torch.int64 or not ids.is_contiguous()
        or ids.device.type!="cuda" or torch.cuda.get_device_capability(ids.device)[0]<7):
        return None
    order,inverse,query=(torch.empty_like(ids) for _ in range(3))
    tx_write=torch.empty_like(writable) if writable is not None else None
    if not n:
        return order,ids.new_zeros(world),query,tx_write,inverse
    blocks=(n+255)//256
    # Bound the temporary peer-by-block histogram on very large marker sets.
    if 4*world*blocks>32<<20:
        return None
    count,scatter=_kernels(ids.device.index)
    table=_table(layout,ids.device.index,cp.cuda.get_current_stream().ptr)
    owners=cp.empty(n,cp.uint8);hist=cp.empty((world,blocks),cp.int32)
    count((blocks,),(256,),(np.uint64(ids.data_ptr()),np.int32(n),table,*map(np.int32,layout.shape_xyz),
          np.int32(world),owners,hist),shared_mem=world*4)
    cp.cumsum(hist,axis=1,dtype=cp.int32,out=hist)
    counts=hist[:,-1].astype(cp.int64)
    ends=cp.cumsum(counts)
    scatter((blocks,),(256,),(np.uint64(ids.data_ptr()),np.uint64(writable.data_ptr() if writable is not None else 0),
            np.int32(n),np.int32(world),owners,hist,ends,np.uint64(order.data_ptr()),np.uint64(inverse.data_ptr()),
            np.uint64(query.data_ptr()),np.uint64(tx_write.data_ptr() if tx_write is not None else 0)),
            shared_mem=8*world*4)
    return order,torch.from_dlpack(counts),query,tx_write,inverse
