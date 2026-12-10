"""Return FP64 surface forces and apply the transpose of local trace stencils."""
from .cartesian_hosts import crosses_host
from functools import lru_cache

import numpy as np
import torch

_SOURCE = r"""
typedef unsigned long long U;
__device__ unsigned slot(U key, unsigned mask) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return ((unsigned)key) & mask;
}
extern "C" __global__ void catalogue(int n, int nx, int ny,
        const long long* z, const long long* y, const long long* x,
        unsigned mask, U* keys, int* indices, int* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    U key=(U)((z[i]*ny+y[i])*nx+x[i]);
    unsigned j=slot(key,mask);
    for(;; j=(j+1)&mask) {
        U old=atomicCAS(keys+j,~0ULL,key);
        if(old==~0ULL) { indices[j]=i; return; }
        if(old==key) { atomicExch(bad,1); return; }
    }
}
extern "C" __global__ void spread(int n,int kind,int w,
        const long long* ix,const long long* iy,const long long* iz,
        const double* wx,const double* wy,const double* wz,
        const double* normals,const double* input,
        int x0,int y0,int z0,int nx,int ny,int nz,
        unsigned mask,const U* keys,const int* indices,double* result,int* bad) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x, row=thread/32, lane=thread&31;
    if(row>=n) return;
    double v[3];
    #pragma unroll
    for(int j=0;j<3;++j) v[j]=kind==1 ? input[row]*normals[3LL*row+j] : input[3LL*row+j];
    for(int t=lane;t<w*w*w;t+=32) {
        int a=row*w+t/(w*w),b=row*w+t/w%w,c=row*w+t%w;
        int x=(int)ix[c]-x0,y=(int)iy[b]-y0,z=(int)iz[a]-z0;
        if((unsigned)x>=(unsigned)nx || (unsigned)y>=(unsigned)ny || (unsigned)z>=(unsigned)nz) continue;
        double weight=(wz[a]*wy[b])*wx[c];
        if(!(weight>0.)) continue;
        U key=((U)z*ny+y)*nx+x;
        unsigned j=slot(key,mask);
        while(keys[j]!=key && keys[j]!=~0ULL) j=(j+1)&mask;
        if(keys[j]!=key) { atomicExch(bad,1); continue; }
        double* dst=result+3LL*indices[j];
        #pragma unroll
        for(int k=0;k<3;++k) atomicAdd(dst+k,weight*v[k]);
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module = cp.RawModule(code=_SOURCE, options=("--fmad=false",))
    return module.get_function("catalogue"), module.get_function("spread")


class MaterialReturn:
    """Fixed-size, one-wave surface return. Volume and material ranks may be empty."""

    def __init__(self, wall, route, volume, cache):
        from .brick_wall import _PeerExchange
        from .wall_trace_exchange import PacketOrder

        cp = wall.cp
        self.device = wall.device
        self.volume = volume
        self.rows = len(route.write_indices[0])
        if self.rows >= 2**30:
            raise ValueError("Local immersed-wall write set exceeds the compact cell index range")
        self.normal_rows, self.stress_rows = cache.rows[1:]
        self.tx = PacketOrder(np.vstack((cache.send[1], 3*cache.send[2])), self.device)
        self.rx = PacketOrder(np.vstack((cache.receive[1], 3*cache.receive[2])), self.device)
        self.exchange = _PeerExchange(self.tx.counts, self.rx.counts, wall.rank, wall.group)

        # The roster is local to this exact pose and to its volume partition.
        # Positive stencil weights may update only cells in the verified write set.
        size = 1 << max(0,(2*self.rows-1).bit_length())
        self.mask = np.uint32(size-1)
        self.keys = cp.full(size, np.uint64(2**64-1), cp.uint64)
        self.indices = cp.empty(size, cp.int32)
        self.invalid = cp.zeros(1, cp.int32)
        self.cell_volume = wall.volume
        if self.rows:
            build = _kernels(self.device.index)[0]
            nx,ny = (end-start for start,end in wall.layout.bounds[:2])
            z,y,x = (cp.ascontiguousarray(cp.from_dlpack(v)) for v in route.write_indices)
            build(((self.rows+255)//256,), (256,),
                  (np.int32(self.rows), np.int32(nx), np.int32(ny), z,y,x,
                   self.mask, self.keys, self.indices, self.invalid))

    def pack(self, multiplier, shear, delta=None):
        return self.tx.pack((torch.from_dlpack(multiplier)[self.normal_rows],
                             torch.from_dlpack(shear)[self.stress_rows]))

    def receive_and_spread(self, payload, bad):
        """Use two independent FP64 sums to preserve stress/volume + normal."""
        return self.apply_payload(self.exchange(payload),bad)

    def apply_payload(self,payload,bad):
        return self._spread(self.rx.unpack(payload),payload,bad)

    def _spread(self, fields, payload, bad):
        normal = payload.new_zeros((self.rows,3))
        stress = torch.zeros_like(normal)
        for trace, values, result in zip(self.volume[1:], fields, (normal,stress), strict=True):
            if trace.count:
                spread = _kernels(self.device.index)[1]
                spread(((trace.count+7)//8,), (256,),
                       (np.int32(trace.count), np.int32(trace.kind), np.int32(trace.width),
                        *trace.axes, trace.normals, np.uint64(values.data_ptr()), *trace.bounds,
                        self.mask, self.keys, self.indices, np.uint64(result.data_ptr()), bad))
        bad |= self.invalid
        return stress.div_(self.cell_volume).add_(normal)


def _rows_for_peers(counts, selected, device):
    """Indices in the existing peer-major row order; counts are fixed for the pose."""
    ends = np.r_[0, np.cumsum(counts)]
    parts = [torch.arange(int(ends[i]), int(ends[i+1]), device=device)
             for i in np.flatnonzero(selected & (counts > 0))]
    return torch.cat(parts) if parts else torch.empty(0, device=device, dtype=torch.int64)


def _subset_trace(trace, rows):
    from copy import copy
    from cupy import ascontiguousarray, from_dlpack

    part = copy(trace)
    part.count = len(rows)
    if part.count and part.count != trace.count:
        take = from_dlpack(rows)
        part.axes = tuple(ascontiguousarray(a[take]) for a in trace.axes)
        part.normals = ascontiguousarray(trace.normals[take])
    return part


class RemoteMaterialReturn(MaterialReturn):
    """Keep original cell deltas for nearby peers and only spread profitable WAN links."""

    def __init__(self, wall, route, volume, cache):
        from types import SimpleNamespace
        from math import prod
        from .brick_wall import _PeerExchange
        from .wall_trace_exchange import PacketOrder, _counts

        send, receive=(np.asarray(a) for a in _counts(route.return_peers,wall.rank,wall.world))
        remote=np.array([crosses_host(wall.layout,i) for i in range(wall.world)])
        # One peer can be selected in only one direction. Both endpoints
        # derive this choice from the same immutable cell and marker counts.
        txm=remote & ((cache.send[1]+3*cache.send[2]) < 3*send)
        rxm=remote & ((cache.receive[1]+3*cache.receive[2]) < 3*receive)
        take=lambda n,k:_rows_for_peers(n,k,wall.device)
        self.cell_tx=route.write_order[take(send,~txm)]
        self.cell_rx=take(receive,~rxm)
        self.material_rx=take(receive,rxm)
        self.all_rows=len(route.write_indices[0])
        self.all_cell_path=not bool(txm.any() or rxm.any())
        row_normal=take(cache.send[1],txm)
        row_stress=take(cache.send[2],txm)
        local=(volume[0],_subset_trace(volume[1],take(cache.receive[1],rxm)),
               _subset_trace(volume[2],take(cache.receive[2],rxm)))
        sub=SimpleNamespace(rows=(None,cache.rows[1][row_normal],cache.rows[2][row_stress]),
                            send=cache.send*txm,receive=cache.receive*rxm)
        super().__init__(wall,SimpleNamespace(write_indices=tuple(a[self.material_rx] for a in route.write_indices)),local,sub)
        self.tx=PacketOrder(np.vstack((3*send*~txm,cache.send[1]*txm,3*cache.send[2]*txm)),wall.device)
        self.rx=PacketOrder(np.vstack((3*receive*~rxm,cache.receive[1]*rxm,3*cache.receive[2]*rxm)),wall.device)
        self.exchange=_PeerExchange(self.tx.counts,self.rx.counts,wall.rank,wall.group)
        self.material_links=int(txm.sum())

    def pack(self,multiplier,shear,delta):
        return self.tx.pack((delta[self.cell_tx],torch.from_dlpack(multiplier)[self.normal_rows],
                             torch.from_dlpack(shear)[self.stress_rows]))

    def apply_payload(self,payload,bad):
        cell,normal,stress=self.rx.unpack(payload)
        if len(self.cell_rx)==self.all_rows:
            # All material destinations are native, hence original receive order.
            return cell.reshape(-1,3)
        scattered=self._spread((normal,stress),payload,bad)
        result=payload.new_empty((self.all_rows,3))
        result[self.cell_rx]=cell.reshape(-1,3)
        result[self.material_rx]=scattered
        return result
