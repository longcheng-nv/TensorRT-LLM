"""Conservative FP64 pressure work masks for the three sequential DC sweeps."""

from functools import lru_cache

import numpy as np

from .brick_dc import _SOURCE


@lru_cache(maxsize=16)
def tile_kernels(device, compact=False, directional=False):
    import cupy as cp

    source = _SOURCE + r"""
    #if DIRECTIONAL
    using TileFlag = unsigned;
    #else
    using TileFlag = unsigned char;
    #endif
    // One flag per 32 x 8 x 4 owned tile. Directional updates use an atomic word. Mark every
    // nonfinite or out-of-band pressure, including exactly the original
    // pressure arithmetic used by the proposal and commit paths.
    extern "C" __global__ void initial_tiles(const double* q, double* p, double gm,
        int nx, int ny, int nz, double lo, double hi, int ready, TileFlag* flags) {
        int bx=(nx+31)/32, by=(ny+7)/8, t=threadIdx.x;
        int ix=blockIdx.x%bx, iy=(blockIdx.x/bx)%by, iz=blockIdx.x/(bx*by);
        int x=32*ix+(t&31), y=8*iy+(t>>5);
        Index n=Index(nx)*ny*nz;
        bool hot=false;
        for(int z=4*iz;z<min(nz,4*iz+4);++z) {
            if(x>=nx || y>=ny) continue;
            Index i=(Index(z)*ny+y)*nx+x;
            double value=ready ? p[i] : pressure(q[i],q[n+i],q[2*n+i],q[3*n+i],q[4*n+i],gm);
            if(!ready)p[i]=value;
            hot |= !(value>=lo && value<=hi);
        }
        int active=__syncthreads_or(hot);
        if(!t) flags[blockIdx.x]=active;
    }
    #if COMPACT
    __device__ void append_tile(bool selected, int tile, int* ids, int* count) {
        unsigned live = __activemask();
        unsigned bits = __ballot_sync(live, selected);
        if (!bits) return;
        int leader = __ffs(bits)-1, lane = threadIdx.x&31, base = 0;
        if (lane == leader) base = atomicAdd(count, __popc(bits));
        base = __shfl_sync(live, base, leader);
        if (selected) ids[base+__popc(bits&((1u<<lane)-1))] = tile;
    }
    #endif
    extern "C" __global__ void schedule_tiles(const TileFlag* flags,
        #if COMPACT
        int* ids,int* counts,
        #else
        unsigned char* work,
        #endif
        int nx,int ny,int nz
        #if DIRECTIONAL
        ,int axis,int open_faces,const unsigned char* received
        #endif
        ) {
        int bx=(nx+31)/32, by=(ny+7)/8, bz=(nz+3)/4;
        int i=blockIdx.x*blockDim.x+threadIdx.x, nt=bx*by*bz;
        if(i>=nt) return;
        int x=i%bx, y=(i/bx)%by, z=i/(bx*by);
        #if DIRECTIONAL
        // Flags include every out-of-band pressure ever observed so far in
        // this sweep. Only the two axial neighbours can enter the next
        // seven-point detector. At a nonperiodic physical boundary every
        // face with a nonzero native coefficient has its whole support inside.
        int coord=axis==0?x:(axis==1?y:z), count=axis==0?bx:(axis==1?by:bz);
        int pitch=axis==0?1:(axis==1?bx:bx*by);
        int size=axis==0?32:(axis==1?8:4), extent=axis==0?nx:(axis==1?ny:nz);
        bool low=(open_faces & (1<<(2*axis))) && size*coord<3;
        bool high=(open_faces & (2<<(2*axis))) && min(size*(coord+1),extent)+3>extent;
        if(received && (low || high)) {
            int face=axis==0?z*by+y:(axis==1?z*bx+x:y*bx+x);
            int tangents=axis==0?by*bz:(axis==1?bx*bz:bx*by);
            low=low && received[face];
            high=high && received[tangents+face];
        }
        bool hot=flags[i] || (coord>0 && flags[i-pitch]) ||
                              (coord+1<count && flags[i+pitch]);
        append_tile(hot||low||high,i,ids+axis*nt,counts+axis);
        #else
        // An initial perturbation can affect at most three cells in each
        // completed direction and three in the direction now being tested.
        // Treat an input footprint extending past the owned grid as unknown,
        // including on an axis with a short partial end tile.
        bool ex=32*x<3 || min(32*x+32,nx)+3>nx;
        bool ey=8*y<3 || min(8*y+8,ny)+3>ny;
        bool ez=4*z<3 || min(4*z+4,nz)+3>nz;
        bool hotX=false, hotY=false, hotZ=false;
        for(int dz=-1;dz<=1;++dz) for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
            int xx=x+dx, yy=y+dy, zz=z+dz;
            if(xx<0||xx>=bx||yy<0||yy>=by||zz<0||zz>=bz)continue;
            bool hot=flags[(zz*by+yy)*bx+xx]!=0;
            hotZ |= hot;
            if(!dz) {hotY |= hot; if(!dy)hotX |= hot;}
        }
        #if COMPACT
        append_tile(hotX||ex, i, ids, counts);
        append_tile(hotY||ex||ey, i, ids+nt, counts+1);
        append_tile(hotZ||ex||ey||ez, i, ids+2*nt, counts+2);
        #else
        work[i]=hotX||ex;
        work[nt+i]=hotY||ex||ey;
        work[2*nt+i]=hotZ||ex||ey||ez;
        #endif
        #endif
    }
    extern "C" __global__ void commit_tiles(double* q,double* p,const double* updated,
        const unsigned char* mask,
        #if COMPACT
        const int* tiles,const int* count,
        #else
        const unsigned char* work,
        #endif
        int nx,int ny,int nz,
        double gm, int update_pressure
        #if DIRECTIONAL
        ,TileFlag* flags,double lo,double hi
        #endif
        ) {
        int bx=(nx+31)/32,by=(ny+7)/8,t=threadIdx.x;
        #if COMPACT
        for(int line=blockIdx.x;line<4*(*count);line+=gridDim.x){
        int tile=tiles[line/4],z=4*(tile/(bx*by))+(line%4),xy=tile%(bx*by);
        if(z>=nz)continue;
        #else
        do {
        int z=blockIdx.x/(bx*by),xy=blockIdx.x%(bx*by);
        if(!work[(z/4)*(bx*by)+xy])return;
        #endif
        int x=(xy%bx)*32+(t&31),y=(xy/bx)*8+(t>>5);
        if(x>=nx||y>=ny)continue;
        Index i=(Index(z)*ny+y)*nx+x, n=Index(nx)*ny*nz;
        if(!mask[i])continue;
        double a[5];
        #pragma unroll
        for(int v=0;v<5;++v){a[v]=updated[v*n+i];q[v*n+i]=a[v];}
        if(update_pressure) {
            double value=pressure(a[0],a[1],a[2],a[3],a[4],gm);
            p[i]=value;
            #if DIRECTIONAL
            // Active cells sharing this warp have the same tile. Publishing
            // once per participating warp is enough for the next kernel.
            unsigned live=__activemask();
            if(__any_sync(live,!(value>=lo && value<=hi)) &&
               (threadIdx.x&31)==(__ffs(live)-1)) atomicOr(flags+tile,1u);
            #endif
        }
        }
        #if !COMPACT
        while(false);
        #endif
    }"""
    mod = cp.RawModule(code=source,options=("--std=c++11","--fmad=false",f"-DCOMPACT={int(compact)}",f"-DDIRECTIONAL={int(directional)}"))
    return tuple(mod.get_function(name) for name in ("initial_tiles","schedule_tiles","commit_tiles"))


class TileSchedule:
    def __init__(self, cp, shape, device, band, gamma, *, adaptive=False, compact=False, open_faces=None, received=False):
        nz,ny,nx=shape
        bx,by,bz=(nx+31)//32,(ny+7)//8,(nz+3)//4
        self.directional = open_faces is not None
        self.open_faces = np.int32(open_faces or 0)
        self.received = None
        if received:
            from .dc_received_tiles import ReceivedPressureTiles
            self.received = ReceivedPressureTiles(cp,device,bx,by,bz)
        self.initial,self.schedule,self.commit=tile_kernels(device, compact, self.directional)
        self.cells=bx*by*nz
        self.nt=bx*by*bz
        self.dimensions=tuple(map(np.int32,(nx,ny,nz)))
        self.flags=cp.empty(self.nt,cp.uint32 if self.directional else cp.uint8)
        self.compact = compact
        self.work = cp.empty((3, self.nt), cp.int32 if compact else cp.uint8)
        if compact:
            self.counts = cp.empty(3, cp.int32)
            sms = cp.cuda.Device(device).attributes["MultiProcessorCount"]
            self.launch_blocks = min(self.cells, 8 * sms)
        else:
            self.launch_blocks = self.cells
        self.gm=np.float64(gamma-1)
        self.band=tuple(map(np.float64,band))
        self.passes=self.dense_passes=0
        self.adaptive=adaptive
        self.use=(True,True,True)

    def prepare(self,q,p,ready):
        self.initial((self.nt,),(256,),(q,p,self.gm,*self.dimensions,*self.band,np.int32(ready),self.flags))
        if self.compact:
            self.counts.fill(0)
            if not self.directional:
                self.schedule(((self.nt+255)//256,),(256,),(self.flags,self.work,self.counts,*self.dimensions))
        else:
            self.schedule(((self.nt+255)//256,),(256,),(self.flags,self.work,*self.dimensions))
        if self.adaptive:
            # Three counters select only the launch layout. A dense direction
            # evaluates the original FP64 detector over every owned cell.
            self.use=tuple(n*10 < 7*self.nt for n in self.work.sum(axis=1).tolist())

    def schedule_axis(self, axis, pressure=None):
        flags = np.uint64(0) if self.received is None else self.received.classify(axis,pressure,self.dimensions,self.band)
        self.schedule(((self.nt+255)//256,), (256,),
                      (self.flags, self.work, self.counts, *self.dimensions, np.int32(axis), self.open_faces, flags))
