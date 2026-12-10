"""Apply directional pressure-gated DC on the owned grid using compact ghost strips."""

from functools import lru_cache
from math import frexp, prod
import os

import numpy as np
import torch

from ..core2d.dc_filter import DC_DETECTOR, DC_STENCILS
from .brick_dc import _kernels
from .brick_dc_exchange import PressureGatedDC, quiet_pressure_interval
from .dc_certificate import SweepDependencies, initial_pressure_certificate, reference_pressure_band
from .mesh import is_wall_mesh, mesh_axes


@lru_cache(maxsize=16)
def _proposals(device, region="full", quiet_bits=-1):
    import cupy as cp

    return cp.RawKernel(
        r"""
    using I = long long;
    // Wrap in the same padded direction as the original operator. Owned cells
    // and received strips reside in separate arrays with identical pencil order.
    __device__ double read_at(const double* q, const double* lo, const double* hi,
        int v,I n,I tangents,I i,int c,int d,int len,I stride,int left,int right) {
        #if DC_REGION == 1
        return q[v*n+i+d*stride];
        #else
        int k=c+d;
        if(k < -left) k+=len+left+right;
        if(k >= len+right) k-=len+left+right;
        if(k>=0 && k<len) return q[v*n+i+(k-c)*stride];
        I group=i/(len*stride), lane=i%stride;
        if(k<0) return lo[v*3*tangents+(group*3+k+left)*stride+lane];
        return hi[v*3*tangents+(group*3+k-len)*stride+lane];
        #endif
    }

    extern "C" __global__ void proposals(const double* q,const double* qlo,const double* qhi,
        const double* p,const double* plo,const double* phi,double* next,unsigned char* mask,
        I n,I tangents,int len,I stride,int left,int right,int first,int global,int periodic,
        const double* metric,int weighted,double scale,double threshold,double cm,double c0,double cp,
        double w0,double w1,double w2,double w3
        #if DC_REGION == 5
        , unsigned* selected,int* words,int* counter,int capacity
        #elif DC_REGION == 3
        , const unsigned char* work,int nx,int ny,int nz
        #elif DC_REGION == 4
        , const int* tiles,const int* count,int nx,int ny,int nz
        #endif
        ) {
        #if DC_REGION != 4
        do {
        #else
        for(int line=blockIdx.x;line<4*(*count);line+=gridDim.x){
        #endif
        #if DC_REGION == 3 || DC_REGION == 4
        int bx=(nx+31)/32,by=(ny+7)/8,t=threadIdx.x;
        #if DC_REGION == 4
        int tile=tiles[line/4],z=4*(tile/(bx*by))+(line%4),xy=tile%(bx*by);
        if(z>=nz)continue;
        #else
        int z=blockIdx.x/(bx*by),xy=blockIdx.x%(bx*by);
        if(!work[(z/4)*(bx*by)+xy])return;
        #endif
        int x=(xy%bx)*32+(t&31),y=(xy/bx)*8+(t>>5);
        if(x>=nx || y>=ny)continue;
        I i=(I(z)*ny+y)*nx+x;
        int c=(i/stride)%len;
        #else
        I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
        #if DC_REGION == 2
        if(i>=6*tangents)return;
        I group=i/(6*stride), lane=i%stride;
        int plane=(i/stride)%6;
        int c=plane<3 ? plane : len-6+plane;
        i=(group*len+c)*stride+lane;
        #else
        if(i>=n)return;
        int c=(i/stride)%len;
        #if DC_REGION == 1
        if(c<3 || c>=len-3)return;
        #endif
        #endif
        #endif
        #if DC_REGION == 5
        int valid=int(min(I(32),n-(i&~I(31))));
        unsigned live=valid==32 ? 0xffffffffu : (1u<<valid)-1u;
        bool quiet=false;
        #endif
        int center=c+first;
        double val[7],dp[5],s[3];
        #pragma unroll
        for(int d=-3;d<=3;++d)
            val[d+3]=read_at(p,plo,phi,0,n,tangents,i,c,d,len,stride,left,right);
        #if QUIET_BITS >= 0
        // A common exponent and k leading fraction bits bound (max-min)/min
        // strictly below 2^-k. Only ordinary positive squared operands qualify.
        unsigned head=(unsigned)__double2hiint(val[3]), changed=0;
        #pragma unroll
        for(int j=0;j<7;++j)changed|=head^(unsigned)__double2hiint(val[j]);
        if((head>>20)-573u<900u && (changed>>(20-QUIET_BITS))==0u){
            #if DC_REGION == 5
            quiet=true;
            #else
            mask[i]=0;
            continue;
            #endif
        }
        #endif
        double a=0.,b=0.;
        #if DC_REGION == 5
        if(!quiet){
        #endif
        #pragma unroll
        for(int j=0;j<5;++j) dp[j]=(cm*val[j]+c0*val[j+1])+cp*val[j+2];
        #pragma unroll
        for(int j=0;j<3;++j){
            double a=dp[j+1]-dp[j+2], b=dp[j+1]-dp[j];
            double t=1.-threshold/(.5*(a*a+b*b)/(val[j+2]*val[j+2])+1e-16);
            t=isnan(t)?t:fmin(1.,fmax(0.,t));
            int pos=center+j-1;
            s[j]=(periodic || (pos>=2 && pos<global-2))?t:t*0.;
        }
        a=(periodic || (center-1>=3 && center-1<global-4))?.5*(s[0]+s[1])*scale:0.;
        b=(periodic || (center>=3 && center<global-4))?.5*(s[1]+s[2])*scale:0.;
        #if DC_REGION == 5
        }
        bool change=a!=0. || b!=0.;
        unsigned bits=__ballot_sync(live,change);
        if(!(threadIdx.x&31)){
            int word=int(i/32);
            selected[word]=bits;
            if(bits && capacity){
                int position=atomicAdd(counter,1);
                if(position<capacity)words[position]=word;
            }
        }
        if(!change)continue;
        #else
        mask[i]=a!=0. || b!=0.;
        if(!mask[i])continue;
        #endif
        for(int v=0;v<5;++v){
            double f[5];
            #pragma unroll
            for(int d=-2;d<=2;++d)
                f[d+2]=read_at(q,qlo,qhi,v,n,tangents,i,c,d,len,stride,left,right);
            double fl=((w0*f[0]+w1*f[1])+w2*f[2])+w3*f[3];
            double fr=((w0*f[1]+w1*f[2])+w2*f[3])+w3*f[4];
            double updated=f[2]-(b*fr-a*fl);
            next[v*n+i]=weighted ? f[2]+metric[c]*(updated-f[2]) : updated;
        }
        }
        #if DC_REGION != 4
        while(false);
        #endif
    }""",
        "proposals",
        options=("--std=c++11", "--fmad=false", f"-DQUIET_BITS={quiet_bits}",
                 "-DDC_REGION=" + {"full": "0", "bulk": "1", "boundary": "2", "tile": "3", "queue": "4", "words": "5"}[region]),
    )


@lru_cache(maxsize=16)
def _summary_kernel(device, band_only=False):
    import cupy as cp

    return cp.RawKernel(
        r"""
    extern "C" __global__ void summary(const double* strip, unsigned char* buffer,
        int n,int groups,double gm,double pmin,double pmax) {
        const int i=blockIdx.x*blockDim.x+threadIdx.x;
        const int lane=threadIdx.x&7;
        const double infinity=__longlong_as_double(0x7ff0000000000000LL);
        double low=infinity, high=-infinity;
        bool valid=true;
        if(i<n){
            for(int d=0;d<6;++d){
                long long idx=(long long)d*n+i, pitch=(long long)6*n;
                double r=strip[idx],x=strip[idx+pitch],y=strip[idx+2*pitch],
                    z=strip[idx+3*pitch],e=strip[idx+4*pitch];
                double p=gm*(e-.5*((x*(x/r)+y*(y/r))+z*(z/r)));
                valid &= isfinite(p);
                low=fmin(low,p);high=fmax(high,p);
            }
            if(!valid){low=-infinity;high=infinity;}
        }
        unsigned mask=__ballot_sync(0xffffffffu,valid && low>=pmin && high<=pmax);
        if (BAND_ONLY) {
            if (!lane && i<n) buffer[i/8]=(mask>>(threadIdx.x&24))&255;
            return;
        }
        for(int d=4;d;d>>=1){
            low=fmin(low,__shfl_xor_sync(0xffffffffu,low,d));
            high=fmax(high,__shfl_xor_sync(0xffffffffu,high,d));
        }
        if(!lane && i<n){
            int g=i/8;
            reinterpret_cast<float*>(buffer)[g]=__double2float_rd(low);
            reinterpret_cast<float*>(buffer)[groups+g]=__double2float_ru(high);
            buffer[groups*8+g]=(mask>>(threadIdx.x&24))&255;
        }
    }""",
        "summary",
        options=("--std=c++11", "--fmad=false", f"-DBAND_ONLY={int(band_only)}"),
    )


def column_summary(strip, gamma, safe_ratio, *, band_only=False):
    width = strip.shape[-1]
    groups = (width + 7) // 8
    packet = strip.new_empty(groups if band_only else 9 * groups, dtype=torch.uint8)
    import cupy as cp

    bounds = reference_pressure_band(gamma, safe_ratio)
    with cp.cuda.ExternalStream(torch.cuda.current_stream(strip.device).cuda_stream):
        _summary_kernel(strip.device.index, band_only)(
            ((width + 127) // 128,),
            (128,),
            (
                cp.from_dlpack(strip.contiguous()),
                cp.from_dlpack(packet),
                np.int32(width),
                np.int32(groups),
                np.float64(gamma - 1),
                np.float64(bounds[0]),
                np.float64(bounds[1]),
            ),
        )
    return packet


def band_active_columns(own, other, offsets):
    # A set bit certifies all six pressures in that *individual* pencil.
    # Both sides in the common safe interval imply zero correction.
    shared = own & other
    return ((shared[:, None] >> offsets[:8]) & 1) == 0


def active_columns(own, other, width, safe_ratio, offsets):
    # Directed rounding expands the pressure interval. These bytes decide
    # only whether to request the original FP64 values. An entire pencil
    # inside the shared freestream band has strictly zero boundary flux.
    groups = (width + 7) // 8
    a, b = (
        v[: 8 * groups].view(torch.float32).reshape(2, groups) for v in (own, other)
    )
    lo = torch.minimum(a[0], b[0]).double()
    hi = torch.maximum(a[1], b[1]).double()
    quiet = quiet_pressure_interval(lo, hi, safe_ratio)
    bits = own[8 * groups :] & other[8 * groups :]
    active = (~quiet)[:, None] & (((bits[:, None] >> offsets[:8]) & 1) == 0)
    return active


class OwnedPressureDC(PressureGatedDC):
    """Reuse pressure across x/y/z, updating it after each real cell write."""

    _flow_certificate = None

    def _allocate(self, config, like):
        import cupy as cp

        self.cp = cp
        self.n = prod(like.shape[1:])
        storage = os.getenv("PCC_DC_PRIVATE_STORAGE")
        if storage in ("pressure", "plain", "compressed") and like.is_cuda:
            from .material_pool import allocation_type, material_pool
            from contextlib import nullcontext

            with material_pool(like, "compressed" if storage == "pressure" else storage):
                self.pressure = like.new_empty(like.shape[1:])
            workspace = nullcontext() if storage == "pressure" else material_pool(like, storage)
            with workspace:
                self.proposed = like.new_empty(like.shape)
                self.mask = like.new_empty(like.shape[1:], dtype=torch.uint8)
            self.private_storage = tuple(allocation_type(a) for a in (self.pressure, self.proposed, self.mask))
        else:
            self.pressure = like.new_empty(like.shape[1:])
            self.proposed = like.new_empty(like.shape)
            self.mask = like.new_empty(like.shape[1:], dtype=torch.uint8)
            self.private_storage = None
        self.initial, _, _, self.commit = _kernels(like.device.index,os.getenv("PCC_DC_UNIT_DENSITY")=="1")
        quiet_bits = -1
        if os.getenv("PCC_DC_PRESSURE_PREFIX") == "1" and self.safe_ratio > 0.:
            candidate = max(0,1-frexp(self.safe_ratio)[1])
            if candidate<=20:
                quiet_bits = candidate
        self.propose = _proposals(like.device.index,quiet_bits=quiet_bits)
        self._bulk_stream = None
        self.bulk_passes = 0
        if os.getenv("PCC_DC_OVERLAP_BULK") == "1":
            self._bulk_stream = torch.cuda.Stream(device=like.device)
            self._bulk_kernel = _proposals(like.device.index, "bulk",quiet_bits)
            self._boundary_kernel = _proposals(like.device.index, "boundary",quiet_bits)
        self.weighted = is_wall_mesh(config.mesh)
        self.metrics = [np.uint64(0)] * 3
        if self.weighted:
            self.metrics = [
                cp.asarray(a.metric.min() / a.metric_slice(lo, hi - lo))
                for a, (lo, hi) in zip(mesh_axes(config), self.layout.bounds)
            ]
        self._current = None
        self.rk_inplace_calls = 0
        self.band_only = os.getenv("PCC_DC_FACE_SUMMARY") == "band"
        self.pair_certificate=None
        dc_framing=os.getenv("PCC_DC_FACE_FRAMING")
        self.stencil_dc=None
        if dc_framing in ("stencil0","stencil1","stencil2"):
            if os.getenv("PCC_DC_FACE_SUMMARY")=="band" or os.getenv("PCC_DC_FACE_PREFETCH") in ("last","pad1","pad2"):
                raise ValueError("Exact stencil framing requires native detailed pressure summaries")
            from .dc_stencil_exchange import StencilDC
            self.stencil_dc=StencilDC(int(dc_framing[-1]))
        if dc_framing in ("predicted-stencil1","predicted-stencil2"):
            if self.band_only or os.getenv("PCC_DC_FACE_PREFETCH") in ("last","pad1","pad2"):
                raise ValueError("Predicted exact stencils require native detailed pressure summaries")
            from .dc_stencil_prediction import PredictedStencilDC
            self.stencil_dc=PredictedStencilDC(int(dc_framing[-1]))
        self.foreground_dc=None
        if dc_framing in ("foreground1","foreground2"):
            if self.band_only or os.getenv("PCC_DC_FACE_PREFETCH") in ("last","pad1","pad2"):
                raise ValueError("Foreground DC needs native detailed pressure summaries")
            from .dc_foreground import ForegroundDC
            direct=None
            if os.getenv("PCC_DC_FOREGROUND_GATHER")=="direct" and like.is_cuda and like.dtype==torch.float64:
                from .dc_foreground_cuda import DirectForeground
                direct=DirectForeground(config.gamma,self.safe_ratio,os.getenv("PCC_DC_UNIT_DENSITY")=="1")
            covered=None
            if os.getenv("PCC_DC_FOREGROUND_RESTORE")=="covered" and like.is_cuda and like.dtype==torch.float64:
                from .dc_foreground_restore import CoveredDC
                covered=CoveredDC()
            self.foreground_dc=ForegroundDC(like,int(dc_framing[-1]),direct=direct,covered=covered)
        if dc_framing in ("quiet-first","resident-quiet","learn-quiet","resident-learn"):
            if self.band_only or os.getenv("PCC_DC_FACE_PREFETCH") in ("last","pad1","pad2"):
                raise ValueError("Quiet-first DC framing requires the original detailed pressure summaries")
            from .dc_pair_certificate import DCPairCertificate
            if dc_framing in ("resident-quiet","resident-learn"):
                from .dc_resident_certificate import ResidentDCPair
                self.pair_certificate=ResidentDCPair(like,config.gamma,self.safe_ratio,learn_selected=dc_framing=="resident-learn")
            else:
                self.pair_certificate=DCPairCertificate(like,learn_selected=dc_framing=="learn-quiet")
        radius = {"last": 0, "pad1": 1, "pad2": 2}.get(os.getenv("PCC_DC_FACE_PREFETCH"))
        self.column_prefetch = None
        if radius is not None:
            from .dc_face_prefetch import DCColumnPrefetch
            self.column_prefetch = DCColumnPrefetch(radius)
        self._active_network_tiles = like.new_zeros((), dtype=torch.int64)
        self.column_selection = None
        if os.getenv("PCC_DC_FACE_SELECTION") == "warp":
            from .dc_column_selection import DCColumnSelection
            self.column_selection = DCColumnSelection(like.device.index,self.band_only)
        self.column_payload = None
        if os.getenv("PCC_DC_FACE_PAYLOAD") == "fused":
            from .dc_column_payload import DCColumnPayload
            self.column_payload = DCColumnPayload(like.device.index, os.getenv("PCC_DC_UNIT_DENSITY") == "1")
        self.face_pressure_pair = None
        face_mode=os.getenv("PCC_DC_FACE_PRESSURE")
        if face_mode in ("pair","pack-pair"):
            from .dc_face_pressure import FacePressurePair
            self.face_pressure_pair = FacePressurePair(like.device.index, os.getenv("PCC_DC_UNIT_DENSITY") == "1", pack=face_mode=="pack-pair")
        self.word_commit = None
        word_mode = os.getenv("PCC_DC_WORD_COMMIT","off")
        if word_mode not in ("off","bitmap","queue"):
            raise ValueError("Expected off, bitmap or queue for DC active words")
        if word_mode != "off" and (self.n+31)//32 < 2**31:
            from .dc_word_commit import WordCommit
            self.word_commit=WordCommit(cp,self.n,like.device.index,word_mode,os.getenv("PCC_DC_UNIT_DENSITY")=="1")
            self._word_propose=_proposals(like.device.index,"words",quiet_bits)
        self.tile_schedule = None
        tile_mode = os.getenv("PCC_DC_TILE_SCHEDULE", "0")
        if tile_mode in ("1", "adaptive", "queue", "direction-queue", "received-queue"):
            from .dc_tile_schedule import TileSchedule

            band = reference_pressure_band(config.gamma, self.safe_ratio)
            if band[0] <= band[1]:
                directional = tile_mode in ("direction-queue", "received-queue")
                open_faces = None
                if directional:
                    open_faces = 0
                    for axis, (lower, upper) in enumerate(self.layout.bounds):
                        periodic = "xyz"[axis] in config.periodic_axes
                        if periodic or lower > 0:
                            open_faces |= 1 << (2 * axis)
                        if periodic or upper < self.layout.shape_xyz[axis]:
                            open_faces |= 2 << (2 * axis)
                self.tile_schedule = TileSchedule(
                    cp, like.shape[1:], like.device.index, band, config.gamma,
                    adaptive=tile_mode == "adaptive", compact=tile_mode == "queue" or directional,
                    open_faces=open_faces, received=tile_mode == "received-queue",
                )
                region = "queue" if self.tile_schedule.compact else "tile"
                self._tile_kernel = _proposals(like.device.index, region, quiet_bits)
        self._register_launch = None
        if os.getenv("PCC_DC_REGISTER_ARGS") == "1":
            from .dc_register_arguments import DCRegisterArguments
            self._register_launch = DCRegisterArguments()
        self._dependencies = self._sweep_plan = None
        self.certified_axes = self.certified_faces = self.certificate_stages = 0
        if os.getenv("PCC_DC_CERTIFY_RANK_FACES") == "1":
            self._pressure_band = reference_pressure_band(config.gamma, self.safe_ratio)
            cuts = [self.layout.cuts(j) for j in range(3)]
            if self._pressure_band[0] <= self._pressure_band[1] and all(
                b - a >= 6 for edges in cuts for a, b in zip(edges, edges[1:])
            ):
                self._dependencies = SweepDependencies(self.layout)
                self._local_flags = like.new_zeros(1, dtype=torch.int32)
                self._all_flags = like.new_empty(self.layout.world_size, dtype=torch.int32)
                self._pressure_with_flags = initial_pressure_certificate(like.device.index)

    def _initial_plan(self, result):
        cp = self.cp
        nz, ny, nx = result.shape[1:]
        flags = self._local_flags.zero_()
        self._pressure_with_flags(
            (min(2048, (self.n + 255) // 256),), (256,),
            (cp.from_dlpack(result), cp.from_dlpack(self.pressure), np.int64(self.n),
             np.float64(self.config.gamma - 1), np.int32(nx), np.int32(ny), np.int32(nz),
             *map(np.float64, self._pressure_band), cp.from_dlpack(flags)),
        )
        if self.layout.world_size > 1:
            torch.distributed.all_gather_into_tensor(self._all_flags, flags, group=self.group)
            flags = self._all_flags
        self.certificate_stages += 1
        return self._dependencies.decide(flags.tolist())

    def _ghosts(self, field, axis, quiet_sides=()):
        sharp=getattr(self,"stencil_dc",None)
        if sharp is not None:return sharp.ghosts(self,field,axis,quiet_sides)
        grouped=getattr(self,"foreground_dc",None)
        if grouped is not None:return grouped.ghosts(self,field,axis,quiet_sides)
        certificate=getattr(self,"pair_certificate",None)
        if certificate is not None and hasattr(certificate,"ghosts") and field is getattr(self,"_current",None):
            return certificate.ghosts(self,field,axis,quiet_sides)
        if self.column_prefetch is None:
            return super()._ghosts(field, axis, quiet_sides)
        return self.column_prefetch.ghosts(self, field, axis, quiet_sides)

    def _summary(self, strip):
        return column_summary(strip, self.config.gamma, self.safe_ratio, band_only=self.band_only)

    def _active_flags(self, own, other, width):
        if self.column_selection is not None:
            flags=self.column_selection(own,other,width,self.safe_ratio,self._active_network_tiles)
            self.network_tiles += flags.shape[0]
            return flags
        if self.band_only:
            active = band_active_columns(own, other, self.offsets)
        else:
            active = active_columns(own, other, width, self.safe_ratio, self.offsets[:8])
        self.network_tiles += active.shape[0]
        self._active_network_tiles.add_(active.any(dim=1).sum())
        return active

    def _select(self, own, other, width):
        active = self._active_flags(own, other, width)
        return torch.nonzero(active.reshape(-1)[:width], as_tuple=True)[0]

    def _pressure(self, field, dest):
        self.initial(
            ((dest.numel() + 255) // 256,),
            (256,),
            (
                self.cp.from_dlpack(field),
                self.cp.from_dlpack(dest),
                np.int64(dest.numel()),
                np.float64(self.config.gamma - 1),
            ),
        )

    def _payload(self, face, indices, side):
        # From the receiving rank, only pressures are read three planes away.
        # The conservative flux stencil reads through the second plane.
        if self.column_payload is not None and indices.dtype == torch.int64:
            return self.column_payload(face,indices,side,self.config.gamma)
        start = int(side > 0)
        outer = 2 if side < 0 else 0
        inner_q = face[:, start : start + 2].index_select(2, indices)
        outer_q = face[:, outer].index_select(1, indices)
        message = face.new_empty((11, indices.numel()))
        message[:10].copy_(inner_q.reshape(10, -1))
        with self.cp.cuda.ExternalStream(
            torch.cuda.current_stream(face.device).cuda_stream
        ):
            self._pressure(outer_q, message[10])
        return message

    def _restore(self, ghost, indices, message, side):
        start = int(side < 0)
        ghost[:, start : start + 2].index_copy_(
            2, indices, message[:10].reshape(5, 2, -1)
        )
        self._far_pressure[side] = indices, message[10]

    def _face_arrays(self, axis, ghosts):
        if self.face_pressure_pair is not None:
            return self.face_pressure_pair.arrays(self,axis,ghosts)
        flow, pressure = [], []
        for side in (-1, 1):
            if side not in ghosts:
                flow.append(np.uint64(0))
                pressure.append(np.uint64(0))
                continue
            face = ghosts[side].contiguous()
            face_p = face.new_empty(face.shape[1:])
            self._pressure(face, face_p)
            if side in self._far_pressure:
                indices, values = self._far_pressure[side]
                plane = face_p.select(2 - axis, 0 if side < 0 else 2)
                plane[indices // plane.shape[1], indices % plane.shape[1]] = values
            if self.stencil_dc is not None:
                self.stencil_dc.publish_pressure(axis,side,face_p)
            flow.append(self.cp.from_dlpack(face))
            pressure.append(self.cp.from_dlpack(face_p))
        return flow, pressure

    def _propose_region(self, result, axis, kernel, cells, flow, pressure, extra=()):
        if result is self._current and self._register_launch is not None and self._register_launch.buffers is not None:
            return self._register_launch.propose(axis,kernel,cells,flow,pressure,extra)
        c, cp = self.config, self.cp
        nz, ny, nx = result.shape[1:]
        length = (nx, ny, nz)[axis]
        kernel(
            ((cells + 255) // 256,), (256,),
            (cp.from_dlpack(result), *flow, cp.from_dlpack(self.pressure), *pressure,
             cp.from_dlpack(self.proposed), cp.from_dlpack(self.mask),
             np.int64(self.n), np.int64(self.n // length), np.int32(length),
             np.int64((1, nx, nx * ny)[axis]),
             np.int32(3 * (-1 in self.peers[axis])), np.int32(3 * (1 in self.peers[axis])),
             np.int32(self.layout.bounds[axis][0]), np.int32(self.layout.shape_xyz[axis]),
             np.int32("xyz"[axis] in c.periodic_axes), self.metrics[axis], np.int32(self.weighted),
             np.float64(c.dc_filter_scale), np.float64(c.dc_filter_threshold),
             *map(np.float64, DC_DETECTOR), *map(np.float64, DC_STENCILS[2]), *extra),
        )

    def apply_axis(self, result, axis):
        cp = self.cp
        quiet_faces = ()
        if result is self._current and self._sweep_plan is not None:
            quiet_axis, quiet_faces = self._sweep_plan[axis]
            self.certified_faces += len(quiet_faces)
            if quiet_axis:
                self.certified_axes += 1
                return
        main = torch.cuda.current_stream(result.device)
        length = result.shape[3 - axis]
        tiles = self.tile_schedule if result is self._current else None
        if tiles is not None and not tiles.use[axis]:
            tiles.dense_passes += 1
            tiles = None
        bulk = self._bulk_stream if tiles is None and length > 6 and self.peers[axis] else None
        self._far_pressure = {}
        with cp.cuda.ExternalStream(main.cuda_stream):
            if result is not self._current:
                self._pressure(result, self.pressure)
            if bulk is None:
                if tiles is not None and tiles.directional and tiles.received is None:
                    tiles.schedule_axis(axis)
                faces = self._ghosts(result, axis, quiet_faces)
                flow, pressure = self._face_arrays(axis, faces)
                if tiles is not None:
                    if tiles.received is not None:
                        tiles.schedule_axis(axis,pressure)
                    work = tiles.work[axis]
                    work_args = (work, tiles.counts[axis:axis+1]) if tiles.compact else (work,)
                    self._propose_region(result, axis, self._tile_kernel, tiles.launch_blocks * 256,
                                         flow, pressure, (*work_args, *tiles.dimensions))
                    if self._register_launch is None or self._register_launch.buffers is None:
                        buffers = (cp.from_dlpack(result), cp.from_dlpack(self.pressure),
                                   cp.from_dlpack(self.proposed), cp.from_dlpack(self.mask))
                    else:
                        buffers = self._register_launch.buffers
                    tiles.commit((tiles.launch_blocks,), (256,), (
                        *buffers, *work_args, *tiles.dimensions, tiles.gm, np.int32(axis != 2),
                        *((tiles.flags, *tiles.band) if tiles.directional else ())))
                    tiles.passes += 1
                    return
                words=self.word_commit
                if words is not None and self._flow_certificate is None:
                    self._propose_region(result,axis,self._word_propose,self.n,flow,pressure,words.prepare())
                    words.apply(cp.from_dlpack(result),cp.from_dlpack(self.pressure),cp.from_dlpack(self.proposed),
                                self.n,self.config.gamma,result is self._current and axis != 2)
                    return
                self._propose_region(result, axis, self.propose, self.n, flow, pressure)
            else:
                # Every pressure word used by the bulk is already owned. Proposals
                # use the old state on both streams. Commit only after the join.
                bulk.wait_stream(main)
                try:
                    with torch.cuda.stream(bulk), cp.cuda.ExternalStream(bulk.cuda_stream):
                        nulls = (np.uint64(0), np.uint64(0))
                        self._propose_region(result, axis, self._bulk_kernel, self.n, nulls, nulls)
                    faces = self._ghosts(result, axis, quiet_faces)
                    flow, pressure = self._face_arrays(axis, faces)
                    self._propose_region(result, axis, self._boundary_kernel,
                                         6 * (self.n // length), flow, pressure)
                finally:
                    main.wait_stream(bulk)
                self.bulk_passes += 1
            args = (cp.from_dlpack(result), cp.from_dlpack(self.pressure), cp.from_dlpack(self.proposed),
                    cp.from_dlpack(self.mask), np.int64(self.n), np.float64(self.config.gamma - 1),
                    np.int32(result is self._current and axis != 2))
            cert = self._flow_certificate if result is self._current else None
            if cert is None:
                self.commit(((self.n+255)//256,), (256,), args)
            else:
                cert.commit(((self.n+255)//256,), (256,), (*args,np.uint64(cert.uncertain.data_ptr())))

    def __call__(self, values):
        return self._filter_register(values.clone(memory_format=torch.contiguous_format))

    def apply_owned_register(self, result):
        """Consume an exclusive contiguous RK temporary. Public calls return a fresh state."""
        if not result.is_contiguous():
            return self(result)
        self.rk_inplace_calls += 1
        return self._filter_register(result)

    def _filter_register(self, result):
        with self.cp.cuda.ExternalStream(
            torch.cuda.current_stream(result.device).cuda_stream
        ):
            if self._dependencies is not None:
                self._sweep_plan = self._initial_plan(result)
            if self.tile_schedule is not None:
                self.tile_schedule.prepare(self.cp.from_dlpack(result), self.cp.from_dlpack(self.pressure),
                                           ready=self._dependencies is not None)
            elif self._flow_certificate is not None:
                self._flow_certificate.start(self.cp,result,self.pressure,self.n,self.config.gamma)
            elif self._dependencies is None:
                self._pressure(result, self.pressure)
        self._current = result
        try:
            if self._register_launch is not None:
                self._register_launch.bind(self,result)
            for axis in range(3):
                self.apply_axis(result, axis)
            if self._flow_certificate is not None:
                self._flow_certificate.finish(result)
            return result
        finally:
            if self._register_launch is not None:
                self._register_launch.release()
            self._current = None
            self._sweep_plan = None
