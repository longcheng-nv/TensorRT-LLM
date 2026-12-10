"""Reversible 32-word residual groups in independent, indexed 64 KiB halo chunks."""

from .halo_nvcomp import PredictiveFace
from functools import lru_cache

import cupy as cp
import numpy as np


# The outer chunk count, 16-byte alignment, and raw fallback are inherited
# from PredictiveFace. Only the payload of a compressed chunk differs.
_SRC=r"""
// A zero chunk carries one zero byte. A raw-residual chunk has an aligned
// eight-byte tag followed by absolute-sized integer residuals. An indexed
// chunk has an eight-byte tag, one uint16 end offset per 32-word group, and
// the concatenated byte strings. Equal adjacent offsets denote a zero group.
//
// A nonempty group starts with a one-byte code. 1..64 denotes a dense fixed
// bit width. 65..128 supplies a mask and a fixed width for nonzeros. Code
// 129 adds a three-bit byte-length code per nonzero. Codes 130..193 add a
// low-bit stream for all words and exceptional high bits for selected lanes.
using U=unsigned long long;
using UC=unsigned char;
constexpr U sign=1ull<<63;
constexpr unsigned wm=0xffffffffu;
__device__ U ord(U x){return x&sign?~x:x^sign;}
__device__ U orig(U x){return x&sign?x^sign:~x;}
__device__ int nbytes(int count,int bits){return (count*bits+7)>>3;}
__device__ int prefix(int n){
    int l=threadIdx.x&31;
    for(int k=1;k<32;k*=2){int a=__shfl_up_sync(wm,n,k);if(l>=k)n+=a;}
    return n;
}
__device__ int before(unsigned m,int l){return __popc(m&((1u<<l)-1u));}
__device__ unsigned bestof(unsigned a,unsigned b){return a<b?a:b;}

#ifdef PCC_RAGGED_PREFIX_GROUP
extern "C" __global__ void batch_analyze(const PacketView* packets,const int2* blocks
#ifdef PCC_RAGGED_GUARDED
        ,const GuardView* guards,int accepted
#endif
){
#ifdef PCC_RAGGED_GUARDED
    const GuardView& guard=guards[blocks[blockIdx.x].x];
    const UC* keep=guard.keep;double tolerance=guard.tolerance;U bound=guard.bound;
    U* held_count=guard.held_count;
#endif
    const int2 id=blocks[blockIdx.x];const PacketView& v=packets[id.x];
    const int input_block=id.y,words=int(v.words);
    const U* src=v.source;const U* history=v.history;U* residual=v.residual;
    UC* codes=v.codes;UC* maxima=v.maxima;unsigned short* lengths=v.lengths;
#elif defined(PCC_GUARDED_SOURCE)
extern "C" __global__ void guarded_analyze(int words,U* src,const U* history,U* residual,
        UC* codes,UC* maxima,unsigned short* lengths,const UC* keep,double tolerance,
        U bound,U* held_count){
#elif defined(PCC_CARTESIAN_RHS_SOURCE)
__device__ U cartesian_word(const long long*,const int*,int);
extern "C" __global__ void analyze(int words,U* src,const U* history,U* residual,
                 UC* codes,UC* maxima,unsigned short* lengths,const long long* rows,
                 const int* first_rows,int source_offset){
#else
extern "C" __global__ void analyze(int words,const U* src,const U* history,U* residual,
                                    UC* codes,UC* maxima,unsigned short* lengths){
#endif
#ifndef PCC_RAGGED_PREFIX_GROUP
    const unsigned input_block=blockIdx.x;
#endif
    int i=input_block*blockDim.x+threadIdx.x, l=threadIdx.x&31;
    int group=i>>5, n=min(32,max(0,words-32*group));
    if(!n)return;
#if defined(PCC_GUARDED_SOURCE) || defined(PCC_RAGGED_GUARDED)
    U d=0;bool held=false;
    if(i<words){
        U x=src[i],h=history[i],xm=x&0x7fffffffffffffffull,hm=h&0x7fffffffffffffffull;
        if(
#ifdef PCC_RAGGED_GUARDED
                accepted && keep && tolerance>0. &&
#endif
                x!=h && (xm|hm)!=0 && max(xm,hm)<=bound && !(keep[i>>3]&(1u<<(i&7)))){
            double q=__longlong_as_double(x),prior=__longlong_as_double(h);
            if(fabs(__dsub_rn(q,prior))<=tolerance){const_cast<U*>(src)[i]=x=h;held=true;}
        }
        d=ord(x)-ord(h);
    }
    if(held_count){
        unsigned bits=__ballot_sync(wm,held);
        if(!l&&bits)atomicAdd(held_count,(U)__popc(bits));
    }
#elif defined(PCC_CARTESIAN_RHS_SOURCE)
    U d=0;
    if(i<words){
        U absolute=cartesian_word(rows,first_rows,i+source_offset);
        src[i]=absolute;
        d=ord(absolute)-ord(history[i]);
    }
#else
    U d=i<words?ord(src[i])-ord(history[i]):0;
#endif
    U z=(d<<1)^(0ull-(d>>63));
#ifndef PCC_IDENTICAL_RHS_GROUPS
    if(i<words)residual[i]=z;
#endif
    int bits=64-__clzll(z), mx=bits;
    for(int k=16;k;k>>=1)mx=max(mx,__shfl_down_sync(wm,mx,k));
    mx=__shfl_sync(wm,mx,0);
    if(!mx){if(!l){codes[group]=maxima[group]=0;lengths[group]=0;}return;}
#ifdef PCC_IDENTICAL_RHS_GROUPS
    if(i<words)residual[i]=z;
#endif
    unsigned mask=__ballot_sync(wm,z!=0);
    int nz=__popc(mask);
    int bv=prefix((bits+7)/8);bv=__shfl_sync(wm,bv,31);
    unsigned best=(1+nbytes(n,mx))*256+mx;
    best=bestof(best,(1+4+nbytes(nz,mx))*256+64+mx);
    best=bestof(best,(1+4+nbytes(nz,3)+bv)*256+129);
    // Lane l evaluates both candidate lower widths l and l+32. The
    // smallest encoded byte count wins; the code is a deterministic tie break.
#ifdef PCC_WARP_WIDTH_COUNTS
    // Every bit plane represents one Boolean per word. As higher bits
    // arrive, preserve the lanes whose lower bits already exceed the
    // threshold only when their current bit ties. Each warp lane evaluates
    // its own thresholds l and l+32 from the same seven ballots.
    unsigned gt=0;
    #pragma unroll
    for(int bit=0;bit<5;++bit){
        unsigned plane=__ballot_sync(wm,bits&(1<<bit));
        gt=(l&(1<<bit)) ? (gt&plane) : (gt|plane);
    }
    unsigned high=__ballot_sync(wm,bits>=32),top=__ballot_sync(wm,bits==64);
    int e0=__popc(high | gt),e1=__popc(top | (high & gt));
#else
    int e0=0,e1=0;
    #pragma unroll
    for(int j=0;j<32;j++){
        int v=__shfl_sync(wm,bits,j);e0+=(v>l);e1+=(v>l+32);
    }
#endif
    if(l<mx)best=bestof(best,(2+4+nbytes(n,l)+nbytes(e0,mx-l))*256+130+l);
    if(l+32<mx)best=bestof(best,(2+4+nbytes(n,l+32)+nbytes(e1,mx-l-32))*256+130+l+32);
    for(int k=16;k;k>>=1)best=bestof(best,__shfl_down_sync(wm,best,k));
    if(!l){codes[group]=best&255;maxima[group]=mx;lengths[group]=best>>8;}
}

#ifdef PCC_RAGGED_PREFIX_GROUP
extern "C" __global__ void batch_plan(const PacketView* packets,const int2* blocks){
    const int2 id=blocks[blockIdx.x];const PacketView& packet=packets[id.x];
    const int c=id.y,words=int(packet.words),stride=int(packet.stride);
    const unsigned short* lengths=packet.lengths;UC* slots=packet.slots;U* sizes=packet.sizes;int* status=packet.status;
#else
extern "C" __global__ void plan(int words,int stride,const unsigned short* lengths,
                                UC* slots,U* sizes,int* status){
    const int c=blockIdx.x;
#endif
    int t=threadIdx.x,l=t&31,w=t>>5;
    int n=min(8192,words-c*8192),groups=(n+31)>>5;
    int span=t<groups?lengths[c*256+t]:0;
    __shared__ int sums[8];
    int end=prefix(span);
    if(l==31)sums[w]=end;
    __syncthreads();
    int v=(w==0&&l<8)?sums[l]:0;
    if(w==0){v=prefix(v);if(l<8)sums[l]=v;}
    __syncthreads();
    end+=w?sums[w-1]:0;
    int bytes=sums[7],meta=8+2*groups,raw=8+8*n;
    int mode=!bytes?0:(meta+bytes<raw?2:1);
    UC* dst=slots+(U)c*stride;
    if(!t){
        reinterpret_cast<U*>(dst)[0]=mode;
        sizes[c]=!mode?1:(mode==1?raw:meta+bytes);
        status[c]=0;
    }
    if(t<groups&&mode==2)reinterpret_cast<unsigned short*>(dst+8)[t]=end;
}

__device__ void write_mask(UC* dst,unsigned mask,int lane){
    if(lane<4)dst[lane]=(mask>>(8*lane))&255;
}
__device__ unsigned load_mask(const UC* p){
    return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
}
__device__ void write_fixed(UC* dst,int width,unsigned mask,U val,U* tmp,int lane){
    if(mask&(1u<<lane))tmp[before(mask,lane)]=val;
    __syncwarp();
    int count=__popc(mask),end=nbytes(count,width);
    for(int b=lane;b<end;b+=32){
        int pos=8*b, id=pos/width, bit=pos-id*width, done=0;
        unsigned result=0;
        do {
            int take=min(8-done,width-bit);
            result|=unsigned((tmp[id]>>bit)&((1u<<take)-1))<<done;
            ++id;bit=0;done+=take;
        } while(done<8&&id<count);
        dst[b]=(UC)result;
    }
    __syncwarp();
}
__device__ U read_fixed(const UC* src,int width,int id){
#ifdef PCC_ALIGNED_WIDTH_READS
    if(!width)return 0;
    int pos=id*width;
    U address=reinterpret_cast<U>(src)+(pos>>3);
    int shift=8*(address&7)+(pos&7);
    // All chunk starts and their validated wire footprints are 16-byte
    // aligned. The second 8-byte word is read only if it contains a bit
    // belonging to this value. Both loads stay within that chunk's footprint.
    const U* aligned=reinterpret_cast<const U*>(address&~7ull);
    U word=aligned[0]>>shift;
    if(shift+width>64)word|=aligned[1]<<(64-shift);
    return width==64?word:word&((1ull<<width)-1);
#else
    U result=0;
    int pos=id*width,done=0;
    while(done<width){
        int bit=pos&7,take=min(8-bit,width-done);
        unsigned value=(src[pos>>3]>>bit)&((1u<<take)-1);
        result|=U(value)<<done;
        pos+=take;done+=take;
    }
    return result;
#endif
}
#if defined(PCC_RAGGED_PREFIX_GROUP)
extern "C" __global__ void batch_write(const PacketView* packets,const int2* blocks,const long long* prior){
    const int2 id=blocks[blockIdx.x];const PacketView& v=packets[id.x];
    const int input_block=id.y,words=int(v.words),stride=int(v.stride);
    const U* residual=v.residual;const UC* codes=v.codes;const UC* maxima=v.maxima;UC* slots=v.slots;
    UC* body=v.frame+16;UC* wire=body+v.header;const U* offsets=v.offsets;const U* sizes=v.sizes;
    const long long* count=v.count;const U* absolute=v.source;
    unsigned reservation=predicted_capacity(prior[id.x],8*v.words);
#elif defined(PCC_FINAL_RHS_WIRE)
extern "C" __global__ void write_groups(int words,int stride,const U* residual,const UC* codes,
            const UC* maxima,UC* slots,UC* wire,const U* offsets,const U* sizes,const long long* count
#ifdef PCC_EXACT_PREFIX_DIRECT
            ,const U* absolute,UC* body,unsigned reservation
#endif
#ifdef PCC_COMMIT_FINAL_WIRE
            ,const U* absolute,U* tx_history
#endif
            ){
#endif
#if defined(PCC_FINAL_RHS_WIRE) || defined(PCC_RAGGED_PREFIX_GROUP)
#ifndef PCC_RAGGED_PREFIX_GROUP
    const unsigned input_block=blockIdx.x;
#endif
#ifdef PCC_EXACT_PREFIX_DIRECT
    long long signed_bytes=*count;
    U size=signed_bytes<0?U(-signed_bytes):U(signed_bytes);
    U word=U(input_block)*blockDim.x+threadIdx.x;
    if(signed_bytes<0 && word<U(words))reinterpret_cast<U*>(body)[word]=absolute[word];
    // Raw, encoded and zero bodies all have an eight-byte aligned extent.
    // The final reservation can also end on an eight-byte raw capacity.
    if(size+8*word<U(reservation))reinterpret_cast<U*>(body+size)[word]=0;
    if(signed_bytes<=0)return;
#else
    if(*count<=0)return; // the complete literal or zero frame needs no encoded body
#endif
#else
extern "C" __global__ void write_groups(int words,int stride,const U* residual,
                                        const UC* codes,const UC* maxima,UC* slots){
    const unsigned input_block=blockIdx.x;
#endif
    __shared__ U sh[128];
    int i=input_block*blockDim.x+threadIdx.x,l=threadIdx.x&31,g=i>>5;
    int c=g>>8, gi=g&255, n=min(32,max(0,words-g*32));
    if(!n)return;
    UC* metadata=slots+(U)c*stride;
    int mode=metadata[0];
#ifdef PCC_FINAL_RHS_WIRE
    UC* slot=wire+offsets[c];
    if(!gi){
        U bytes=sizes[c],padding=offsets[c+1]-offsets[c]-bytes;
        if(l<8 && l<bytes)slot[l]=metadata[l];
        for(int pos=l;pos<padding;pos+=32)slot[bytes+pos]=0;
    }
    if(mode==2&&!l)reinterpret_cast<unsigned short*>(slot+8)[gi]=
        reinterpret_cast<const unsigned short*>(metadata+8)[gi];
#else
    UC* slot=metadata;
#endif
#ifdef PCC_COMMIT_FINAL_WIRE
    // Pack has accepted this positive frame. Each nonzero group owns these
    // absolute history words, including raw residual chunks in a mixed frame.
    if(l<n && codes[g])tx_history[i]=absolute[i];
#endif
    if(mode==0)return;
#ifdef PCC_IDENTICAL_RHS_GROUPS
    int code=codes[g];
    // A zero group need not touch the analysis workspace. A raw fallback
    // within this chunk still carries explicit zero residuals in those lanes.
    U z=(code && l<n)?residual[i]:0;
#else
    U z=l<n?residual[i]:0;
#endif
    if(mode==1){if(l<n)reinterpret_cast<U*>(slot+8)[i-c*8192]=z;return;}
#ifndef PCC_IDENTICAL_RHS_GROUPS
    int code=codes[g];
#endif
    if(!code)return;
    U* tmp=sh+(threadIdx.x&~31);
    int groups=(min(8192,words-c*8192)+31)/32;
    const unsigned short* ends=reinterpret_cast<const unsigned short*>(metadata+8);
    UC* d=slot+8+2*groups+(gi?ends[gi-1]:0);
    if(!l)d[0]=code;
    unsigned all=__ballot_sync(wm,l<n);
    if(code<=64){write_fixed(d+1,code,all,z,tmp,l);return;}
    unsigned nz=__ballot_sync(wm,z!=0);
    if(code<=128){write_mask(d+1,nz,l);write_fixed(d+5,code-64,nz,z,tmp,l);return;}
    if(code==129){
        int len=(64-__clzll(z)+7)>>3,nzlen=nbytes(__popc(nz),3);
        write_mask(d+1,nz,l);
        write_fixed(d+5,3,nz,len?len-1:0,tmp,l);
        int start=prefix(len)-len;
        for(int j=0;j<len;j++)d[5+nzlen+start+j]=(z>>(8*j))&255;
        return;
    }
    int k=code-130,mx=maxima[g];
    unsigned exceptions=__ballot_sync(wm,(z>>k)!=0);
    if(!l)d[1]=mx;
    write_mask(d+2,exceptions,l);
    write_fixed(d+6,k,all,z,tmp,l);
    write_fixed(d+6+nbytes(n,k),mx-k,exceptions,z>>k,tmp,l);
}

#ifdef PCC_RAGGED_PREFIX_RECEIVE
extern "C" __global__ void batch_restore_groups(const PrefixReceive* packets,const int2* jobs,
                                                const int* directory_ok){
    const int2 job=jobs[blockIdx.x];
    const PrefixReceive& packet=packets[job.x];
    if(!directory_ok[job.x] || *packet.rx_count<=0)return;
    int words=int(packet.words);
    const U* ptrs=packet.pointers;const U* sizes=packet.sizes;
    const U* history=packet.rx_history;U* output=packet.staged;
    int i=job.y*blockDim.x+threadIdx.x,l=threadIdx.x&31,g=i>>5;
#else
#ifdef PCC_DIRECT_GHOST_RESTORE
__device__ U* cartesian_address(const long long*,const int*,int);
extern "C" __global__ void restore_groups(int words,const U* ptrs,const U* sizes,
                      U* history,U* output,int* status,const long long* valid,
                      const long long* rows,const int* first_rows,int initialized){
#else
extern "C" __global__ void restore_groups(int words,const U* ptrs,const U* sizes,
                                          const U* history,U* output,int* status,const long long* valid){
#endif
    if(!valid[0]) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x,l=threadIdx.x&31,g=i>>5;
#endif
    int c=g>>8,gi=g&255,n=min(32,max(0,words-g*32));
    if(!n)return;
    const UC* slot=reinterpret_cast<const UC*>(ptrs[c]);
    int size=(int)sizes[c], total_words=min(8192,words-8192*c);
    int ng=(total_words+31)/32,meta=8+2*ng;
    U z=0;
    bool err=false;
    int mode=slot[0];
#ifdef PCC_IDENTICAL_RHS_CHUNKS
    if(!mode&&size==1)return;  // No staged write; guarded commit retains the prior absolute words.
#endif
    if(!mode)err=size!=1;
    else if(mode==1){
        err=size!=8+8*total_words;
        if(!err&&l<n)z=reinterpret_cast<const U*>(slot+8)[i-c*8192];
    } else if(mode==2&&size>=meta){
        const unsigned short* ends=reinterpret_cast<const unsigned short*>(slot+8);
        int b=gi?ends[gi-1]:0,e=ends[gi],s=e-b;
        err=s<0||e>size-meta||(gi==ng-1&&e!=size-meta);
#ifdef PCC_IDENTICAL_RHS_GROUPS
        if(!err && s==0)return;
#endif
        if(!err&&s){
            const UC* d=slot+meta+b;
            int code=d[0];
            if(code>0&&code<=64){
                err=s!=1+nbytes(n,code);
                if(!err&&l<n)z=read_fixed(d+1,code,l);
            } else if(code>64&&code<=128&&s>=5){
                int bits=code-64;
                unsigned mask=load_mask(d+1);
                err=(n<32&&(mask>>n))||s!=5+nbytes(__popc(mask),bits);
                if(!err&&(mask&(1u<<l)))z=read_fixed(d+5,bits,before(mask,l));
            } else if(code==129&&s>=5){
                unsigned mask=load_mask(d+1);
                int nb=nbytes(__popc(mask),3),len=0;
                err=(n<32&&(mask>>n))||s<5+nb;
                if(!err&&(mask&(1u<<l)))len=1+read_fixed(d+5,3,before(mask,l));
                int end=prefix(len),total=__shfl_sync(wm,end,31);
                err=err||s!=5+nb+total;
                if(!err)for(int j=0;j<len;j++) z|=U(d[5+nb+end-len+j])<<(8*j);
            } else if(code>=130&&code<=193&&s>=6){
                int k=code-130,mx=d[1],low=nbytes(n,k);
                unsigned exc=load_mask(d+2);
                err=mx<=k||mx>64||(n<32&&(exc>>n))||s!=6+low+nbytes(__popc(exc),mx-k);
                if(!err&&l<n){
                    z=read_fixed(d+6,k,l);
                    if(exc&(1u<<l))z|=read_fixed(d+6+low,mx-k,before(exc,l))<<k;
                }
            } else err=true;
        }
    }else err=true;
#ifdef PCC_RAGGED_PREFIX_RECEIVE
    if(err){if(!l)atomicExch(reinterpret_cast<U*>(packet.health),0ull);return;}
#else
    if(err){if(!l)atomicExch(status+c,1);return;}
#endif
#ifndef PCC_VALIDATE_RHS_ONLY
    if(l<n){
        U prior=history[i];
        U v=orig(ord(prior)+((z>>1)^(0ull-(z&1ull))));
#ifdef PCC_DIRECT_GHOST_RESTORE
        // All peer directories and payload extents were validated before
        // this launch. Each lane owns one prior word and one Cartesian cell.
        if(z)history[i]=v;
#ifndef PCC_PRIVATE_RX_HISTORY
        if(z || !initialized)output[i]=v;
#endif
        U* ghost=cartesian_address(rows,first_rows,i);
        if(ghost)*ghost=v;
#else
        output[i]=v;
#endif
    }
#endif
}
extern "C" __global__ void verdict(int chunks,const int* status,long long* good){
    bool ok=good[0]!=0;
    for(int i=threadIdx.x;i<chunks;i+=32)ok=ok&&status[i]==0;
    ok=__all_sync(wm,ok);
    if(!threadIdx.x)good[0]=ok;
}
extern "C" __global__ void commit(int words,const U* staged,U* history,U* output){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<words) output[i]=history[i]=staged[i];
}
"""


@lru_cache(maxsize=8)
def _kernels(device):
    module=cp.RawModule(code=_SRC,options=("--std=c++11",))
    return tuple(module.get_function(k) for k in ("analyze","plan","write_groups","restore_groups","commit","verdict"))


class _AdaptiveBlocks:
    """Build chunks independently; payload format is shared by full and early sends."""
    def __init__(self, c):
        self.c=c
        n=self.words=len(c.source)
        g=(n+31)//32
        with cp.cuda.Device(c.device.index), c._stream():
            self.codes=cp.empty(g,cp.uint8)
            self.maxima=cp.empty_like(self.codes)
            self.glen=cp.empty(g,cp.uint16)
            self.residual=c.predictor.planes.view(cp.uint64)
            (self.analysis, self.plan, self.encode, self.decode,
             self.commit, self.verdict) = _kernels(c.device.index)

    def compress_chunks(self, begin, end, *, cartesian_source=None, write_slots=True):
        c = self.c
        if write_slots and c.compact_metadata:
            raise ValueError("Compact chunk metadata requires the final indexed wire writer")
        first = begin * c.chunk // 8
        words = min(self.words, end * c.chunk // 8) - first
        group = begin * (c.chunk // (8 * 32))
        grid = ((words + 127) // 128,)
        count = np.int32(words)
        stride = np.int32(c.stride)
        with cp.cuda.Device(c.device.index), c._stream():
            residual = self.residual[first:]
            codes, maxima, lengths = self.codes[group:], self.maxima[group:], self.glen[group:]
            slots = c.slots[begin * c.stride:]
            args = (count, c.source[first:], c.predictor.tx_history[first:], residual, codes, maxima, lengths)
            if cartesian_source is None:
                self.analysis(grid, (128,), args)
            else:
                cartesian_source.analyze(grid,args,first)
            self.plan((end - begin,), (256,), (count, stride, lengths, slots,
                                               c.sizes[begin:], c.status[begin:]))
            if write_slots:
                self.encode(grid, (128,), (count, stride, residual, codes, maxima, slots))

    def measure(self, *, cartesian_source=None, write_slots=True):
        c = self.c
        self.compress_chunks(0, c.chunks, cartesian_source=cartesian_source, write_slots=write_slots)
        with cp.cuda.Device(c.device.index), c._stream():
            c._plan(len(c.send_raw), decode=False)

    def unpack(self,size):
        c=self.c
        with cp.cuda.Device(c.device.index), c._stream():
            if size<0:
                c.predictor.rx_history[:]=c.target
                return
            c._plan(size,decode=True)
            if not c.valid.item():
                raise ValueError("Bad block directory")
            c.status.fill(0)
            self.decode(((self.words+127)//128,),(128,),
                        (np.int32(self.words),c.pointers,c.sizes,c.predictor.rx_history,self.residual,c.status,c.valid))
            if cp.any(c.status).item():
                raise ValueError("Bad residual group or frame")
            # A corrupt later chunk cannot advance an earlier chunk's history.
            self.commit(((self.words+127)//128,), (128,),
                        (np.int32(self.words),self.residual,c.predictor.rx_history,c.target))

    def prepare_unpack(self, size):
        c = self.c
        with cp.cuda.Device(c.device.index), c._stream():
            if size < 0:
                c.valid.fill(1)
                return
            c._plan(size, decode=True)
            c.status.fill(0)
            # The device verdict gates all dereferences of untrusted directory
            # pointers. A malformed packet can only affect scratch storage.
            self.decode(((self.words+127)//128,), (128,),
                        (np.int32(self.words),c.pointers,c.sizes,c.predictor.rx_history,
                         self.residual,c.status,c.valid))
            self.verdict((1,), (32,), (np.int32(c.chunks), c.status, c.valid))

    def commit_unpack(self, size):
        c = self.c
        with cp.cuda.Device(c.device.index), c._stream():
            if size < 0:
                c.predictor.rx_history[:] = c.target
                return
            self.commit(((self.words+127)//128,), (128,),
                        (np.int32(self.words),self.residual,c.predictor.rx_history,c.target))



class AdaptiveBitpackFace(PredictiveFace):
    """Use the common packet/header/history contract with a lossless block payload."""

    def __init__(self, send, receive, workspace=None, *, private_receive=False, compact_metadata=False):
        # The inherited Bitcomp slot meets the maximum custom chunk size:
        # an 8-byte aligned header plus 65,536 bytes in its raw-residual case.
        super().__init__(send, receive, "Bitcomp", workspace, private_receive=private_receive, compact_metadata=compact_metadata)
        if self.capacity < self.chunk + 8:
            raise ValueError("The chunk slot cannot contain a raw adaptive residual")
        self.blocks = _AdaptiveBlocks(self)

    def compress_chunks(self, begin, end):
        self.blocks.compress_chunks(begin, end)

    def measure(self):
        self.blocks.measure()

    def unpack(self, size):
        self.blocks.unpack(size)

    def share_verdict(self, tensor):
        with cp.cuda.Device(self.device.index), self._stream():
            self.valid = cp.from_dlpack(tensor)

    def prepare_unpack(self, size):
        self.blocks.prepare_unpack(size)

    def commit_unpack(self, size):
        self.blocks.commit_unpack(size)
