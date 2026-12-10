"""One cooperative launch for scalar wall-normal PCG with 32-marker Morton blocks."""

from functools import lru_cache
import os

import numpy as np

_SOURCE = r"""
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#if COMPACT_COLUMNS
using column_t = unsigned short;
#else
using column_t = int;
#endif
#if SPARSE_INVERSE==2 || SPARSE_INVERSE==3
#if SPARSE_INVERSE==3
using sparse_val_t=float;
#else
using sparse_val_t=double;
#endif
#define PRECOND_PARAMS ,const int* gptr,const column_t* gcol,const sparse_val_t* gval,const int* mptr,const column_t* mcol,const sparse_val_t* mval,double* gr
#define PRECOND_INPUTS ,gptr,gcol,gval,mptr,mcol,mval,gr
#elif SPARSE_INVERSE==4
#define PRECOND_PARAMS ,const int* mptr,const column_t* mcol,const float* mval
#define PRECOND_INPUTS ,mptr,mcol,mval
#elif SPARSE_INVERSE
#define PRECOND_PARAMS ,const int* mptr,const column_t* mcol,const double* mval
#define PRECOND_INPUTS ,mptr,mcol,mval
#else
#define PRECOND_PARAMS
#define PRECOND_INPUTS
#endif
#if SPARSE_CACHE_KIB
#if SPARSE_INVERSE==4
using product_val_t = float;
#else
using product_val_t = double;
#endif
constexpr int CACHE_COUNT = (1024*SPARSE_CACHE_KIB)/(sizeof(product_val_t)+sizeof(column_t));
#define CACHE_PARAMS ,const product_val_t* cached_val,const column_t* cached_col
#define CACHE_INPUTS ,cached_val,cached_col
#else
#define CACHE_PARAMS
#define CACHE_INPUTS
#endif

// Only the block preconditioner has selectable precision. Its two triangular
// products use the same stored coefficients in the forward and transpose pass.
#if FACTOR_PRECISION
using factor_t = float;
#else
using factor_t = double;
#endif
#if FACTOR_PRECISION == 2
using apply_t = float;
#else
using apply_t = double;
#endif
__device__ double preconditioned_dot(apply_t z, apply_t local_r, const double* r,
                                     const long long* order, int i, int n) {
#if FACTOR_PRECISION == 2
    // The PCG recurrence uses the original FP64 residual even when M r is rounded.
    return double(z)*(i<n ? r[order[i]] : 0.);
#else
    return z*local_r;
#endif
}

// Match the reference graph's two-level reduction, including its partition
// into 32-marker groups and 256-entry contiguous register-vector groups.
template<typename T>
__device__ T warp_sum(T x) {
    for (int d=16; d; d/=2) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}
__device__ double block_sum(double x) {
    __shared__ double sums[8];
    int t = threadIdx.x;
    x = warp_sum(x);
    if ((t & 31) == 0) sums[t>>5] = x;
    __syncthreads();
    x = t < 32 ? warp_sum(t < 8 ? sums[t] : 0.) : 0.;
    __syncthreads();
    return x;
}
__device__ double read_sum(int count, const double* values) {
    __shared__ double total;
    double x = 0.;
    for (int i=threadIdx.x; i<count; i+=256) x += values[i];
    x = block_sum(x);
    if (!threadIdx.x) total = x;
    __syncthreads();
    double answer = total;
    __syncthreads();
    return answer;
}
__device__ void precondition(int n, int groups, const long long* order, const factor_t* inverse,
                             const double* r, double* z, double* partial PRECOND_PARAMS CACHE_PARAMS) {
    #if SPARSE_INVERSE
    int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    #if SPARSE_INVERSE==2 || SPARSE_INVERSE==3
    for(int row=8*blockIdx.x+warp;row<n;row+=8*gridDim.x) {
        double sum=0.;
        for(int k=gptr[row]+lane;k<gptr[row+1];k+=32) sum+=gval[k]*r[gcol[k]];
        sum=warp_sum(sum);
        if(!lane) gr[row]=sum;
    }
    cg::this_grid().sync();
    const double* source=gr;
    #else
    const double* source=r;
    #endif
    for(int g=blockIdx.x;g<groups;g+=gridDim.x) {
        double dot=0.;
        for(int row=32*g+warp;row<min(n,32*g+32);row+=8) {
            double sum=0.;
            int k=mptr[row]+lane, end=mptr[row+1];
            #if SPARSE_CACHE_KIB
            if(g==blockIdx.x) {
                int first=mptr[32*g], limit=min(end,first+CACHE_COUNT);
                for(; k<limit; k+=32) sum+=cached_val[k-first]*source[cached_col[k-first]];
            }
            #endif
            for(;k<end;k+=32) sum+=mval[k]*source[mcol[k]];
            sum=warp_sum(sum);
            if(!lane) {z[row]=sum;dot+=r[row]*sum;}
        }
        dot=block_sum(dot);
        if(!threadIdx.x) partial[g]=dot;
    }
    #elif CONTRACTED
    // One warp applies a prepared (L^-1)^T L^-1 block to one material vector.
    int lane=threadIdx.x&31;
    for(int g=8*blockIdx.x+(threadIdx.x>>5);g<groups;g+=8*gridDim.x) {
        int row=32*g+lane;
        double value=row<n ? r[order[row]] : 0.;
        apply_t input=value, total=0;
        #pragma unroll
        for(int k=0;k<32;++k)
            total+=inverse[(long long)g*1024+32*k+lane]*__shfl_sync(0xffffffffu,input,k);
        if(row<n) z[order[row]]=total;
        double local=warp_sum(total*value);
        if(!lane) partial[g]=local;
    }
    #else
    __shared__ factor_t factor[32][33];
    __shared__ apply_t residual[32], lower[32], result[32];
    int t=threadIdx.x, lane=t&31, warp=t>>5;
    for (int group=blockIdx.x; group<groups; group+=gridDim.x) {
        int start=32*group;
        for (int j=t; j<1024; j+=256) factor[j>>5][j&31]=inverse[(long long)group*1024+j];
        if (t<32) residual[t]=start+t<n ? r[order[start+t]] : 0.;
        __syncthreads();
        for (int i=warp; i<32; i+=8) {
            double v=warp_sum(factor[i][lane]*residual[lane]);
            if (!lane) lower[i]=v;
        }
        __syncthreads();
        for (int i=warp; i<32; i+=8) {
            double v=warp_sum(factor[lane][i]*lower[lane]);
            if (!lane) result[i]=v;
        }
        __syncthreads();
        if (!warp) {
            if (start+lane<n) z[order[start+lane]]=result[lane];
            double v=warp_sum(preconditioned_dot(result[lane],residual[lane],r,order,start+lane,n));
            if (!lane) partial[group]=v;
        }
        __syncthreads();
    }
    #endif
}
#if SHARED_GROUPS
// Keep consecutive assignments of this CTA resident throughout the solve. The
// grid can be smaller than the number of Morton blocks without reloading them.
struct TileCache {
    factor_t factor[32][33];
    int ptr[33];
    #if SHARED_CSR
    int col[32][32];
    double val[32][32];
    #endif
};
__device__ void load_tiles(int n, int groups, const factor_t* inverse, const int* ptr,
        const column_t* col, const double* val, TileCache* tiles) {
    int t=threadIdx.x;
    for(int g=blockIdx.x, slot=0; g<groups; g+=gridDim.x,++slot) {
        TileCache& tile=tiles[slot];
        for(int i=t;i<1024;i+=256) tile.factor[i/32][i%32]=inverse[(long long)g*1024+i];
        if(t<33) tile.ptr[t]=ptr[min(n,32*g+t)];
        __syncthreads();
        #if SHARED_CSR
        for(int i=t;i<1024;i+=256) {
            int row=i/32,lane=i%32,entry=tile.ptr[row]+lane;
            tile.col[row][lane]=entry<tile.ptr[row+1] ? col[entry] : -1;
            tile.val[row][lane]=entry<tile.ptr[row+1] ? val[entry] : 0.;
        }
        #endif
    }
    __syncthreads();
}
__device__ void apply_tiles(int n,int groups,const long long* order,const TileCache* tiles,
        const double* r,double* z,double* partial) {
    __shared__ apply_t residual[32], lower[32], result[32];
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    for(int g=blockIdx.x, slot=0;g<groups;g+=gridDim.x,++slot) {
        int start=32*g;
        if(t<32) residual[t]=start+t<n ? r[order[start+t]] : 0.;
        __syncthreads();
        for(int i=warp;i<32;i+=8) {
            double v=warp_sum(tiles[slot].factor[i][lane]*residual[lane]);
            if(!lane) lower[i]=v;
        }
        __syncthreads();
        for(int i=warp;i<32;i+=8) {
            double v=warp_sum(tiles[slot].factor[lane][i]*lower[lane]);
            if(!lane) result[i]=v;
        }
        __syncthreads();
        if(!warp) {
            if(start+lane<n) z[order[start+lane]]=result[lane];
            double v=warp_sum(preconditioned_dot(result[lane],residual[lane],r,order,start+lane,n));
            if(!lane) partial[g]=v;
        }
        __syncthreads();
    }
}
#endif
#if RESIDENT_FACTOR
// One CTA holds an unchanged 32-marker Morton block for the entire solve.
// A lane owns one factor coefficient of each of its warp's four dot products.
// The transpose view is loaded once; all dot-product reduction trees are unchanged.
__device__ void apply_cached(int n, const long long* order, const factor_t (&row)[4],
        const factor_t (&column)[4], const double* r, double* z, double* partial) {
    #if FACTOR_MMA
    __shared__ double input[32], halves[2][32];
    int tid=threadIdx.x, lane=tid&31, warp=tid>>5, start=32*blockIdx.x;
    if(tid<32) input[lane]=start+lane<n ? r[order[start+lane]] : 0.;
    __syncthreads();
    double c0=0.,c1=0.;
    #pragma unroll
    for(int j=0;j<4;++j) {
        double a=row[j], b=input[16*(warp>>2)+4*j+(lane&3)];
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                     "{%0, %1}, {%2}, {%3}, {%0, %1};"
                     : "+d"(c0), "+d"(c1) : "d"(a), "d"(b));
    }
    if(!(lane&3)) halves[warp>>2][8*(warp&3)+(lane>>2)]=c0;
    __syncthreads();
    if(!warp) {
        double value=halves[0][lane]+halves[1][lane];
        if(start+lane<n) z[order[start+lane]]=value;
        double dot=warp_sum(value*input[lane]);
        if(!lane) partial[blockIdx.x]=dot;
    }
    #else
    __shared__ apply_t residual[32], lower[32], result[32];
    int t=threadIdx.x, lane=t&31, warp=t>>5, start=32*blockIdx.x;
    if(t<32) residual[t]=start+t<n ? r[order[start+t]] : 0.;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;++j) {
        double v=warp_sum(row[j]*residual[lane]);
        #if CONTRACTED
        if(!lane) result[8*j+warp]=v;
        #else
        if(!lane) lower[8*j+warp]=v;
        #endif
    }
    __syncthreads();
    #if !CONTRACTED
    #pragma unroll
    for(int j=0;j<4;++j) {
        double v=warp_sum(column[j]*lower[lane]);
        if(!lane) result[8*j+warp]=v;
    }
    __syncthreads();
    #endif
    if(!warp) {
        if(start+lane<n) z[order[start+lane]]=result[lane];
        double v=warp_sum(preconditioned_dot(result[lane],residual[lane],r,order,start+lane,n));
        if(!lane) partial[blockIdx.x]=v;
    }
    #endif
}
#endif
// Mode 1 uses A(z+beta*p)=A*z+beta*A*p. Mode 2 evaluates the original
// parenthesized direction at each column, storing new p in a separate array.
__device__ __forceinline__ double input_value(int j,int it,double beta,const double* p,const double* z) {
    #if DIRECTION_MODE==1
    return z[j];
    #elif DIRECTION_MODE==2
    return it==1 ? z[j] : z[j]+beta*p[j];
    #else
    return p[j];
    #endif
}
__device__ __forceinline__ void finish_row(int j,int it,double beta,double v,
        double* p,const double* z,double* ap,double* next_p,double& sum) {
    #if DIRECTION_MODE==1
    double pj=it==1 ? z[j] : z[j]+beta*p[j];
    double aj=it==1 ? v : v+beta*ap[j];
    p[j]=pj;ap[j]=aj;sum+=pj*aj;
    #elif DIRECTION_MODE==2
    double pj=input_value(j,it,beta,p,z);
    next_p[j]=pj;ap[j]=v;sum+=pj*v;
    #else
    ap[j]=v;sum+=p[j]*v;
    #endif
}
extern "C" __global__
#if LIMIT_REGS
__launch_bounds__(256,4)
#endif
void pcg(int n, const int* ptr, const column_t* col, const double* val,
        const long long* order, const factor_t* inverse, const double* b,
        #if DEVICE_STATUS
        const double* norm_address, double inner_rtol,
        #else
        double threshold,
        #endif
        int limit, double* x, double* r, double* z, double* p, double* ap,
        double* part_a, double* part_b, int* status PRECOND_PARAMS
        #if DIRECTION_MODE
        , double* direction_sums
        #endif
        #if DIRECTION_MODE==2
        , double* next_p
        #endif
        #if JOINT_UPDATE
        , unsigned char* norm_flags
        #endif
        #if INITIAL_GUESS
        , const double* guess,
        #if !DEVICE_STATUS
        double norm_b,
        #endif
        double* initial_ratio
        #endif
        ) {
    auto grid = cg::this_grid();
    int t=threadIdx.x, lane=t&31;
    int groups=(n+31)/32, vectors=(n+255)/256;
    int first=256*blockIdx.x+t, stride=256*gridDim.x;
    #if DEVICE_STATUS
    const double norm_b=*norm_address;
    const double scaled=norm_b*inner_rtol, threshold=scaled*scaled;
    // The zero-RHS solution is independent of the predictor, including NaNs.
    if(norm_b==0.) {
        for(int i=first;i<n;i+=stride) x[i]=0.;
        if(!first) {
            *status=0;
            #if INITIAL_GUESS
            *initial_ratio=__longlong_as_double(0x7ff0000000000000LL);
            #endif
        }
        return;
    }
    #endif
    #if INITIAL_GUESS
    // The marker impulse uses material order. Reapply this pose's assembled
    // density-weighted matrix, with the same warp row sum as the recurrence.
    for (int g=blockIdx.x;g<groups;g+=gridDim.x) {
        double local=0.;
        for (int j=32*g+(t>>5);j<min(n,32*(g+1));j+=8) {
            double v=0.;
            for(int i=ptr[j]+lane;i<ptr[j+1];i+=32) v+=val[i]*guess[col[i]];
            v=warp_sum(v);
            if (!lane) {
                double value=b[j]-v;
                r[j]=value;
                local+=value*value;
            }
        }
        double sum=block_sum(local);
        if(!t) part_a[g]=sum;
    }
    grid.sync();
    double rr0=read_sum(groups,part_a);
    double ratio=sqrt(rr0)/norm_b;
    bool accept=isfinite(ratio) && ratio<1.;
    if (!first) *initial_ratio=ratio;
    for (int i=first;i<n;i+=stride) {
        x[i]=accept ? guess[i] : 0.;
        if (!accept) r[i]=b[i];
    }
    if (accept && rr0<=threshold) { if (!first) *status=0; return; }
    #else
    for (int i=first; i<n; i+=stride) { r[i]=b[i]; x[i]=0.; }
    #endif
    grid.sync();
    #if SPARSE_CACHE_KIB
    // Keep the first contiguous group assigned to this CTA resident for all
    // iterations. Larger groups retain an ordinary CSR tail in the same order.
    __shared__ product_val_t cached_val[CACHE_COUNT];
    __shared__ column_t cached_col[CACHE_COUNT];
    int group_begin=mptr[32*blockIdx.x],group_end=mptr[min(n,int(32*(blockIdx.x+1)))];
    for(int i=t;i<min(CACHE_COUNT,group_end-group_begin);i+=blockDim.x) {
        cached_val[i]=mval[group_begin+i];
        cached_col[i]=mcol[group_begin+i];
    }
    __syncthreads();
    #endif
    #if SHARED_GROUPS
    __shared__ TileCache tiles[SHARED_GROUPS];
    load_tiles(n,groups,inverse,ptr,col,val,tiles);
    apply_tiles(n,groups,order,tiles,r,z,part_a);
    #elif RESIDENT_FACTOR
    factor_t row[4], column[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        int i=(t>>5)+8*j;
        long long base=(long long)blockIdx.x*1024;
        #if FACTOR_MMA
        int warp=t>>5;
        row[j]=inverse[base+32*(8*(warp&3)+(lane>>2))+16*(warp>>2)+4*j+(lane&3)];
        #else
        row[j]=inverse[base+32*i+lane];
        #endif
        #if !CONTRACTED
        column[j]=inverse[base+32*lane+i];
        #endif
    }
    #if RESIDENT_CSR
    int heads[4], ends[4], cached_col[4][RESIDENT_CSR];
    double cached_val[4][RESIDENT_CSR];
    #pragma unroll
    for(int j=0;j<4;++j) {
        int k=32*blockIdx.x+(t>>5)+8*j;
        heads[j]=k<n ? ptr[k]+lane : 0;
        ends[j]=k<n ? ptr[k+1] : 0;
        #pragma unroll
        for(int m=0;m<RESIDENT_CSR;++m) {
            int index=heads[j]+32*m;
            cached_col[j][m]=index<ends[j] ? col[index] : -1;
            cached_val[j][m]=index<ends[j] ? val[index] : 0.;
        }
    }
    #endif
    apply_cached(n,order,row,column,r,z,part_a);
    #else
    precondition(n,groups,order,inverse,r,z,part_a PRECOND_INPUTS CACHE_INPUTS);
    #endif
    grid.sync();
    double rz=read_sum(groups,part_a);
    double beta_entry=0.;
    #if !DIRECTION_MODE
    double* direction_sums=part_b;
    for (int i=first;i<n;i+=stride) p[i]=z[i];
    grid.sync();
    #endif
    #if DIRECTION_MODE!=2
    double* next_p=nullptr;
    #endif
    for (int it=1; it<=limit; ++it) {
        #if RESIDENT_CSR
        double local=0.;
        #pragma unroll
        for(int j=0;j<4;++j) {
            int k=32*blockIdx.x+(t>>5)+8*j;
            if(k>=n) break;
            double v=0.;
            #pragma unroll
            for(int m=0;m<RESIDENT_CSR;++m)
                if(cached_col[j][m]>=0) v+=cached_val[j][m]*input_value(cached_col[j][m],it,beta_entry,p,z);
            for(int i=heads[j]+32*RESIDENT_CSR;i<ends[j];i+=32) v+=val[i]*input_value(col[i],it,beta_entry,p,z);
            v=warp_sum(v);
            if(!lane) { finish_row(k,it,beta_entry,v,p,z,ap,next_p,local); }
        }
        double dot=block_sum(local);
        if(!t) direction_sums[blockIdx.x]=dot;
        #else
        for (int g=blockIdx.x;g<groups;g+=gridDim.x) {
            double local=0.;
            for (int j=32*g+(t>>5);j<min(n,32*(g+1));j+=8) {
                double v=0.;
                #if SHARED_GROUPS
                const TileCache& tile=tiles[(g-blockIdx.x)/gridDim.x];
                int row=j-32*g, start=tile.ptr[row]+lane;
                #if SHARED_CSR
                int k=tile.col[row][lane];
                if(k>=0) v+=tile.val[row][lane]*input_value(k,it,beta_entry,p,z);
                start+=32;
                #endif
                for(int i=start;i<tile.ptr[row+1];i+=32) v+=val[i]*input_value(col[i],it,beta_entry,p,z);
                #else
                for (int i=ptr[j]+lane;i<ptr[j+1];i+=32) v+=val[i]*input_value(col[i],it,beta_entry,p,z);
                #endif
                v=warp_sum(v);
                if (!lane) { finish_row(j,it,beta_entry,v,p,z,ap,next_p,local); }
            }
            double v=block_sum(local);
            if (!t) direction_sums[g]=v;
        }
        #endif
        grid.sync();
        double den=read_sum(groups,direction_sums);
        #if DIRECTION_MODE==2
        double* old=p; p=next_p; next_p=old;
        #endif
        if (!(den>0.) || !isfinite(den)) {
            if (!first) *status=-1;
            return;
        }
        double alpha=rz/den;
        #if JOINT_UPDATE
        // An unchanged Morton block owns its r update and block solve. No
        // other block reads this block's residual until the following grid sync.
        if(t<32) {
            int flag=0;
            for(int group=blockIdx.x;group<groups;group+=gridDim.x) {
                int id=32*group+lane;
                double square=0.;
                if(id<n) {
                    int i=order[id];
                    x[i]+=alpha*p[i];
                    r[i]-=alpha*ap[i];
                    square=r[i]*r[i];
                }
                unsigned exceeds=__ballot_sync(0xffffffffu,square>threshold);
                unsigned extreme=__ballot_sync(0xffffffffu,!isfinite(square) || square>1.e300/n);
                flag|=(exceeds!=0) | ((extreme!=0)<<1);
                #if RESIDENT_FACTOR
                break;
                #endif
            }
            if(!lane) norm_flags[blockIdx.x]=flag;
        }
        #if SHARED_GROUPS
        apply_tiles(n,groups,order,tiles,r,z,part_a);
        #elif RESIDENT_FACTOR
        apply_cached(n,order,row,column,r,z,part_a);
        #else
        precondition(n,groups,order,inverse,r,z,part_a PRECOND_INPUTS CACHE_INPUTS);
        #endif
        grid.sync();
        int reason=0;
        for(int i=t;i<(int)gridDim.x;i+=256) reason|=norm_flags[i];
        bool possible_overflow=__syncthreads_or(reason&2);
        bool definitely_above=__syncthreads_or(reason&1);
        if(!definitely_above || possible_overflow) {
            // Each summand is nonnegative. When one already exceeds the
            // threshold and the sum is finite, the original tree cannot stop.
            // In every other case evaluate its exact original FP64 order.
            for(int v=blockIdx.x;v<vectors;v+=gridDim.x) {
                int i=v*256+t;
                double total=block_sum(i<n ? r[i]*r[i] : 0.);
                if(!t) part_b[v]=total;
            }
            grid.sync();
            double rr=read_sum(vectors,part_b);
            if(!isfinite(rr) || rr<=threshold) {
                if(!first) *status=isfinite(rr) ? it : -1;
                return;
            }
        }
        double next=read_sum(groups,part_a);
        #else
        for (int g=blockIdx.x;g<vectors;g+=gridDim.x) {
            int i=g*256+t;
            double local=0.;
            if (i<n) {
                x[i]+=alpha*p[i];
                r[i]-=alpha*ap[i];
                local=r[i]*r[i];
            }
            double v=block_sum(local);
            if (!t) part_a[g]=v;
        }
        grid.sync();
        double rr=read_sum(vectors,part_a);
        if (!isfinite(rr) || rr<=threshold) {
            if (!first) *status=isfinite(rr) ? it : -1;
            return;
        }
        #if SHARED_GROUPS
        apply_tiles(n,groups,order,tiles,r,z,part_b);
        #elif RESIDENT_FACTOR
        apply_cached(n,order,row,column,r,z,part_b);
        #else
        precondition(n,groups,order,inverse,r,z,part_b PRECOND_INPUTS CACHE_INPUTS);
        #endif
        grid.sync();
        double next=read_sum(groups,part_b);
        #endif
        double beta=next/rz;
        rz=next;
        #if DIRECTION_MODE
        // z is published. The new matvec writes independent reduction scratch
        // while other blocks finish reading the preceding reduction.
        beta_entry=beta;
        #else
        for (int i=first;i<n;i+=stride) p[i]=z[i]+beta*p[i];
        grid.sync();
        #endif
    }
    if (!first) *status=-2;
}
"""


@lru_cache(maxsize=32)
def _kernel(device, resident=False, cached_csr=0, shared_groups=0, shared_csr=False, limit_regs=False,
            joint=False, initial=False, device_status=False, contracted=False, direction=0, factor_mma=False,
            factor_precision=0,sparse_inverse=0,sparse_cache_kib=0,compact_columns=False):
    import cupy as cp

    return cp.RawKernel(
        _SOURCE,
        "pcg",
        options=("--std=c++17", "--fmad=false", f"-DRESIDENT_FACTOR={int(resident)}",
                 f"-DRESIDENT_CSR={cached_csr}", f"-DSHARED_GROUPS={shared_groups}",
                 f"-DSHARED_CSR={int(shared_csr)}", f"-DLIMIT_REGS={int(limit_regs)}",
                 f"-DJOINT_UPDATE={int(joint)}", f"-DINITIAL_GUESS={int(initial)}",
                 f"-DDEVICE_STATUS={int(device_status)}", f"-DFACTOR_MMA={int(factor_mma)}", f"-DCONTRACTED={int(contracted)}", f"-DDIRECTION_MODE={int(direction)}",
                 f"-DFACTOR_PRECISION={factor_precision}",f"-DSPARSE_INVERSE={int(sparse_inverse)}",
                 f"-DSPARSE_CACHE_KIB={sparse_cache_kib}",f"-DCOMPACT_COLUMNS={int(compact_columns)}"),
        enable_cooperative_groups=True,
    )


class CooperativeNormalPCG:
    def __init__(self, groups_per_sm=3, *, residency=None):
        self.groups_per_sm = groups_per_sm
        self.compact_columns = os.getenv("PCC_WALL_PCG_COLUMNS") == "16"
        self.compact_column_calls = 0
        self.sparse_cache_kib=int(os.getenv("PCC_WALL_FSAI_CACHE_KIB","0"))
        if self.sparse_cache_kib not in (0,16,32,40):
            raise ValueError("Wall FSAI shared CSR cache must be 0, 16, 32 or 40 KiB")
        self.fuse_initial_guess = os.getenv("PCC_WALL_PCG_GUESS_KERNEL", "1") == "1"
        self.residency = os.getenv("PCC_WALL_PCG_RESIDENCY", "off") if residency is None else residency
        if self.residency not in ("off", "factor", "csr1", "csr2", "regcap", "joint", "joint-csr", "joint-strided", "shared2", "shared2csr", "shared4"):
            raise ValueError(f"Unknown wall PCG residency {self.residency!r}")
        self.resident_calls = 0
        self.strided_joint_calls = 0
        order = os.getenv("PCC_WALL_PCG_ORDER", "material")
        if order not in ("material", "morton"):
            raise ValueError(f"Unknown normal PCG order {order!r}")
        self.morton_layout = None
        if order == "morton":
            from .ib_morton_layout import MortonSystemLayout
            self.morton_layout = MortonSystemLayout()
        self.rebuilds = 0
        self.device_status = os.getenv("PCC_WALL_PCG_DEVICE_STATUS") == "1"
        self.defer_inputs = os.getenv("PCC_WALL_PCG_DEFER_INPUTS") == "1"
        self._launch_capacities = {}
        self.factor_contraction = os.getenv("PCC_WALL_PCG_FACTOR_PRODUCT") == "1"
        mode=os.getenv("PCC_WALL_PCG_DIRECTION","standard")
        if mode not in ("standard","action","inline"):
            raise ValueError(f"Unknown cooperative PCG direction {mode!r}")
        self.direction_mode=("standard","action","inline").index(mode)
        self._last_factor = self._last_product = None
        self.factor_mma = os.getenv("PCC_WALL_PCG_FACTOR_MMA") == "1"
        self.mma_calls = 0
        self.product_builds = self.product_calls = 0
        precision=os.getenv("PCC_WALL_PCG_PRECISION","fp64")
        if precision not in ("fp64","factor32","apply32"):
            raise ValueError(f"Unknown wall PCG preconditioner precision {precision!r}")
        self.factor_precision=("fp64","factor32","apply32").index(precision)
        self._full_factor = self._float_factor = None
        self.precision_calls = self.precision_builds = 0
        cap=int(os.getenv("PCC_WALL_PCG_FSAI","0"))
        self.sparse_inverse=None
        if cap:
            from .ib_normal_fsai import SparseInverse
            self.sparse_inverse=SparseInverse(cap)

    def solve(self, cp, matrix, inverse_lower, order, b, norm, inner_rtol, limit, *, initial_guess=None, defer_status=False, force_factor=False):
        from .ib_root_gpu_mega import grid_size

        n = b.shape[0]
        compact = self.compact_columns and 0 < n <= 65536 and matrix.shape == (n, n)

        def columns(csr):
            return csr.indices.astype(cp.uint16, copy=False) if compact else csr.indices

        def capacity(kernel, groups_per_sm):
            if not defer_status:
                return grid_size(cp, kernel, 256, reserve=16, minb=groups_per_sm)
            key = (cp.cuda.Device().id, kernel, groups_per_sm)
            if key not in self._launch_capacities:
                self._launch_capacities[key] = grid_size(cp, kernel, 256, reserve=16, minb=groups_per_sm)
            return self._launch_capacities[key]

        reference_norm = None if defer_status else float(norm.item())
        if reference_norm == 0.0:
            if initial_guess is not None:
                self.last_initial_ratio = float('inf')
            return cp.zeros_like(b), cp.zeros(1, cp.int64)
        initial = initial_guess is not None
        sparse=None
        sparse_kind=0
        sparse_args=()
        if self.sparse_inverse is not None and not force_factor:
            sparse=self.sparse_inverse.get(cp,matrix,inverse_lower,order)
            if sparse is not None:
                transposed=self.sparse_inverse.transpose
                sparse_args=(sparse.indptr,columns(sparse),sparse.data)
                sparse_kind=4 if sparse.dtype==cp.float32 else 1
                if transposed is not None:
                    sparse_kind=3 if sparse.dtype==cp.float32 else 2
                    sparse_args+=(transposed.indptr,columns(transposed),transposed.data,cp.empty_like(b))
        layout = None
        if self.morton_layout is not None and not force_factor and sparse is None:
            layout, matrix = self.morton_layout.prepare(cp, matrix, order)
            b = b[layout.perm]
            order = layout.identity
            if initial:
                initial_guess = initial_guess[layout.perm]
        # Shared tile variants explicitly cache the two triangular contractions.
        contracted = self.factor_contraction and not force_factor and sparse is None and not self.residency.startswith("shared")
        if contracted:
            if self._last_factor is not inverse_lower:
                self._last_product = cp.ascontiguousarray(cp.matmul(inverse_lower.swapaxes(1,2), inverse_lower))
                self._last_factor = inverse_lower
                self.product_builds += 1
            inverse_lower = self._last_product
            self.product_calls += 1
        direction=0 if force_factor else self.direction_mode
        precision=0 if force_factor or sparse is not None else self.factor_precision
        if precision:
            if self._full_factor is not inverse_lower:
                self._float_factor=cp.ascontiguousarray(inverse_lower,dtype=cp.float32)
                self._full_factor=inverse_lower
                self.precision_builds+=1
            inverse_lower=self._float_factor
            self.precision_calls+=1
        kernel = _kernel(cp.cuda.Device().id, initial=initial, device_status=defer_status, contracted=contracted,direction=direction,
                         factor_precision=precision,sparse_inverse=sparse_kind,
                         sparse_cache_kib=self.sparse_cache_kib if sparse_kind in (1,4) else 0, compact_columns=compact)
        groups = (n + 31) // 32
        grid = min(
            groups, capacity(kernel, self.groups_per_sm)
        )
        joint = False
        if self.residency != "off" and sparse is None:
            tiles = {"shared2": 2, "shared2csr": 2, "shared4": 4}.get(self.residency, 0)
            joint_requested = self.residency in ("joint","joint-csr","joint-strided")
            taps = {"csr1": 1, "csr2": 2, "joint-csr": 1}.get(self.residency, 0)
            mma = self.factor_mma and contracted and not tiles and precision!=2 and int(cp.cuda.Device().compute_capability) >= 80
            cached = _kernel(cp.cuda.Device().id, resident=not tiles, cached_csr=taps, shared_groups=tiles,
                             shared_csr=self.residency == "shared2csr", limit_regs=joint_requested or self.residency == "regcap",
                             joint=joint_requested, initial=initial, device_status=defer_status, contracted=contracted,
                             direction=direction, factor_mma=mma, factor_precision=precision, compact_columns=compact)
            available = capacity(cached, 8)
            if groups <= available * max(tiles, 1):
                kernel, grid = cached, min(groups, available)
                joint = joint_requested
                self.resident_calls += 1
                self.mma_calls += int(mma)
            elif self.residency == "joint-strided" and not contracted:
                # Morton groups assigned to one CTA have disjoint residual entries.
                # The same CTA can update and precondition several groups before
                # the recurrence consumes the globally reduced inner product.
                for slots in (2, 4, 0):
                    candidate = _kernel(cp.cuda.Device().id, shared_groups=slots, joint=True,
                                        initial=initial, device_status=defer_status, direction=direction, factor_precision=precision, compact_columns=compact)
                    blocks = capacity(candidate, 8 if slots else self.groups_per_sm)
                    if slots and groups>slots*blocks:
                        continue
                    kernel,grid,joint=candidate,min(groups,blocks),True
                    self.strided_joint_calls+=1
                    break
        x, r, z, p, ap = [cp.empty_like(b) for _ in range(5)]
        a, beta = [cp.empty(groups, cp.float64) for _ in range(2)]
        status = cp.empty(1, cp.int32)
        ratio = cp.empty(1, cp.float64) if initial else None
        self.compact_column_calls += int(compact)
        kernel(
            (grid,),
            (256,),
            (
                np.int32(n),
                matrix.indptr,
                columns(matrix),
                matrix.data,
                order,
                cp.ascontiguousarray(inverse_lower),
                b,
                *((norm, np.float64(inner_rtol)) if defer_status else (np.float64((reference_norm * inner_rtol) ** 2),)),
                np.int32(limit),
                x,
                r,
                z,
                p,
                ap,
                a,
                beta,
                status,
                *sparse_args,
                *((cp.empty(groups, cp.float64),) if direction else ()),
                *((cp.empty_like(b),) if direction==2 else ()),
                *((cp.empty(grid, cp.uint8),) if joint else ()),
                *((cp.ascontiguousarray(initial_guess),) if initial else ()),
                *((np.float64(reference_norm),) if initial and not defer_status else ()),
                *((ratio,) if initial else ()),
            ),
        )
        if layout is not None:
            x = x[layout.inverse]
        if defer_status:
            # The caller checks the recurrence and the independently recomputed
            # original residual together, before it can publish any wall update.
            return x, status, ratio
        it = int(status.item())
        if initial:
            self.last_initial_ratio = float(ratio.item())
        if it == -1:
            raise RuntimeError("Root exact PCG lost a positive finite search curvature")
        if it < 0 or (it == 0 and not initial):
            raise RuntimeError(f"Root exact PCG exceeded{limit}iterations; no fallback")
        return x, cp.asarray([it], dtype=cp.int64)
