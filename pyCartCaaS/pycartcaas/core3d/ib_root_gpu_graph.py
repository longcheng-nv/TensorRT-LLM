"""Opt-in large-NS CUDA Graph execution of the unchanged exact IB operator.

Persistent FP64 CSR and principal-block products execute eight PCG iterations
per graph replay. Converged columns are frozen on-device; host checks only
occur at batch boundaries. The original CuPy sparse operator verifies every
accepted solution. No regularization, modified equation or numerical fallback
is used. Geometry factors remain the original Morton principal blocks.
"""
from __future__ import annotations
import weakref
import threading
import numpy as np

try:
    from .nvtx import nvtx_range
except ImportError:              # loaded as a standalone file (CPU fake-CuPy tests): no NVTX ranges
    from contextlib import nullcontext as _nullcontext

    def nvtx_range(name):
        return _nullcontext()


_POSE_STREAMS=threading.local()

# ---------------------------------------------------------------------------
# Root projection launch-overhead work (2026-11-07), all opt-in through
# PCC_IB_ROOT_FAST (comma list; empty = the unchanged execution above):
#   block=<variant>  block-Jacobi kernels with more loads in flight per thread
#                    (same per-output FMA chain over j, same NVRTC options)
#   iters=1          capture one PCG iteration and launch it batch_size times
#   predict          launch the expected number of batches before the first
#                    convergence read (extra batches after convergence are
#                    exact no-ops: alpha = 0, p = +0, x never -0)
#   precapture       capture in the root prebuild (overlaps the fluid kernels)
#   async            solve_device_async: no host read until PendingSolve.read
#   prio             the root IB streams (pose assembly, prebuild, PCG) at the
#                    device's highest stream priority (ib_side_stream)
#   fuse             one PCG iteration in 6 fused kernels + the 3 column sums
#                    (step_fused; bitwise the buffers of step())
#   mega[=reserve]   one cooperative kernel per solve (ib_root_gpu_mega): block
#                    inverse preconditioner, deterministic in-kernel dots; same
#                    recurrence and checks, different rounding (not bitwise)
# ---------------------------------------------------------------------------
import os
import math

_ITERATION_HINT={}


def fast_options():
    out={}
    for token in os.environ.get('PCC_IB_ROOT_FAST','').split(','):
        token=token.strip()
        if token:
            key,_,value=token.partition('=')
            out[key]=value or '1'
    return out


_FAST_COLS=r'''
#define BS 256
#define CH __CH__
#define RPC __RPC__
extern "C" __global__ void __launch_bounds__(RPC) ib_block_cols(const double* __restrict__ mat,
    const double* __restrict__ input, double* __restrict__ output) {
  __shared__ double xs[BS*3];
  const int b = blockIdx.x, l = blockIdx.y*RPC + threadIdx.x;
  const double* m = mat + (size_t)b*BS*BS + l;
  const double* in = input + (size_t)b*BS*3;
  for (int k = threadIdx.x; k < BS*3; k += RPC) xs[k] = in[k];
  __syncthreads();
  double a0 = 0., a1 = 0., a2 = 0.;
#if __PIPE__
  double w[CH], wn[CH];
  #pragma unroll
  for (int u = 0; u < CH; ++u) w[u] = m[u*BS];
  #pragma unroll 1
  for (int j0 = 0; j0 < BS; j0 += CH) {
    if (j0 + CH < BS) {
      #pragma unroll
      for (int u = 0; u < CH; ++u) wn[u] = m[(j0 + CH + u)*BS];
    }
    #pragma unroll
    for (int u = 0; u < CH; ++u) {
      const double* x = xs + (j0 + u)*3;
      a0 += w[u]*x[0]; a1 += w[u]*x[1]; a2 += w[u]*x[2];
    }
    #pragma unroll
    for (int u = 0; u < CH; ++u) w[u] = wn[u];
  }
#else
  #pragma unroll 1
  for (int j0 = 0; j0 < BS; j0 += CH) {
    double w[CH];
    #pragma unroll
    for (int u = 0; u < CH; ++u) w[u] = m[(j0 + u)*BS];
    #pragma unroll
    for (int u = 0; u < CH; ++u) {
      const double* x = xs + (j0 + u)*3;
      a0 += w[u]*x[0]; a1 += w[u]*x[1]; a2 += w[u]*x[2];
    }
  }
#endif
  double* o = output + ((size_t)b*BS + l)*3;
  o[0] = a0; o[1] = a1; o[2] = a2;
}'''

_FAST_ROWS=r'''
#define BS 256
#define CH 16
extern "C" __global__ void __launch_bounds__(256) ib_block_rows(const double* __restrict__ mat,
    const double* __restrict__ input, double* __restrict__ output) {
  __shared__ double xs[BS*3];
  __shared__ double tile[CH][BS + 1];
  const int b = blockIdx.x, t = threadIdx.x;
  const double* m = mat + (size_t)b*BS*BS;
  const double* in = input + (size_t)b*BS*3;
  for (int k = t; k < BS*3; k += BS) xs[k] = in[k];
  double pre[CH];
  #pragma unroll
  for (int i = 0; i < CH; ++i) { const int k = t + i*BS; pre[i] = m[(k / CH)*BS + (k % CH)]; }
  double a0 = 0., a1 = 0., a2 = 0.;
  #pragma unroll 1
  for (int j0 = 0; j0 < BS; j0 += CH) {
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < CH; ++i) { const int k = t + i*BS; tile[k % CH][k / CH] = pre[i]; }
    __syncthreads();
    if (j0 + CH < BS) {
      #pragma unroll
      for (int i = 0; i < CH; ++i) { const int k = t + i*BS; pre[i] = m[(k / CH)*BS + j0 + CH + (k % CH)]; }
    }
    #pragma unroll
    for (int u = 0; u < CH; ++u) {
      const double w = tile[u][t];
      const double* x = xs + (j0 + u)*3;
      a0 += w*x[0]; a1 += w*x[1]; a2 += w*x[2];
    }
  }
  double* o = output + ((size_t)b*BS + t)*3;
  o[0] = a0; o[1] = a1; o[2] = a2;
}'''

_FAST_KERNELS={}

# ---------------------------------------------------------------------------
# PCC_IB_ROOT_FAST=...,fuse (2026-11-30): one PCG iteration in 6 custom kernels + the 3 unchanged CuPy/CUB
# column sums instead of 19 kernels + the sums. Every fused kernel evaluates the production expressions in
# production order (same per-row CSR FMA chain, same j = 0..255 block chains, products and selects written
# the same way, NVRTC options as production), so every buffer the iteration leaves behind is bitwise the one
# of GraphPCGExecution.step (except the scratch `selected` / `lower`, which stay in shared memory).
# ---------------------------------------------------------------------------
_FUSED_SOURCE=r"""
#define BS 256
#define CH __CH__
typedef __IDX_T__ idx_t;

// ib_graph csr_three_rhs on I^T, then cp.multiply(grid, invrho[:,None]).
extern "C" __global__ void ib_fused_it_invrho(const int rows,const int input_rows,const int* __restrict__ starts,
    const int* __restrict__ columns,const double* __restrict__ values,const double* __restrict__ input,
    const double* __restrict__ invrho,double* __restrict__ output) {
  const int row=blockDim.x*blockIdx.x+threadIdx.x;
  if(row>=rows)return;
  double a0=0.,a1=0.,a2=0.;
  for(int item=starts[row];item<starts[row+1];++item){
    const int col=columns[item];const double weight=values[item];
    a0+=weight*input[col];a1+=weight*input[col+input_rows];
    a2+=weight*input[col+2*input_rows];
  }
  const double scale=invrho[row];
  output[row]=a0*scale;output[row+rows]=a1*scale;output[row+2*rows]=a2*scale;
}

// csr_three_rhs on I (Ap), then the dot's cp.multiply(p, Ap).
extern "C" __global__ void ib_fused_i_pap(const int rows,const int input_rows,const int* __restrict__ starts,
    const int* __restrict__ columns,const double* __restrict__ values,const double* __restrict__ input,
    const double* __restrict__ p,double* __restrict__ output,double* __restrict__ product) {
  const int row=blockDim.x*blockIdx.x+threadIdx.x;
  if(row>=rows)return;
  double a0=0.,a1=0.,a2=0.;
  for(int item=starts[row];item<starts[row+1];++item){
    const int col=columns[item];const double weight=values[item];
    a0+=weight*input[col];a1+=weight*input[col+input_rows];
    a2+=weight*input[col+2*input_rows];
  }
  output[row]=a0;output[row+rows]=a1;output[row+2*rows]=a2;
  product[row]=p[row]*a0;product[row+rows]=p[row+rows]*a1;product[row+2*rows]=p[row+2*rows]*a2;
}

// ib_graph_alpha (threads 0..2 keep its bookkeeping), ib_graph_advance, then the dot's cp.multiply(r, r).
extern "C" __global__ void ib_fused_advance(const int n,const double* __restrict__ denom,const double* __restrict__ rz,
    const int* __restrict__ active,long long* counts,int* invalid,double* alpha_out,const double* __restrict__ p,
    const double* __restrict__ Ap,double* __restrict__ x,double* __restrict__ r,double* __restrict__ product) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i<3){
    const double d=denom[i];const int a=active[i];
    int bad=invalid[i];double value=0.;
    counts[i]=counts[i]+(a?1:0);
    if(a){if(!(d>0.)||!isfinite(d)){bad=1;}else{value=rz[i]/d;}}
    invalid[i]=bad;alpha_out[i]=value;
  }
  if(i>=3*n)return;
  const int c=i/n;
  const double d=denom[c];const int a=active[c];
  double alpha=0.;
  if(a){if(!(d>0.)||!isfinite(d)){}else{alpha=rz[c]/d;}}
  const double x1=x[i]+p[i]*alpha;const double r1=r[i]-Ap[i]*alpha;
  x[i]=x1;r[i]=r1;product[i]=r1*r1;
}

// One production block chain (the ib_block_cols arithmetic): a += w_j * x_j, j = 0..BS-1.
__device__ __forceinline__ void block_chain(const double* __restrict__ m,const double* xs,
    double& a0,double& a1,double& a2) {
  a0=0.;a1=0.;a2=0.;
#if __PIPE__
  double w[CH],wn[CH];
  #pragma unroll
  for(int u=0;u<CH;++u)w[u]=m[u*BS];
  #pragma unroll 1
  for(int j0=0;j0<BS;j0+=CH){
    if(j0+CH<BS){
      #pragma unroll
      for(int u=0;u<CH;++u)wn[u]=m[(j0+CH+u)*BS];
    }
    #pragma unroll
    for(int u=0;u<CH;++u){
      const double* x=xs+(j0+u)*3;
      a0+=w[u]*x[0];a1+=w[u]*x[1];a2+=w[u]*x[2];
    }
    #pragma unroll
    for(int u=0;u<CH;++u)w[u]=wn[u];
  }
#else
  #pragma unroll 1
  for(int j0=0;j0<BS;j0+=CH){
    double w[CH];
    #pragma unroll
    for(int u=0;u<CH;++u)w[u]=m[(j0+u)*BS];
    #pragma unroll
    for(int u=0;u<CH;++u){
      const double* x=xs+(j0+u)*3;
      a0+=w[u]*x[0];a1+=w[u]*x[1];a2+=w[u]*x[2];
    }
  }
#endif
}

// ib_graph_active (block 0), precondition(): take + valid multiply, Linv (mirror), Linv^T, the inverse_order
// take (as the equivalent scatter through index: positions < count hold the Morton permutation), then the
// dot's cp.multiply(r, z).
extern "C" __global__ void __launch_bounds__(BS) ib_fused_precondition(const int count,
    const idx_t* __restrict__ index,const bool* __restrict__ valid,const double* __restrict__ r,
    const double* __restrict__ lower_t,const double* __restrict__ lower,double* __restrict__ unsorted,
    double* __restrict__ z,double* __restrict__ product,int* active,const double* __restrict__ norm2,
    const double* __restrict__ safe,const double tol) {
  __shared__ double xs[BS*3];
  __shared__ double ys[BS*3];
  const int b=blockIdx.x,t=threadIdx.x;
  if(b==0&&t<3)active[t]=active[t]&&(sqrt(norm2[t])/safe[t]>tol);
  for(int k=t;k<BS*3;k+=BS){
    const size_t pos=(size_t)b*BS+k/3;const int c=k%3;
    xs[k]=r[(size_t)index[pos]+(size_t)c*count]*(double)valid[pos];
  }
  __syncthreads();
  double a0,a1,a2;
  block_chain(lower_t+(size_t)b*BS*BS+t,xs,a0,a1,a2);
  ys[t*3]=a0;ys[t*3+1]=a1;ys[t*3+2]=a2;
  __syncthreads();
  block_chain(lower+(size_t)b*BS*BS+t,ys,a0,a1,a2);
  const size_t pos=(size_t)b*BS+t;
  unsorted[pos*3]=a0;unsorted[pos*3+1]=a1;unsorted[pos*3+2]=a2;
  if(pos<(size_t)count){
    const size_t i=(size_t)index[pos];
    z[i]=a0;z[i+count]=a1;z[i+2*(size_t)count]=a2;
    product[i]=r[i]*a0;product[i+count]=r[i+count]*a1;product[i+2*(size_t)count]=r[i+2*(size_t)count]*a2;
  }
}

// ib_graph_beta + ib_graph_direction; the last block to finish writes beta and rz (every block reads the old rz).
extern "C" __global__ void ib_fused_direction(const int n,const double* __restrict__ next_rz,double* rz,
    const int* __restrict__ active,double* beta_out,const double* __restrict__ z,double* __restrict__ p,
    unsigned int* counter) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i<3*n){
    const int c=i/n;const int a=active[c];
    const double beta=a?next_rz[c]/rz[c]:0.;
    p[i]=a?(z[i]+beta*p[i]):0.;
  }
  __shared__ bool last;
  __syncthreads();
  if(threadIdx.x==0){__threadfence();last=atomicAdd(counter,1u)==gridDim.x-1;}
  __syncthreads();
  if(last&&threadIdx.x<3){
    const int c=threadIdx.x;const int a=active[c];
    const double next=next_rz[c],old=rz[c];
    beta_out[c]=a?next/old:0.;rz[c]=a?next:old;
  }
  if(last&&threadIdx.x==0)*counter=0u;
}
"""

_FUSED_KERNELS={}


def _fused_kernels(cp,index_dtype,ch,pipe):
    """The `fuse` kernels for one device, index dtype and block chain variant (compiled once)."""
    index_type={np.dtype(np.int64):'long long',np.dtype(np.int32):'int'}.get(np.dtype(index_dtype))
    if index_type is None:
        raise ValueError(f'Unsupported block index dtype {index_dtype}')
    key=(cp.cuda.Device().id,index_type,int(ch),bool(pipe))
    if key not in _FUSED_KERNELS:
        source=(_FUSED_SOURCE.replace('__CH__',str(int(ch))).replace('__PIPE__','1' if pipe else '0')
                .replace('__IDX_T__',index_type))
        module=cp.RawModule(code=source,options=('--std=c++11',))
        _FUSED_KERNELS[key]={name:module.get_function(f'ib_fused_{name}')
                             for name in ('it_invrho','i_pap','advance','precondition','direction')}
    return _FUSED_KERNELS[key]



def _fast_block_runner(cp,spec,role):
    """Runner(mat, input, output) for one block product. spec: 'colsCH_rRPC[_pipe]' for both calls on the
    column layout (call 1 on the transposed mirror), or 'rows+colsCH_rRPC[_pipe]' (call 1 reads Linv rows
    through shared-memory tiles: no mirror). Each output keeps production's chain a += w_j * x_j, j = 0..255."""
    rows_first=spec.startswith('rows+')
    cols=spec[5:] if rows_first else spec
    if role==1 and rows_first:
        key=(cp.cuda.Device().id,'rows')
        if key not in _FAST_KERNELS:
            _FAST_KERNELS[key]=cp.RawKernel(_FAST_ROWS,'ib_block_rows',options=('--std=c++11',))
        kernel=_FAST_KERNELS[key]

        def run(mat,x,out):
            kernel((mat.shape[0],),(256,),(mat,x,out))
        run.mirror=False
        return run
    parts=cols.split('_')
    ch=int(parts[0][4:]);rpc=int(parts[1][1:]);pipe=len(parts)>2 and parts[2]=='pipe'
    if not (parts[0].startswith('cols') and ch in (8,16,32) and rpc in (64,128,256)):
        raise ValueError(f'Unknown fast block variant {spec}')
    key=(cp.cuda.Device().id,ch,rpc,pipe)
    if key not in _FAST_KERNELS:
        source=_FAST_COLS.replace('__CH__',str(ch)).replace('__RPC__',str(rpc)).replace('__PIPE__','1' if pipe else '0')
        _FAST_KERNELS[key]=cp.RawKernel(source,'ib_block_cols',options=('--std=c++11',))
    kernel=_FAST_KERNELS[key]

    def run(mat,x,out):
        kernel((mat.shape[0],256//rpc),(rpc,),(mat,x,out))
    run.mirror=True
    return run


def ib_side_stream(cp):
    """A new nonblocking stream for the root IB work (pose assembly, prebuild, PCG).

    With PCC_IB_ROOT_FAST=...,prio the stream gets the device's highest priority (CUDA maps the
    out-of-range request -1024 to it). Its small kernels are then dispatched as soon as thread blocks
    of a large fluid kernel on the compute stream retire, instead of after that kernel's last block
    has been dispatched (equal priorities), so host reads on these streams no longer wait for the
    queued fluid work. Order within every stream, cross-stream events and all values are unchanged.
    """
    if 'prio' in fast_options():
        return cp.cuda.Stream(non_blocking=True,priority=-1024)
    return cp.cuda.Stream(non_blocking=True)


def _pose_stream(cp,device_index):
    """Reuse the serial root solver's stream across moving surface poses.

    CuPy's default memory pool has per-stream free arenas. Creating a stream
    for every pose keeps accumulating cached block-factor buffers even after
    the pose itself has been evicted. Separate threads/devices retain separate
    streams; each graph continues to own its private capture-only pool.
    """
    streams=getattr(_POSE_STREAMS,'by_device',None)
    if streams is None:
        streams={}
        _POSE_STREAMS.by_device=streams
    key=(id(cp),int(device_index))
    if key not in streams:
        with cp.cuda.Device(int(device_index)):
            streams[key]=cp.cuda.Stream(non_blocking=True)
    return streams[key]


def _prio_pose_stream(cp,device_index):
    """_pose_stream for PCC_IB_ROOT_FAST=...,prio: the same per-thread, per-device reuse, with the stream at
    the highest priority (ib_side_stream)."""
    streams=getattr(_POSE_STREAMS,'prio_by_device',None)
    if streams is None:
        streams={}
        _POSE_STREAMS.prio_by_device=streams
    key=(id(cp),int(device_index))
    if key not in streams:
        with cp.cuda.Device(int(device_index)):
            streams[key]=ib_side_stream(cp)
    return streams[key]


class GraphPCGExecution:
    def __init__(self, owner, batch_size=8):
        self._owner_ref=weakref.ref(owner)
        for name in ('cp','strategy','ns_flag','device_index','count','active_count',
                     'I','IT','index','valid','inverse_order','inner_rtol','tolerance',
                     'max_iterations','block_storage_bytes','block_size'):
            setattr(self,name,getattr(owner,name))
        if batch_size!=8 or self.strategy!='spatial_block_pcg' or self.ns_flag!=1:
            raise ValueError('CUDA Graph PCG requires batch_size8 and the large NS strategy')
        self.inverse_lower=owner.inverse_lower
        self.batch_size=batch_size
        cp=self.cp
        self.inverse_lower=cp.ascontiguousarray(self.inverse_lower)
        owner.inverse_lower=self.inverse_lower
        self.coalesced_blocks=getattr(owner,'coalesced_blocks',False)
        self.block_mirror_bytes=getattr(owner,'block_mirror_bytes',0)
        if self.coalesced_blocks:
            # Explicit opt-in: contiguous transposed storage changes addresses,
            # not the FP64 j-ordered sums. The owner checked both block payloads
            # against max_block_bytes before any CPU or GPU block allocation.
            self.inverse_lower_T=cp.ascontiguousarray(self.inverse_lower.swapaxes(1,2))
            owner.inverse_lower_T=self.inverse_lower_T
        self.stream=(_prio_pose_stream if 'prio' in fast_options() else _pose_stream)(cp,self.device_index)
        # Capture-only temporaries must not return to the application's pool:
        # another cached pose could otherwise reuse graph-referenced memory.
        self.capture_pool=cp.cuda.MemoryPool()
        self.graph=None
        self.preconditioner_parity_relative=None
        self.buffer={name:cp.empty((self.count,3),dtype=cp.float64,order='F')
            for name in ['b','x','r','p','Ap','z','product']}
        self.scalars={name:cp.empty(3,dtype=cp.float64)
            for name in ['safe','norm2','rz','next_rz','denom','alpha','beta']}
        self.active=cp.empty(3,dtype=cp.int32)
        self.counts=cp.empty(3,dtype=cp.int64)
        self.invalid=cp.empty(3,dtype=cp.int32)
        self.invrho=cp.empty(self.active_count,dtype=cp.float64)
        self.grid=cp.empty((self.active_count,3),dtype=cp.float64,order='F')
        shape=(*self.index.shape,3)
        self.selected=cp.empty(shape,dtype=cp.float64)
        self.lower=cp.empty(shape,dtype=cp.float64)
        self.unsorted=cp.empty(shape,dtype=cp.float64)
        # Persistent FP64 CSR products avoid capture-unsupported CuPy
        # cuSPARSE wrappers. Acceptance uses the original CuPy operator.
        if any(matrix.indices.dtype!=cp.int32 or matrix.indptr.dtype!=cp.int32
               for matrix in (self.I,self.IT)):
            raise ValueError('CUDA Graph CSR kernels require32-bit CSR indices')
        self.row_kernel=cp.RawKernel(r'''
        extern "C" __global__ void csr_three_rhs(const int rows,const int input_rows,
            const int* starts,const int* columns,const double* values,
            const double* input,double* output) {
            const int row=blockDim.x*blockIdx.x+threadIdx.x;
            if(row>=rows)return;
            double a0=0.,a1=0.,a2=0.;
            for(int item=starts[row];item<starts[row+1];++item){
                const int col=columns[item];const double weight=values[item];
                a0+=weight*input[col];a1+=weight*input[col+input_rows];
                a2+=weight*input[col+2*input_rows];
            }
            output[row]=a0;output[row+rows]=a1;output[row+2*rows]=a2;
        }''','csr_three_rhs',options=('--std=c++11',))
        self.block_kernel=cp.RawKernel(r'''
        extern "C" __global__ void block_three_rhs(const int total_rows,const int bs,
            const int transpose,const double* inverse_lower,const double* input,
            double* output) {
            const int row=blockDim.x*blockIdx.x+threadIdx.x;
            if(row>=total_rows)return;
            const int block=row/bs,local=row%bs;
            const double* matrix=inverse_lower+block*bs*bs;
            double a0=0.,a1=0.,a2=0.;
            for(int j=0;j<bs;++j){
                const double weight=matrix[transpose?j*bs+local:local*bs+j];
                const int source=(block*bs+j)*3;
                a0+=weight*input[source];a1+=weight*input[source+1];
                a2+=weight*input[source+2];
            }
            output[row*3]=a0;output[row*3+1]=a1;output[row*3+2]=a2;
        }''','block_three_rhs',options=('--std=c++11',))
        if self.coalesced_blocks:
            self.coalesced_block_kernel=cp.RawKernel(r'''
            extern "C" __global__ void block_three_rhs_coalesced(const int total_rows,const int bs,
                const double* inverse_lower,const double* input,double* output) {
                const int row=blockDim.x*blockIdx.x+threadIdx.x;
                if(row>=total_rows)return;
                const int block=row/bs,local=row%bs;
                const double* matrix=inverse_lower+block*bs*bs;
                double a0=0.,a1=0.,a2=0.;
                for(int j=0;j<bs;++j){
                    const double weight=matrix[j*bs+local];
                    const int source=(block*bs+j)*3;
                    a0+=weight*input[source];a1+=weight*input[source+1];
                    a2+=weight*input[source+2];
                }
                output[row*3]=a0;output[row*3+1]=a1;output[row*3+2]=a2;
            }''','block_three_rhs_coalesced',options=('--std=c++11',))
        self.alpha_kernel=cp.ElementwiseKernel(
            'float64 d,float64 rz,int32 a,int64 nc,int32 bad0',
            'float64 alpha,int64 count,int32 bad',
            'count=nc+(a?1:0);bad=bad0;alpha=0.;if(a){if(!(d>0.)||!isfinite(d)){bad=1;}else{alpha=rz/d;}}',
            'ib_graph_alpha')
        self.advance_kernel=cp.ElementwiseKernel(
            'float64 p,float64 Ap,float64 alpha,float64 x0,float64 r0',
            'float64 x,float64 r','x=x0+p*alpha;r=r0-Ap*alpha;','ib_graph_advance')
        self.active_kernel=cp.ElementwiseKernel(
            'float64 norm2,float64 safe,int32 old,float64 tol','int32 a',
            'a=old&&(sqrt(norm2)/safe>tol);','ib_graph_active')
        self.beta_kernel=cp.ElementwiseKernel(
            'float64 next,float64 old,int32 a','float64 beta,float64 rz',
            'beta=a?next/old:0.;rz=a?next:old;','ib_graph_beta')
        self.direction_kernel=cp.ElementwiseKernel(
            'float64 z,float64 p0,float64 beta,int32 active','float64 p',
            'p=active?(z+beta*p0):0.;','ib_graph_direction')
        self.fast=fast_options()
        self.graph_iterations=1 if self.fast.get('iters')=='1' else self.batch_size
        # The opt-in methods own a separate graph (graph_iterations steps): solve()/solve_device() keep
        # capturing and launching their own eight-step self.graph.
        self.fast_graph=None
        self.fast_block=None
        spec=self.fast.get('block')
        if spec and self.index.shape[1]==256 and (self.coalesced_blocks or spec.startswith('rows+')):
            self.fast_block=(_fast_block_runner(cp,spec,1),_fast_block_runner(cp,spec,2))
        # Opt-in `fuse`: the fused iteration (step_fused) needs the column-layout block variant with the
        # transposed mirror (the production layout of the fast block kernels); otherwise step() is kept.
        self._fused=None
        if 'fuse' in self.fast and self.fast_block is not None and self.fast_block[0].mirror:
            chain=spec[5:] if spec.startswith('rows+') else spec
            parts=chain.split('_')
            self._fused=_fused_kernels(cp,self.index.dtype,int(parts[0][4:]),len(parts)>2 and parts[2]=='pipe')
            self._fused_counter=cp.zeros(1,dtype=cp.uint32)
        self._iteration=self.step if self._fused is None else self.step_fused
        # Opt-in `mega` (ib_root_gpu_mega): one cooperative kernel per solve, block inverse preconditioner,
        # deterministic in-kernel dot products. Built here, i.e. on the constructor's stream (the root
        # prebuild's side stream), before the ready event below orders it before the solver stream.
        self._mega=None
        self.parity_tolerance=1e-12
        self.parity_message='Raw preconditioner differs from unchanged Linv.T@Linv operation'
        if 'mega' in self.fast:
            from .ib_root_gpu_mega import MegaPCG
            value=self.fast['mega']
            self._mega=MegaPCG(self,reserve=32 if value=='1' else int(value))
            self.parity_tolerance=1e-10
            self.parity_message='PCG megakernel block-inverse product differs from CuPy M @ b'
        if 'async' in self.fast:
            # cupyx caches has_canonical_format per matrix after one check kernel and a host read; the first
            # verification matmul of a pose otherwise does that read after the queued PCG batches (16 ms/step of
            # host waiting on B200). Checking here (constructor stream: the root prebuild's side stream) only
            # caches the flag; the matrices and every product are unchanged.
            owner.I.has_canonical_format
            owner.IT.has_canonical_format
        # The factor-layout copy above belongs to the constructor's current
        # stream. Establish its dependency before the nonblocking solve stream
        # reads any CSR/factor buffer, even for a nondefault caller stream.
        self.ready_event=cp.cuda.Event()
        self.ready_event.record(cp.cuda.get_current_stream())
        self.stream.wait_event(self.ready_event)

    def dot(self,a,b,out):
        self.cp.multiply(a,b,out=self.buffer['product'])
        self.cp.sum(self.buffer['product'],axis=0,out=out)

    def precondition(self):
        cp=self.cp
        cp.take(self.buffer['r'],self.index.ravel(),axis=0,out=self.selected.reshape(-1,3))
        cp.multiply(self.selected,self.valid,out=self.selected)
        total=self.index.size;bs=self.index.shape[1]
        if self.fast_block is not None:
            first,second=self.fast_block
            first(self.inverse_lower_T if first.mirror else self.inverse_lower,self.selected,self.lower)
            second(self.inverse_lower,self.lower,self.unsorted)
        elif self.coalesced_blocks:
            for matrix,value,out in [(self.inverse_lower_T,self.selected,self.lower),(self.inverse_lower,self.lower,self.unsorted)]:
                self.coalesced_block_kernel(((total+255)//256,),(256,),
                    (np.int32(total),np.int32(bs),matrix,value,out))
        else:
            for transpose,value,out in [(0,self.selected,self.lower),(1,self.lower,self.unsorted)]:
                self.block_kernel(((total+255)//256,),(256,),
                    (np.int32(total),np.int32(bs),np.int32(transpose),self.inverse_lower,value,out))
        cp.take(self.unsorted.reshape(-1,3),self.inverse_order,axis=0,out=self.buffer['z'])

    def step(self):
        cp=self.cp;b=self.buffer;s=self.scalars
        self.csr_product(self.IT,b['p'],self.grid)
        cp.multiply(self.grid,self.invrho[:,None],out=self.grid)
        self.csr_product(self.I,self.grid,b['Ap'])
        self.dot(b['p'],b['Ap'],s['denom'])
        self.alpha_kernel(s['denom'],s['rz'],self.active,self.counts,self.invalid,
            s['alpha'],self.counts,self.invalid)
        self.advance_kernel(b['p'],b['Ap'],s['alpha'],b['x'],b['r'],b['x'],b['r'])
        self.dot(b['r'],b['r'],s['norm2'])
        self.active_kernel(s['norm2'],s['safe'],self.active,self.inner_rtol,self.active)
        self.precondition();self.dot(b['r'],b['z'],s['next_rz'])
        self.beta_kernel(s['next_rz'],s['rz'],self.active,s['beta'],s['rz'])
        self.direction_kernel(b['z'],b['p'],s['beta'],self.active,b['p'])

    def step_fused(self):
        """step() with PCC_IB_ROOT_FAST=...,fuse: the same recurrence, expressions and CuPy/CUB column sums,
        in 6 fused kernels plus the 3 sums (see _FUSED_SOURCE); bitwise the buffers step() leaves behind."""
        cp=self.cp;b=self.buffer;s=self.scalars;k=self._fused
        n,m=self.count,self.active_count
        rows=((m+255)//256,);markers=((n+255)//256,);flat=((3*n+255)//256,);threads=(256,)
        k['it_invrho'](rows,threads,(np.int32(m),np.int32(n),self.IT.indptr,self.IT.indices,self.IT.data,
            b['p'],self.invrho,self.grid))
        k['i_pap'](markers,threads,(np.int32(n),np.int32(m),self.I.indptr,self.I.indices,self.I.data,
            self.grid,b['p'],b['Ap'],b['product']))
        cp.sum(b['product'],axis=0,out=s['denom'])
        k['advance'](flat,threads,(np.int32(n),s['denom'],s['rz'],self.active,self.counts,self.invalid,
            s['alpha'],b['p'],b['Ap'],b['x'],b['r'],b['product']))
        cp.sum(b['product'],axis=0,out=s['norm2'])
        k['precondition']((self.index.shape[0],),threads,(np.int32(n),self.index,self.valid,b['r'],
            self.inverse_lower_T,self.inverse_lower,self.unsorted,b['z'],b['product'],self.active,
            s['norm2'],s['safe'],np.float64(self.inner_rtol)))
        cp.sum(b['product'],axis=0,out=s['next_rz'])
        k['direction'](flat,threads,(np.int32(n),s['next_rz'],s['rz'],self.active,s['beta'],b['z'],b['p'],
            self._fused_counter))

    def csr_product(self,matrix,value,out):
        self.row_kernel(((matrix.shape[0]+255)//256,),(256,),
            (np.int32(matrix.shape[0]),np.int32(matrix.shape[1]),matrix.indptr,
             matrix.indices,matrix.data,value,out))

    def initialize(self,rhs,rho):
        cp=self.cp;b=self.buffer;s=self.scalars
        b['b'].set(np.asfortranarray(rhs));self.invrho.set(1/rho)
        b['x'].fill(0.);cp.copyto(b['r'],b['b'])
        self.dot(b['b'],b['b'],s['norm2']);cp.sqrt(s['norm2'],out=s['safe'])
        cp.greater(s['safe'],0,out=self.active)
        cp.maximum(s['safe'],np.finfo(float).tiny,out=s['safe'])
        self.counts.fill(0);self.invalid.fill(0)
        self.precondition();cp.copyto(b['p'],b['z']);self.dot(b['r'],b['z'],s['rz'])

    def _initialize_device(self,rhs,rho):
        """initialize() for CuPy inputs (already ordered before this stream): identical values,
        the RHS copied and 1/rho an IEEE division exactly as NumPy's."""
        cp=self.cp;b=self.buffer;s=self.scalars
        cp.copyto(b['b'],rhs);cp.divide(1.,rho,out=self.invrho)
        b['x'].fill(0.);cp.copyto(b['r'],b['b'])
        self.dot(b['b'],b['b'],s['norm2']);cp.sqrt(s['norm2'],out=s['safe'])
        cp.greater(s['safe'],0,out=self.active)
        cp.maximum(s['safe'],np.finfo(float).tiny,out=s['safe'])
        self.counts.fill(0);self.invalid.fill(0)
        self.precondition();cp.copyto(b['p'],b['z']);self.dot(b['r'],b['z'],s['rz'])

    def solve_device(self,rhs,rho):
        """solve() for CuPy inputs produced on the caller's current stream; returns a private
        C-ordered CuPy solution complete before return. Same graph, recurrence and acceptance."""
        cp=self.cp
        with cp.cuda.Device(self.device_index):
            produced=cp.cuda.Event();produced.record(cp.cuda.get_current_stream())
            self.stream.wait_event(produced)
        with cp.cuda.Device(self.device_index),self.stream:
            self._initialize_device(rhs,rho)
            if self.graph is None:
                reference_z=self._owner_ref()._precondition(self.buffer['r'])
                difference=cp.linalg.norm(reference_z-self.buffer['z'])
                denominator=cp.linalg.norm(reference_z)
                self.preconditioner_parity_relative=float(difference/cp.where(denominator>0,denominator,1.))
                if not np.isfinite(self.preconditioner_parity_relative) or self.preconditioner_parity_relative>1e-12:
                    raise RuntimeError('Raw preconditioner differs from unchanged Linv.T@Linv operation')
                with cp.cuda.using_allocator(self.capture_pool.malloc):
                    self.step();self.stream.synchronize()
                    self.stream.begin_capture()
                    try:
                        for _ in range(self.batch_size):self.step()
                        self.graph=self.stream.end_capture()
                    except Exception as error:
                        try:self.stream.end_capture()
                        except Exception:pass
                        raise RuntimeError('CUDA Graph capture failed; no fallback selected') from error
                self._initialize_device(rhs,rho)
            batches=0
            for first in range(0,self.max_iterations,self.batch_size):
                remaining=min(self.batch_size,self.max_iterations-first)
                if remaining==self.batch_size:self.graph.launch(stream=self.stream)
                else:
                    for _ in range(remaining):self.step()
                batches+=1
                if not bool(cp.any(self.active)):break
            else:
                raise RuntimeError('CUDA Graph PCG reached unchanged maximum iterations')
            original=self.buffer['b']-self._owner_ref()._operator(self.buffer['x'],self.invrho)
            columns=cp.sqrt(cp.sum(original*original,axis=0))/self.scalars['safe']
            if bool(cp.any(self.invalid)) or not bool(cp.all(cp.isfinite(columns)&(columns<=self.tolerance))):
                raise RuntimeError('CUDA Graph PCG failed original-operator/curvature verification; no fallback')
            denominator=cp.linalg.norm(self.buffer['b'])
            relative=float(cp.linalg.norm(original)/cp.where(denominator>0,denominator,1.))
            counts=cp.asnumpy(self.counts)
            info={'root_gpu_strategy':'spatial_block_pcg_cuda_graph',
                'root_gpu_dense_matrix_bytes':0,'root_gpu_dependency':'cupy '+cp.__version__,
                'root_gpu_block_factor_bytes':self.block_storage_bytes,'root_gpu_block_size':self.block_size,
                'root_gpu_coalesced_blocks':self.coalesced_blocks,'root_gpu_block_mirror_bytes':self.block_mirror_bytes,
                'root_gpu_parallel_iterations':int(counts.max()),'root_gpu_column_residuals':cp.asnumpy(columns).tolist(),
                'root_gpu_original_operator_residual':relative,'root_gpu_internal_rtol':self.inner_rtol,
                'root_gpu_preconditioner_parity_relative':self.preconditioner_parity_relative,
                'root_gpu_graph_batch_size':self.batch_size,'root_gpu_graph_batches':batches}
            info.update(root_gpu_execution='cuda_graph_raw_fp64',root_gpu_graph_batch_size=self.batch_size,
                root_gpu_column_iterations=counts.tolist(),
                root_gpu_residual_oracle='original CuPy I diag(1/rho) I.T',
                root_gpu_cupy_pool_used_bytes=cp.get_default_memory_pool().used_bytes(),
                root_gpu_cupy_pool_total_bytes=cp.get_default_memory_pool().total_bytes(),
                root_gpu_graph_capture_pool_bytes=self.capture_pool.total_bytes(),
                root_gpu_cupy_pool_scope='Root process CuPy default pool; not included in Torch allocator statistics')
            # Private copy: the F-ordered buffer is reused by the next solve.
            solution=cp.ascontiguousarray(self.buffer['x']);self.stream.synchronize()
            return solution,relative,int(counts.sum()),info

    def solve(self,rhs,rho):
        cp=self.cp
        with cp.cuda.Device(self.device_index),self.stream:
            self.initialize(rhs,rho)
            if self.graph is None:
                reference_z=self._owner_ref()._precondition(self.buffer['r'])
                difference=cp.linalg.norm(reference_z-self.buffer['z'])
                denominator=cp.linalg.norm(reference_z)
                self.preconditioner_parity_relative=float(difference/cp.where(denominator>0,denominator,1.))
                if not np.isfinite(self.preconditioner_parity_relative) or self.preconditioner_parity_relative>1e-12:
                    raise RuntimeError('Raw preconditioner differs from unchanged Linv.T@Linv operation')
                # Compile kernels/initialize libraries outside capture, then
                # capture fixed buffers and reset to the identical predictor.
                with cp.cuda.using_allocator(self.capture_pool.malloc):
                    self.step();self.stream.synchronize()
                    self.stream.begin_capture()
                    try:
                        for _ in range(self.batch_size):self.step()
                        self.graph=self.stream.end_capture()
                    except Exception as error:
                        try:self.stream.end_capture()
                        except Exception:pass
                        raise RuntimeError('CUDA Graph capture failed; no fallback selected') from error
                self.initialize(rhs,rho)
            batches=0
            for first in range(0,self.max_iterations,self.batch_size):
                remaining=min(self.batch_size,self.max_iterations-first)
                if remaining==self.batch_size:self.graph.launch(stream=self.stream)
                else:
                    for _ in range(remaining):self.step()
                batches+=1
                if not bool(cp.any(self.active)):break
            else:
                raise RuntimeError('CUDA Graph PCG reached unchanged maximum iterations')
            original=self.buffer['b']-self._owner_ref()._operator(self.buffer['x'],self.invrho)
            columns=cp.sqrt(cp.sum(original*original,axis=0))/self.scalars['safe']
            if bool(cp.any(self.invalid)) or not bool(cp.all(cp.isfinite(columns)&(columns<=self.tolerance))):
                raise RuntimeError('CUDA Graph PCG failed original-operator/curvature verification; no fallback')
            denominator=cp.linalg.norm(self.buffer['b'])
            relative=float(cp.linalg.norm(original)/cp.where(denominator>0,denominator,1.))
            counts=cp.asnumpy(self.counts)
            info={'root_gpu_strategy':'spatial_block_pcg_cuda_graph',
                'root_gpu_dense_matrix_bytes':0,'root_gpu_dependency':'cupy '+cp.__version__,
                'root_gpu_block_factor_bytes':self.block_storage_bytes,'root_gpu_block_size':self.block_size,
                'root_gpu_coalesced_blocks':self.coalesced_blocks,'root_gpu_block_mirror_bytes':self.block_mirror_bytes,
                'root_gpu_parallel_iterations':int(counts.max()),'root_gpu_column_residuals':cp.asnumpy(columns).tolist(),
                'root_gpu_original_operator_residual':relative,'root_gpu_internal_rtol':self.inner_rtol,
                'root_gpu_preconditioner_parity_relative':self.preconditioner_parity_relative,
                'root_gpu_graph_batch_size':self.batch_size,'root_gpu_graph_batches':batches}
            info.update(root_gpu_execution='cuda_graph_raw_fp64',root_gpu_graph_batch_size=self.batch_size,
                root_gpu_column_iterations=counts.tolist(),
                root_gpu_residual_oracle='original CuPy I diag(1/rho) I.T',
                root_gpu_cupy_pool_used_bytes=cp.get_default_memory_pool().used_bytes(),
                root_gpu_cupy_pool_total_bytes=cp.get_default_memory_pool().total_bytes(),
                root_gpu_graph_capture_pool_bytes=self.capture_pool.total_bytes(),
                root_gpu_cupy_pool_scope='Root process CuPy default pool; not included in Torch allocator statistics')
            return cp.asnumpy(self.buffer['x']),relative,int(counts.sum()),info


    # ------------------------------------------------------------------
    # 2026-11-07 opt-in execution (fast_options). The methods above are
    # unchanged; these reuse them in the same order with fewer host reads.
    # ------------------------------------------------------------------
    @property
    def fast_execution(self):
        return bool({'iters','predict','precapture','async'}&set(self.fast))

    def capture(self):
        """The solve's warm-up step and capture of graph_iterations steps, callable before the first solve
        (precapture: from the root prebuild while the fluid kernels still run). The next _initialize_device
        rewrites every buffer the warm-up step wrote before any use."""
        cp=self.cp
        if self.fast_graph is not None or self._mega is not None:
            return
        with cp.cuda.Device(self.device_index),self.stream:
            with cp.cuda.using_allocator(self.capture_pool.malloc):
                with nvtx_range("ib:pcg_warmup"):
                    self._iteration();self.stream.synchronize()
                self.stream.begin_capture()
                try:
                    for _ in range(self.graph_iterations):self._iteration()
                    self.fast_graph=self.stream.end_capture()
                except Exception as error:
                    try:self.stream.end_capture()
                    except Exception:pass
                    raise RuntimeError('CUDA Graph capture failed; no fallback selected') from error

    def _launch_batch(self):
        for _ in range(self.batch_size//self.graph_iterations):
            self.fast_graph.launch(stream=self.stream)

    def _predicted_batches(self):
        """Full batches launched before the first convergence read: the previous solve's iteration count on
        this device plus three iterations of margin (predict); otherwise one, the original first read."""
        if self.max_iterations<self.batch_size:
            return 0
        hint=_ITERATION_HINT.get(self.device_index)
        if 'predict' not in self.fast or hint is None:
            return 1
        return max(1,min(self.max_iterations//self.batch_size,-(-(hint+3)//self.batch_size)))

    def _continue_batches(self,launched):
        """The original batch loop from batch `launched` on, with its host read after every batch."""
        cp=self.cp
        for first in range(launched*self.batch_size,self.max_iterations,self.batch_size):
            remaining=min(self.batch_size,self.max_iterations-first)
            with nvtx_range("ib:pcg_continue"):
                if remaining==self.batch_size:self._launch_batch()
                else:
                    for _ in range(remaining):self._iteration()
                if not bool(cp.any(self.active)):
                    return
        raise RuntimeError('CUDA Graph PCG reached unchanged maximum iterations')

    def _parity_device(self):
        cp=self.cp
        reference_z=self._owner_ref()._precondition(self.buffer['r'])
        difference=cp.linalg.norm(reference_z-self.buffer['z'])
        denominator=cp.linalg.norm(reference_z)
        return difference/cp.where(denominator>0,denominator,1.)

    def _verification_device(self):
        cp=self.cp
        original=self.buffer['b']-self._owner_ref()._operator(self.buffer['x'],self.invrho)
        columns=cp.sqrt(cp.sum(original*original,axis=0))/self.scalars['safe']
        denominator=cp.linalg.norm(self.buffer['b'])
        relative=cp.linalg.norm(original)/cp.where(denominator>0,denominator,1.)
        return columns,relative

    def _info(self,counts,columns,relative):
        """solve_device's info dict; graph batches = the original loop's count (the batch holding the last
        active iteration), whatever number of no-op batches the predicted launch added."""
        cp=self.cp
        counts=np.asarray(counts,dtype=np.int64)
        _ITERATION_HINT[self.device_index]=int(counts.max())
        batches=max(1,-(-int(counts.max())//self.batch_size))
        info={'root_gpu_strategy':'spatial_block_pcg_cuda_graph',
            'root_gpu_dense_matrix_bytes':0,'root_gpu_dependency':'cupy '+cp.__version__,
            'root_gpu_block_factor_bytes':self.block_storage_bytes,'root_gpu_block_size':self.block_size,
            'root_gpu_coalesced_blocks':self.coalesced_blocks,'root_gpu_block_mirror_bytes':self.block_mirror_bytes,
            'root_gpu_parallel_iterations':int(counts.max()),'root_gpu_column_residuals':list(columns),
            'root_gpu_original_operator_residual':relative,'root_gpu_internal_rtol':self.inner_rtol,
            'root_gpu_preconditioner_parity_relative':self.preconditioner_parity_relative,
            'root_gpu_graph_batch_size':self.batch_size,'root_gpu_graph_batches':batches}
        info.update(root_gpu_execution='cuda_graph_raw_fp64',root_gpu_graph_batch_size=self.batch_size,
            root_gpu_column_iterations=counts.tolist(),
            root_gpu_residual_oracle='original CuPy I diag(1/rho) I.T',
            root_gpu_cupy_pool_used_bytes=cp.get_default_memory_pool().used_bytes(),
            root_gpu_cupy_pool_total_bytes=cp.get_default_memory_pool().total_bytes(),
            root_gpu_graph_capture_pool_bytes=self.capture_pool.total_bytes(),
            root_gpu_cupy_pool_scope='Root process CuPy default pool; not included in Torch allocator statistics')
        return info

    def solve_device_fast(self,rhs,rho):
        """solve_device with the opt-in execution (one-iteration graph, predicted batches, precapture):
        same recurrence, kernels, checks, exceptions and returned values."""
        cp=self.cp
        with cp.cuda.Device(self.device_index):
            produced=cp.cuda.Event();produced.record(cp.cuda.get_current_stream())
            self.stream.wait_event(produced)
        with cp.cuda.Device(self.device_index),self.stream:
            if self._mega is not None:
                # One cooperative kernel; the parity check reads z = M r of the final r.
                self._mega.solve(rhs,rho)
                launched=-(-self.max_iterations//self.batch_size)
                if self.preconditioner_parity_relative is None:
                    self.preconditioner_parity_relative=float(self._mega.parity_device())
                    if not np.isfinite(self.preconditioner_parity_relative) or self.preconditioner_parity_relative>self.parity_tolerance:
                        raise RuntimeError(self.parity_message)
                if bool(cp.any(self.active)):
                    self._continue_batches(launched)
            else:
                self._initialize_device(rhs,rho)
                if self.preconditioner_parity_relative is None:
                    self.preconditioner_parity_relative=float(self._parity_device())
                    if not np.isfinite(self.preconditioner_parity_relative) or self.preconditioner_parity_relative>1e-12:
                        raise RuntimeError('Raw preconditioner differs from unchanged Linv.T@Linv operation')
                if self.fast_graph is None:
                    self.capture();self._initialize_device(rhs,rho)
                launched=self._predicted_batches()
                for _ in range(launched):self._launch_batch()
                if launched==0 or bool(cp.any(self.active)):
                    self._continue_batches(launched)
            columns,relative=self._verification_device()
            if bool(cp.any(self.invalid)) or not bool(cp.all(cp.isfinite(columns)&(columns<=self.tolerance))):
                raise RuntimeError('CUDA Graph PCG failed original-operator/curvature verification; no fallback')
            relative=float(relative)
            counts=cp.asnumpy(self.counts)
            info=self._info(counts,cp.asnumpy(columns).tolist(),relative)
            # Private copy: the F-ordered buffer is reused by the next solve.
            solution=cp.ascontiguousarray(self.buffer['x']);self.stream.synchronize()
            return solution,relative,int(counts.sum()),info

    def solve_device_async(self,rhs,rho,rhs_ok,rho_ok):
        """Enqueue solve_device without any host read and return a PendingSolve. rhs_ok / rho_ok are the
        caller's device input checks; the first solve's preconditioner parity value, the predicted batches,
        the original-operator verification and the private solution copy are all stream ordered."""
        cp=self.cp
        with cp.cuda.Device(self.device_index):
            caller=cp.cuda.get_current_stream()
            produced=cp.cuda.Event();produced.record(caller)
            self.stream.wait_event(produced)
        with cp.cuda.Device(self.device_index),self.stream:
            if self._mega is not None:
                with nvtx_range("ib:pcg_mega"):
                    self._mega.solve(rhs,rho)
                    parity=self._mega.parity_device() if self.preconditioner_parity_relative is None else None
                # Every iteration up to the maximum has run (or the solve stopped): a still active column
                # makes PendingSolve.resume raise the original maximum-iteration error.
                with nvtx_range("ib:pcg_outcome"):
                    return self._enqueue_outcome(caller,rhs_ok,rho_ok,parity,-(-self.max_iterations//self.batch_size))
            with nvtx_range("ib:pcg_init"):
                self._initialize_device(rhs,rho)
                parity=self._parity_device() if self.preconditioner_parity_relative is None else None
                if self.fast_graph is None:
                    self.capture();self._initialize_device(rhs,rho)
            launched=self._predicted_batches()
            with nvtx_range(f"ib:pcg_batches x{launched}"):
                for _ in range(launched):self._launch_batch()
            with nvtx_range("ib:pcg_outcome"):
                return self._enqueue_outcome(caller,rhs_ok,rho_ok,parity,launched)

    def _enqueue_outcome(self,caller,rhs_ok,rho_ok,parity,launched):
        """(on the solver stream) verification + packed device flags, then the caller-stream hand-off."""
        cp=self.cp
        columns,relative=self._verification_device()
        head=cp.stack([cp.any(self.active),rhs_ok,rho_ok,cp.any(self.invalid),
                       cp.all(cp.isfinite(columns)&(columns<=self.tolerance))]).astype(cp.float64)
        parity_value=parity.reshape(1) if parity is not None else cp.zeros(1,dtype=cp.float64)
        flags=cp.concatenate([head,parity_value,relative.reshape(1),self.counts.astype(cp.float64),columns])
        done=cp.cuda.Event();done.record(self.stream)
        caller.wait_event(done)
        with caller:
            # Private C-ordered copy on the caller's stream: the F-ordered buffer is reused by the next solve,
            # whose solver-stream work waits for an event recorded on the caller's stream after this copy.
            solution=cp.ascontiguousarray(self.buffer['x'])
        return PendingSolve(self,solution,flags,parity is not None,launched,caller,rhs_ok,rho_ok)


class PendingSolve:
    """A solve enqueued by GraphPCGExecution.solve_device_async. ``solution`` and ``flags`` (float64:
    any active, rhs ok, rho ok, any invalid, columns ok, parity, relative residual, counts x3, column
    residuals x3) are valid in the caller's stream order. read() takes a host copy of ``flags``."""
    size=13

    def __init__(self,execution,solution,flags,parity_checked,launched,caller,rhs_ok,rho_ok):
        self.execution,self.solution,self.flags=execution,solution,flags
        self.parity_checked,self.launched,self.caller=parity_checked,launched,caller
        self.rhs_ok,self.rho_ok=rhs_ok,rho_ok
        self.result=None

    def read(self,values):
        """The original checks in their original order on the host copy: True when complete and verified
        (``result`` = solve_device's return tuple), False when the predicted batches had not converged
        (continue with resume()). Raises the original exceptions."""
        exe=self.execution
        values=np.asarray(values,dtype=np.float64)
        active,rhs_ok,rho_ok,invalid,columns_ok,parity,relative=(float(v) for v in values[:7])
        if not rhs_ok:
            raise ValueError(f"Expected finite RHS shape{(exe.count,3)}")
        if not rho_ok:
            raise ValueError("Expected positive finite active-cell density")
        if self.parity_checked:
            exe.preconditioner_parity_relative=parity
            if not np.isfinite(parity) or parity>getattr(exe,'parity_tolerance',1e-12):
                raise RuntimeError(getattr(exe,'parity_message','Raw preconditioner differs from unchanged Linv.T@Linv operation'))
        if active:
            return False
        if invalid or not columns_ok:
            raise RuntimeError('CUDA Graph PCG failed original-operator/curvature verification; no fallback')
        counts=values[7:10].astype(np.int64)
        info=exe._info(counts,values[10:13].tolist(),relative)
        self.result=(self.solution,relative,int(counts.sum()),info)
        return True

    def resume(self):
        """The rest of the original batch loop (a host read after every batch), then a new PendingSolve."""
        exe=self.execution;cp=exe.cp
        with cp.cuda.Device(exe.device_index),exe.stream:
            exe._continue_batches(self.launched)
            return exe._enqueue_outcome(self.caller,self.rhs_ok,self.rho_ok,None,self.launched)
