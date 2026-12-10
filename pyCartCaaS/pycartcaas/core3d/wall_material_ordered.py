"""Deterministic local FP64 transposes for the surface-force return protocol."""
from functools import lru_cache
import numpy as np

from .wall_material_return import MaterialReturn, RemoteMaterialReturn, _SOURCE as _HASH_SOURCE

_SOURCE = r"""
template<bool fill>
__device__ void visit(int n,int w,
        const long long* ix,const long long* iy,const long long* iz,
        const double* wx,const double* wy,const double* wz,
        int x0,int y0,int z0,int nx,int ny,int nz,unsigned mask,
        const U* keys,const int* indices,int* tail,int* cols,double* coeff,int* bad) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x,row=thread/32,lane=thread&31;
    if(row>=n) return;
    for(int t=lane;t<w*w*w;t+=32) {
        int a=row*w+t/(w*w),b=row*w+t/w%w,c=row*w+t%w;
        int x=(int)ix[c]-x0,y=(int)iy[b]-y0,z=(int)iz[a]-z0;
        if((unsigned)x>=(unsigned)nx || (unsigned)y>=(unsigned)ny || (unsigned)z>=(unsigned)nz) continue;
        double wt=(wz[a]*wy[b])*wx[c];
        if(!(wt>0.)) continue;
        U key=((U)z*ny+y)*nx+x;
        unsigned j=slot(key,mask);
        while(keys[j]!=key && keys[j]!=~0ULL) j=(j+1)&mask;
        if(keys[j]!=key) { atomicExch(bad,1); continue; }
        int cell=indices[j];
        if(fill) {
            int pos=atomicAdd(tail+cell,1);
            cols[pos]=row;coeff[pos]=wt;
        } else atomicAdd(tail+cell+1,1);
    }
}
#define ARGS n,w,ix,iy,iz,wx,wy,wz,x0,y0,z0,nx,ny,nz,mask,keys,indices,tail,cols,coeff,bad
#define DECL int n,int w,const long long* ix,const long long* iy,const long long* iz, \
    const double* wx,const double* wy,const double* wz,int x0,int y0,int z0,int nx,int ny,int nz, \
    unsigned mask,const U* keys,const int* indices,int* tail,int* cols,double* coeff,int* bad
extern "C" __global__ void count(DECL) { visit<false>(ARGS); }
extern "C" __global__ void insert(DECL) { visit<true>(ARGS); }
extern "C" __global__ void order_rows(int n,const int* starts,int* cols,double* wt) {
    int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=n) return;
    int first=starts[cell],last=starts[cell+1];
    for(int j=first+1;j<last;++j) {
        int col=cols[j];double v=wt[j];int k=j;
        while(k>first && cols[k-1]>col){cols[k]=cols[k-1];wt[k]=wt[k-1];--k;}
        cols[k]=col;wt[k]=v;
    }
}
extern "C" __global__ void apply_rows(int n,
    const int* normal_ptr,const int* normal_col,const double* normal_w,
    const int* stress_ptr,const int* stress_col,const double* stress_w,
    const double* normals,const double* lambda,const double* shear,
    double vol,double* result) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double sn[3]={0.,0.,0.},ss[3]={0.,0.,0.};
    for(int j=normal_ptr[i];j<normal_ptr[i+1];++j) {
        int m=normal_col[j];double w=normal_w[j],l=lambda[m];
        #pragma unroll
        for(int k=0;k<3;++k) sn[k]+=w*(l*normals[3LL*m+k]);
    }
    for(int j=stress_ptr[i];j<stress_ptr[i+1];++j) {
        int m=stress_col[j];double w=stress_w[j];
        #pragma unroll
        for(int k=0;k<3;++k) ss[k]+=w*shear[3LL*m+k];
    }
    #pragma unroll
    for(int k=0;k<3;++k) result[3LL*i+k]=ss[k]/vol+sn[k];
}
"""


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module=cp.RawModule(code=_HASH_SOURCE+_SOURCE,options=("--fmad=false",))
    return tuple(module.get_function(f) for f in ("count","insert","order_rows","apply_rows"))


class _OrderedVolume:
    """Build sparse transposes on the pose stream, retaining original material order."""
    def __init__(self,wall,route,volume,cache):
        super().__init__(wall,route,volume,cache)
        cp=wall.cp
        traces=self.volume[1:]
        self.start=cp.zeros((2,self.rows+1),cp.int32)
        self.csr=[]
        self.directions=np.uint64(traces[0].normals.data.ptr if traces[0].count else 0)
        if self.rows==0 and not any(t.count for t in traces):
            return
        count,insert,sort,_=_kernels(self.device.index)
        for i,t in enumerate(traces):
            if t.count:
                if t.count*t.width**3>=2**31:
                    raise ValueError("Local transpose exceeds the 32-bit entry range")
                metadata=(np.int32(t.count),np.int32(t.width),*t.axes,*t.bounds,self.mask,self.keys,self.indices)
                count(((t.count+7)//8,), (256,), (*metadata,self.start[i],np.uint64(0),np.uint64(0),self.invalid))
        cp.cumsum(self.start,axis=1,dtype=cp.int32,out=self.start)
        lengths=self.start[:,-1].get()
        cursor=self.start[:,:-1].copy()
        for i,(length,t) in enumerate(zip(lengths,traces,strict=True)):
            cols=cp.empty(int(length),dtype=cp.int32);wt=cp.empty(int(length),dtype=cp.float64)
            if t.count:
                metadata=(np.int32(t.count),np.int32(t.width),*t.axes,*t.bounds,self.mask,self.keys,self.indices)
                insert(((t.count+7)//8,), (256,), (*metadata,cursor[i],cols,wt,self.invalid))
                if self.rows:sort(((self.rows+255)//256,), (256,), (np.int32(self.rows),self.start[i],cols,wt))
            self.csr.extend((self.start[i],cols,wt))

    def _spread(self,fields,payload,bad):
        result=payload.new_empty((self.rows,3))
        if self.rows:
            normal,stress=fields
            apply=_kernels(self.device.index)[3]
            apply(((self.rows+255)//256,), (256,),
                  (np.int32(self.rows),*self.csr,self.directions,np.uint64(normal.data_ptr()),
                   np.uint64(stress.data_ptr()),np.float64(self.cell_volume),np.uint64(result.data_ptr())))
        bad |= self.invalid
        return result


class OrderedMaterialReturn(_OrderedVolume,MaterialReturn):
    pass


class OrderedRemoteMaterialReturn(_OrderedVolume,RemoteMaterialReturn):
    pass
