"""Write original DC pressure words, selected limits and predicted conservative data from an owned brick."""
from functools import lru_cache
import numpy as np
import torch
from .dc_certificate import reference_pressure_band

_SOURCE=r"""
using I=long long;
using Byte=unsigned char;
__device__ I owned_at(int col,int plane,int len,int pitch){
    return (I(col/pitch)*len+plane)*pitch+col%pitch;
}
__device__ double original_pressure(const double* q,I idx,I volume,double gm,bool unit){
    double r=q[idx],x=q[idx+volume],y=q[idx+2*volume],z=q[idx+3*volume],e=q[idx+4*volume];
    if(unit && r==1.)return gm*(e-.5*((x*x+y*y)+z*z));
    return gm*(e-.5*((x*(x/r)+y*(y/r))+z*(z/r)));
}
__device__ void put_u32(Byte*d,unsigned val){
    for(int k=0;k<4;k++)d[k]=Byte(val>>(8*k));
}
extern "C" __global__ void foreground_first(const double*q,Byte*native,Byte*wire,
    const int* slot,const I* columns,int n,int len,int pitch,int side,
    int covered,int early,double gm,double low_bound,double high_bound,int unit){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int g=i/8,groups=(n+7)/8,lane=threadIdx.x&7;
    int start=side>0?len-6:0;
    I volume=I(len)*n;
    double infinity=__longlong_as_double(0x7ff0000000000000LL);
    double low=infinity,high=-infinity;bool good=true;
    if(i<n){
        I idx=owned_at(i,start,len,pitch);
        for(int d=0;d<6;++d){
            double p=original_pressure(q,idx+I(d)*pitch,volume,gm,false);
            good &= isfinite(p);low=fmin(low,p);high=fmax(high,p);
        }
        if(!good){low=-infinity;high=infinity;}
    }
    unsigned mask=__ballot_sync(0xffffffffu,good && low>=low_bound && high<=high_bound);
    for(int shift=4;shift;shift>>=1){
        low=fmin(low,__shfl_xor_sync(0xffffffffu,low,shift));
        high=fmax(high,__shfl_xor_sync(0xffffffffu,high,shift));
    }
    if(!lane && i<n){
        float lo=__double2float_rd(low),hi=__double2float_ru(high);
        Byte bands=(mask>>(threadIdx.x&24))&255;
        reinterpret_cast<float*>(native)[g]=lo;reinterpret_cast<float*>(native)[groups+g]=hi;
        native[8*groups+g]=bands;
        if(wire){
            wire[g]=bands;int pos=slot[g];
            if(pos>=0){
                put_u32(wire+groups+4*pos,__float_as_uint(lo));
                put_u32(wire+groups+4*(covered+pos),__float_as_uint(hi));
            }
        }
    }
    if(i<early){
        int col=int(columns[i]);int base=side>0?len-2:0;
        int far=side>0?len-3:2;
        int bytes=groups+8*covered,aligned=(bytes+7)&~7;
        double* body=reinterpret_cast<double*>(wire+aligned);
        for(int d=0;d<2;++d){
            I at=owned_at(col,base+d,len,pitch);
            for(int var=0;var<5;++var)body[I(2*var+d)*early+i]=q[I(var)*volume+at];
        }
        body[I(10)*early+i]=original_pressure(q,owned_at(col,far,len,pitch),volume,gm,unit);
        if(!i)for(int j=bytes;j<aligned;++j)wire[j]=0;
    }
}
"""

@lru_cache(maxsize=16)
def _first(device):
    import cupy as cp
    return cp.RawKernel(_SOURCE,'foreground_first',options=('--std=c++11','--fmad=false'))


class DirectForeground:
    def __init__(self,gamma,ratio,unit_density):
        self.gm=gamma-1
        self.band=reference_pressure_band(gamma,ratio)
        self.unit_density=unit_density
        self.calls=0
    def prepare(self,field,axis,side,old=None):
        if axis not in (0,1,2) or side not in (-1,1):
            raise ValueError('Expected a Cartesian axis and an oriented face')
        if (field.ndim!=4 or field.shape[0]!=5 or not field.is_contiguous()
                or field.dtype!=torch.float64 or field.device.type!='cuda'):
            raise ValueError('Direct DC source requires an owned, contiguous five-component FP64 CUDA field')
        nz,ny,nx=field.shape[1:];length=(nx,ny,nz)[axis];pitch=(1,nx,nx*ny)[axis]
        if length<6 or min(nx,ny,nz)<1:
            raise ValueError('Direct DC summaries require six owned planes and at least one tangent column')
        width=nx*ny*nz//length;groups=(width+7)//8
        if width>2**31-128 or pitch>2**31-1 or length>2**31-1:
            raise ValueError('Direct DC face exceeds the native 32-bit summary dimensions')
        import cupy as cp
        ptr=lambda t:np.uint64(t.data_ptr())
        native=field.new_empty(9*groups,dtype=torch.uint8)
        covered=0 if old is None else old.groups.numel()
        early=0 if old is None else old.columns.numel()
        wire=None;slots=cols=np.uint64(0)
        if covered:
            if old.group_slot is None:
                old.group_slot=old.groups.new_full((groups,),-1,dtype=torch.int32)
                old.group_slot.index_copy_(0,old.groups,torch.arange(covered,device=field.device,dtype=torch.int32))
            slots=ptr(old.group_slot);cols=ptr(old.columns)
            n=groups+8*covered
            wire=native.new_empty((((n+7)&-8)+88*early) if early else n)
        with cp.cuda.Device(field.device.index),cp.cuda.ExternalStream(torch.cuda.current_stream(field.device).cuda_stream):
            _first(field.device.index)(((width+127)//128,),(128,),(
                ptr(field),ptr(native),ptr(wire) if wire is not None else np.uint64(0),slots,cols,
                *map(np.int32,(width,length,pitch,side,covered,early)),np.float64(self.gm),
                *map(np.float64,self.band),np.int32(self.unit_density)))
        self.calls+=1
        return native,wire
