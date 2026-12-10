"""Verify every complete leading frame while collecting its length for tail handling."""
from functools import lru_cache

import cupy as cp
import numpy as np
import torch

from .halo_adaptive import _SRC
from .halo_cadence import read_index
from .halo_prefix_receive_batch import BatchedPrefixReceive, _RECEIVER

_PREFLIGHT=r"""
extern "C" __global__ void read_first_counts(const PrefixReceive* packets,const long long* old,
                                            int* coverage,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const PrefixReceive& p=packets[i];
    long long rx=reinterpret_cast<const long long*>(p.wire)[-2];
    *const_cast<long long*>(p.rx_count)=rx;
    *p.health=0;
    Word maximum=8*p.words, prior=old[i]<0?Word(-old[i]):Word(old[i]);
    #ifdef PCC_LAG3_RESERVATION
    Word cap=(prior==0 || prior==maximum)?0:min(maximum,(prior+((prior+63)>>6)+1024+15)&~15ull);
    #else
    Word cap=(prior==0 || prior==maximum)?0:min(maximum,(prior+((prior+15)>>4)+15)&~15ull);
    #endif
    bool legal=(rx==0 || rx==-static_cast<long long>(maximum) ||
                (rx>=static_cast<long long>(p.header) && rx<=static_cast<long long>(maximum)));
    Word length=rx<0 ? Word(0)-Word(rx):Word(rx);
    coverage[i]=legal?int(length<=cap):-1;
}
extern "C" __global__ void report_first(const PrefixReceive* packets,const int* coverage,
                                        long long* report,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const PrefixReceive& p=packets[i];int ready=coverage[i];
    report[3*i]=*p.tx_count;report[3*i+1]=*p.rx_count;
    report[3*i+2]=ready==1?(*p.health?1:-1):ready;
}
"""

@lru_cache(maxsize=16)
def _kernels(device):
    code='#define PCC_RAGGED_PREFLIGHT\n'+_RECEIVER+_SRC+_PREFLIGHT
    module=cp.RawModule(code=code,options=("--std=c++11",))
    return tuple(module.get_function(k) for k in ('read_first_counts','batch_receive_directory',
                            'batch_restore_groups','report_first','batch_receive_commit'))


@lru_cache(maxsize=16)
def _cadence_counts(device):
    code='#define PCC_LAG3_RESERVATION\n#define PCC_RAGGED_PREFLIGHT\n'+_RECEIVER+_SRC+_PREFLIGHT
    return cp.RawKernel(code,'read_first_counts',options=('--std=c++11',))


class PreflightPrefixReceive(BatchedPrefixReceive):
    def __init__(self,codecs,*,guarded=False):
        super().__init__(codecs,guarded=guarded)
        with cp.cuda.Device(self.device.index),self._stream():
            self.read_counts,self.directory,self.restore,self.report,self.publish=_kernels(self.device.index)
            self.coverage=cp.empty(len(self.codecs),cp.int32)
            policies=[c.cadence is not None for c in self.codecs]
            if any(policies)!=all(policies):raise ValueError('Preflight peers must share a reservation policy')
            self.lagged_counts=_cadence_counts(self.device.index) if any(policies) else None
            self.accepted_rx=cp.zeros((3,len(self.codecs)) if self.lagged_counts is not None else len(self.codecs),cp.int64)
            self.result=torch.empty((len(self.codecs),3),device=self.device,dtype=torch.int64)
        self.validated_first=self.overflow_checks=0
        self.fully_checked=False
        self.invalid_first=False

    def _prepare_selected(self,selection):
        self.directory((len(self.codecs),),(32,),(self.table,self.directory_ok,self.coverage,np.int32(selection)))
        self.restore((len(self.indices),),(128,),(self.table,self.indices,self.directory_ok))

    def first_counts(self):
        n=len(self.codecs);grid=((n+127)//128,)
        with cp.cuda.Device(self.device.index),self._stream():
            prior=self.accepted_rx if self.lagged_counts is None else self.accepted_rx[read_index(self.committed)]
            read=self.lagged_counts if self.lagged_counts is not None and self.committed>=3 else self.read_counts
            read(grid,(128,),(self.table,prior,self.coverage,np.int32(n)))
            self._prepare_selected(1)
            self.report(grid,(128,),(self.table,self.coverage,np.uint64(self.result.data_ptr()),np.int32(n)))
        rows=self.result.tolist()
        self.invalid_first=any(r[2]<0 for r in rows)
        self.fully_checked=all(r[2]!=0 for r in rows)
        self.validated_first+=sum(r[2]==1 for r in rows)
        return [v for tx,rx,_ in rows for v in (tx,rx)]

    def confirm_first(self):
        # A malformed complete frame is rejected after every valid-length tail
        # has been exchanged, including other peers' unidirectional sends.
        if self.invalid_first:
            raise ValueError("Invalid directory or residual group in a complete routed prefix")
        return self.fully_checked

    def prepare(self,sizes):
        self.overflow_checks+=1
        with cp.cuda.Device(self.device.index),self._stream():
            self._prepare_selected(0)
        self.prepared+=1

    def commit(self,sizes):
        with cp.cuda.Device(self.device.index),self._stream():
            slot=self.accepted_rx if self.lagged_counts is None else self.accepted_rx[self.committed%3]
            self.publish((len(self.indices),),(128,),(self.table,self.indices,np.int32(self.initialized),slot))
        self._finish_commit()
