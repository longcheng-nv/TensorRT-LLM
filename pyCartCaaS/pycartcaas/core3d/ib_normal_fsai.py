"""Factorized sparse approximate inverse for the moving wall-normal equation."""
from functools import lru_cache
import os

import numpy as np


_SOURCE=r"""
// One warp builds a row g with g A g^T = 1. The final column is the
// diagonal. Forward neighbours do not enter this triangular factor.
extern "C" __global__ void build(int n, const int* ptr, const int* col,
        const double* a, const double* diag, const int* reach_ptr, const int* reach_col,
        const double* priority, int* ids, double* weights) {
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int row=blockIdx.x*(blockDim.x/32)+warp;
    if(row>=n) return;
    __shared__ int selected[4][32], counts[4];
    int* J=selected[warp];
    if(!lane) {
        // On the rare rows with more than CAP-1 predecessors, retain the
        // strongest diagonal-scaled entries. The current row is always last.
        double scores[CAP];
        int m=0;
        for(int k=reach_ptr[row];k<reach_ptr[row+1];k++) {
            int j=reach_col[k];
            if(j>=row || priority[k]==0.) continue;
            double s=LEVEL==1 ? fabs(priority[k])/sqrt(diag[j]) : priority[k];
            if(m<CAP-1) {scores[m]=s;J[m++]=j;}
            else {
                int lowest=0;
                for(int h=1;h<m;h++) if(scores[h]<scores[lowest]) lowest=h;
                if(s>scores[lowest]) {scores[lowest]=s;J[lowest]=j;}
            }
        }
        J[m]=row;
        counts[warp]=m+1;
    }
    __syncwarp();
    const int m=counts[warp];
    double L[CAP];
    // Each lane owns one row of the principal matrix in registers. The
    // Cholesky product uses only its lower triangle.
    for(int j=0;j<CAP;j++) L[j]=0.;
    if(lane<m) {
        int i=J[lane], first=ptr[i], end=ptr[i+1];
        for(int j=0;j<=lane;j++) {
            int target=J[j],lo=first,hi=end;
            while(lo<hi) {
                int mid=lo+(hi-lo)/2;
                if(col[mid]<target) lo=mid+1; else hi=mid;
            }
            if(lo<end && col[lo]==target) L[j]=a[lo];
        }
    }
    for(int k=0;k<m;k++) {
        double column=lane<CAP ? L[k] : 0.;
        double pivot=sqrt(__shfl_sync(0xffffffffu,column,k));
        column=lane==k ? pivot : column/pivot;
        L[k]=column;
        for(int j=k+1;j<m;j++) {
            double entry=__shfl_sync(0xffffffffu,column,j);
            if(lane>=j) L[j]-=column*entry;
        }
    }
    double value=0.;
    for(int k=m-1;k>=0;k--) {
        double sum=lane>k && lane<m ? L[k]*value : 0.;
        for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d);
        sum=__shfl_sync(0xffffffffu,sum,0);
        if(lane==k) value=((k==m-1 ? 1. : 0.)-sum)/L[k];
    }
    if(lane<CAP) {
        ids[(long long)row*CAP+lane]=lane<m ? J[lane] : -1;
        weights[(long long)row*CAP+lane]=value;
    }
}
"""


@lru_cache(maxsize=16)
def _row_kernel(device,cap,level):
    import cupy as cp
    return cp.RawKernel(_SOURCE,"build",options=("--std=c++17",f"-DCAP={cap}",f"-DLEVEL={level}"))


def _drop_product(cp, sp, product, tolerance):
    # Replace each removed symmetric pair (i,j) by |a_ij| on both diagonals.
    # Its difference from the original is positive semidefinite on that pair.
    symmetric = ((product + product.T) * 0.5).tocsr()
    entries = symmetric.tocoo()
    magnitude = cp.abs(entries.data)
    diag = symmetric.diagonal()
    threshold = tolerance * cp.sqrt(diag[entries.row] * diag[entries.col])
    drop = (entries.row != entries.col) & (magnitude < threshold)
    add = cp.bincount(entries.row, weights=cp.where(drop, magnitude, 0.),
                      minlength=product.shape[0])
    retained = sp.csr_matrix((entries.data[~drop], (entries.row[~drop], entries.col[~drop])),
                             shape=product.shape)
    return (retained + sp.diags(add, format="csr")).tocsr()


class SparseInverse:
    def __init__(self,cap,*,level=None,storage=None,ordering=None,drop=None):
        if not 2<=cap<=32:
            raise ValueError("Wall FSAI row size must be between 2 and 32")
        self.cap=cap
        self.level=int(os.getenv("PCC_WALL_FSAI_LEVEL","1")) if level is None else level
        self.storage=os.getenv("PCC_WALL_FSAI_STORAGE","product") if storage is None else storage
        if self.level not in (1,2) or self.storage not in ("product","product32","factors","factors32"):
            raise ValueError("Expected wall FSAI levels 1 or 2 and product, product32, factors, or factors32 storage")
        self.drop = float(os.getenv("PCC_WALL_FSAI_DROP", "0")) if drop is None else drop
        if not 0. <= self.drop < 1.:
            raise ValueError("Wall FSAI drop tolerance must lie in [0, 1)")
        self.budget_bytes = int(os.getenv("PCC_WALL_FSAI_WORKSPACE_MIB", "256")) * 2**20
        if self.budget_bytes <= 0:
            raise ValueError("Wall FSAI workspace budget must be positive")
        self.ordering = ordering if ordering is not None else os.getenv("PCC_WALL_FSAI_ORDER", "material")
        if self.ordering not in ("material", "reverse-material", "morton", "reverse-morton"):
            raise ValueError("Unknown wall FSAI predecessor order")
        self.active_storage = None
        self.active_level = None
        self.anchor=self.matrix=self.transpose=None
        self.builds=self.uses=0

    def get(self, cp, current, anchor, order=None):
        if self.anchor is not anchor:
            # Release the previous anchor's factor before allocating its replacement.
            self.matrix = self.transpose = self.anchor = None
            self.active_storage = self.active_level = None
            try:
                self._build(cp, current, order)
            except cp.cuda.memory.OutOfMemoryError:
                # The normal equation can always use its original block factor.
                self.matrix = self.transpose = None
                self.active_storage = "original"
            self.anchor = anchor
            self.builds += 1
        self.uses += 1
        return self.matrix

    def _build(self,cp,current,order):
        import cupyx.scipy.sparse as sp
        # Sorting a copy preserves the density matrix's original summation
        # order in the PCG operator and in the final residual check.
        n=current.shape[0]
        perm=None
        if self.ordering=="material":
            a=current.copy()
        else:
            if "morton" in self.ordering:
                if order is None:
                    raise ValueError("Morton predecessor ordering needs the marker permutation")
                perm=order.ravel()[:n].astype(cp.int32,copy=False)
            else:
                perm=cp.arange(n,dtype=cp.int32)
            if self.ordering.startswith("reverse-"):
                perm=perm[::-1].copy()
            inverse=cp.empty(n,cp.int32)
            inverse[perm]=cp.arange(n,dtype=cp.int32)
            data=current.tocoo()
            a=sp.csr_matrix((data.data,(inverse[data.row],inverse[data.col])),shape=current.shape)
        a.sort_indices()
        diag=a.diagonal()
        reach=a
        self.active_level = self.level
        if self.level == 2:
            lengths = cp.diff(a.indptr).astype(cp.int64)
            # Each symmetric CSR row j can contribute degree(j)^2 products.
            if int(cp.dot(lengths, lengths).item()) * 12 > self.budget_bytes:
                self.active_level = 1
        if self.active_level == 2:
            row=cp.repeat(cp.arange(n,dtype=cp.int32),cp.diff(a.indptr))
            scaled=cp.abs(a.data)/cp.sqrt(diag[row]*diag[a.indices])
            correlation=sp.csr_matrix((scaled,a.indices,a.indptr),shape=a.shape)
            reach=correlation@correlation
        ids=cp.empty((n,self.cap),cp.int32)
        values=cp.empty((n,self.cap),cp.float64)
        _row_kernel(cp.cuda.Device().id,self.cap,self.active_level)(((n+3)//4,),(128,),
                (np.int32(n),a.indptr,a.indices,a.data,diag,reach.indptr,reach.indices,reach.data,ids,values))
        mask=ids>=0
        offsets=cp.empty(n+1,cp.int32)
        offsets[0]=0
        cp.cumsum(cp.sum(mask,axis=1,dtype=cp.int32),dtype=cp.int32,out=offsets[1:])
        columns=ids[mask]
        if perm is not None:
            # G's rows can stay permuted. Its columns address the physical
            # residual, so its transpose returns the result in material order.
            columns=perm[columns]
        g=sp.csr_matrix((values[mask],columns,offsets),shape=a.shape)
        self.active_storage = self.storage
        if self.storage in ("product", "product32") and 12 * n * self.cap**2 > self.budget_bytes:
            self.active_storage = "factors32" if self.storage == "product32" else "factors"
        if self.active_storage in ("product", "product32"):
            self.matrix=(g.T.tocsr()@g).tocsr()
            if self.drop:
                self.matrix = _drop_product(cp, sp, self.matrix, self.drop)
            if self.active_storage == "product32":
                self.matrix = self.matrix.astype(cp.float32)
            self.transpose=None
        else:
            if self.active_storage=="factors32":
                g=g.astype(cp.float32)
            self.matrix=g
            self.transpose=g.T.tocsr()
