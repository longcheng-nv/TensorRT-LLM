"""Pure-CPU, bounded construction of the root solver's exact geometry blocks.

For row selection P, (P I)(P I).T == P(I I.T)P.T. Only these requested
principal blocks are formed. Column compaction retains original column order
and values, removing empty global columns from each temporary transpose.
This module never imports a CUDA library or changes the influence operator.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse


def block_layout(count,block_size,max_block_bytes,*,mirror=False):
    """Check the complete dense-block allocation before sparse products/arrays."""
    if not isinstance(count,(int,np.integer)) or count<1:
        raise ValueError('A nonempty marker interpolation is required')
    if not isinstance(block_size,int) or block_size<1:
        raise ValueError('block_size must be positive')
    if not isinstance(max_block_bytes,int) or max_block_bytes<1:
        raise ValueError('max_block_bytes must be positive')
    if type(mirror) is not bool:
        raise ValueError('mirror must be a bool')
    count=int(count);bs=min(block_size,count);number=(count+bs-1)//bs
    storage=number*bs*bs*np.dtype(np.float64).itemsize
    required=storage*(2 if mirror else 1)
    if required>max_block_bytes:
        raise MemoryError(f'Root block factors and mirror require{required}bytes, exceeding max_block_bytes={max_block_bytes}')
    return bs,number,storage


def interpolation_csr(interpolation):
    """Validate a private CSR wrapper while borrowing canonical FP64 buffers.

    SciPy check_format may prune/rebind its argument's arrays. The pose's
    immutable interpolation and cached-transpose identities must stay intact.
    """
    if not sparse.issparse(interpolation) or len(interpolation.shape)!=2:
        raise ValueError('A two-dimensional sparse interpolation is required')
    if not np.issubdtype(interpolation.dtype,np.number) or np.issubdtype(interpolation.dtype,np.complexfloating):
        raise ValueError('Interpolation coefficients must be real numeric values')
    source=interpolation.tocsr(copy=False)
    matrix=sparse.csr_matrix((source.data,source.indices,source.indptr),shape=source.shape,copy=False)
    matrix=matrix.astype(np.float64,copy=False)
    matrix.check_format(full_check=True)
    if not np.isfinite(matrix.data).all():raise ValueError('Nonfinite interpolation coefficients')
    return matrix


@dataclass(frozen=True)
class PrincipalBlocks:
    blocks: np.ndarray
    order: np.ndarray
    index: np.ndarray
    valid: np.ndarray
    inverse_order: np.ndarray
    block_size: int
    block_count: int
    storage_bytes: int
    maximum_compact_columns: int


def principal_blocks(interpolation,normals,ns_flag,order,*,block_size=256,
                     max_block_bytes=512*1024**2,compact_columns=True):
    """Return identical unshifted geometry principal blocks and identity padding.

    Each sparse product has at most block_size rows. Euler uses the same
    entrywise three-component normal dot product as the original full Gram.
    No Cholesky, diagonal modification, inverse approximation or regularizer
    is applied here; the existing GPU factorization/original oracle are kept.
    """
    block_layout(interpolation.shape[0],block_size,max_block_bytes)
    return _assemble_principal_blocks(interpolation_csr(interpolation),normals,ns_flag,order,
        block_size=block_size,max_block_bytes=max_block_bytes,compact_columns=compact_columns)


def _assemble_principal_blocks(I,normals,ns_flag,order,*,block_size,max_block_bytes,compact_columns=True):
    """Internal assembly from an already validated private FP64 CSR wrapper."""
    bs,number,storage=block_layout(I.shape[0],block_size,max_block_bytes);count=I.shape[0]
    normals=np.asarray(normals,dtype=np.float64);order=np.asarray(order)
    if ns_flag not in (0,1) or normals.shape!=(count,3) or not np.isfinite(normals).all():
        raise ValueError('Finite marker normals and ns_flag0/1 required')
    if order.shape!=(count,) or not np.issubdtype(order.dtype,np.integer) or not np.array_equal(np.sort(order),np.arange(count)):
        raise ValueError('Block order must be a permutation of all markers')
    order=order.astype(np.int64,copy=False)
    blocks=np.empty((number,bs,bs),dtype=np.float64)
    maximum_columns=0
    for block_index,start in enumerate(range(0,count,bs)):
        selected=order[start:start+bs];rows=I[selected]
        if compact_columns:
            columns,local=np.unique(rows.indices,return_inverse=True)
            rows=sparse.csr_matrix((rows.data,local,rows.indptr),shape=(len(selected),len(columns)),copy=False)
        maximum_columns=max(maximum_columns,rows.shape[1])
        gram=(rows@rows.T).tocsr()
        if not ns_flag:
            coo=gram.tocoo(copy=False);normal=normals[selected]
            gram.data*=np.einsum('ij,ij->i',normal[coo.row],normal[coo.col])
        size=len(selected)
        if size==bs:
            # Avoid a second dense block temporary when the output is contiguous.
            gram.toarray(out=blocks[block_index])
        else:
            target=blocks[block_index];target.fill(0.)
            target[:size,:size]=gram.toarray()
            padding=np.arange(size,bs);target[padding,padding]=1.
    padded=np.concatenate((order,np.zeros(number*bs-count,dtype=np.int64)))
    valid=(np.arange(number*bs)<count).reshape(number,bs,1)
    return PrincipalBlocks(blocks,order,padded.reshape(number,bs),valid,np.argsort(order),bs,number,storage,maximum_columns)


def principal_blocks_from_matrix(geometry_matrix,order,*,block_size=256,max_block_bytes=512*1024**2):
    """Slice a caller-owned NS geometry Gram without another sparse product.

    The caller supplies the same pose's unweighted I I.T. This matrix is only
    a preconditioner: the density-weighted original operator still determines
    every accepted solve. The input's CSR identity and buffers are borrowed
    through a private validated wrapper and never modified.
    """
    if not sparse.issparse(geometry_matrix):raise ValueError('A sparse geometry matrix is required')
    count=geometry_matrix.shape[0];bs,number,storage=block_layout(count,block_size,max_block_bytes)
    matrix=interpolation_csr(geometry_matrix);order=np.asarray(order)
    if matrix.shape!=(count,count):raise ValueError('Geometry matrix must be square')
    if order.shape!=(count,) or not np.issubdtype(order.dtype,np.integer) or not np.array_equal(np.sort(order),np.arange(count)):
        raise ValueError('Block order must be a permutation of all markers')
    order=order.astype(np.int64,copy=False)
    # One vectorized pass over the stored entries instead of a SciPy slice per block: entry
    # (r,c,v) lands in block b when both Morton positions fall in block b. toarray() zeroes its
    # output and adds the stored entries in order; np.bincount sums its weights into zeros in
    # input order too (duplicates included), so the blocks equal the sliced ones bit for bit
    # (_principal_blocks_from_matrix_loop). Its output is the zero-initialized block storage.
    position=np.empty(count,dtype=np.int64);position[order]=np.arange(count,dtype=np.int64)
    rows=np.repeat(position,np.diff(matrix.indptr));columns=position[matrix.indices]
    keep=rows//bs==columns//bs
    flat=rows[keep]*bs+columns[keep]%bs          # == (block*bs+row%bs)*bs+column%bs
    blocks=np.bincount(flat,weights=matrix.data[keep],minlength=number*bs*bs).reshape(number,bs,bs)
    size=count-(number-1)*bs
    if size<bs:
        padding=np.arange(size,bs);blocks[number-1,padding,padding]=1.
    padded=np.concatenate((order,np.zeros(number*bs-count,dtype=np.int64)))
    valid=(np.arange(number*bs)<count).reshape(number,bs,1)
    return PrincipalBlocks(blocks,order,padded.reshape(number,bs),valid,np.argsort(order),bs,number,storage,0)


def _principal_blocks_from_matrix_loop(geometry_matrix,order,*,block_size=256,max_block_bytes=512*1024**2):
    """Original per-block slicing; the reference of principal_blocks_from_matrix (tests)."""
    count=geometry_matrix.shape[0];bs,number,storage=block_layout(count,block_size,max_block_bytes)
    matrix=interpolation_csr(geometry_matrix);order=np.asarray(order).astype(np.int64,copy=False)
    blocks=np.empty((number,bs,bs),dtype=np.float64)
    for block_index,start in enumerate(range(0,count,bs)):
        selected=order[start:start+bs];principal=matrix[selected][:,selected];size=len(selected)
        if size==bs:principal.toarray(out=blocks[block_index])
        else:
            target=blocks[block_index];target.fill(0.);target[:size,:size]=principal.toarray()
            padding=np.arange(size,bs);target[padding,padding]=1.
    padded=np.concatenate((order,np.zeros(number*bs-count,dtype=np.int64)))
    valid=(np.arange(number*bs)<count).reshape(number,bs,1)
    return PrincipalBlocks(blocks,order,padded.reshape(number,bs),valid,np.argsort(order),bs,number,storage,0)


__all__=['PrincipalBlocks','block_layout','interpolation_csr','principal_blocks','principal_blocks_from_matrix']
