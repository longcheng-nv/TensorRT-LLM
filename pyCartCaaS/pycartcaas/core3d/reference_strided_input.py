"""Certify a leased strided source without copying its whole uniform tile to dense storage."""
from struct import pack, unpack

_ENTRIES={}


def _build(reference, pitches):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from .prepare_cute import _warp_ballot

    nx,ny,field,plane,row=pitches
    bits=tuple(unpack('q',pack('d',v))[0] for v in reference)
    @cute.kernel
    def scan(source:cute.Tensor, dense:cute.Tensor, flags:cute.Tensor, volume:cutlass.Int32):
        t,_,_=cute.arch.thread_idx()
        b,_,_=cute.arch.block_idx()
        i=b*256+t
        valid=i<volume
        if valid:
            si=(i//(nx*ny))*plane+((i//nx)%ny)*row+i%nx
            ins=cute.recast_tensor(source,cutlass.Int64)
            out=cute.recast_tensor(dense,cutlass.Int64)
            for c in cutlass.range_constexpr(5):
                word=ins[c*field+si]
                valid=valid & (word==cutlass.Int64(bits[c]))
                if i==0:
                    out[c*volume]=word
        votes=_warp_ballot(valid)
        if (t%32==0) & (i<volume):
            flags[i//32]=cutlass.Float64(votes)

    @cute.jit
    def launch(source:cute.Tensor,dense:cute.Tensor,flags:cute.Tensor,volume:cutlass.Int32,
               stream:driver.CUstream):
        scan(source,dense,flags,volume).launch(grid=[(volume+255)//256,1,1],block=[256,1,1],stream=stream)
    launch._pcc_reference_gate=('strided_scan',2)
    return launch


def scan(source,q,pitches,flags,metrics,shape,mesh,stream,direct,reference):
    from . import cute_launch
    from .reference_tile import certify
    import os
    if os.getenv('PCC_CUTE_REFERENCE_SCAN')=='grouped':
        from . import reference_scan_groups
        if reference_scan_groups.certify(source,q,pitches,flags,metrics,shape,mesh,stream,direct,reference):
            return True
    args,aligns=cute_launch.arguments((source,q,flags),direct)
    size=(q.numel()//5,)
    key=(q.device,pack('5d',*reference),pitches,aligns,direct)
    entry=_ENTRIES.get(key)
    if entry is None:
        entry=cute_launch.compile_launcher(cute_launch.cache_rhs_launcher(_build(reference,pitches),'strided_precheck',(reference,pitches)),args,aligns,size,stream,direct)
        _ENTRIES[key]=entry
    cute_launch.invoke(entry,args,size,stream,direct)
    return certify(flags,metrics,shape,mesh,stream,direct)


def eligible_plan(plan):
    """Restrict automatic leases to the measured multi-axis PML regions."""
    import os
    requested=os.getenv('PCC_CUTE_REFERENCE_BOUNDARY_AXES')
    minimum=3 if requested=='3' else 2
    if sum(bool(row) for row in plan.rows)<minimum:
        return False
    return (os.getenv('PCC_CUTE_REFERENCE_PROOF') in ('1','3')
            and all(os.getenv('PCC_CUTE_REFERENCE_'+key)=='1' for key in
                    ('STRIDED_SCAN','JOINT_PML','TILE','TILE_ACTIVE','PML','SPARSE_XY','ANCHOR','PRECHECK')))


def rebindable(source,q):
    import os
    from .prepare_cute import _PackedInput
    return (os.getenv('PCC_CARTESIAN_REFERENCE_STRIDED_GRAPH')=='1'
            and type(source) is _PackedInput and source.dense is q and source.arguments is not None)
