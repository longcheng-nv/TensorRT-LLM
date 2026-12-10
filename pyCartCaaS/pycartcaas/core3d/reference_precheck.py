"""A GPU all-word check before materializing private Cartesian freestream intermediates."""

_ENTRIES={}


from .reference_material import ordinary_material


def _build(reference):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from .prepare_cute import _warp_ballot
    from struct import unpack,pack

    bits=tuple(unpack('q',pack('d',v))[0] for v in reference)
    @cute.kernel
    def check(q:cute.Tensor,flags:cute.Tensor,vol:cutlass.Int32):
        t,_,_=cute.arch.thread_idx()
        b,_,_=cute.arch.block_idx()
        i=b*256+t
        valid=i<vol
        if valid:
            words=cute.recast_tensor(q,cutlass.Int64)
            for c in cutlass.range_constexpr(5):
                valid=valid & (words[c*vol+i]==cutlass.Int64(bits[c]))
        result=_warp_ballot(valid)
        if (t%32==0) & (i<vol):
            flags[i//32]=cutlass.Float64(result)

    @cute.jit
    def launch(q:cute.Tensor,flags:cute.Tensor,n:cutlass.Int32,stream:driver.CUstream):
        check(q,flags,n).launch(grid=[(n+255)//256,1,1],block=[256,1,1],stream=stream)
    launch._pcc_reference_gate=('scan',1)
    return launch


def run(q,flags,hs,shape,mesh,stream,direct,reference):
    from . import cute_launch
    from .reference_tile import certify
    import os
    if os.getenv('PCC_CUTE_REFERENCE_SCAN')=='grouped':
        from . import reference_scan_groups
        if reference_scan_groups.certify(q,q,(),flags,hs,shape,mesh,stream,direct,reference):
            return True
    args,aligns=cute_launch.arguments((q,flags),direct)
    scalars=(q.numel()//5,)
    from struct import pack
    key=(q.device,pack('5d',*reference),aligns,direct)
    entry=_ENTRIES.get(key)
    if entry is None:
        entry=_ENTRIES[key]=cute_launch.compile_launcher(cute_launch.cache_rhs_launcher(_build(reference),'precheck',reference),args,aligns,scalars,stream,direct)
    cute_launch.invoke(entry,args,scalars,stream,direct)
    return certify(flags,hs,shape,mesh,stream,direct)
