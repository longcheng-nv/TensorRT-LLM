"""Bind the conservative momenta as private velocities when divided by exactly one."""
from .reference_tile import certify

_REPAIR={}


def _build():
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver

    @cute.kernel
    def restore(q:cute.Tensor,fields:cute.Tensor,flags:cute.Tensor,vol:cutlass.Int32,blocks:cutlass.Int32):
        thread,_,_=cute.arch.thread_idx()
        block,_,_=cute.arch.block_idx()
        base=vol//2
        words=(vol+31)//32
        if flags[base+words+2]==cutlass.Float64(0.0):
            for turn in range((vol+blocks*256-1)//(blocks*256)):
                index=(turn*blocks+block)*256+thread
                if index<vol:
                    mask=cutlass.Int32(flags[base+index//32])
                    if ((mask>>(index%32)) & 1)!=0:
                        for c in cutlass.range_constexpr(3):
                            fields[c*vol+index]=q[(c+1)*vol+index]

    @cute.jit
    def launch(q:cute.Tensor,fields:cute.Tensor,flags:cute.Tensor,vol:cutlass.Int32,
               blocks:cutlass.Int32,stream:cuda_driver.CUstream):
        restore(q,fields,flags,vol,blocks).launch(grid=[blocks,1,1],block=[256,1,1],stream=stream)
    return launch


def finish(q,fields,flags,shape,stream,direct):
    from . import cute_launch
    volume=flags.numel()
    storage=flags.view(-1)[volume//2:]
    if not certify(storage,(),shape,False,stream,direct):
        raise ValueError('Insufficient scratch for the private velocity representation')
    args,aligns=cute_launch.arguments((q,fields,flags),direct)
    blocks=min(512,(volume+255)//256)
    scalars=volume,blocks
    key=q.device,aligns,direct
    entry=_REPAIR.get(key)
    if entry is None:
        entry=cute_launch.compile_launcher(cute_launch.cache_rhs_launcher(_build(),'unit_density',()),args,aligns,scalars,stream,direct)
        _REPAIR[key]=entry
    cute_launch.invoke(entry,args,scalars,stream,direct)


def build_source():
    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def source_tensor(q,field,flags,vol,alignment:cutlass.Constexpr):
        # Both operands remain live for this stream. WIDE separately proves an
        # even spatial pitch and 16-byte aligned field bases.
        address=field.iterator.toint()
        if flags[vol//2+(vol+31)//32+2]==cutlass.Float64(1.0):
            address=(q.iterator+vol).toint()
        ptr=cute.make_ptr(cutlass.Float64,address,cute.AddressSpace.gmem,assumed_align=alignment)
        return cute.make_tensor(ptr,cute.make_layout(3*vol))

    return source_tensor


def build_lookup(mode):
    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def lookup(flags,default,vol,index,alignment:cutlass.Constexpr):
        if cutlass.const_expr(mode!=2):
            return default
        addresses=cute.recast_tensor(flags,cutlass.Int64)
        base=addresses[vol//2+index//32]
        ptr=cute.make_ptr(cutlass.Float64,base,cute.AddressSpace.gmem,assumed_align=alignment)
        return cute.make_tensor(ptr,cute.make_layout(3*vol))

    return lookup
