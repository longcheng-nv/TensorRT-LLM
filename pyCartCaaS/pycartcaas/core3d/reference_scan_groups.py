"""Fuse the exact per-warp reference scan with the first whole-tile reduction."""
from struct import pack, unpack

_ENTRIES = {}
_THREADS = 256
_PLANES = 8


def _build(reference, pitches, mesh):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from .energy_cute import _cta_all
    from .prepare_cute import _warp_ballot

    bits = tuple(unpack('q',pack('d',v))[0] for v in reference)
    pitch_x, pitch_y, pitch_field, pitch_plane, pitch_row = pitches or (1,1,1,1,1)

    @cute.kernel
    def scan(source:cute.Tensor, dense:cute.Tensor, flags:cute.Tensor, hx:cute.Tensor, hy:cute.Tensor,
             hz:cute.Tensor, nx:cutlass.Int32, ny:cutlass.Int32, nz:cutlass.Int32):
        tid,_,_=cute.arch.thread_idx()
        block,_,_=cute.arch.block_idx()
        volume=nx*ny*nz
        group_ok=tid>=0
        raw=cute.recast_tensor(source,cutlass.Int64)
        for pos in cutlass.range_constexpr(_PLANES):
            i=(block*_PLANES+pos)*_THREADS+tid
            active=i<volume
            same=active
            if active:
                at=i
                field=volume
                if cutlass.const_expr(bool(pitches)):
                    at=(i//(pitch_x*pitch_y))*pitch_plane+((i//pitch_x)%pitch_y)*pitch_row+i%pitch_x
                    field=pitch_field
                for component in cutlass.range_constexpr(5):
                    word=raw[component*field+at]
                    same=same & (word==cutlass.Int64(bits[component]))
                    if cutlass.const_expr(bool(pitches)):
                        if i==0:
                            out=cute.recast_tensor(dense,cutlass.Int64)
                            out[component*volume]=word
            vote=_warp_ballot(same)
            if active and tid%32==0:
                flags[i//32]=cutlass.Float64(vote)
            group_ok=group_ok & (same | (not active))
            if cutlass.const_expr(mesh):
                for axis in cutlass.range_constexpr(3):
                    if i<(nx,ny,nz)[axis]:
                        step=(hx,hy,hz)[axis][i]
                        group_ok=group_ok & (step>cutlass.Float64(2.**-80)) & (step<cutlass.Float64(2.**80))
        complete=_cta_all(group_ok)
        if tid==0:
            flags[(volume+31)//32+3+block]=cutlass.Float64(1.) if complete else cutlass.Float64(0.)

    @cute.jit
    def launch(source:cute.Tensor, dense:cute.Tensor, flags:cute.Tensor, hx:cute.Tensor, hy:cute.Tensor,
               hz:cute.Tensor, nx:cutlass.Int32, ny:cutlass.Int32, nz:cutlass.Int32, groups:cutlass.Int32,
               stream:driver.CUstream):
        scan(source,dense,flags,hx,hy,hz,nx,ny,nz).launch(grid=[groups,1,1],block=[_THREADS,1,1],stream=stream)
    return launch


def certify(source,dense,pitches,flags,metrics,shape,mesh,stream,direct,reference):
    from . import cute_launch, reference_tile
    nx,ny,nz=shape
    volume=nx*ny*nz
    words=(volume+31)//32
    groups=(volume+_PLANES*_THREADS-1)//(_PLANES*_THREADS)
    if not volume or words+3+groups>flags.numel():
        return False
    hs=metrics if mesh else (flags,flags,flags)
    args,aligns=cute_launch.arguments((source,dense,flags,*hs),direct)
    key=(flags.device,pack('5d',*reference),tuple(pitches),mesh,aligns,direct)
    entry=_ENTRIES.get(key)
    scalars=(nx,ny,nz,groups)
    if entry is None:
        launch=_build(reference,pitches,mesh)
        if hasattr(cute_launch,'cache_rhs_launcher'):
            launch=cute_launch.cache_rhs_launcher(launch,'reference_scan_groups',(reference,pitches,mesh,_THREADS,_PLANES))
        entry=_ENTRIES[key]=cute_launch.compile_launcher(launch,args,aligns,scalars,stream,direct)
    cute_launch.invoke(entry,args,scalars,stream,direct)
    args,aligns=cute_launch.arguments((flags,*hs),direct)
    scalars=(*scalars,(1<<(volume%32))-1 if volume%32 else -1)
    last=(flags.device,aligns,direct,True,mesh)
    end=reference_tile._ENTRIES.get(last)
    if end is None:
        launch=reference_tile._build(True,mesh)
        if hasattr(cute_launch,'cache_rhs_launcher'):
            launch=cute_launch.cache_rhs_launcher(launch,'reference_tile',(True,mesh))
        end=reference_tile._ENTRIES[last]=cute_launch.compile_launcher(launch,args,aligns,scalars,stream,direct)
    cute_launch.invoke(end,args,scalars,stream,direct)
    return True
