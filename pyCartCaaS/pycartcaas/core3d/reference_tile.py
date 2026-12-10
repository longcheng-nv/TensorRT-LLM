"""Reduce the exact freestream/material words from split prepare A on the owning stream."""
import torch

_ENTRIES = {}
_THREADS = 128
_WORDS_PER_CTA = 1024


def _build(final, mesh):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    from .energy_cute import _cta_all

    @cute.kernel
    def kernel(flags: cute.Tensor, hx: cute.Tensor, hy: cute.Tensor, hz: cute.Tensor,
               nx: cutlass.Int32, ny: cutlass.Int32, nz: cutlass.Int32,
               groups: cutlass.Int32, tail: cutlass.Int32):
        thread,_,_=cute.arch.thread_idx()
        block,_,_=cute.arch.block_idx()
        words=(nx*ny*nz+31)//32
        valid=thread>=0
        offset=words+3
        if cutlass.const_expr(final):
            for start in range((groups+_THREADS-1)//_THREADS):
                index=start*_THREADS+thread
                if index<groups:
                    valid=valid & (flags[offset+index]==cutlass.Float64(1.0))
            match=_cta_all(valid)
            if thread==0:
                flags[words+2]=cutlass.Float64(1.0) if match else cutlass.Float64(0.0)
        else:
            low=cutlass.Float64(2.0**-80)
            high=cutlass.Float64(2.0**80)
            for n in cutlass.range_constexpr(_WORDS_PER_CTA//_THREADS):
                index=block*_WORDS_PER_CTA+n*_THREADS+thread
                if index<words:
                    expected=cutlass.Int32(-1)
                    if index==words-1:
                        expected=tail
                    valid=valid & (cutlass.Int32(flags[index])==expected)
                if cutlass.const_expr(mesh):
                    for axis in cutlass.range_constexpr(3):
                        if index<(nx,ny,nz)[axis]:
                            h=(hx,hy,hz)[axis][index]
                            valid=valid & (h>low) & (h<high)
            match=_cta_all(valid)
            if thread==0:
                flags[offset+block]=cutlass.Float64(1.0) if match else cutlass.Float64(0.0)

    @cute.jit
    def launch(flags:cute.Tensor,hx:cute.Tensor,hy:cute.Tensor,hz:cute.Tensor,
               nx:cutlass.Int32,ny:cutlass.Int32,nz:cutlass.Int32,groups:cutlass.Int32,
               tail:cutlass.Int32,stream:cuda_driver.CUstream):
        count=1 if cutlass.const_expr(final) else groups
        kernel(flags,hx,hy,hz,nx,ny,nz,groups,tail).launch(grid=[count,1,1],block=[_THREADS,1,1],stream=stream)

    launch._pcc_reference_gate=('reduce_final' if final else 'reduce_groups',0)
    return launch


def certify(flags, metrics, shape, mesh, stream, direct):
    from . import cute_launch

    nx,ny,nz=shape
    volume=nx*ny*nz
    words=(volume+31)//32
    # A long axial shape can exceed its ballot count on a single-plane slice.
    count=max(words,nx,ny,nz) if mesh else words
    groups=(count+_WORDS_PER_CTA-1)//_WORDS_PER_CTA
    if words+3+groups > flags.numel():
        return False
    tail=(1<<(volume%32))-1 if volume%32 else -1
    operands=(flags,*metrics) if mesh else (flags,flags,flags,flags)
    args,aligns=cute_launch.arguments(operands,direct)
    scalars=(nx,ny,nz,groups,tail)
    for final in (False,True):
        key=(flags.device,aligns,direct,final,mesh)
        entry=_ENTRIES.get(key)
        if entry is None:
            entry=cute_launch.compile_launcher(cute_launch.cache_rhs_launcher(_build(final,mesh),'reference_tile',(final,mesh)),args,aligns,scalars,stream,direct)
            _ENTRIES[key]=entry
        cute_launch.invoke(entry,args,scalars,stream,direct)
    return True
