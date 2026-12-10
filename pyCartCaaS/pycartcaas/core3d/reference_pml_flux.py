"""Exact device flux corrections shared by certified freestream PML cells and stages."""
from contextlib import contextmanager
from struct import pack
import threading

import torch

_CACHE={}
_ENTRIES={}
_CAPTURE=threading.local()


@contextmanager
def retain_for_graph(graph):
    previous=getattr(_CAPTURE,'keep',None)
    keep=[]
    graph._pycart_reference_flux_tables=keep
    _CAPTURE.keep=keep
    try:
        yield
    finally:
        _CAPTURE.keep=previous


def word_key(values):
    return pack(f'{len(values)}d',*values)


def _build(betas):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from .energy_cute import C_ZERO,C_HALF,C_GM1
    rn=cute.math.RoundingMode.NEAREST_EVEN

    @cute.kernel
    def kernel(q:cute.Tensor,cx:cute.Tensor,cy:cute.Tensor,cz:cute.Tensor,table:cute.Tensor):
        t,_,_=cute.arch.thread_idx()
        if t<5:
            table[t]=q[t]
        for d in cutlass.range_constexpr(3):
            if t==5+d:
                cc=(cx,cy,cz)[d]
                q1,q2,q3,q4=q[1],q[2],q[3],q[4]
                uc=(q1,q2,q3)[d]
                qv=cute.math.mul(q2,q2,rounding=rn)
                xy=cute.math.fma(q1,q1,qv)
                moving=cute.math.fma(q3,q3,xy)
                thermal=cute.math.fma(-cc[C_HALF],moving,q4)
                pressure=cute.math.mul(cc[C_GM1],thermal,rounding=rn)
                for c in cutlass.range_constexpr(5):
                    value=cc[C_ZERO]
                    if cutlass.const_expr(betas[d]):
                        if cutlass.const_expr(c==0):
                            flux=uc
                        elif cutlass.const_expr(c==4):
                            flux=(q4+pressure)*uc
                        elif cutlass.const_expr(c==d+1):
                            flux=(q1,q2,q3)[c-1]*uc+pressure
                        else:
                            flux=(q1,q2,q3)[c-1]*uc
                        # The native emitter shares the completed physical flux
                        # across the PML sites. Store this rounded state flux;
                        # the runtime reference subtraction remains in apply.
                        value=flux
                    table[5+5*d+c]=value

    @cute.jit
    def launch(q:cute.Tensor,cx:cute.Tensor,cy:cute.Tensor,cz:cute.Tensor,table:cute.Tensor,stream:driver.CUstream):
        kernel(q,cx,cy,cz,table).launch(grid=[1,1,1],block=[32,1,1],stream=stream)
    return launch


def get(rows,reference,stream,direct):
    """Return a ready immutable tuple, falling back when capture/versions cannot prove it."""
    from . import cute_launch
    constants=tuple(row['constants'] for row in rows)
    betas=tuple(row['beta'] for row in rows)
    try: versions=tuple(c._version for c in constants)
    except RuntimeError:return None
    device=constants[0].device
    key=(device,word_key(reference),betas,tuple(c.data_ptr() for c in constants),versions)
    here=torch.cuda.current_stream(device)
    captured=torch.cuda.is_current_stream_capturing()
    old=_CACHE.get(key)
    if old is not None:
        table,saved,owner,ready,complete=old
        # Event queries are forbidden while a stream is being captured.
        # Only an eager call may attest to completion across streams.
        if not captured and not complete and ready.query():
            complete=True
            _CACHE[key]=(table,saved,owner,ready,True)
        keep=None
        if captured and not cute_launch.private_graph_capture():
            keep=getattr(_CAPTURE,'keep',None)
            if keep is None:
                return None
        if here!=owner and not complete:
            if captured:
                return None
            here.wait_event(ready)
        if keep is not None:
            keep.append(table)
        if here!=owner and not captured:
            table.record_stream(here)
        return table
    if captured:
        return None
    q=constants[0].new_tensor(reference)
    table=q.new_empty(20)
    args,aligns=cute_launch.arguments((q,*constants,table),direct)
    mask=(device,betas,aligns,direct)
    entry=_ENTRIES.get(mask)
    if entry is None:
        entry=_ENTRIES[mask]=cute_launch.compile_launcher(cute_launch.cache_rhs_launcher(_build(betas),'reference_flux',betas),args,aligns,(),stream,direct)
    cute_launch.invoke(entry,args,(),stream,direct)
    ready=torch.cuda.Event()
    ready.record(here)
    if len(_CACHE)>=256:
        _CACHE.clear()
    _CACHE[key]=(table,constants,here,ready,False)
    return table
