"""Skip repeated DLPack adaptation of the static, flat tensor ABI of the CuTe RHS kernels."""
import ctypes
from contextlib import contextmanager
import os
import threading


def direct_launch():
    value = os.environ.get("PCC_CUTE_DIRECT_LAUNCH")
    return {"1":1, "2":2, "3":3}.get(value, 0)


class _FlatPointers:
    __slots__ = ("tensors", "addresses")

    def __init__(self, tensors, prefix=()):
        self.tensors = tensors
        self.addresses = (*prefix, *(t.data_ptr() for t in tensors[len(prefix):]))


def validated_arguments(tensors, prefix):
    """Raw addresses of an invocation whose one-dimensional storage has already been checked."""
    prepared = _FlatPointers(tensors, prefix)
    return prepared, tuple(16 if p % 16 == 0 else 8 for p in prepared.addresses)


def arguments(tensors, direct):
    if not direct:
        from ..core2d.stage_kernels import cute_wrap_all
        return cute_wrap_all(tensors)
    if direct >= 2 and all(t.is_contiguous() for t in tensors):
        prepared = _FlatPointers(tensors)
        return prepared, tuple(16 if p % 16 == 0 else 8 for p in prepared.addresses)
    flat = tuple(t.view(-1) for t in tensors)
    return flat, tuple(16 if t.data_ptr() % 16 == 0 else 8 for t in flat)


class _PersistentFrame:
    """One native, device-bound executor and argument buffer owned by one host thread."""

    @classmethod
    def create(cls, entry, frame_type, offsets, tensor):
        if not hasattr(entry, "to") or not tensor.is_cuda:
            return None
        from cutlass.base_dsl.jit_executor import JitExecutor
        executor = entry.to(tensor.device.index)
        # This CuTe API creates a new per-device executor for each to() call.
        # Keep its native launch, return-code checking, and error reporting.
        if (type(executor) is not JitExecutor or getattr(executor, "_has_profiler", True)
                or "_get_invoke_packed_args_func" not in JitExecutor.run_compiled_program.__code__.co_names):
            return None
        packed_args = getattr(executor, "_get_invoke_packed_args_func", None)
        if packed_args is None:
            return None
        frame = frame_type()
        base = ctypes.addressof(frame)
        addresses = tuple(base+off for off in offsets)
        native = packed_args(addresses)
        if not isinstance(native, ctypes.Array) or tuple(native[:len(offsets)]) != addresses:
            return None
        # The checked CuTe adapter supplied its own trailing kernel and result
        # parameters. Their addresses and our frame remain live with this executor.
        executor._get_invoke_packed_args_func = lambda _args: native
        return cls(executor, frame)

    def __init__(self, executor, frame):
        self.executor = executor
        self.frame = frame
        self.address = ctypes.addressof(frame)
        self.size = ctypes.sizeof(frame)
        self.active = False

    def invoke(self, values):
        self.active = True
        try:
            ctypes.memmove(self.address, ctypes.addressof(values), self.size)
            return self.executor.run_compiled_program(())
        finally:
            self.active = False


class _FlatLaunch:
    """Use the compiled function's checked launch entry with call-local, typed argument storage."""

    def __init__(self, entry, wrapped, tensors, scalars, stream, *, persistent=False):
        self.entry = entry
        self.thread_frames = threading.local() if persistent else None
        self.frame = None
        if (not hasattr(entry, "run_compiled_program") or not hasattr(entry, "generate_execution_args")
                or any(t.stride() != (1,) for t in tensors)
                or any(any(w.dynamic_shapes_mask) or any(w.dynamic_strides_mask) for w in wrapped)):
            return
        if any(type(x) not in (int, float) for x in scalars):
            return
        types = ([ctypes.c_void_p] * len(tensors)
                 + [ctypes.c_double if type(x) is float else ctypes.c_int32 for x in scalars]
                 + [ctypes.c_void_p])
        fields = [(f"a{i}", t) for i, t in enumerate(types)]
        frame_type = type("FlatCuTeArguments", (ctypes.Structure,), {"_fields_": fields})
        offsets = [getattr(frame_type, name).offset for name, _ in fields]
        frame = frame_type(*(t.data_ptr() for t in tensors), *scalars, int(stream))
        # Compare each native parameter value with the CuTe-generated ABI, including
        # the stream. Any other descriptor or scalar convention keeps the native adapter.
        native, keepalive = entry.generate_execution_args(*wrapped, *scalars, stream)
        if len(native) != len(types) or not all(native):
            return
        base = ctypes.addressof(frame)
        if all(ctypes.string_at(addr, ctypes.sizeof(kind)) == ctypes.string_at(base+off, ctypes.sizeof(kind))
               for addr, kind, off in zip(native, types, offsets)):
            self.frame, self.offsets = frame_type, offsets

    def invoke(self, tensors, scalars, stream):
        packed = isinstance(tensors, _FlatPointers)
        if self.frame is None or (not packed and any(t.stride() != (1,) for t in tensors)):
            from ..core2d.stage_kernels import cute_wrap_all
            wrapped, _ = cute_wrap_all(tensors.tensors if packed else tensors)
            return self.entry(*wrapped, *scalars, stream)
        # The driver copies the values before returning. No mutable launch frame or
        # borrowed data pointer survives this call or crosses streams or threads.
        addresses = tensors.addresses if packed else (t.data_ptr() for t in tensors)
        frame = self.frame(*addresses, *scalars, int(stream))
        if self.thread_frames is not None:
            if not hasattr(self.thread_frames, "native"):
                import torch
                if not torch.cuda.is_current_stream_capturing():
                    first = tensors.tensors[0] if packed else tensors[0]
                    self.thread_frames.native = _PersistentFrame.create(self.entry, self.frame, self.offsets, first)
            native = getattr(self.thread_frames, "native", None)
            if native is not None and not native.active:
                return native.invoke(frame)
        base = ctypes.addressof(frame)
        return self.entry.run_compiled_program([base+off for off in self.offsets])


def cache_rhs_launcher(launcher, name, specialization):
    """Tag a private CuTe builder's complete compile-time arguments for optional AOT reuse."""
    if os.getenv('PCC_CUTE_OBJECT_CACHE') and os.getenv('PCC_CUTE_OBJECT_CACHE_SCOPE')=='all':
        launcher._pcc_object_flags=(name,specialization)
    return launcher


def compile_launcher(launcher, args, aligns, scalars, stream, direct):
    import cutlass.cute as cute
    if not direct:
        return cute.compile(launcher, *args, *scalars, stream)
    from ..core2d.stage_kernels import cute_wrap_all
    compile_args = tuple(t.view(-1) for t in args.tensors) if isinstance(args, _FlatPointers) else args
    wrapped, actual = cute_wrap_all(compile_args)
    if actual != aligns:
        raise RuntimeError("CuTe flat tensor alignment changed during argument preparation")
    cache = os.getenv('PCC_CUTE_OBJECT_CACHE')
    flags = getattr(launcher, '_pcc_object_flags', None)
    if cache and direct >= 2 and flags is not None:
        from .cute_object_cache import get_or_compile
        if os.getenv('PCC_CUTE_OBJECT_CANONICAL')=='1':
            from .canonical_euler import contract, exemplars
            from .cute_object_cache import _add
            abi=contract(launcher,compile_args,aligns,scalars,direct)
            if abi is not None:
                def canonical_compile():
                    fake,values=exemplars(wrapped,aligns,scalars)
                    return cute.compile(launcher,*fake,*values,stream)
                try:
                    entry=get_or_compile(cache,flags,compile_args,aligns,scalars,direct,canonical_compile,abi)
                    checked=_FlatLaunch(entry,wrapped,compile_args,scalars,stream,persistent=(direct==3))
                    if checked.frame is not None:
                        _add('canonical_admitted')
                        return checked
                except (TypeError,ValueError,RuntimeError,AttributeError):
                    pass
                _add('canonical_native_fallback')
        entry = get_or_compile(cache, flags, compile_args, aligns, scalars, direct,
                               lambda: cute.compile(launcher, *wrapped, *scalars, stream))
    else:
        entry = cute.compile(launcher, *wrapped, *scalars, stream)
    native = _FlatLaunch(entry, wrapped, compile_args, scalars, stream, persistent=(direct == 3))
    native.reference_gate = getattr(launcher,'_pcc_reference_gate',None)
    return native


_GRAPH_CAPTURE = threading.local()


@contextmanager
def observe_graph_arguments(observer):
    """Record a private native capture. Witness pointers are never submitted for execution."""
    if getattr(_GRAPH_CAPTURE, 'observer', None) is not None:
        raise RuntimeError('A private RHS graph capture is already active')
    _GRAPH_CAPTURE.observer = observer
    try:
        yield
    finally:
        del _GRAPH_CAPTURE.observer


def private_graph_capture():
    return getattr(_GRAPH_CAPTURE, 'observer', None) is not None


def invoke(entry, args, scalars, stream, direct):
    observer = getattr(_GRAPH_CAPTURE, 'observer', None)
    if observer is not None:
        import torch
        if (not torch.cuda.is_current_stream_capturing() or not isinstance(args, _FlatPointers)
                or type(entry) is not _FlatLaunch or entry.frame is None):
            raise RuntimeError('RHS graph binding requires the checked flat CuTe capture ABI')
        args = observer(args)
        if hasattr(observer,'launch_gate'):
            return observer.launch_gate(entry,args,scalars,stream)
    if direct:
        return entry.invoke(args, scalars, stream)
    return entry(*args, *scalars, stream)
