"""Replay one private, host-limited Cartesian CuTe RHS on its original stream."""
import ctypes as C
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import torch

from . import cute_launch

_WORD = C.c_uint64
_PTR = C.POINTER(_WORD)


@lru_cache(maxsize=1)
def _driver():
    """Build the optional driver shim once per ABI, atomically across local ranks."""
    override = os.getenv('PCC_RHS_GRAPH_LIBRARY')
    if override:
        target = Path(override)
    else:
        source = Path(__file__).with_name('native')/'rhs_graph_bind.cpp'
        toolkit = Path(os.getenv('CUDA_HOME','/usr/local/cuda'))/'include'
        tag = sha256(source.read_bytes() + (toolkit/'cuda.h').read_bytes()).hexdigest()[:20]
        cache = Path(tempfile.gettempdir())/f'pycart-rhs-graph-{os.getuid()}'
        cache.mkdir(exist_ok=True,mode=0o700)
        target = cache/f'{tag}.so'
        with (cache/f'{tag}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=cache) as directory:
                    output = Path(directory)/'binding.so'
                    subprocess.run(['g++','-O2','-std=c++17','-fPIC','-shared',f'-I{toolkit}',
                                    str(source),'-l:libcuda.so.1','-o',str(output)],
                                   check=True,capture_output=True)
                    output.replace(target)
    lib = C.CDLL(str(target))
    err = [C.c_char_p,C.c_size_t]
    for name, result, args in (
        ('graph_roles_make',C.c_void_p,[_WORD,_WORD,_PTR,_PTR,_PTR,C.c_size_t,_PTR,*err]),
        ('graph_roles_apply',C.c_int,[C.c_void_p,_WORD,_PTR,C.c_size_t,*err]),
        ('graph_roles_free',None,[C.c_void_p]),
        ('graph_roles_reserve',_WORD,[_WORD,*err]),
        ('graph_roles_release',C.c_int,[_WORD,_WORD,*err])):
        function = getattr(lib,name)
        function.argtypes = args
        function.restype = result
    return lib


class _Operands:
    """Changing tensor storages, plus the shapes and offsets of their views."""

    def __init__(self, tensors):
        self.starts = []
        self.sizes = []
        shape = []
        positions = {}
        for t in tensors:
            if not t.numel():
                shape.append(None)
                continue
            if (type(t) is not torch.Tensor or t.dtype != torch.float64 or not t.is_cuda
                    or t.is_conj() or t.is_neg() or any(v<0 for v in t.stride())):
                raise ValueError('Unsupported private graph operand')
            backing = t.untyped_storage()
            start = backing.data_ptr()
            role = positions.get(start)
            if role is None:
                role = len(self.starts)
                positions[start] = role
                self.starts.append(start)
                self.sizes.append(backing.nbytes())
            shape.append((role,t.storage_offset(),tuple(t.size()),tuple(t.stride())))
        self.signature = tuple(shape),tuple(self.sizes),tuple(x%16 for x in self.starts)
        self.words = _WORD*len(self.starts)
        self.addresses = self.words(*self.starts)

    def locate(self, address):
        for i,(start,size) in enumerate(zip(self.starts,self.sizes)):
            if start <= address < start+size:
                return i,address-start
        return None


@contextmanager
def _distinct_addresses(lib, operands, error):
    # One disjoint virtual reservation.  Its subranges are page aligned and
    # never mapped.  The second capture is destroyed without instantiation.
    quantum = 2**21
    offsets = []
    total = 0
    for start,size in zip(operands.starts,operands.sizes):
        offsets.append(total+start%16)
        total += ((size+start%16+quantum-1)//quantum)*quantum
    base = lib.graph_roles_reserve(total,error,len(error))
    if not base:
        raise RuntimeError(error.value.decode())
    try:
        yield [base+i for i in offsets]
    finally:
        if lib.graph_roles_release(base,total,error,len(error)):
            raise RuntimeError(error.value.decode())


def _capture(fn, stream, observer, scratch):
    from .graph_prepare_scratch import capture_scratch
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream):
        graph.capture_begin(capture_error_mode='thread_local')
        try:
            with cute_launch.observe_graph_arguments(observer),capture_scratch(scratch):
                fn()
        finally:
            graph.capture_end()
    return graph


class _BoundGraph:
    def __init__(self, fn, operands, stream, device, scratch=None):
        self.pointer = None
        self.lib = _driver()
        self.error = C.create_string_buffer(768)
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(stream)
        self.kept = []
        self.conditional = None
        self.conditional_failure = None
        capture_roles = None
        if os.getenv('PCC_CUTE_REFERENCE_CONDITIONAL')=='1':
            from .rhs_conditional import CaptureRoles
            capture_roles = CaptureRoles(operands)
        def remember(args):
            for tensor,address in zip(args.tensors,args.addresses):
                if operands.locate(address) is None:
                    self.kept.append(tensor)
            return args
        if capture_roles is not None:
            remember.launch_gate = capture_roles.launch
        self.graph = _capture(fn,capture_stream,remember,scratch)
        with _distinct_addresses(self.lib,operands,self.error) as other:
            def redirect(args):
                new = object.__new__(type(args))
                new.tensors = args.tensors
                words = []
                for address in args.addresses:
                    match = operands.locate(address)
                    words.append(address if match is None else other[match[0]]+match[1])
                new.addresses = tuple(words)
                return new
            witness = _capture(fn,capture_stream,redirect,scratch)
            try:
                count = len(operands.starts)
                stats = (_WORD*(count+2))()
                self.pointer = self.lib.graph_roles_make(self.graph.raw_cuda_graph(),witness.raw_cuda_graph(),
                            operands.addresses,operands.words(*other),operands.words(*operands.sizes),
                            count,stats,self.error,len(self.error))
                if not self.pointer:
                    raise RuntimeError(self.error.value.decode())
                self.node_counts = (int(stats[0]),int(stats[1]))
            finally:
                # No operation recorded with witness addresses can be launched.
                witness.reset()
        self.graph.instantiate()
        self.executable = self.graph.raw_cuda_graph_exec()
        if capture_roles is not None:
            try:
                self.conditional = capture_roles.finish(self.graph)
            except (KeyError,OSError,ValueError,RuntimeError,AttributeError) as exc:
                self.conditional_failure = str(exc)

    def bind(self, operands):
        if self.conditional is not None:
            try:
                return self.conditional.bind(self,operands)
            except (OSError,ValueError,RuntimeError,AttributeError) as exc:
                self.conditional_failure = str(exc)
                self.conditional = None
        status = self.lib.graph_roles_apply(self.pointer,self.executable,operands.addresses,
                                            len(operands.starts),self.error,len(self.error))
        if status == 2:
            return False
        if status:
            raise RuntimeError(self.error.value.decode())
        return True

    def __del__(self):
        if getattr(self,'pointer',None):
            self.lib.graph_roles_free(self.pointer)


@dataclass
class _Entry:
    signature: tuple
    plan: object=None
    disabled: bool=False


class CartesianRHSGraph:
    """One cache per actual solver-owned thin tile; callers publish only after the usual stage checks."""

    def __init__(self, config, coefficients):
        self.config, self.coefficients = config,coefficients
        self.entries = {}
        self.binds = 0
        self.captures = 0
        self.conditional_replays = 0
        self.last_failure = None
        self.stream = None
        self.prepare_workspace=None
        self.max_cells = int(os.getenv('PCC_CARTESIAN_RHS_GRAPH_MAX_CELLS','2000000'))

    def eligible(self, cells, widths, owned_aux, policy_tier=None):
        if min(widths)<=12 and cells<=self.max_cells:
            return True
        limit=int(os.getenv('PCC_CARTESIAN_REFERENCE_GRAPH_MAX_CELLS','0'))
        if (policy_tier=='low' and cells<=limit and
                os.getenv('PCC_CUTE_REFERENCE_GRAPH_TIER')=='stable'):
            return True
        minimum_axes=0 if os.getenv('PCC_CUTE_REFERENCE_GRAPH_AXES')=='all' else 2
        if cells>limit or not owned_aux or sum(bool(row[0]) for row in owned_aux)<minimum_axes:
            return False
        return (os.getenv('PCC_CUTE_REFERENCE_PROOF') in ('1','3') and
                all(os.getenv('PCC_CUTE_REFERENCE_'+k)=='1' for k in
                    ('TILE','TILE_ACTIVE','PML','SPARSE_XY','ANCHOR','PRECHECK')))

    def _fixed(self,q,operands):
        from . import energy_cute, prepare_cute
        from .mesh import metric_spacing
        c = self.coefficients
        guards = [c.reference,c.viscosity_mask,*c.sigma]
        if self.config.mesh is not None:
            guards.extend(metric_spacing(self.config,d,q) for d in range(3))
        geometry = []
        for t in guards:
            if t is not None:
                address = t.data_ptr()
                if operands.locate(address) is not None:
                    raise ValueError('Private geometry overlaps changing RHS graph storage')
                geometry.append((address,t._version,tuple(t.shape),tuple(t.stride())))
        # The native binder compares every CuTe/prepare environment variable
        # before it updates any node. Mutable checked geometry and schedule
        # objects remain ordinary Python data.
        return (tuple(geometry),tuple(c.beta),tuple(energy_cute.OPTIONS.items()),
                os.getenv('PCC_CARTESIAN_RHS_GRAPH_SHARED_PREPARE'),
                tuple((k,tuple(v)) for k,v in energy_cute._schedule_table().items()),
                tuple(energy_cute.TILES.items()),prepare_cute.SPLIT_TX,prepare_cute.SPLIT_TY,prepare_cute.SPLIT_ZC,
                prepare_cute.SPLIT_ASYNC,prepare_cute.SPLIT_PIPE,prepare_cute.SPLIT_INC,prepare_cute.SPLIT_ZQ,
                energy_cute.rare_flag(q.device).data_ptr())

    def run(self, fn, q, output, aux, stage, rk, owned_aux, owned_xy, input_source=None, *, policy_tier=None):
        from . import energy_cute
        k = stage[0]
        xl,xh,yl,yh = owned_xy
        candidate_rows=owned_aux
        if candidate_rows is None and os.getenv('PCC_CUTE_REFERENCE_GRAPH_AXES')=='all':
            from .pml_compact import CompactPMLAux
            # A zero-layer tile still runs the usual three staged kernels and
            # registers. Never infer absent auxiliary data from the rank name.
            if all(type(a) is CompactPMLAux and a.data.numel()==0 and not any(a.boxes)
                   for a in (aux,stage[2] if k==1 else stage[1])):
                candidate_rows=(((),(),()),)*3
        if (not self.eligible(q.numel()//5,(xh-xl,yh-yl,output.shape[1]),candidate_rows,policy_tier)
                or torch.cuda.is_current_stream_capturing() or cute_launch.direct_launch()<2):
            return False
        stream = torch.cuda.current_stream(q.device)
        owner = (threading.get_ident(),stream.cuda_stream)
        if self.stream is None:
            self.stream = owner
        if self.stream != owner:
            return False
        tensors = [q,output,stage[3],rk[1],rk[2]]
        pitches=()
        if input_source is not None:
            from .reference_strided_input import rebindable
            if owned_aux is None or not rebindable(input_source,q):
                return False
            source,pitches=input_source.arguments
            tensors.append(source)

        if owned_aux is not None:
            layout = tuple((tuple((lo,hi) for lo,hi,_ in a),tuple(pitches)) for a,_,pitches in owned_aux)
            for current,partner,_ in owned_aux:
                tensors.extend(view for _,_,view in (*current,*partner))
        else:
            layout = aux.boxes
            tensors.append(aux.data)
            tensors.append((stage[2] if k==1 else stage[1]).data)
        mode = (k,energy_cute.fast_division_enabled(),energy_cute.fast_division_active(),policy_tier)
        entry = self.entries.get(mode)
        if entry is not None and entry.disabled:
            return False
        try:
            operands = _Operands(tensors)
            signature = (operands.signature,layout,tuple(rk[4:]),pitches,self._fixed(q,operands))
            if entry is None:
                # Run the real operator once to warm its math, metrics and ABI.
                self.entries[mode] = _Entry(signature)
                return False
            if signature != entry.signature:
                return False
            if entry.plan is None:
                scratch=None
                if (os.getenv('PCC_CARTESIAN_RHS_GRAPH_SHARED_PREPARE')=='1'
                        and os.getenv('PCC_CUTE_PRESSURE_RECOMPUTE')=='1'
                        and os.getenv('PCC_CUTE_STORED_STRESS')=='1'):
                    from .graph_prepare_scratch import PrepareScratch
                    if self.prepare_workspace is None:
                        self.prepare_workspace=PrepareScratch(q)
                    if self.prepare_workspace.matches(q):
                        scratch=self.prepare_workspace
                entry.plan = _BoundGraph(fn,operands,stream,q.device,scratch)
                self.captures += 1
            if not entry.plan.bind(operands):
                return False
        except (OSError,ValueError,RuntimeError,AttributeError,subprocess.SubprocessError) as exc:
            # Neither graph capture nor parameter update has executed a kernel.
            # A launch error must propagate; replay cannot be safely repeated.
            self.last_failure = str(exc)
            if entry is not None:
                entry.disabled = True
            return False
        if entry.plan.conditional is None:
            entry.plan.graph.replay()
        else:
            entry.plan.conditional.replay()
            self.conditional_replays += 1
        self.binds += 1
        return True
