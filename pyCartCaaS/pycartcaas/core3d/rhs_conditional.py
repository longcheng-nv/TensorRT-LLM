"""A stream-ordered IF around five private RHS kernels with a common exact early return."""
import ctypes
from functools import lru_cache
import os

import torch


def _conditional_library():
    """Build once per host ABI and toolkit. An explicit, prebuilt shim takes precedence."""
    override=os.getenv('PCC_CUDA_RHS_CONDITIONAL_LIBRARY')
    if override:
        return override
    import fcntl
    from hashlib import sha256
    from pathlib import Path
    import platform
    import subprocess
    import tempfile

    toolkit=Path(os.environ.get('CUDA_HOME','/usr/local/cuda'))
    source=Path(__file__).with_name('native')/'rhs_conditional.cu'
    compiler=toolkit/'bin/nvcc'
    inputs=[source.read_bytes(),platform.machine().encode(),
            subprocess.check_output([str(compiler),'--version'])]
    for name in ('cuda.h','cuda_runtime.h','cuda_runtime_api.h','driver_types.h'):
        inputs.append((toolkit/'include'/name).read_bytes())
    tag=sha256(b'\x00'.join(inputs)).hexdigest()[:32]
    cache=Path(tempfile.gettempdir())/f'pycart-conditional-{os.getuid()}'
    cache.mkdir(mode=0o700,exist_ok=True)
    target=cache/f'{tag}.so'
    with (cache/f'{tag}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                library=Path(work)/'rhs_conditional.so'
                subprocess.run([str(compiler),'-std=c++17','-O2','-arch=sm_90','-rdc=true',
                                '-Xcompiler=-fPIC','-shared',str(source),f'-L{toolkit}/lib64/stubs',
                                '-lcuda','-o',str(library)],check=True,capture_output=True)
                library.replace(target)
    return str(target)


@lru_cache(maxsize=1)
def _driver():
    lib = ctypes.CDLL(_conditional_library())
    word, ptr = ctypes.c_size_t, ctypes.c_void_p
    lib.pcc_conditional_make.argtypes = [word, word, word, word, ptr, ptr, ctypes.c_char_p, word]
    lib.pcc_conditional_make.restype = ptr
    lib.pcc_conditional_launch.argtypes = [ptr, word]
    lib.pcc_conditional_launch.restype = ctypes.c_int
    lib.pcc_conditional_free.argtypes = [ptr]
    lib.pcc_conditional_free.restype = None
    return lib


class FixedConditionalGraph:
    """Retain the captured storage. This executable is valid only for those precise addresses."""
    def __init__(self, graph, count, first, stop, flag, audit=None):
        if (not flag.is_cuda or flag.dtype != torch.float64 or flag.numel() != 1 or
                (audit is not None and (audit.device != flag.device or audit.dtype != torch.int64 or
                                        audit.numel() != 2 or not audit.is_contiguous()))):
            raise ValueError('Invalid whole-state flag or audit buffer')
        self.graph, self.flag, self.audit = graph, flag, audit
        self.lib = _driver()
        self.ptr = None
        error = ctypes.create_string_buffer(512)
        self.ptr = self.lib.pcc_conditional_make(graph.raw_cuda_graph(), count, first, stop,
                        flag.data_ptr(), audit.data_ptr() if audit is not None else 0, error, len(error))
        if not self.ptr:
            raise RuntimeError(error.value.decode())

    def replay(self):
        stream = torch.cuda.current_stream(self.flag.device)
        status = self.lib.pcc_conditional_launch(self.ptr, stream.cuda_stream)
        if status:
            raise RuntimeError(f'cudaGraphLaunch on conditional RHS returned {status}')

    def __del__(self):
        if getattr(self, 'ptr', None):
            self.lib.pcc_conditional_free(self.ptr)


class CaptureRoles:
    """Accept only the scan, two reductions and six native kernels with the same verdict."""
    expected = ('scan', 'reduce_groups', 'reduce_final', 'prepare_A', 'prepare_B',
                'direction_x', 'direction_y', 'direction_z', 'joint_pml')

    def __init__(self, operands):
        self.operands = operands
        self.tags = []
        self.storage = None
        self.words = None
        self.transitions = []
        self.error = None

    def observe(self, gate, args, scalars):
        if gate is None:
            self.tags.append(None)
            return
        name, slot = gate
        self.tags.append(name)
        flags = args.tensors[slot]
        address = args.addresses[slot]
        if (flags.dtype != torch.float64 or flags.data_ptr() != address or not flags.is_contiguous()
                or self.operands.locate(address) is not None):
            self.tags[-1] = None
            return
        if name in ('scan','strided_scan'):
            self.storage = flags
            self.words = (scalars[0]+31)//32
        if self.storage is None or self.storage.data_ptr() != address:
            self.tags[-1] = None

    def launch(self, entry, args, scalars, stream):
        from .rhs_conditional_bounds import capture_tip
        if self.error is not None:
            return entry.invoke(args,scalars,stream)
        self.observe(getattr(entry,'reference_gate',None),args,scalars)
        try:
            before=capture_tip(stream)
        except (OSError,AttributeError,RuntimeError,ValueError) as exc:
            self.error=str(exc)
        result=entry.invoke(args,scalars,stream)
        if self.error is None:
            try:
                self.transitions.append((before,capture_tip(stream)))
            except (OSError,AttributeError,RuntimeError,ValueError) as exc:
                self.error=str(exc)
        return result

    def finish(self, graph):
        if self.error is not None:
            raise ValueError(self.error)
        tags = tuple(self.tags)
        expected = self.expected
        if not (tags == expected or tags == ('strided_scan',*expected[1:])):
            return None
        flat = self.storage.view(-1)
        if self.words+2 >= flat.numel():
            return None
        from .rhs_conditional_bounds import chain,locate
        count,first,stop,_=locate(chain(graph.raw_cuda_graph()),self.transitions,3,8)
        return MappedConditionalGraph(graph,count,first,stop,flat[self.words+2])


class MappedConditionalGraph(FixedConditionalGraph):
    """Use the original dual-capture proof for every dynamic pointer in either graph body."""
    def __init__(self, graph, count, first, stop, flag):
        super().__init__(graph,count,first,stop,flag)
        word = ctypes.c_uint64
        pointer = ctypes.POINTER(word)
        self.lib.pcc_conditional_nodes.argtypes = [ctypes.c_void_p,pointer,pointer,ctypes.c_size_t]
        self.lib.pcc_conditional_nodes.restype = word
        self.lib.pcc_conditional_update.argtypes = [ctypes.c_void_p,ctypes.c_char_p,ctypes.c_size_t]
        self.lib.pcc_conditional_update.restype = ctypes.c_int
        self.original = (word*count)()
        self.relocated = (word*count)()
        self.executable = self.lib.pcc_conditional_nodes(self.ptr,self.original,self.relocated,count)
        if not self.executable:
            raise RuntimeError('Unable to recover the conditional graph nodes for pointer binding')
        self.definition_mode = False

    def bind(self, controller, operands):
        native = controller.lib.graph_roles_apply_mapped
        word = ctypes.c_uint64
        pointer = ctypes.POINTER(word)
        native.argtypes = [ctypes.c_void_p,word,pointer,ctypes.c_size_t,pointer,pointer,
                           ctypes.c_size_t,ctypes.c_int,ctypes.c_char_p,ctypes.c_size_t]
        native.restype = ctypes.c_int
        def apply(definition):
            return native(controller.pointer,self.executable,operands.addresses,len(operands.starts),
                          self.original,self.relocated,len(self.original),definition,controller.error,len(controller.error))
        if not self.definition_mode:
            result = apply(False)
            if result == 0:
                return True
            if result == 2:
                return False
            # Some CUDA versions cannot patch a child kernel in the executable.
            # Updating the original definition and checking the complete executable
            # update includes both paths. A rejected update never gets replayed.
            self.definition_mode = True
        result = apply(True)
        if result == 2:
            return False
        if result or self.lib.pcc_conditional_update(self.ptr,controller.error,len(controller.error)):
            raise RuntimeError(controller.error.value.decode())
        return True
