"""Match observed CuTe calls to actual CUDA graph nodes before omitting any work."""
import ctypes
from functools import lru_cache


@lru_cache(maxsize=1)
def _driver():
    lib=ctypes.CDLL('libcuda.so.1')
    pointer=ctypes.c_void_p
    size=ctypes.c_size_t
    lib.cuStreamGetCaptureInfo_v3.argtypes=[pointer,ctypes.POINTER(ctypes.c_int),pointer,pointer,
            ctypes.POINTER(ctypes.POINTER(pointer)),pointer,ctypes.POINTER(size)]
    lib.cuGraphGetRootNodes.argtypes=[pointer,ctypes.POINTER(pointer),ctypes.POINTER(size)]
    lib.cuGraphNodeGetType.argtypes=[pointer,ctypes.POINTER(ctypes.c_int)]
    lib.cuGraphNodeGetDependentNodes_v2.argtypes=[pointer,ctypes.POINTER(pointer),pointer,ctypes.POINTER(size)]
    return lib


def _check(code,op):
    if code:
        raise RuntimeError(f'{op} failed with CUDA error {code}')


def capture_tip(stream):
    """A single stream must have at most one dependency for its next captured operation."""
    pointer=ctypes.c_void_p
    status=ctypes.c_int()
    deps=ctypes.POINTER(pointer)()
    count=ctypes.c_size_t()
    code=_driver().cuStreamGetCaptureInfo_v3(int(stream),ctypes.byref(status),None,None,
            ctypes.byref(deps),None,ctypes.byref(count))
    _check(code,'cuStreamGetCaptureInfo_v3')
    if status.value!=1 or count.value>1:
        raise ValueError(f'Unexpected capture status {status.value} with {count.value} tips')
    return int(deps[0]) if count.value else None


def chain(graph):
    lib=_driver()
    integer=ctypes.c_size_t()
    _check(lib.cuGraphGetRootNodes(graph,None,ctypes.byref(integer)),'graph roots')
    if integer.value!=1:
        raise ValueError(f'Expected a single graph root, found {integer.value}')
    current=ctypes.c_void_p()
    _check(lib.cuGraphGetRootNodes(graph,ctypes.byref(current),ctypes.byref(integer)),'graph root')
    nodes=[]
    while current.value is not None:
        typ=ctypes.c_int()
        _check(lib.cuGraphNodeGetType(current,ctypes.byref(typ)),'graph node type')
        nodes.append((current.value,typ.value))
        count=ctypes.c_size_t()
        get=lib.cuGraphNodeGetDependentNodes_v2
        _check(get(current,None,None,ctypes.byref(count)),'graph children')
        if not count.value:
            break
        if count.value!=1:
            raise ValueError(f'Expected one graph path, found {count.value} children')
        child=ctypes.c_void_p()
        _check(get(current,ctypes.byref(child),None,ctypes.byref(count)),'graph child')
        current=child
    return nodes


def locate(nodes,transitions,first,stop):
    """Preserve unobserved prefix/suffix kernels. Require exact native calls within the IF."""
    if not 0<=first<stop<len(transitions):
        raise ValueError('Invalid observed region')
    # CU_GRAPH_NODE_TYPE_KERNEL=0, CU_GRAPH_NODE_TYPE_EMPTY=5.
    if any(t not in (0,5) for _,t in nodes):
        raise ValueError(f'Unsupported graph node types {[t for _,t in nodes]}')
    ordinal={node:i for i,(node,_) in enumerate(nodes)}
    kernels=[node for node,kind in nodes if kind==0]
    idx={node:i for i,node in enumerate(kernels)}
    observed=[]
    for before,after in transitions:
        start=-1 if before is None else ordinal[before]
        finish=ordinal[after]
        emitted=[node for node,kind in nodes[start+1:finish+1] if kind==0]
        if len(emitted)!=1:
            raise ValueError(f'One observed CuTe launch emitted {len(emitted)} kernels, original positions {start} to {finish}')
        observed.append(idx[emitted[0]])
    if observed!=sorted(set(observed)):
        raise ValueError(f'CUDA graph order differs from the CuTe call sequence {observed}')
    body=observed[first:stop]
    if body!=list(range(body[0],body[-1]+1)):
        raise ValueError(f'Unobserved kernel inside a candidate IF region: {observed} of {len(kernels)}')
    return len(kernels),body[0],body[-1]+1,observed
