"""Partition a directional grid by the exact finite metric footprint of its thread blocks."""
from functools import lru_cache
from inspect import signature
from itertools import groupby

import numpy as np
import torch

_CACHE={}


def classify(values, first, length, span, h, radius=6):
    """(first CTA, count, uniform h) with the same padded rows as the full native launch."""
    n=len(values)
    if n<span+2*radius or length<=span or length+first>n:
        return ()
    origins=first+np.arange((length+span-1)//span)*span
    footprint=(origins[:,None]+np.arange(-radius,span+radius)[None,:])%n
    regular=np.all(values[footprint]==h,axis=1)
    if not regular.any():
        return ()
    runs=[]
    for flag,group in groupby(enumerate(regular),key=lambda item:bool(item[1])):
        indices=[idx for idx,_ in group]
        runs.append((indices[0],len(indices),flag))
    # Many isolated short plateaus incur extra launches without a useful regular slab.
    return tuple(runs) if len(runs)<=5 else ()


def plan(metric,first,length,span,h):
    capturing=metric.is_cuda and torch.cuda.is_current_stream_capturing()
    try:version=metric._version
    except RuntimeError:return ()
    if capturing:
        from .cute_launch import private_graph_capture
        if not private_graph_capture():return ()
    cache_key=(metric.device,metric.data_ptr(),metric.numel())
    record=_CACHE.get(cache_key)
    if record is None or record[1]!=version:
        if capturing:return ()
        host=metric.detach().cpu().reshape(-1).numpy().copy()
        record=(metric,version,host,{})
        if len(_CACHE)>=512:_CACHE.clear()
        _CACHE[cache_key]=record
    key=(first,length,span,h)
    if key not in record[3]:
        if capturing:return ()
        record[3][key]=classify(record[2],first,length,span,h)
    return record[3][key]


@lru_cache(maxsize=4)
def positions(builder):
    return {name:i for i,name in enumerate(signature(builder).parameters)}


def dispatch(runs,axis,h,contract,flags,device,aligns,direct,args,scalars,stream,builder,entries,cute_launch):
    indices=positions(builder)
    gridaxis=axis
    if axis==2 and flags[indices['GRIDZ']]:
        gridaxis=0 if flags[indices['GORD']]==1 else 1
    for offset,count,uniform in runs:
        specific=list(flags)
        specific[indices['CTA_OFFSET']]=offset
        specific[indices['METRIC_INV']]=1./h if uniform else 0.
        specific[indices['CONTRACT_HYPER']]=contract if uniform else 0
        specific[indices['LOCAL_HYPER_INV']]=0.
        specific[indices['CONSTANT_MU']]=False
        key=(str(device),tuple(specific),aligns,direct)
        grid=list(scalars[-3:]);grid[gridaxis]=count
        local=(*scalars[:-3],*grid)
        entry=entries.get(key)
        if entry is None:
            entry=entries[key]=cute_launch.compile_launcher(builder(*specific),args,aligns,local,stream,direct)
        cute_launch.invoke(entry,args,local,stream,direct)
