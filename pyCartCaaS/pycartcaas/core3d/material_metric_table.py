"""Exact common-viscosity quotients for a versioned, one-dimensional Cartesian metric."""
from collections import OrderedDict
from math import isfinite

import numpy as np
import torch

_CACHE=OrderedDict()


def case_words(config):
    mu=float(config.viscosity)
    if config.viscosity_law=='sutherland':
        tref=float(config.temperature_ref)
        s=float(config.sutherland_temperature)
        if not (2.**-64<tref<2.**64 and 0.<=s<2.**64):
            return ()
        summed=tref+s
        mu=(mu*summed)/summed
    elif config.viscosity_law!='constant':
        return ()
    den=(float(config.gamma)-1.)*float(config.prandtl)
    if not (2.**-64<mu<2.**64 and 2.**-40<den<2.**40):
        return ()
    return (mu,den,mu/den)


def values(metric,length,correction,unit_mu):
    from .energy_metric_table import table_values
    h=np.ascontiguousarray(metric,dtype=np.float64).reshape(-1)
    if not isfinite(unit_mu) or not 2.**-64<unit_mu<2.**64:
        return None
    base=table_values(h,length,correction)
    if base is None:
        return None
    face=(h+np.roll(h,-1))*0.5
    return np.concatenate((base,unit_mu/h,unit_mu/face))


def for_launch(metric,length,correction,unit_mu):
    """Preserve the existing four metric regions. Two added rows hold cell and face quotients."""
    capturing=metric.is_cuda and torch.cuda.is_current_stream_capturing()
    # A CUDA graph can outlive this cache. Its ordinary kernel continues to read
    # its original metric pointer during replay.
    if capturing:
        return None
    try:
        version=metric._version
    except RuntimeError:
        return None
    owner=metric
    while owner._base is not None:
        owner=owner._base
    key=(metric.device,id(owner),metric.data_ptr(),metric.numel(),length,correction,unit_mu)
    hit=_CACHE.get(key)
    if hit is None or hit[1]!=version:
        host=values(metric.detach().cpu().numpy(),length,correction,unit_mu)
        # Blocking copy from ordinary host memory completes before the table is published.
        table=None if host is None else torch.from_numpy(host).to(metric.device,non_blocking=False)
        hit=(owner,version,table)
        _CACHE[key]=hit
        if len(_CACHE)>1024:
            _CACHE.popitem(last=False)
    _CACHE.move_to_end(key)
    table=hit[2]
    if table is not None and table.is_cuda and not capturing:
        table.record_stream(torch.cuda.current_stream(table.device))
    return table
