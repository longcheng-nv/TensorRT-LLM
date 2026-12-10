"""Reusable binary64 Cartesian divisors and exact CTA classification."""
from collections import OrderedDict
from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch


_TABLES = OrderedDict()
_RADIUS = 6


@lru_cache(maxsize=8192)
def one_correction(divisor):
    """Sufficient rational proof that one FP64 residual correction rounds x/d exactly.

    With r=RN(1/d), delta=|1-r*d|, u=2^-53, and y=x/d, q=RN(x*r)
    differs from y by at most |y|*(u+delta+u*delta). Rounding the FMA
    residual introduces at most u*|x-q*d|+2^-1075. Thus the exact
    argument of the correcting FMA has relative error bounded below.
    In units of y's normal binade spacing the exact ratio has an odd
    denominator dividing the odd significand of d. Its distance from a
    rounding midpoint is at least 1/(2*odd). The strict test covers
    ordinary x in [2^-900,2^900]. The native rare path handles the rest.
    """
    if not 2.0**-80 < divisor < 2.0**80:
        return False
    d=Fraction(float(divisor))
    reciprocal=Fraction(1.0/float(divisor))
    delta=abs(1-reciprocal*d)
    u=Fraction(1,2**53)
    odd=d.numerator//(d.numerator & -d.numerator)
    error=(u+delta+u*delta)*(delta+u*(1+delta)) + Fraction(1,2**175)*(1+delta)
    return error*(2**53)*2*odd<1


def table_values(h, length, correction=1):
    """Return the original cells, RN cell/face reciprocals and the native CTA vote."""
    h = np.ascontiguousarray(h, dtype=np.float64).reshape(-1)
    if not h.size or np.any(~((h > 2.0**-80) & (h < 2.0**80))):
        return None
    face = 0.5 * (h + np.roll(h, -1))
    # In this range the fused remainder r*h-1 vanishes exactly iff h is a
    # binary power of two. Count only faces whose values the native CTA votes.
    non_dyadic = np.frexp(h)[0] != 0.5
    non_dyadic_face = np.frexp(face)[0] != 0.5
    starts = np.arange(h.size)
    vote = np.zeros(h.size, dtype=np.bool_)
    for shift in range(-_RADIUS, length + _RADIUS):
        vote |= non_dyadic[(starts+shift) % h.size]
    for shift in range(2-_RADIUS, length+2):
        vote |= non_dyadic_face[(starts+shift) % h.size]
    flags=vote.astype(np.float64)
    cell_r,face_r=1.0/h,1.0/face
    if correction==4:
        # Preserve the native mixed-CTA vote. A negative stored reciprocal
        # means that the original, finite divisor was an exact power of two.
        cell_r=np.where(non_dyadic,cell_r,-cell_r)
        face_r=np.where(non_dyadic_face,face_r,-face_r)
    elif correction>=2:
        cell_ok=np.array([one_correction(float(v)) for v in h])
        face_ok=np.array([one_correction(float(v)) for v in face])
        if correction==2:
            safe=np.ones(h.size,dtype=np.bool_)
            for shift in range(-_RADIUS,length+_RADIUS):
                safe &= cell_ok[(starts+shift)%h.size]
            for shift in range(2-_RADIUS,length+2):
                safe &= face_ok[(starts+shift)%h.size]
            flags[vote&safe]=2.0
        else:
            cell_r=np.where(cell_ok,-cell_r,cell_r)
            face_r=np.where(face_ok,-face_r,face_r)
    return np.concatenate((h,cell_r,face_r,flags))


def for_launch(metric, length, correction=1):
    """Read a new metric version once. Generic graphs always read the live metric."""
    capturing = metric.is_cuda and torch.cuda.is_current_stream_capturing()
    if capturing:
        from .cute_launch import private_graph_capture
        if not private_graph_capture():
            return None
    try:
        version = metric._version
    except RuntimeError:
        return None
    key = (metric.device, metric.data_ptr(), metric.numel(), length, correction)
    cached = _TABLES.get(key)
    if cached is None or cached[1] != version:
        if capturing:
            return None
        values = table_values(metric.detach().cpu().numpy(), length, correction)
        table = None if values is None else torch.from_numpy(values).to(metric.device)
        owner_stream = torch.cuda.current_stream(metric.device).cuda_stream if metric.is_cuda else None
        cached = (metric, version, table, owner_stream)
        _TABLES[key] = cached
        if len(_TABLES)>1024:
            _TABLES.popitem(last=False)
    _TABLES.move_to_end(key)
    _,_,table,owner = cached
    if table is not None and table.is_cuda and not capturing:
        stream = torch.cuda.current_stream(table.device)
        if stream.cuda_stream != owner:
            table.record_stream(stream)
    return table
