"""Disjoint z bands of the unchanged separable sixth-difference filter."""
from __future__ import annotations


def _write_z_band(source,result,sigma,source_start,target_start,count):
    """Identical arithmetic to numerics_gpu.filter_axis, without wrapped edges."""
    center=source[:,source_start:source_start+count]
    def shifted(offset):return source[:,source_start+offset:source_start+offset+count]
    high=(20*center-15*(shifted(-1)+shifted(1))+
          6*(shifted(-2)+shifted(2))-(shifted(-3)+shifted(3)))/64
    result[:,target_start:target_start+count].copy_(center-sigma*high)
    return result


def make_z_filter_regions(layout,sigma,*,compiled=False):
    """Interior needs no received halo; each edge kernel writes just3 planes."""
    n=layout.local_nz;g=layout.halo_width;r=3
    if n<=2*g:raise ValueError('Small slabs must use the synchronous filter path')
    def interior(q,result):return _write_z_band(q,result,sigma,r,r,n-2*r)
    def lower(padded,result):return _write_z_band(padded,result,sigma,g,0,r)
    def upper(padded,result):return _write_z_band(padded,result,sigma,g+n-r,n-r,r)
    functions=(interior,lower,upper)
    if compiled:
        import torch
        functions=tuple(torch.compile(f,fullgraph=True) for f in functions)
    return functions
