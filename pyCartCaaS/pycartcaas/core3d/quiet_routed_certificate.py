"""Certify a native RHS stencil from its completed face/edge exchange on the local device."""
from itertools import pairwise,product
from math import prod
from types import CodeType
import torch


def _native_receives(solver,halo,field):
    from .rhs_halo import RhsHaloExchange,_Face,face_regions
    layout=solver.layout
    if (type(halo) is not RhsHaloExchange or halo.layout is not layout or halo.out is not field
            or tuple(field.shape)!=tuple(halo.shape) or halo._out_begin!=field.data_ptr()
            or getattr(halo,'_face_pipeline',None) is not None or getattr(halo,'_ipc_export_memory',None) is not None
            or bool(layout.periodic) or not field.is_contiguous()
            or len(halo.sweeps)!=3):
        return False
    if getattr(getattr(solver,"_quiet_transverse_rhs",None),"cached_receive_geometry",False):
        from .quiet_receive_geometry import verify
        return verify(halo,field,_Face,face_regions)
    for axis,sweep in enumerate(halo.sweeps):
        faces=sweep[0]
        if set(faces)!={s for s in (-1,1) if layout.peer(axis,s) is not None}:
            return False
        for side,face in faces.items():
            expected=face_regions(layout,axis,side)
            if type(face) is not _Face or len(face.pieces)!=len(expected):
                return False
            for (_,sl),(_,target,_,_) in zip(expected,face.pieces):
                recorded=field[(slice(None),*sl)]
                if recorded.data_ptr()!=target.data_ptr() or recorded.shape!=target.shape or recorded.stride()!=target.stride():
                    return False
    return True


def first_gap(origin,shape,sizes):
    """Count missing cell addresses and select the earliest in native ZYX order."""
    spans=[(start,start+n) for start,n in zip(origin,shape)]
    cuts=[sorted({lo,hi}|{c for c in (-6,-3,0,n,n+3,n+6) if lo<c<hi})
          for (lo,hi),n in zip(spans,sizes)]
    missing=[]
    for part in product(*(pairwise(v) for v in cuts)):
        d=[max(-a,a-n+1,0) for (a,_),n in zip(part,sizes)]
        if sum(x>0 for x in d)>2 or (sum(x>0 for x in d)==2 and max(d)>3):
            missing.append(part)
    if not missing:return 0,None
    box=min(missing,key=lambda p:tuple(a for a,_ in reversed(p)))
    return sum(prod(b-a for a,b in p) for p in missing),tuple(a-s for (a,_),s in zip(box,origin))


def scan(quiet,view,origin,sizes,flag):
    from .quiet_routed_triton import certify_published
    nz,ny,nx=view.shape[1:]
    certify_published[(((nx+31)//32)*((ny+7)//8),nz)](
        view,flag,ny,nx,*view.stride()[:3],*origin,*sizes,*quiet.ref_bits,BX=32,BY=8,EXACT=quiet.exact_words)


class RoutedVerdicts:
    def __init__(self,quiet,stage,field,layout,candidates):
        self.quiet=quiet
        self.stage=stage
        self.field=field
        self.sizes=tuple(b-a for a,b in layout.bounds)
        self.global_start=tuple(a for a,_ in layout.bounds)
        self.candidates=candidates
        self.lease=None
        self.batch_answers=None
        self.batch_version=None

    def _flag(self,evaluate,view,origin,flag):
        if self.lease is None or not self.lease.scan(self.quiet,self.stage,self.field,evaluate,flag):
            scan(self.quiet,view,origin,self.sizes,flag)

    def prefetch(self,groups,version):
        from .quiet_transverse_batch import _signature,_version
        self.batch_answers=None
        self.batch_version=None
        records=[]
        for evaluate,view in groups:
            entry=self.candidates.get(evaluate)
            if entry is None or view.shape[1]>65535 or _signature(view)!=_signature(entry[0]):
                return None
            records.append((evaluate,view,entry[1]))
        if len(records)<2 or version is None or _version(self.field)!=version:
            return None
        flags=self.field.new_zeros(len(records),dtype=torch.int32)
        for i,(evaluate,view,origin) in enumerate(records):
            self._flag(evaluate,view,origin,flags[i])
        values=flags.cpu().tolist()
        if _version(self.field)!=version:
            return None
        self.batch_answers={(ev,_signature(v)):value==0 for (ev,v,_),value in zip(records,values)}
        self.batch_version=version
        self.quiet.phase_groups+=1
        self.quiet.phase_views+=len(records)
        self.quiet.phase_counts["routed-final"]=self.quiet.phase_counts.get("routed-final",0)+1
        return self

    def eligible(self,quiet,stage,field,evaluate,view):
        record=self.candidates.get(evaluate)
        if (quiet is not self.quiet or stage is not self.stage or field is not self.field or record is None
                or not quiet.scannable(view) or view.shape[1]>65535):
            return quiet.eligible(view)
        expected,origin=record
        if (view.data_ptr()!=expected.data_ptr() or view.shape!=expected.shape or view.stride()!=expected.stride()):
            return quiet.eligible(view)
        if quiet.routed_witness is not None and evaluate not in quiet.routed_witness:
            n,pt=first_gap(origin,tuple(reversed(view.shape[1:])),self.sizes)
            key=None if pt is None else tuple(a+v+b for a,v,b in zip(origin,pt,self.global_start))
            words=None if pt is None else [hex(int(v)&0xffffffffffffffff) for v in
                view[(slice(None),*reversed(pt))].view(torch.int64).cpu().tolist()]
            quiet.routed_witness[evaluate]=dict(owned_offset=origin,first_global_xyz=key,omitted_cells=n,actual_words=words)
        result=None
        if self.batch_answers is not None:
            from .quiet_transverse_batch import _signature,_version
            if _version(field)==self.batch_version:
                result=self.batch_answers.pop((evaluate,_signature(view)),None)
            if result is None:
                quiet.phase_fallback+=1
            else:
                quiet.phase_used+=1
        if (result is None and getattr(quiet, "negative_witnesses", None) is not None
                and self.lease is None and self.batch_answers is None and view[0].numel() < 2**31):
            from .quiet_negative_witness import check
            result = check(quiet, evaluate, view, origin, self.sizes)
        if result is None:
            if quiet.bad is None:quiet.bad=view.new_empty((),dtype=torch.int32)
            quiet.bad.zero_()
            self._flag(evaluate,view,origin,quiet.bad)
            result=not bool(quiet.bad.item())
        quiet.attempts+=1
        quiet.hits+=int(result)
        quiet.routed_checks+=1
        quiet.routed_hits+=int(result)
        return result


def final_phase(solver,quiet,stage,field,q,out,aux,ahead,precalculated):
    from .energy_cute import fast_division_active
    from .cartesian import CartesianSolver3D
    from .quiet_transverse_rhs import QuietTransverseRHS
    from .pml import make_compiled_pml_rhs
    from .quiet_transverse_batch import _writable_storage
    cfg=solver.config
    if (type(quiet) is not QuietTransverseRHS or not quiet.evaluators or fast_division_active()
            or ahead is not None or precalculated or getattr(solver,'_active_next_halo',None) is not None
            or getattr(solver,'_flow_rk_base',None) is None or solver._rhs_copy_patches is not None
            or not q.is_cuda or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream(q.device).cuda_stream!=quiet.stream
            or not (cfg.ns_flag and cfg.viscous_scheme=='energy_stable' and cfg.les_model in ('none','wale')
                    and cfg.compile_rhs and cfg.fused_energy_kernels and cfg.energy_kernel_backend=='cute_dsl')):
        return None
    for name in ('_rhs_stage','_evaluate_rhs_tile','_project','_farfield','_farfield_aux','_validate_stage','_validate_coupled'):
        if getattr(getattr(solver,name,None),'__func__',None) is not getattr(CartesianSolver3D,name):return None
    for name in ('eligible','joint','spatial_input','update'):
        if getattr(getattr(quiet,name,None),'__func__',None) is not getattr(QuietTransverseRHS,name):return None
    wall=getattr(solver,'ib',None)
    if wall is not None:
        from .brick_wall import RotorWallOwners
        if (type(wall) is not RotorWallOwners or getattr(wall.apply,'__func__',None) is not RotorWallOwners.apply
                or getattr(wall._project,'__func__',None) is not RotorWallOwners._project):return None
    native=_native_receives(solver,solver._volume_halo,field)
    if not native or _writable_storage(field,(out,aux.data,*(a.data for a in stage[1:3] if a is not None))):
        return None
    layout=solver.layout
    pad=layout.padded_bounds(6)
    natives=tuple(v for v in make_compiled_pml_rhs.__code__.co_consts if isinstance(v,CodeType) and v.co_name=='evaluate')
    candidates={}
    for ev,*rest in solver._rhs_tiles:
        if ev not in quiet.evaluators or rest[-1] is not None:continue
        if getattr(ev,'__code__',None) not in natives:return None
        sl=rest[4]
        view=field[sl]
        origin=tuple(s.start+p[0]-owned[0] for s,p,owned in zip(reversed(sl[1:]),pad,layout.bounds))
        if view.stride(-1)==1 and view.dtype==torch.float64:candidates[ev]=(view,origin)
    return RoutedVerdicts(quiet,stage,field,layout,candidates) if candidates else None
