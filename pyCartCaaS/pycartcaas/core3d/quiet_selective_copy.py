"""Deferred padded-owner materialization for native deep/shell schedules and certified delayed leaves."""
from itertools import chain
from functools import lru_cache
from math import prod
import torch

from . import quiet_copy_certificate as bitmap
from .quiet_fused_copy import scan
from .quiet_copy_geometry import clip,omitted
from .quiet_skin_copy import _stamp,_native_sends,joint_for_owner,received_rectangles


def shifted(box,origin):
    return tuple((a-c,b-c) for (a,b),(c,_) in zip(box,origin))


def relative_box(sl,origin):
    return tuple((s.start+c,s.stop+c) for s,(c,_) in zip(reversed(sl[1:]),origin))


def _slices(box):
    return (slice(None),*(slice(a,b) for a,b in reversed(box)))


class SelectiveOwnerLease:
    def __init__(self,solver,quiet,q,stage,proof,entries,missing):
        self.solver=solver;self.quiet=quiet;self.q=q;self.stage=stage
        self.field=proof.field;self.halo=solver._volume_halo
        self.version=_stamp(q);self.proof=proof;self.entries=entries;self.missing=missing
        self.device_boxes=tuple(tuple(chain.from_iterable(shifted(b,solver.layout.bounds))) for b in missing)
        self.bitmap=None;self.examined=set();self.busy=False
        self.words=5*sum(prod(h-l for l,h in b) for b in missing)

    def copy_owned(self,halo,q):
        if (halo is not self.halo or q is not self.q or self.bitmap is not None or self.busy
                or _stamp(q)!=self.version or torch.cuda.is_current_stream_capturing()):
            return False
        validated = getattr(self.solver, '_validated_owner', None)
        flags = None if validated is None else validated.take(q, self.stage[0])
        self.busy = True
        owned = self.field[(slice(None), *halo.owned)]
        if flags is None:
            flags = bitmap.allocate(q)
            bitmap.copy(q, owned, flags, self.quiet.ref_bits, omit=self.device_boxes, exact=self.quiet.exact_words)
        else:
            from .quiet_validated_owner import copy_required
            copy_required(q, owned, self.device_boxes)
        torch.autograd.graph.increment_version(self.field)
        q.record_stream(torch.cuda.current_stream(q.device))
        self.bitmap=flags;self.quiet.selective_copies+=1
        return True

    def restore(self):
        if self.busy:
            self.field[(slice(None),*self.halo.owned)].copy_(self.q)
            self.busy=False;self.bitmap=None;self.quiet.selective_full_restores+=1

    def exchange(self,q,**options):
        try:return self.halo(q,**options,_owned_transverse=self)
        except BaseException:
            self.restore()
            raise

    def apply(self,tile,direct,field,out,aux,stage,base):
        ev=tile[0];record=self.entries.get(ev)
        if not self.busy or self.bitmap is None or record is None:return False
        if (stage is not self.stage or field is not self.field or _stamp(self.q)!=self.version
                or torch.cuda.current_stream(field.device).cuda_stream!=self.quiet.stream
                or torch.cuda.is_current_stream_capturing()):
            self.restore()
            return False
        current,part,recover=record
        try:
            flag=self.q.new_zeros((),dtype=torch.int32)
            self.bitmap.record_stream(torch.cuda.current_stream(field.device))
            scan(self.quiet,field,self.bitmap,part,flag)
            self.quiet.routed_checks+=1;self.quiet.attempts+=1
            self.examined.add(ev)
            if flag.item()==0:
                self.quiet.routed_hits+=1;self.quiet.hits+=1
                if joint_for_owner(self.solver,tile,direct,self.q,field,out,aux,stage,base,current):
                    self.quiet.selective_leaf_hits+=1
                    return True
            # Each ordinary fallback reads just this halo-extended tile. If
            # its core intersects a delayed piece, materialize that piece first.
            for source,target,words in recover:
                field[target].copy_(self.q[source])
                self.quiet.selective_restored_words+=words
            self.quiet.selective_leaf_fallbacks+=1
            return False
        except BaseException:
            self.restore()
            raise

    def close(self):
        if not self.busy:return
        if self.examined!=self.entries.keys():
            self.restore()
            return
        self.quiet.selective_omitted_words+=self.words
        self.busy=False;self.bitmap=None


def _describe(layout, normal, selected, published):
    owner, pad = layout.bounds, layout.padded_bounds(6)
    missing=omitted(layout,normal)
    if not missing:return (), ()
    descriptions=[]
    for ext in selected:
        inp=shifted(ext,pad)
        inside=clip(ext,owner)
        if inside is None:return (), ()
        outside=tuple(cell for box in published if (cell:=clip(inp,box)) is not None)
        recover=[]
        for box in missing:
            common=clip(box,ext)
            if common is not None:
                recover.append((_slices(shifted(common,owner)),_slices(shifted(common,pad)),5*prod(b-a for a,b in common)))
        descriptions.append(((shifted(inside,owner),outside),tuple(recover)))
    return missing, tuple(descriptions)


_cached_description = lru_cache(maxsize=256)(_describe)


def offer(solver,quiet,stage,q,out,aux,ahead,precalculated):
    from .cartesian import CartesianSolver3D
    from .quiet_routed_certificate import final_phase
    from .quiet_transverse_rhs import QuietTransverseRHS
    halo=solver._volume_halo;layout=solver.layout
    if (not getattr(quiet,'selective_copy',False) or (getattr(quiet,'exact_words',False) and not quiet.exact_copy) or not quiet.routed_cert
            or getattr(quiet,'phase_batch',False) or getattr(quiet,'routed_batch',False)
            or quiet.routed_witness is not None
            or solver._comm_pool is None or not solver.operator_rhs_halo or solver._rhs_copy_patches is not None
            or getattr(solver,'_adaptive_rank_rhs',None) is not None or getattr(solver,'_public_halo',None) is halo
            or getattr(solver._filter_halo,'filter_stage_anchors',()) or getattr(halo,'_viscous_faces',())
            or not hasattr(halo,'out') or halo.out.numel()>=2**31
            or not q.is_contiguous() or q.requires_grad or _stamp(q) is None
            or q.untyped_storage().data_ptr() in (halo.out.untyped_storage().data_ptr(),out.untyped_storage().data_ptr())
            or not all(getattr(getattr(solver,m,None),'__func__',None) is getattr(CartesianSolver3D,m)
                        for m in ('_capture_filter_stage','_exchange','refresh_halos'))
            or not all(getattr(getattr(quiet,m,None),'__func__',None) is getattr(QuietTransverseRHS,m)
                        for m in ('eligible','scan_to','joint'))):
        return None
    from .quiet_transverse_batch import _writable_storage
    if (q.dtype!=torch.float64 or q.device!=halo.out.device or q.dtype!=halo.out.dtype or not q.is_cuda
            or q.shape!=halo.out[(slice(None),*halo.owned)].shape
            or _writable_storage(q,(out,aux.data,*(a.data for a in stage[1:3] if a is not None)))):
        return None
    proof=final_phase(solver,quiet,stage,halo.out,q,out,aux,ahead,precalculated)
    cached = getattr(quiet, "cached_receive_geometry", False)
    if proof is None or not _native_sends(halo, cached=cached):return None
    pad=layout.padded_bounds(6)
    published=received_rectangles(layout, cached=cached);normal=[];selected=[]
    for tile,early in zip(solver._rhs_tiles,solver._rhs_local_tiles):
        ev,_,_,_,_,sl,_,dst,local=tile
        if local is not None:continue
        ext=relative_box(sl,pad);entry=proof.candidates.get(ev)
        if early or entry is None or ev not in quiet.operator:
            normal.append(ext);continue
        view=entry[0];orig=view[quiet.evaluators[ev]];current=q[dst]
        actual=halo.out[(slice(None),*halo.owned)][dst]
        if orig.data_ptr()!=actual.data_ptr() or orig.shape!=current.shape or orig.stride()!=actual.stride():
            normal.append(ext);continue
        selected.append((ev,ext,current))
    if not selected:return None
    describe = _cached_description if cached and getattr(layout, "_geometry", None) is not None else _describe
    missing, descriptions = describe(layout, tuple(normal), tuple(ext for _,ext,_ in selected), published)
    if not missing:
        return None
    entries = {ev: (cur, parts, restore) for (ev, _, cur), (parts, restore) in zip(selected, descriptions)}
    return SelectiveOwnerLease(solver,quiet,q,stage,proof,entries,missing)
