"""Private complete-rank copy and certificate for a single native delayed RHS leaf."""
from math import prod
from functools import lru_cache
import torch


def unneeded_owner_core(layout,width=6):
    return tuple((width if layout.peer(axis,-1) is not None else 0,
                  stop-start-(width if layout.peer(axis,1) is not None else 0))
                 for axis,(start,stop) in enumerate(layout.bounds))


def certify_skin(quiet,layout,field,q,bad):
    from .quiet_skin_triton import certify_and_copy_skin
    out=field[(slice(None),*layout.owned_slices(6))]
    core=unneeded_owner_core(layout)
    if (q.shape!=out.shape or not q.is_contiguous() or not field.is_contiguous() or q.dtype!=torch.float64
            or field.dtype!=q.dtype or field.device!=q.device or q.device!=bad.device
            or bad.dtype!=torch.int32 or bad.numel()!=1 or q.requires_grad or field.requires_grad
            or field.numel()>=2**31 or field.untyped_storage().data_ptr()==q.untyped_storage().data_ptr()
            or not all(hi>lo for lo,hi in core)):
        return False
    _,nz,ny,nx=q.shape
    certify_and_copy_skin[(((nx+255)//256)*ny*nz,)](q.view(torch.int64),out.view(torch.int64),bad,
        ny,nx,q.stride(0),out.stride(0),out.stride(1),out.stride(2),
        *core[0],*core[1],*core[2],*quiet.ref_bits,
        EXACT=getattr(quiet,'exact_words',False),BX=256)
    torch.autograd.graph.increment_version(field)
    return True


def received_rectangles(layout, *, cached=False):
    from .rhs_halo import face_regions
    if cached and getattr(layout, "_geometry", None) is not None:
        return _cached_rectangles(layout, face_regions)
    return _rectangles(layout, face_regions)


def _rectangles(layout, face_regions):
    return tuple(tuple((s.start,s.stop) for s in reversed(target))
                 for axis in range(3) for side in (-1,1) if layout.peer(axis,side) is not None
                 for _,target in face_regions(layout,axis,side))


_cached_rectangles = lru_cache(maxsize=256)(_rectangles)

def check_arrived(quiet,field,boxes,bad):
    from .quiet_fused_copy import schedule
    from .quiet_fused_copy_triton import fused_scan
    if not boxes:
        return
    if getattr(quiet,'exact_words',False) and not getattr(quiet,'exact_copy',False):
        # Preserve the established exact scanner unless fused exact copies are requested.
        for box in boxes:
            quiet.scan_to(field[(slice(None),*(slice(a,b) for a,b in reversed(box)))],bad)
        return
    # The degenerate owner scheduling interval is never addressed. Every CTA
    # belongs to a native receive rectangle; duplicate routed corners are absent.
    _,blocks,segments=schedule(((0,0),(0,0),(0,0)),boxes)
    fused_scan[(blocks,)](field,bad,bad,*field.stride()[:3],1,1,0,1,0,1,0,1,0,segments,*quiet.ref_bits,BLOCK=256,
                          EXACT=getattr(quiet,"exact_words",False))


def matching_owner_leaf(solver,q,proof):
    from .quiet_transverse_rhs import QuietTransverseRHS
    quiet=solver._quiet_transverse_rhs
    native=type(quiet) is QuietTransverseRHS and all(
        getattr(getattr(quiet,m,None),"__func__",None) is getattr(QuietTransverseRHS,m)
        for m in ("eligible","scan_to","joint"))
    if (proof is None or len(solver._rhs_tiles)!=1 or len(proof.candidates)!=1 or not native
            or getattr(solver._filter_halo,'filter_stage_anchors',()) or getattr(solver,'_early_rhs_groups',())
            or getattr(solver,'_pack_rhs_input',False) or getattr(solver,'_rhs_graphs',{})):
        return None
    tile=solver._rhs_tiles[0]
    ev,_,_,_,_,_,_,output,direct=tile
    if direct is not None or ev not in quiet.operator or ev not in proof.candidates:
        return None
    field=proof.field
    padded=proof.candidates[ev][0]
    original=padded[quiet.evaluators[ev]]
    expected=field[(slice(None),*solver.layout.owned_slices(6))]
    if (original.data_ptr()!=expected.data_ptr() or original.shape!=q.shape or original.stride()!=expected.stride()
            or q[output].data_ptr()!=q.data_ptr() or q[output].shape!=q.shape):
        return None
    return tile


def try_joint(solver,q,field,out,aux,stage,base,proof):
    tile=matching_owner_leaf(solver,q,proof)
    if (tile is None or q.requires_grad or not q.is_contiguous() or
            q.untyped_storage().data_ptr() in (field.untyped_storage().data_ptr(),out.untyped_storage().data_ptr(),
                aux.data.untyped_storage().data_ptr(),stage[2].data.untyped_storage().data_ptr())):
        return False
    return joint_for_owner(solver,tile,solver._rhs_direct_z[0],q,field,out,aux,stage,base,q)


def joint_for_owner(solver,tile,direct,q,field,out,aux,stage,base,current):
    ev,aux_in,aux_base,aux_target,pairs,slices,interior,dst,_=tile
    k,rollback_pml,target,dt=stage
    shape=aux_in.owned_shape
    rhs=solver._rhs_storage[:prod(shape)].view(shape) if direct is None else out[:,direct]
    view=field[slices]
    plan=solver._owned_pml_plans.get(ev)
    rows=None
    if plan is not None and ev.owned_pml_available():
        rows=plan.bind(aux,rollback_pml,target,k,view,rhs,dt,out,base,q)
    if rows is None:
        if pairs or any(aux_in.boxes):
            return False
        rows=(((),(),()),)*3
    tile_stage=(k,None if k==1 else aux_base,aux_target if k==1 else aux_in,dt)
    quiet=solver._quiet_transverse_rhs
    if not quiet.joint(ev,view,interior,rhs,out[dst],base[dst],tile_stage,rows,separate_current=current):
        return False
    if plan is not None:
        solver._owned_pml_calls+=1
        solver._owned_pml_saved_words+=(2 if k==1 else 3)*plan.owned_words
    return True


def _stamp(view):
    try:
        return (view.untyped_storage()._cdata,view.data_ptr(),tuple(view.shape),tuple(view.stride()),view._version)
    except RuntimeError:
        return None


def _native_sends(halo, *, cached=False):
    from .rhs_halo import _Face,face_regions
    if cached:
        from .quiet_receive_geometry import verify
        return verify(halo, halo.out, _Face, face_regions, sends=True)
    for axis,(faces,_,_) in enumerate(halo.sweeps):
        for side,face in faces.items():
            if (getattr(face.pack,'__func__',None) is not _Face.pack
                    or getattr(face.unpack,'__func__',None) is not _Face.unpack):
                return False
            expected=face_regions(halo.layout,axis,side)
            if len(face.pieces)!=len(expected):return False
            for (source,_,_,_),(sl,_) in zip(face.pieces,expected):
                original=halo.out[(slice(None),*sl)]
                if source.data_ptr()!=original.data_ptr() or source.shape!=original.shape or source.stride()!=original.stride():
                    return False
    return True


class SingleOwnerLease:
    """One immutable source, native exchange and completed stage on the original streams."""
    def __init__(self,solver,quiet,q,stage,proof):
        self.solver=solver
        self.quiet=quiet
        self.q=q
        self.source_stamp=_stamp(q)
        self.stage=stage
        self.proof=proof
        self.halo=solver._volume_halo
        self.bad=None
        self.boxes=received_rectangles(solver.layout, cached=getattr(quiet, "cached_receive_geometry", False))
        self.words=5*prod(h-l for l,h in unneeded_owner_core(solver.layout))

    def copy_owned(self,halo,q):
        if (halo is not self.halo or q is not self.q or _stamp(q)!=self.source_stamp or self.bad is not None
                or torch.cuda.is_current_stream_capturing()):
            return False
        flag=q.new_zeros((),dtype=torch.int32)
        if not certify_skin(self.quiet,self.solver.layout,halo.out,q,flag):
            return False
        self.bad=flag
        q.record_stream(torch.cuda.current_stream(q.device))
        self.quiet.skin_copies+=1
        return True

    def restore(self):
        if self.bad is not None:
            self.halo.out[(slice(None),*self.halo.owned)].copy_(self.q)
            self.bad=None
            self.quiet.skin_restores+=1

    def exchange(self,q,**options):
        try:
            return self.halo(q,**options,_owned_transverse=self)
        except BaseException:
            self.restore()
            raise

    def finish(self,field,out,aux,stage,base):
        if self.bad is None:return False
        success=False
        try:
            if (field is not self.halo.out or stage is not self.stage or _stamp(self.q)!=self.source_stamp
                    or torch.cuda.current_stream(field.device).cuda_stream!=self.quiet.stream
                    or torch.cuda.is_current_stream_capturing()):
                return False
            self.bad.record_stream(torch.cuda.current_stream(field.device))
            check_arrived(self.quiet,field,self.boxes,self.bad)
            self.quiet.attempts+=1;self.quiet.routed_checks+=1
            if self.bad.item():
                return False
            self.quiet.hits+=1;self.quiet.routed_hits+=1
            success=try_joint(self.solver,self.q,field,out,aux,stage,base,self.proof)
            if success:
                self.bad=None
                self.quiet.skin_completed+=1
                self.quiet.skin_saved_words+=self.words
            return success
        finally:
            if not success:self.restore()


def offer(solver,quiet,stage,q,out,aux,ahead,precalculated):
    from .cartesian import CartesianSolver3D
    from .quiet_routed_certificate import final_phase
    halo=solver._volume_halo
    if (not getattr(quiet,'skin_copy',False) or not quiet.routed_cert or len(solver._rhs_tiles)!=1
            or getattr(quiet,'phase_batch',False) or getattr(quiet,'routed_batch',False)
            or quiet.routed_witness is not None
            or solver._comm_pool is None or not solver.operator_rhs_halo or solver._rhs_copy_patches is not None
            or any(solver._rhs_local_tiles) or getattr(solver,'_adaptive_rank_rhs',None) is not None
            or getattr(solver,'_public_halo',None) is halo or getattr(halo,'_viscous_faces',())
            or not q.is_contiguous() or q.requires_grad or _stamp(q) is None or not hasattr(halo,'out')
            or q.untyped_storage().data_ptr() in (halo.out.untyped_storage().data_ptr(),out.untyped_storage().data_ptr())
            or not all(getattr(getattr(solver,m,None),'__func__',None) is getattr(CartesianSolver3D,m)
                       for m in ('_capture_filter_stage','_exchange','refresh_halos'))):
        return None
    from .quiet_transverse_batch import _writable_storage
    if (q.dtype!=torch.float64 or q.device!=halo.out.device or q.dtype!=halo.out.dtype or not q.is_cuda
            or q.shape!=halo.out[(slice(None),*halo.owned)].shape
            or _writable_storage(q,(out,aux.data,*(a.data for a in stage[1:3] if a is not None)))):
        return None
    proof=final_phase(solver,quiet,stage,halo.out,q,out,aux,ahead,precalculated)
    if matching_owner_leaf(solver,q,proof) is None or not _native_sends(halo, cached=getattr(quiet, "cached_receive_geometry", False)):return None
    return SingleOwnerLease(solver,quiet,q,stage,proof)
