"""One-use reference bitmap of the immutable validated SSPRK input for an owned halo exchange."""
import torch
from .quiet_copy_certificate import LIMIT, allocate
from .quiet_skin_copy import _stamp


def mark(q, quiet):
    from .quiet_validated_triton import mark_validated_words
    _, nz, ny, nx = q.shape
    bits = allocate(q)
    doubtful = torch.zeros((), dtype=torch.int32, device=q.device)
    mark_validated_words[(((nx+255)//256)*ny*nz,)](
        q.view(torch.int64), bits, doubtful, ny, nx, q.stride(0), *quiet.ref_bits, LIMIT,
        EXACT=getattr(quiet,'exact_words',False), BLOCK=256)
    return bits, doubtful


def copy_required(q, out, missing):
    from .quiet_validated_triton import copy_retained
    _, nz, ny, nx = q.shape
    copy_retained[(((nx+255)//256)*ny*nz,)](
        q.view(torch.int64), out.view(torch.int64), ny, nx, q.stride(0),
        out.stride(0), out.stride(1), out.stride(2), OMIT=missing, BLOCK=256)


class ValidatedOwner:
    def __init__(self, solver, quiet, rollback):
        self.solver = solver
        self.quiet = quiet
        self.rollback = rollback
        self.positive = torch.ones((), dtype=torch.bool, device=rollback.device)
        self.expected = None
        self.pending = None

    def enter_rhs(self, stage, q, out, base):
        if base is not self.rollback:
            self.expected = self.pending = None
            return
        k = stage[0]
        if self.pending is not None and (k != self.pending[0] or q is not self.pending[1]):
            self.pending = None
        self.expected = (k, out) if k in (1, 2) else None

    def local(self, q, native):
        current = self.expected
        self.expected = self.pending = None
        if (current is None or current[1] is not q or self.solver._projection_stage != current[0]
                or native is not self.solver._standard_local_valid or _stamp(q) is None
                or q.dtype != torch.float64 or not q.is_cuda or not q.is_contiguous() or q.requires_grad
                or q.untyped_storage().data_ptr() == self.rollback.untyped_storage().data_ptr()
                or torch.cuda.is_current_stream_capturing() or q.numel() >= 2**31
                or torch.cuda.current_stream(q.device).cuda_stream != self.quiet.stream):
            return native(q)
        bits, doubtful = mark(q, self.quiet)
        self.pending = (current[0]+1, q, _stamp(q), bits)
        self.quiet.validated_owner_scans += 1
        if doubtful.item():
            self.quiet.validated_owner_fallbacks += 1
            return native(q)
        return self.positive

    def take(self, q, k):
        entry, self.pending = self.pending, None
        if entry is None or k != entry[0] or q is not entry[1] or _stamp(q) != entry[2]:
            return None
        self.quiet.validated_owner_uses += 1
        bits = entry[3]
        bits.record_stream(torch.cuda.current_stream(q.device))
        return bits


def start(solver, quiet, q0):
    from .cartesian import CartesianSolver3D
    from .energy_cute import fast_division_active
    from .quiet_transverse_rhs import QuietTransverseRHS
    if (type(quiet) is not QuietTransverseRHS or not getattr(quiet,'validated_owner',False)
            or not quiet.selective_copy or not quiet.routed_cert or not quiet.evaluators or fast_division_active()
            or solver._comm_pool is None or not getattr(solver,'_flow_rk_enabled',False)
            or getattr(solver,'_active_next_halo',None) is not None or solver._wall_rhs_ahead is not None
            or q0 is not solver.state.q or not q0.is_cuda or q0.dtype != torch.float64 or q0.requires_grad
            or not (1.+1.e-12 <= solver.config.gamma <= 64.)
            or solver._local_valid is not solver._standard_local_valid or _stamp(q0) is None
            or solver._rhs_copy_patches is not None or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream(q0.device).cuda_stream != quiet.stream
            or not any(t[0] in quiet.evaluators and t[-1] is None and not early
                       for t,early in zip(solver._rhs_tiles,solver._rhs_local_tiles))):
        return None
    wall = solver.ib
    if wall is not None:
        from .brick_wall import RotorWallOwners
        observer = wall.stage_scalar_observer
        if (type(wall) is not RotorWallOwners or getattr(wall.apply,'__func__',None) is not RotorWallOwners.apply
                or getattr(wall._project,'__func__',None) is not RotorWallOwners._project
                or (observer is not None and not getattr(observer,'reads_only_stage_scalars',False))):
            return None
    for name in ('_rhs_stage','_evaluate_rhs_tile','_advance_persistent','_rhs_stage_into_flow','_private_register',
                 '_project','_validate_stage','_validate_coupled','_farfield','_farfield_aux','_apply_filters'):
        if getattr(getattr(solver,name,None),'__func__',None) is not getattr(CartesianSolver3D,name):
            return None
    return ValidatedOwner(solver,quiet,q0)
