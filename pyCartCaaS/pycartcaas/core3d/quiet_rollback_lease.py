"""Scope exact FP64 rollback operands to one native SSPRK attempt."""
import torch


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None


def _signature(view):
    return view.data_ptr(), tuple(view.shape), tuple(view.stride())


class RollbackLease:
    def __init__(self, base, stream):
        self.base = base
        self.storage = base.untyped_storage()
        self.base_signature = _signature(base)
        self.version = _version(base)
        self.stream = stream
        self.stage = None
        self.next_stage = 1
        self.regions = {}

    def _valid(self):
        return (self.version is not None and self.version == _version(self.base)
                and self.storage._cdata == self.base.untyped_storage()._cdata
                and self.base_signature == _signature(self.base)
                and torch.cuda.current_stream(self.base.device).cuda_stream == self.stream
                and not torch.cuda.is_current_stream_capturing())

    def begin_stage(self, q, out, stage, base):
        k = stage[0]
        if (k != self.next_stage or base is not self.base or not self._valid()
                or (q is base) != (k == 1)
                or out.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
                or (k > 1 and q.untyped_storage().data_ptr() == base.untyped_storage().data_ptr())):
            self.next_stage = 0
            self.regions.clear()
            self.stage = None
            return
        self.next_stage += 1
        self.stage = stage

    def after_exact_test(self, evaluate, stage, field, actual, rollback, proof):
        from .quiet_routed_certificate import RoutedVerdicts
        if (stage is not self.stage or not self._valid()
                or rollback.untyped_storage().data_ptr() != self.base.untyped_storage().data_ptr()):
            return False
        key = _signature(rollback)
        if stage[0] == 1:
            # The direct-owned view aliases q0. For a native completed halo,
            # verify the same global owner coordinates and exact observed view.
            matches = _signature(actual) == key
            if not matches and type(proof) is RoutedVerdicts and proof.stage is stage and proof.field is field:
                entry = proof.candidates.get(evaluate)
                if entry is not None and actual.shape == rollback.shape and actual.stride(-1) == 1:
                    seen, origin = entry
                    off = actual.storage_offset() - seen.storage_offset()
                    sz, sy = actual.stride()[1:3]
                    z, tail = divmod(off, sz)
                    y, x = divmod(tail, sy)
                    low = (x + origin[0], y + origin[1], z + origin[2])
                    shape_xyz=tuple(reversed(actual.shape[1:]))
                    inside=all(0<=l and l+w<=n for l,w,n in zip(low,shape_xyz,proof.sizes))
                    if inside and actual.untyped_storage().data_ptr() == seen.untyped_storage().data_ptr():
                        sl=tuple(slice(l,l+w) for l,w in zip(reversed(low),reversed(shape_xyz)))
                        matches=_signature(self.base[(slice(None),*sl)])==key
            if matches:
                self.regions[evaluate] = key
            return False
        return self.regions.get(evaluate) == key


def attempt(solver, quiet, base):
    from .cartesian import CartesianSolver3D
    native = ('_advance_persistent','_can_flow_rk','_rhs_stage_into_flow','_rhs_stage','_evaluate_rhs_tile','_project','_farfield',
              '_farfield_aux','_apply_filters','_validate_stage','_validate_coupled','_reduce')
    if (not (quiet.exact_words or quiet.fixed_rollback) or not quiet.native_operand_proof() or base is not solver.state.q or not base.is_cuda
            or base.dtype != torch.float64 or not base.is_contiguous() or base.requires_grad
            or _version(base) is None or getattr(solver,'_wall_rhs_ahead',None) is not None
            or getattr(solver,'_active_next_halo',None) is not None
            or solver._filter is not getattr(solver,"_standard_rk_filter",None) or solver._dc_filter is not solver._gated_dc
            or any(getattr(getattr(solver,name,None),'__func__',None) is not getattr(CartesianSolver3D,name)
                   for name in native)
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream(base.device).cuda_stream != quiet.stream):
        return None
    # _rhs_stage_into_flow runs only after CartesianSolver3D._can_flow_rk
    # admits the native wall hooks and disjoint source / writable registers.
    return RollbackLease(base,quiet.stream)
