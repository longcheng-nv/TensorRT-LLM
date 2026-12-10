"""Read one vector of transverse-input verdicts per published Cartesian halo phase."""
from types import CodeType

import torch


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        # Inference tensors can be mutated without a version counter.
        return None


def _signature(view):
    return view.data_ptr(), tuple(view.shape), tuple(view.stride())


def _writable_storage(field, arrays):
    pointer=field.untyped_storage().data_ptr()
    return any(v is not None and v.numel() and v.untyped_storage().data_ptr()==pointer for v in arrays)


class PhaseVerdicts:
    """A one-use certificate for an exact tensor view and a single RK stage."""
    def __init__(self, quiet, stage, field, version, answers):
        self.quiet=quiet
        self.stage=stage
        self.field=field
        self.version=version
        self.answers=answers

    def eligible(self, quiet, stage, field, evaluate, view):
        if (quiet is self.quiet and stage is self.stage and field is self.field
                and _version(field)==self.version and self.version is not None):
            result=self.answers.pop((evaluate,_signature(view)),None)
            if result is not None:
                quiet.attempts+=1
                quiet.hits+=int(result)
                quiet.phase_used+=1
                return result
        quiet.phase_fallback+=1
        return quiet.eligible(view)


def stage_enabled(solver, quiet, stage, q, out, ahead, precalculated):
    if len(quiet.evaluators) < 2:
        return False
    from .cartesian import CartesianSolver3D
    from .energy_cute import fast_division_active
    from .quiet_transverse_rhs import QuietTransverseRHS
    if (type(quiet) is not QuietTransverseRHS or not (quiet.phase_batch or quiet.routed_batch) or not q.is_cuda
            or fast_division_active() or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream(q.device).cuda_stream!=quiet.stream
            or ahead is not None or precalculated or getattr(solver,'_active_next_halo',None) is not None
            or getattr(solver,'_flow_rk_base',None) is None or _version(q) is None
            or _writable_storage(q,(out,))):
        return False
    for name in ('_rhs_stage','_evaluate_rhs_tile','_project','_farfield','_farfield_aux','_validate_stage',
                 '_validate_coupled'):
        if getattr(getattr(solver,name,None),'__func__',None) is not getattr(CartesianSolver3D,name):
            return False
    for name in ('eligible','scan_to','joint','spatial_input','update'):
        if getattr(getattr(quiet,name,None),'__func__',None) is not getattr(QuietTransverseRHS,name):
            return False
    wall=getattr(solver,'ib',None)
    if wall is not None:
        from .brick_wall import RotorWallOwners
        if (type(wall) is not RotorWallOwners or getattr(wall.apply,'__func__',None) is not RotorWallOwners.apply
                or getattr(wall._project,'__func__',None) is not RotorWallOwners._project):
            return False
    return True


def scan_phase(solver, quiet, stage, field, out, aux, indices, owned, label, *, routed=None):
    indices = tuple(indices)
    registered = quiet.evaluators
    if sum(solver._rhs_tiles[i][0] in registered for i in indices) < 2:
        return None
    from .pml import make_compiled_pml_rhs
    from .pml_owned_views import OwnedPMLPlan
    codes=tuple(v for v in make_compiled_pml_rhs.__code__.co_consts if isinstance(v,CodeType) and v.co_name=='evaluate')
    version=_version(field)
    if version is None or not field.is_cuda or field.dtype!=torch.float64:
        return None
    groups=[]
    arrays=[out,getattr(solver,'_rhs_storage',None),aux.data]
    arrays.extend(v.data for v in stage[1:3] if v is not None)
    for i in indices:
        tile=solver._rhs_tiles[i]
        evaluate,local,base,target,pairs,padded,_,_,own=tile
        # Unregistered hooks may mutate an input retained for a later leaf.
        if getattr(evaluate,'__code__',None) not in codes:
            return None
        if any(getattr(getattr(evaluate,name,None),'__code__',None) not in make_compiled_pml_rhs.__code__.co_consts
               for name in ('owned_pml_available','input_pack_available')):
            return None
        arrays.extend(v.data for v in (local,base,target) if v is not None)
        if evaluate not in quiet.evaluators:
            continue
        plan=getattr(solver,'_owned_pml_plans',{}).get(evaluate)
        if plan is not None and (type(plan) is not OwnedPMLPlan or getattr(plan.bind,'__func__',None) is not OwnedPMLPlan.bind):
            return None
        if plan is None and (pairs or any(local.boxes)):
            continue
        view=field[own if owned else padded]
        if view.stride(-1)==1 and quiet.scannable(view):
            groups.append((evaluate,view))
    if len(groups)<2 or _writable_storage(field,arrays):
        return None
    if len({(ev,_signature(v)) for ev,v in groups})!=len(groups):
        return None
    if routed is not None:
        return routed.prefetch(groups,version)
    return scan_views(quiet,stage,field,version,groups,label)


def scan_views(quiet,stage,field,version,groups,label):
    n=len(groups)
    flags=field.new_zeros((n,),dtype=torch.int32)
    for i,(_,view) in enumerate(groups):
        quiet.scan_to(view,flags[i])
    values=flags.cpu().tolist()
    quiet.phase_groups+=1
    quiet.phase_views+=n
    quiet.phase_counts[label]=quiet.phase_counts.get(label,0)+1
    if _version(field)!=version:
        return None
    return PhaseVerdicts(quiet,stage,field,version,{(ev,_signature(v)):value==0 for (ev,v),value in zip(groups,values)})
