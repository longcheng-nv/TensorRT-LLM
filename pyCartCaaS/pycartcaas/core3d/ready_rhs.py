"""Evaluate a complete, already-delivered Cartesian halo once with native rank PML registers."""
from math import prod
import os
from types import SimpleNamespace

import torch

from .pml import make_compiled_pml_rhs
from .pml_compact import plan_boxes
from .pml_owned_views import OwnedPMLPlan


class ReadyRankRHS:
    def __init__(self,solver):
        from .cartesian import _aux_views,_local_slices
        layout=solver.layout
        padded=layout.padded_bounds(6)
        owned=layout.bounds
        output=(*padded[:2],owned[2])
        self.full_shape=tuple(b-a for a,b in reversed(padded))
        self.output_shape=(5,*(b-a for a,b in reversed(output)))
        self.rank_shape=layout.owned_shape
        self.owned=(slice(None),*layout.owned_slices(6))
        box_shape=tuple(a for a,_ in output)
        box_rows,_=plan_boxes(solver.config,self.output_shape,starts_xyz=box_shape)
        # Only interval/shape metadata is needed to bind the native rank views.
        # No second copy of the full-rank PML auxiliary is allocated.
        tile=SimpleNamespace(owned_shape=self.output_shape,boxes=box_rows)
        rank=solver.state.pml_aux
        pairs=_aux_views(rank,tile,owned,output,owned)
        xy=tuple(x-o for bounds,(o,_) in zip(owned[:2],padded[:2]) for x in bounds)
        self.plan=OwnedPMLPlan.build(rank,tile,pairs,xy)
        self.evaluate=make_compiled_pml_rhs(solver.local_config,solver.pml_coefficients,
                 owned_slice=_local_slices(output,padded)[1],owned_xy=xy)
        self.candidates=[0,0,0]
        self.hits=[0,0,0]
        self.speculative_skips=0
        self.owned_refreshes=0

    def run(self,solver,q,padded,aux,out,stage,*,refresh_owned):
        from . import energy_cute
        from .energy_triton import _overlap
        k,base,target,dt=stage
        self.candidates[k-1]+=1
        # A speculative division can raise the retry flag on a staged value
        # beyond the last active output of an original tile. Keep that exact
        # launch topology for every such attempt, including its first warning.
        if energy_cute.fast_division_active():
            self.speculative_skips+=1
            return False
        if (os.getenv('PCC_CUTE_UNIFORM_VISC')=='2' or os.getenv('PCC_CUTE_REFERENCE_PROOF') in ('2','4')
                or self.plan is None or not self.evaluate.owned_pml_available()):
            return False
        rollback=solver._flow_rk_base
        if (rollback is None or type(padded) is not torch.Tensor or padded.shape!=(5,*self.full_shape)
                or not padded.is_contiguous() or padded.dtype!=torch.float64 or padded.device!=q.device
                or tuple(q.shape)!=self.rank_shape or tuple(out.shape)!=self.rank_shape
                or _overlap(padded,out) or _overlap(padded,rollback)):
            return False
        n=prod(self.output_shape)
        if solver._rhs_storage.numel()<n:
            # All previous native uses and all subsequent stage calls are ordered
            # on the solver stream. The larger buffer also serves ordinary tiles.
            solver._rhs_storage=q.new_empty(n)
        partial=solver._rhs_storage[:n].view(self.output_shape)
        rows=self.plan.bind(aux,base,target,k,padded,partial,q,out,dt,rollback)
        if rows is None:
            return False
        if refresh_owned:
            # The early wall exchange refreshes only the owned skin. Deep cells
            # in its main buffer belong to a previous stage until this copy.
            padded[self.owned].copy_(q)
            self.owned_refreshes+=1
        self.evaluate(padded,aux,out=partial,stage=(k,None if k==1 else base,target,dt),
                      rk_output=(None if k==1 else rollback,out),owned_aux=rows)
        if self.plan.owned_words:
            solver._owned_pml_calls+=1
            solver._owned_pml_saved_words+=(2 if k==1 else 3)*self.plan.owned_words
        self.hits[k-1]+=1
        return True
