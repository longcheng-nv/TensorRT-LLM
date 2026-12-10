"""Carry final-state CFL maxima between two consecutive native solver steps."""
import os

import torch
import torch.distributed as dist


class ConsecutiveCFL:
    def __init__(self,speed):
        self.speed=speed
        self.field=self.iteration=self.rates=None
        self.has_next=self.demands_next=False
        self.reuses=0

    @classmethod
    def open(cls,solver):
        from .brick_wall import RotorWallOwners
        from .cartesian import CartesianSolver3D
        wall=solver.ib
        native=all(getattr(getattr(solver,name),'__func__',None) is getattr(CartesianSolver3D,name)
                   for name in ('step','estimate_dt','diagnostics','_project','_validate_stage','_validate_coupled','_farfield'))
        simple_wall=(type(wall) is RotorWallOwners and getattr(wall,'_constant_speed',None) is not None
                     and getattr(wall.apply,'__func__',None) is RotorWallOwners.apply
                     and getattr(wall._project,'__func__',None) is RotorWallOwners._project
                     and getattr(wall.maximum_wall_speed,'__func__',None) is RotorWallOwners.maximum_wall_speed
                     and (wall.stage_scalar_observer is None or getattr(wall.stage_scalar_observer,'reads_only_stage_scalars',False)))
        eligible=(native and (wall is None or simple_wall) and solver.config.wall_refinement is None
                  and solver._local_cfl is solver._consecutive_local_cfl and
                  os.getenv('PCC_WALL_BATCH_STAGE_LOADS')!='1' and
                  (wall is None or getattr(wall,'_mixed_collective',None) is None)
                  and getattr(solver,'_wall_rhs_ahead',None) is None)
        local=solver.state.q.new_tensor([float(not eligible),wall._constant_speed if simple_wall else 0.,
                                         float(simple_wall)])
        bad,speed,wall_present=solver._reduce(local,dist.ReduceOp.MAX).tolist()
        if bad:return None
        return cls(speed if wall_present else None)

    @staticmethod
    def refresh_due(solver,iteration):
        cache=getattr(solver,'_les_dt_cache',None)
        return (solver.config.les_model!='none' and
                (cache is None or abs(iteration-cache[0])>=solver.config.les_dt_interval))

    def local(self,solver,q):
        if (self.has_next and self.demands_next and getattr(solver,'_projection_stage',0)==3
                and not self.refresh_due(solver,solver.state.iteration+1)):
            return solver._local_cfl(q)
        return None

    def remember(self,solver,field,rates):
        self.field,self.iteration,self.rates=field,solver.state.iteration+1,rates

    def take(self,solver):
        state=solver.state
        if (self.field is not state.q or self.iteration!=state.iteration
                or self.refresh_due(solver,state.iteration)):
            self.clear()
            return None
        # Keep the original three-lane reduction on the solver's device.
        rates=torch.as_tensor(self.rates,dtype=state.q.dtype,device=state.q.device)
        wave,nu=torch.stack((rates[:3].sum(),rates[3])).tolist()
        if solver.config.les_model!='none':nu=max(nu,solver._les_dt_cache[1])
        self.reuses+=1
        self.clear()
        return wave,nu,self.speed

    def clear(self):
        self.field=self.iteration=self.rates=None
