"""Accumulate the three output-only wall load reductions of an SSPRK attempt."""
import numpy as np
import torch
import torch.distributed as dist


class RKWallLoads:
    def __init__(self,stage_number):
        self.stage_number=stage_number
        self.records=[]

    def finish(self,wall,pending,valid,provisional):
        sums,extrema,_,error,forces,counts,diagnostic=pending
        stage=self.stage_number()
        if self.records and stage<=self.records[-1][0]:
            self._flush(wall)
        # Wall projection failures and flow/PML admissibility still reach all
        # ranks before any rank starts the next RK stage.
        flow=valid.logical_not().reshape(1).to(extrema.dtype)
        packet=torch.cat((extrema,2.*flow if provisional else flow))
        ticket=dist.all_reduce(packet,op=dist.ReduceOp.MAX,group=wall.group,async_op=True)
        loads=work=None
        if stage==3:
            loads=torch.stack([r[1] for r in self.records]+[sums])
            work=dist.all_reduce(loads,group=wall.group,async_op=True)
        ticket.wait()
        fields=packet.cpu().numpy()
        if fields[-2]:
            if work is not None:
                work.wait()
            self._flush(wall)
            wall._raise_collective_error("wall correction",error)
        stats=fields[:-2].copy()
        stats[-1]=-stats[-1]
        self.records.append((stage,sums,stats,forces,counts,diagnostic))
        if wall.stage_scalar_observer is not None:
            wall.stage_scalar_observer(stats[0],stats[1],int(stats[2]))
        if stage==3 or fields[-1] or stage not in (1,2):
            self._flush(wall,loads,work)
        wall.combined_stage_verdicts+=1
        wall._retry_flow_verdict=fields[-1]==2.
        return not bool(fields[-1])

    def _flush(self,wall,loads=None,work=None):
        if not self.records:
            return
        if loads is None:
            loads=torch.stack([r[1] for r in self.records])
            work=dist.all_reduce(loads,group=wall.group,async_op=True)
        work.wait()
        host=loads.cpu().numpy()
        for row,(_,sums,stats,forces,counts,diagnostic) in zip(host,self.records):
            diagnostic.update(wall._finish_projection(np.concatenate((row,stats)),sums.numel(),
                                                      forces,counts,notify=False))
        self.records.clear()
        wall.stage_load_reductions+=1
