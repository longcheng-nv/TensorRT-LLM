"""Predict the active pressure columns so exact pressure and Q reads can travel in the first flight."""
from dataclasses import dataclass
import os

import torch

from .brick_halo import exchange_faces
from .dc_foreground import _expand
from .dc_stencil_exchange import (
    StencilDC, _frame, _indices, _next, _packet_size, _predict, _qbytes, _read_pressures,
    _restore_q, _true_pressures, exchange_repairs, requirements,
)


@dataclass
class PredictedSurface:
    selected: torch.Tensor
    tx: tuple
    rx: tuple


def aligned(n):
    return (n+7)&~7


def _ghost(field,dim,side,width):
    f=field.narrow(dim,0 if side<0 else field.shape[dim]-1,1)
    shape=list(f.shape);shape[dim]=width
    return f.expand(shape)


def _materialize_predicted(ghost,indices,slots,packet,offset,selected,side):
    for depth,positions in enumerate(slots):
        count=positions.numel()
        if count:
            raw=packet[offset:offset+40*count].view(torch.float64).reshape(5,count)
            absolute=indices.index_select(0,positions)
            keep=_indices(selected.index_select(0,absolute))
            if keep.numel():
                plane=2-depth if side<0 else depth
                ghost[:,plane].index_copy_(1,absolute.index_select(0,keep),raw.index_select(1,keep))
            offset+=40*count


class PredictedStencilDC(StencilDC):
    def __init__(self,radius):
        super().__init__(radius)
        self.predicted_columns=self.new_columns=self.predicted_sent_Q=0
        self.cold_frames=self.one_flight=self.two_flights=0
        self.prefetch_plan=os.getenv("PCC_DC_STENCIL_PLAN")=="prefetch"
        self.planner_calls=self.planner_ready=self.planner_waits=0
        self.receiver=None
        receive_mode=os.getenv("PCC_DC_STENCIL_RECEIVE")
        self.frontier=receive_mode=="frontier"
        self.frontier_calls=self.frontier_empty=0
        if receive_mode in ("direct","frontier"):
            from .dc_stencil_receive import StencilReceiver
            self.receiver=StencilReceiver()
        self.gather=None
        if os.getenv("PCC_DC_STENCIL_GATHER")=="direct":
            from .dc_stencil_gather import DirectStencilGather
            self.gather=DirectStencilGather(os.getenv("PCC_DC_UNIT_DENSITY")=="1")

    def _first(self,op,strip,axis,side,summary):
        prior=self.previous.get((axis,side))
        group_B=summary.numel()
        if prior is None:
            self.cold_frames+=1
            return summary,torch.empty_like(summary),None
        if hasattr(prior,"read"):
            ids,tx,rx,ready=prior.read()
            self.planner_ready+=int(ready)
            self.planner_waits+=int(not ready)
        else:
            ids=_indices(prior.selected)
            _,tx=_predict(prior.tx,ids)
            _,rx=_predict(prior.rx,ids)
        if not ids.numel():
            return summary,torch.empty_like(summary),None
        if self.gather is not None and strip.is_cuda and ids.numel()<2**31-128:
            packet,pressure,vote=self.gather.pack(op,strip,ids,tx,side,summary)
        else:
            pressure,vote=_true_pressures(op,strip,ids,side)
            body=_frame(pressure,vote,_qbytes(strip,ids,side,tx))
            packet=summary.new_empty(aligned(group_B)+body.numel())
            packet[:group_B].copy_(summary)
            packet[group_B:aligned(group_B)].zero_()
            packet[aligned(group_B):].copy_(body)
        incoming=packet.new_empty(aligned(group_B)+_packet_size(ids.numel(),rx))
        self.predicted_columns+=ids.numel()
        self.predicted_sent_Q+=sum(x.numel() for x in tx)
        self.sent_near+=tx[0].numel()
        self.sent_second+=tx[1].numel()
        return packet,incoming,(ids,pressure,vote,tx,rx,prior)

    def ghosts(self,op,field,axis,quiet_sides=()):
        dim=3-axis;length=field.shape[dim]
        tangents=tuple(n for i,n in enumerate(field.shape[1:]) if i!=dim-1)
        width=tangents[0]*tangents[1]
        group_B=9*((width+7)//8)
        faces={};first={};active={}
        self.exact_pressure={}
        for side,(peer,remote) in op.peers[axis].items():
            if side in quiet_sides:
                faces[side]=_ghost(field,dim,side,3)
            elif not remote:
                tx=field.narrow(dim,0 if side<0 else length-3,3).contiguous()
                rx=torch.empty_like(tx);first[side]=(peer,tx,rx);faces[side]=rx
            else:
                strip=field.narrow(dim,0 if side<0 else length-6,6).movedim(dim,1).reshape(5,6,-1)
                summary=op._summary(strip)
                if summary.dtype!=torch.uint8 or summary.numel()!=group_B:
                    raise ValueError('Predicted exact stencils require native detailed pressure summaries')
                tx,rx,previous=self._first(op,strip,axis,side,summary)
                first[side]=(peer,tx,rx)
                active[side]=(strip,previous)
                self.first_B+=tx.nbytes-group_B
                self.summaries_B+=group_B
        exchange_faces(first,op.group)

        repairs={};outputs={};new_history={}
        for side,(strip,previous) in active.items():
            peer,packet,received=first[side]
            def make_ghost():
                base=_ghost(field,dim,side,1).movedim(dim,1).reshape(5,1,-1)
                return base.expand(-1,3,-1).contiguous()

            fused=None
            if self.frontier and previous is not None and field.is_cuda:
                from .dc_stencil_frontier import restore_selected
                fused=restore_selected(packet[:group_B],received[:group_B],previous,received[aligned(group_B):],
                    side,op.safe_ratio,op.config.dc_filter_threshold,width,make_ghost)
            if fused is not None:
                ids,ghost,resolved,active_tiles=fused
                op.network_tiles+=(width+7)//8
                op._active_network_tiles.add_(active_tiles)
                self.frontier_calls+=1
                self.frontier_empty+=int(not ids.numel())
            else:
                ids=op._select(packet[:group_B],received[:group_B],width)
                ghost=resolved=None
            self.frames+=1;self.selected+=ids.numel()
            if not ids.numel():
                faces[side]=_ghost(field,dim,side,3)
                self.empty_frames+=1;self.one_flight+=1
                new_history[side]=None
                continue
            if ghost is None:
                ghost=make_ghost()
                if self.receiver is not None and previous is not None and field.is_cuda:
                    resolved=self.receiver.receive(ghost,ids,previous,received[aligned(group_B):],side,op.config.dc_filter_threshold)
            plan_on_gpu=self.prefetch_plan and field.is_cuda and width<2**31-128
            if not plan_on_gpu or (resolved is None and previous is not None):
                selected=field.new_zeros(width,dtype=torch.bool)
                selected[ids]=True
            if resolved is not None:
                unknown,common,received_pressure,missing_tx,missing_rx,tx_need,rx_need=resolved
            else:
                # New columns travel in the second flight with all original 11 words.
                unknown=ids
                common=ids[:0]
                received_pressure=None
                tx_need=[torch.ones_like(ids,dtype=torch.bool) for _ in range(2)]
                rx_need=[torch.ones_like(ids,dtype=torch.bool) for _ in range(2)]
                missing_tx=missing_rx=(ids[:0],ids[:0])
            if resolved is None and previous is not None:
                pids,p,vote,tx,rx,prior=previous
                known=prior.selected.index_select(0,ids)
                unknown=ids[~known]
                common_slots=_indices(known)
                common=ids.index_select(0,common_slots)
                received_body=received[aligned(group_B):]
                opressure,ovote=_read_pressures(received_body,pids.numel())
                if common.numel():
                    loc=torch.searchsorted(pids,common)
                    lp=p.index_select(1,loc);lv=vote.index_select(0,loc)
                    rp=opressure.index_select(1,loc);rv=ovote.index_select(0,loc)
                    if side>0:rn,tn=requirements(lp,rp,lv,rv,op.config.dc_filter_threshold)
                    else:tn,rn=requirements(rp,lp,rv,lv,op.config.dc_filter_threshold)
                    for dest,needed in ((tx_need,tn),(rx_need,rn)):
                        for mask,actual in zip(dest,needed):mask.index_copy_(0,common_slots,actual)
                    missing_tx=tuple(_indices(m&~prev.index_select(0,common)) for m,prev in zip(tn,prior.tx))
                    missing_rx=tuple(_indices(m&~prev.index_select(0,common)) for m,prev in zip(rn,prior.rx))
                    received_pressure=rp
                    start=aligned(32*pids.numel()+(pids.numel()+7)//8)
                    _materialize_predicted(ghost,pids,rx,received_body,start,selected,side)
            self.new_columns+=unknown.numel()
            self.sent_near+=unknown.numel()+missing_tx[0].numel()
            self.sent_second+=unknown.numel()+missing_tx[1].numel()
            if plan_on_gpu:
                from .dc_stencil_plan import prepare
                new_history[side]=prepare(ids,tx_need,rx_need,tangents,self.radius)
                self.planner_calls+=1
            else:
                new_history[side]=PredictedSurface(_expand(selected,tangents,self.radius),
                    _next(tx_need,ids,tangents,self.radius),_next(rx_need,ids,tangents,self.radius))
            tx_q=sum(x.numel() for x in missing_tx);rx_q=sum(x.numel() for x in missing_rx)
            full_B=88*unknown.numel()
            if full_B or tx_q or rx_q:
                parts=[]
                if full_B:
                    face=strip[:,:3] if side<0 else strip[:,-3:]
                    parts.append(op._payload(face,unknown,side).contiguous().view(torch.uint8).flatten())
                if tx_q:parts.append(_qbytes(strip,common,side,missing_tx))
                body=torch.cat(parts) if parts else strip.new_empty(0,dtype=torch.uint8)
                repairs[side]=(peer,body,body.new_empty(full_B+40*rx_q))
                self.repaired+=1;self.two_flights+=1;self.repair_B+=body.nbytes
            else:self.covered+=1;self.one_flight+=1
            outputs[side]=(ghost,common,received_pressure,missing_rx,unknown,full_B)
        exchange_repairs(repairs,op.group)
        for side,(ghost,common,rp,missing,unknown,full_B) in outputs.items():
            if side in repairs:
                raw=repairs[side][2]
                if full_B:op._restore(ghost,unknown,raw[:full_B].view(torch.float64).reshape(11,-1),side)
                _restore_q(ghost,common,side,missing,raw,full_B)
            if rp is not None:self.exact_pressure[side]=(common,rp)
            faces[side]=ghost.reshape(5,3,*tangents).movedim(1,dim)
        for side,plan in new_history.items():self.previous[axis,side]=plan
        op.wire_bytes+=sum(first[s][1].nbytes for s in active)+sum(t[1].nbytes for t in repairs.values())
        op.raw_network_bytes+=len(active)*5*3*8*width
        return faces
