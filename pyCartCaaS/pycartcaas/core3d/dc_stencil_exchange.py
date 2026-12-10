"""Send original pressures and only conservative words used by active boundary DC stencils."""
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .brick_halo import exchange_faces
from .dc_foreground import _expand


def _may_be_active(pressure,threshold):
    # Inputs are always in increasing global-coordinate order. This matters
    # because the native three-term sum is not bitwise symmetric under reversal.
    dp=(-.25*pressure[:-2]+.5*pressure[1:-1])-.25*pressure[2:]
    a=dp[1:-1]-dp[2:]
    b=dp[1:-1]-dp[:-2]
    p=pressure[2:-2]
    ratio=.5*(a*a+b*b)/(p*p)+1.e-16
    # A native positive coefficient requires ratio > threshold before native
    # rounded division. The inclusive comparison intentionally keeps the
    # ambiguous equality. NaN remains active in the native update mask.
    return ~(ratio < threshold)


def requirements(left,right,far_left,far_right,threshold):
    # Four pressure layers per participant cover the two central sensors per
    # participant. Each participant also supplies its local fifth-point vote.
    flags=_may_be_active(torch.cat((left.flip(0),right)),threshold)
    left_both=(flags[0]|flags[1])|flags[2]
    right_both=(flags[1]|flags[2])|flags[3]
    return ((far_left|left_both,left_both),(right_both|far_right,right_both))


def _indices(mask):
    return torch.nonzero(mask,as_tuple=True)[0]


def _vote_bits(bits):
    n=bits.numel()
    padded=bits.new_zeros((n+7)&~7,dtype=torch.uint8)
    padded[:n]=bits
    shifts=torch.arange(8,device=bits.device,dtype=torch.uint8)
    return (padded.reshape(-1,8)<<shifts).sum(1).to(torch.uint8)


def _read_pressures(packet,n):
    p=packet[:32*n].view(torch.float64).reshape(4,n)
    bits=packet[32*n:32*n+(n+7)//8]
    shifts=torch.arange(8,device=bits.device,dtype=torch.uint8)
    return p,((bits[:,None]>>shifts)&1).reshape(-1)[:n].bool()


def _true_pressures(op,strip,indices,side):
    # Existing native pressure kernels, including their selected density path,
    # define the bits actually observed in the receive-side DC detector.
    planes=(5,4,3,2,1) if side>0 else (0,1,2,3,4)
    first=min(planes)
    subset=strip[:,first:first+5].index_select(2,indices).contiguous()
    pressure=strip.new_empty((5,indices.numel()))
    context=op.cp.cuda.ExternalStream(torch.cuda.current_stream(strip.device).cuda_stream) if strip.is_cuda else nullcontext()
    with context:op._pressure(subset,pressure)
    vote=_may_be_active(pressure,op.config.dc_filter_threshold)[0]
    near_first=pressure.flip(0) if side>0 else pressure
    return near_first[:4],vote


def _qbytes(strip,indices,side,slots):
    parts=[]
    for depth,positions in enumerate(slots):
        if positions.numel():
            plane=5-depth if side>0 else depth
            selected=indices.index_select(0,positions)
            values=strip[:,plane].index_select(1,selected)
            parts.append(values.contiguous().view(torch.uint8).flatten())
    return torch.cat(parts) if parts else strip.new_empty(0,dtype=torch.uint8)


def _frame(pressure,vote,qbytes):
    parts=[pressure.contiguous().view(torch.uint8).flatten(),_vote_bits(vote)]
    n=sum(v.numel() for v in parts)
    if qbytes.numel():
        if n%8:parts.append(qbytes.new_zeros(8-n%8))
        parts.append(qbytes)
    return torch.cat(parts)


def _packet_size(n,slots):
    first=32*n+(n+7)//8
    body=40*sum(p.numel() for p in slots)
    return ((first+7)&~7)+body if body else first


def _restore_q(ghost,indices,side,slots,packet,offset):
    for depth,positions in enumerate(slots):
        count=positions.numel()
        if count:
            vals=packet[offset:offset+40*count].view(torch.float64).reshape(5,count)
            plane=2-depth if side<0 else depth
            ghost[:,plane].index_copy_(1,indices.index_select(0,positions),vals)
            offset+=40*count


def exchange_repairs(packets,group):
    operations=[]
    for side in (-1,1):
        for s,sending in ((side,True),(-side,False)):
            if s not in packets:continue
            peer,send,recv=packets[s];x=send if sending else recv
            if x.numel():operations.append(dist.P2POp(dist.isend if sending else dist.irecv,x,peer,group))
    if operations:
        for w in dist.batch_isend_irecv(operations):w.wait()


@dataclass
class StencilPlan:
    tx:tuple
    rx:tuple


def _predict(previous,indices):
    if previous is None:
        flags=indices.new_zeros(indices.shape,dtype=torch.bool)
        empty=indices[:0]
        return (flags,flags),(empty,empty)
    masks=tuple(p.index_select(0,indices) for p in previous)
    return masks,tuple(_indices(m) for m in masks)


def _next(needed,indices,shape,radius):
    n=shape[0]*shape[1]
    result=[]
    for mask in needed:
        full=mask.new_zeros(n)
        full.index_copy_(0,indices,mask)
        result.append(_expand(full,shape,radius))
    return tuple(result)


class StencilDC:
    def __init__(self,radius):
        if radius not in (0,1,2):raise ValueError('Expected a zero, one or two cell prediction radius')
        self.radius=radius
        self.previous={};self.exact_pressure={}
        self.frames=self.empty_frames=self.covered=self.repaired=0
        self.selected=self.sent_near=self.sent_second=0
        self.summaries_B=self.first_B=self.repair_B=0

    def ghosts(self,op,field,axis,quiet_sides=()):
        dim=3-axis;length=field.shape[dim]
        shape=tuple(n for j,n in enumerate(field.shape[1:]) if j!=dim-1)
        width=shape[0]*shape[1]
        self.exact_pressure={}
        faces={};first={};normal={};material={}
        def nearest(side):
            f=field.narrow(dim,0 if side<0 else length-1,1)
            dst=list(f.shape);dst[dim]=3
            return f.expand(dst)
        for side,(peer,remote) in op.peers[axis].items():
            if side in quiet_sides:
                faces[side]=nearest(side)
            elif not remote:
                tx=field.narrow(dim,0 if side<0 else length-3,3).contiguous()
                rx=torch.empty_like(tx);faces[side]=rx;first[side]=(peer,tx,rx)
            else:
                strip=field.narrow(dim,0 if side<0 else length-6,6).movedim(dim,1).reshape(5,6,-1)
                summary=op._summary(strip)
                if summary.dtype!=torch.uint8 or summary.numel()!=9*((width+7)//8):
                    raise ValueError('Exact stencil transport requires native detailed column summaries')
                first[side]=(peer,summary,torch.empty_like(summary))
                normal[side]=strip
        exchange_faces(first,op.group)
        early={};plans={}
        for side,strip in normal.items():
            peer,own,other=first[side];self.summaries_B+=own.nbytes
            ids=op._select(own,other,width)
            self.frames+=1;self.selected+=ids.numel()
            if not ids.numel():
                faces[side]=nearest(side);plans[side]=None;self.empty_frames+=1
                continue
            prior=self.previous.get((axis,side))
            ts,tids=_predict(prior.tx if prior else None,ids)
            rs,rids=_predict(prior.rx if prior else None,ids)
            p,vote=_true_pressures(op,strip,ids,side)
            out=_frame(p,vote,_qbytes(strip,ids,side,tids));incoming=out.new_empty(_packet_size(ids.numel(),rids))
            early[side]=(peer,out,incoming)
            material[side]=(ids,p,vote,ts,rs,tids,rids)
            self.first_B+=out.nbytes
        exchange_faces(early,op.group)
        repairs={};restore={}
        for side,(ids,p,vote,ts,rs,tids,rids) in material.items():
            peer,_,packet=early[side]
            other_p,other_vote=_read_pressures(packet,ids.numel())
            if side>0:
                rx_needed,tx_needed=requirements(p,other_p,vote,other_vote,op.config.dc_filter_threshold)
            else:
                tx_needed,rx_needed=requirements(other_p,p,other_vote,vote,op.config.dc_filter_threshold)
            tx=tuple(_indices(m&~have) for m,have in zip(tx_needed,ts))
            rx=tuple(_indices(m&~have) for m,have in zip(rx_needed,rs))
            if any(x.numel() for x in (*tx,*rx)):
                out=_qbytes(normal[side],ids,side,tx)
                repairs[side]=(peer,out,out.new_empty(40*sum(r.numel() for r in rx)))
                self.repaired+=1;self.repair_B+=out.nbytes
            else:self.covered+=1
            restore[side]=(ids,other_p,rids,rx)
            plans[side]=StencilPlan(_next(tx_needed,ids,shape,self.radius),_next(rx_needed,ids,shape,self.radius))
            self.sent_near+=tids[0].numel()+tx[0].numel()
            self.sent_second+=tids[1].numel()+tx[1].numel()
        exchange_repairs(repairs,op.group)
        for side,(ids,p,rids,rx) in restore.items():
            near=nearest(side).narrow(dim,0,1).movedim(dim,1).reshape(5,1,-1)
            ghost=near.expand(-1,3,-1).contiguous()
            packet=early[side][2];start=32*ids.numel()+(ids.numel()+7)//8
            # Predictions beyond current need are true original remote words.
            # Only arithmetic Q reads require those words to be present.
            _restore_q(ghost,ids,side,rids,packet,(start+7)&~7)
            if side in repairs:_restore_q(ghost,ids,side,rx,repairs[side][2],0)
            self.exact_pressure[side]=(ids,p)
            op._far_pressure[side]=(ids,p[2])
            faces[side]=ghost.reshape(5,3,*shape).movedim(1,dim)
        for side,plan in plans.items():self.previous[axis,side]=plan
        op.wire_bytes+=sum(first[s][1].nbytes for s in normal)+sum(p[1].nbytes for p in early.values())+sum(p[1].nbytes for p in repairs.values())
        op.raw_network_bytes+=len(normal)*5*3*8*width
        return faces

    def publish_pressure(self,axis,side,face_pressure):
        entry=self.exact_pressure.get(side)
        if entry is None:return
        ids,p=entry
        for d in range(3):
            plane=face_pressure.select(2-axis,2-d if side<0 else d)
            plane[ids//plane.shape[1],ids%plane.shape[1]]=p[d]
