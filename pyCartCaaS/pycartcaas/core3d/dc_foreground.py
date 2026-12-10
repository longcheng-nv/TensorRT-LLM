"""Pair compact eight-column pressure bounds with the previous accepted set of true DC values."""
from dataclasses import dataclass

import torch

from .brick_dc_exchange import quiet_pressure_interval
from .brick_halo import exchange_faces
from .dc_pair_certificate import DCPairCertificate


def _expand(mask,shape,radius):
    source=mask.reshape(shape)
    for _ in range(radius):
        extended=source.clone()
        extended[1:]|=source[:-1];extended[:-1]|=source[1:]
        extended[:,1:]|=source[:,:-1];extended[:,:-1]|=source[:,1:]
        source=extended
    return source.reshape(-1)


def _indices(mask):
    return torch.nonzero(mask,as_tuple=True)[0]


@dataclass
class Foreground:
    groups:torch.Tensor
    group_bits:torch.Tensor
    columns:torch.Tensor
    column_bits:torch.Tensor
    group_slot:torch.Tensor|None=None
    column_slot:torch.Tensor|None=None


def _forecast(unsafe,selected,shape,radius):
    width=selected.numel()
    if unsafe.numel()*8==width:
        lanes=unsafe.repeat_interleave(8)
    else:
        lanes=unsafe.repeat_interleave(8)[:width]
    expanded=_expand(lanes,shape,2)
    padded=torch.zeros(unsafe.numel()*8,device=unsafe.device,dtype=torch.bool)
    padded[:width]=expanded
    groups=padded.reshape(-1,8).any(1)
    groups[1:]|=unsafe[:-1];groups[:-1]|=unsafe[1:]
    columns=_expand(selected,shape,radius)
    return Foreground(_indices(groups),groups,_indices(columns),columns)


def _limits(summary):
    return summary[:8*(summary.numel()//9)].view(torch.float32).reshape(2,-1)


def _group_flags(own,other,ratio):
    low=torch.minimum(own[0],other[0]).double()
    high=torch.maximum(own[1],other[1]).double()
    return ~quiet_pressure_interval(low,high,ratio)


def _pack(parts,body):
    # All dimensions derive from bilateral masks and accepted histories; no
    # counts or host-side shape inferred from unvalidated remote bytes.
    byte_parts=[v.contiguous().view(torch.uint8).flatten() for v in parts]
    n=sum(v.numel() for v in byte_parts)
    pad=(-n)%8 if body is not None else 0
    if pad:byte_parts.append(byte_parts[0].new_zeros(pad))
    if body is not None:byte_parts.append(body.contiguous().view(torch.uint8).flatten())
    return torch.cat(byte_parts)


def _read_body(packet,num_summary_bytes,n):
    start=(num_summary_bytes+7)&~7
    return packet[start:start+88*n].view(torch.float64).reshape(11,n)


class ForegroundDC:
    """Use one flight when predicted data is sufficient; repair new groups and columns together."""
    def __init__(self,like,radius,*,direct=None,covered=None):
        self.direct=direct
        self.covered=covered
        self.radius=radius
        self.proof=DCPairCertificate(like)
        self.previous={}
        self.frames=self.active_frames=self.quiet_frames=0
        self.complete_active=self.repaired_active=self.cold_repairs=0
        self.first_bytes=self.repair_bytes=self.extra_columns=0

    def ghosts(self,op,field,axis,quiet_sides=()):
        dim=3-axis;length=field.shape[dim]
        shape=tuple(n for d,n in enumerate(field.shape[1:]) if d!=dim-1)
        width=shape[0]*shape[1];groups=(width+7)//8
        bounds={};local={};first={};physical={};faces={};plans={}
        def nearest(side):
            q=field.narrow(dim,0 if side<0 else length-1,1)
            sizes=list(q.shape);sizes[dim]=3
            return q.expand(sizes)
        def get_face(side):
            if side not in faces:
                faces[side]=field.narrow(dim,0 if side<0 else length-3,3).movedim(dim,1).reshape(5,3,-1)
            return faces[side]
        def payload(side,ids):
            return op._payload(get_face(side),ids,side) if ids.numel() else None
        for side,(peer,remote) in op.peers[axis].items():
            if side in quiet_sides:local[side]=nearest(side);continue
            if not remote:
                tx=field.narrow(dim,0 if side<0 else length-3,3).contiguous()
                rx=torch.empty_like(tx);first[side]=(peer,tx,rx);local[side]=rx;continue
            physical[side]=peer
            old=self.previous.get((axis,side))
            if self.direct is not None and field.is_cuda and field.is_contiguous() and field.dtype==torch.float64:
                native,tx=self.direct.prepare(field,axis,side,old)
                bounds[side]=native
                if tx is not None:
                    first[side]=(peer,tx,torch.empty_like(tx));plans[side]=old
                continue
            strip=field.narrow(dim,0 if side<0 else length-6,6).movedim(dim,1).reshape(5,6,-1)
            faces[side]=strip.narrow(1,0 if side<0 else 3,3)
            native=op._summary(strip);bounds[side]=native
            if native.dtype!=torch.uint8 or native.numel()!=9*groups:
                raise ValueError('Foreground pairing needs the original nine-byte DC groups')
            if old is None or not old.groups.numel():continue
            mask=native[8*groups:]
            limits=_limits(native).index_select(1,old.groups)
            data=payload(side,old.columns)
            tx=_pack((mask,limits),data)
            first[side]=(peer,tx,torch.empty_like(tx));plans[side]=old
        cold=set(physical)-set(plans)
        self.proof._flags({side:bounds[side] for side in cold},self.proof.bits[0])
        for side in cold:
            i=int(side>0);first[side]=(physical[side],self.proof.side_flags[0][i],self.proof.side_flags[1][i])
        exchange_faces(first,op.group)
        agreed={}
        if cold:
            a,b=self.proof.bits.tolist()
            agreed={s:bool(a[int(s>0)] and b[int(s>0)]) for s in cold}
        repairs={};forecasts={};scratch={}
        for side,value in agreed.items():
            if value:
                local[side]=nearest(side);op.network_tiles+=groups;forecasts[side]=None
                self.quiet_frames+=1
            else:
                tx=bounds[side];repairs[side]=(physical[side],tx,torch.empty_like(tx))
                self.cold_repairs+=1
        completed={}
        if self.covered is not None and field.is_cuda and field.dtype==torch.float64:
            completed=self.covered.finish(op,field,shape,plans,first,bounds,self.radius)
        for side,old in plans.items():
            if side in completed:continue
            _,_,remote=first[side];own=bounds[side]
            band=own[8*groups:]&remote[:groups]
            unsafe=band!=255
            gaps=_indices(unsafe & ~old.group_bits)
            # Rows in the mask are ordered as the native eight-column groups.
            possible=((band[:,None]>>op.offsets[:8])&1)==0
            # Slice the raw bytes before reinterpreting. The initial masks need
            # not end at a four-byte boundary; copy only if dtype alignment requires it.
            segment=remote[groups:groups+8*old.groups.numel()]
            if segment.storage_offset()%4:segment=segment.clone()
            peer_limits=segment.view(torch.float32).reshape(2,-1)
            known=_group_flags(_limits(own).index_select(1,old.groups),peer_limits,op.safe_ratio)
            possible[old.groups]&=known[:,None]
            candidates=possible.reshape(-1)[:width]
            missing=_indices(candidates & ~old.column_bits)
            sparse_bounds=_limits(own).index_select(1,gaps)
            if gaps.numel() or missing.numel():
                transmit=_pack((sparse_bounds,),payload(side,missing))
                repairs[side]=(physical[side],transmit,torch.empty_like(transmit))
            scratch[side]=unsafe,possible,gaps,missing
        exchange_faces(repairs,op.group)
        final={};ready={}
        for side,(ids,data,forecast,active_groups) in completed.items():
            ready[side]=ids,data
            forecasts[side]=forecast
            op.network_tiles+=groups
            op._active_network_tiles.add_(active_groups)
            self.complete_active+=1
            self.extra_columns+=plans[side].columns.numel()-ids.numel()
        for side,q in agreed.items():
            if q:continue
            own=bounds[side];received=repairs[side][2]
            ids=op._select(own,received,width)
            selected=own.new_zeros(width,dtype=torch.bool)
            selected.index_fill_(0,ids,True)
            if ids.numel():
                tx=payload(side,ids);final[side]=(physical[side],tx,torch.empty_like(tx))
            unsafe=(own[8*groups:]&received[8*groups:])!=255
            forecasts[side]=_forecast(unsafe,selected,shape,self.radius)
            ready[side]=ids,None
        for side,old in plans.items():
            if side in completed:continue
            unsafe,possible,gaps,missing=scratch[side]
            if gaps.numel():
                new_bounds=repairs[side][2][:8*gaps.numel()].view(torch.float32).reshape(2,-1)
                active=_group_flags(_limits(bounds[side]).index_select(1,gaps),new_bounds,op.safe_ratio)
                possible[gaps]&=active[:,None]
            flat=possible.reshape(-1)[:width];ids=_indices(flat)
            op.network_tiles+=groups
            op._active_network_tiles.add_(possible.any(1).sum())
            if ids.numel():
                # Each selected value has exactly one source bucket: its first
                # transmitted column, or one of the conservatively repaired ones.
                data=field.new_empty((11,ids.numel()))
                in_first=old.column_bits.index_select(0,ids)
                for slots,choice,packet,nbytes in (
                    (old.columns,in_first,first[side][2],groups+8*old.groups.numel()),
                    (missing,~in_first,repairs[side][2] if side in repairs else None,8*gaps.numel())):
                    if not slots.numel():continue
                    at=_indices(choice);wanted=ids.index_select(0,at)
                    cols=torch.searchsorted(slots,wanted)
                    data.index_copy_(1,at,_read_body(packet,nbytes,slots.numel()).index_select(1,cols))
            else:data=None
            ready[side]=ids,data
            forecasts[side]=_forecast(unsafe,flat,shape,self.radius)
            self.extra_columns+=old.columns.numel()+missing.numel()-ids.numel()
            self.complete_active+=side not in repairs;self.repaired_active+=side in repairs
        exchange_faces(final,op.group)
        for side,(ids,data) in ready.items():
            if not ids.numel():local[side]=nearest(side);continue
            if data is None:data=final[side][2]
            near=nearest(side).narrow(dim,0,1).movedim(dim,1).reshape(5,1,-1)
            ghost=near.expand(-1,3,-1).contiguous()
            op._restore(ghost,ids,data,side)
            local[side]=ghost.reshape(5,3,*shape).movedim(1,dim)
        for side,forecast in forecasts.items():self.previous[axis,side]=forecast
        first_bytes=sum(first[s][1].nbytes for s in physical)
        repair_bytes=sum(v.nbytes for _,v,_ in (*repairs.values(),*final.values()))
        self.frames+=len(physical);self.active_frames+=len(plans)
        self.first_bytes+=first_bytes;self.repair_bytes+=repair_bytes
        op.wire_bytes+=first_bytes+repair_bytes
        op.raw_network_bytes+=len(physical)*5*3*8*width
        return local
