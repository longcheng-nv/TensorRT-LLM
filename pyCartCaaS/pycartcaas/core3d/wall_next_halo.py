"""Exchange the next RK halo during wall projection and repair its sparse writes."""
from .cartesian_hosts import crosses_host
from itertools import accumulate
from math import prod

import torch
import torch.distributed as dist


def ghost_destinations(layout, ids, width):
    """Each corrected cell also belongs to up to seven adjacent padded bricks."""
    nx,ny,_=layout.shape_xyz
    axes=(ids % nx,(ids//nx)%ny,ids//(nx*ny))
    coords=[];sides=[]
    for j,axis in enumerate(axes):
        cuts=ids.new_tensor(layout.cuts(j))
        c=torch.bucketize(axis.contiguous(),cuts[1:-1],right=True)
        left=(c>0)&(axis<cuts[c]+width)
        right=(c<layout.partitions[j]-1)&(axis>=cuts[c+1]-width)
        coords.append(c)
        sides.append(right.to(c.dtype)-left.to(c.dtype))
    # All writes on the imposed physical rim are restored before the next RHS.
    interior=torch.ones_like(ids,dtype=torch.bool)
    for axis,size in zip(axes,layout.shape_xyz):
        interior&=(axis>=3)&(axis<size-3)
    ranks=[];rows=[]
    for subset in range(1,8):
        if any(layout.partitions[j]==1 and subset&(1<<j) for j in range(3)):
            continue
        valid=interior
        dest=list(coords)
        for j in range(3):
            if subset&(1<<j):
                valid=valid&(sides[j]!=0)
                dest[j]=coords[j]+sides[j]
        chosen=torch.nonzero(valid,as_tuple=True)[0]
        ranks.append(layout.rank_at(tuple(c[chosen] for c in dest)))
        rows.append(chosen)
    if not ranks:
        return ids[:0],ids[:0]
    rank=torch.cat(ranks);row=torch.cat(rows)
    order=torch.argsort(rank,stable=True)
    return rank[order],row[order]


class WallHaloReturn:
    """Add ghost recipients to the ordinary sparse wall return in the same P2P wave."""
    def __init__(self,wall,route,width):
        from .brick_wall import _PeerExchange,_exchange
        layout=wall.layout;ids=route.global_cells
        write=route.write_order
        wids=ids[write]
        ranks,rows=ghost_destinations(layout,wids,width)
        counts=torch.bincount(ranks,minlength=wall.world)
        receive=torch.empty_like(counts)
        dist.all_to_all_single(receive,counts,group=wall.group)
        tx,rx=torch.stack((counts,receive)).tolist()
        wire=wids[rows].to(torch.int32) if prod(layout.shape_xyz)<=2**31 else wids[rows]
        ghost_ids=_exchange(wire,tx,rx,wall.group).to(torch.int64)
        # The ordinary reverse route already exchanged each owned writable ID.
        # Only newly subscribing ghost cells need the extra geometry request.
        old=route.return_peers
        # Recover the original per-rank splits, including the self segment.
        old_tx=[0]*wall.world;old_rx=[0]*wall.world
        old_tx[wall.rank]=old.self_source.stop-old.self_source.start
        old_rx[wall.rank]=old.self_target.stop-old.self_target.start
        for peer,a,b in old.packets:
            peer=peer if old.group is None else dist.get_group_rank(old.group,peer)
            old_tx[peer]=0 if a is None else a.stop-a.start
            old_rx[peer]=0 if b is None else b.stop-b.start
        merged_tx=[a+b for a,b in zip(old_tx,tx)]
        merged_rx=[a+b for a,b in zip(old_rx,rx)]
        self.exchange=_PeerExchange(merged_tx,merged_rx,wall.rank,wall.group)
        starts=lambda c:list(accumulate(c,initial=0))
        orig,extras,output=starts(old_tx),starts(tx),starts(merged_rx)
        ghost_order=write[rows]
        self.send_order=torch.cat([part for j in range(wall.world) for part in
                  (write[orig[j]:orig[j+1]],ghost_order[extras[j]:extras[j+1]]) if len(part)]) if len(write) else write
        def received_rows(start,length):
            ranges=[torch.arange(a,a+b,device=ids.device) for a,b in zip(start,length) if b]
            return torch.cat(ranges) if ranges else ids[:0]
        self.owned_rows=received_rows(output[:-1],old_rx)
        ghost_rows=received_rows([a+b for a,b in zip(output,old_rx)],rx)
        nx,ny,_=layout.shape_xyz
        bounds=layout.bounds;pad=layout.padded_bounds(width)
        owned_global=tuple(i+lo for i,(lo,hi) in zip(route.write_indices,reversed(bounds)))
        owned_valid=torch.ones_like(self.owned_rows,dtype=torch.bool)
        for axis,size in zip(owned_global,reversed(layout.shape_xyz)):
            owned_valid&=(axis>=3)&(axis<size-3)
        gz,gy,gx=ghost_ids//(nx*ny),(ghost_ids//nx)%ny,ghost_ids%nx
        self.pad_indices=tuple(torch.cat((og[owned_valid],gg))-lo for og,gg,(lo,hi) in
                               zip(owned_global,(gz,gy,gx),reversed(pad)))
        self.pad_rows=torch.cat((self.owned_rows[owned_valid],ghost_rows))
        self.ghost_rows=len(ghost_order)
        self.wan_rows=sum(n for peer,n in enumerate(tx) if crosses_host(layout,peer))

    def project(self,corrected,padded):
        values=self.exchange(corrected[self.send_order])
        padded[(slice(1,5),*self.pad_indices)]=values[self.pad_rows].T
        return values[self.owned_rows]


class NextWallHalo:
    def __init__(self,solver):
        self.solver=solver
        self.stage=None
        self.future=self.pending=None
        self.exchanges=self.reused=self.ghost_rows=self.wan_rows=0

    def start(self,q,wall,route):
        if self.stage not in (1,2):
            return None
        plan=getattr(route,'next_wall_return',None)
        if plan is None:
            plan=route.next_wall_return=WallHaloReturn(wall,route,6)
        solver=self.solver
        stream=solver._comm_stream
        stream.wait_stream(torch.cuda.current_stream(q.device))

        def exchange():
            with torch.cuda.device(q.device),torch.cuda.stream(stream):
                solver._volume_halo(q,owned_patches=solver._rhs_copy_patches)
        self.future=solver._comm_pool.submit(exchange)
        self.exchanges+=1
        return plan

    def join(self):
        future,self.future=self.future,None
        if future is None:
            return None
        try:
            future.result()
        except Exception as exc:
            return f'{type(exc).__name__}: {exc}'
        finally:
            torch.cuda.current_stream(self.solver.state.q.device).wait_stream(self.solver._comm_stream)
        return None

    def publish(self,plan,corrected):
        out=self.solver._volume_halo.out
        updated=plan.project(corrected,out)
        self.pending=self.stage+1
        self.ghost_rows+=plan.ghost_rows
        self.wan_rows+=plan.wan_rows
        return updated

    def enter(self,stage):
        self.stage=stage
        if self.pending==stage:
            self.pending=None
            self.reused+=1
            return self.solver._volume_halo.out
        self.pending=None
        return None

    def clear(self):
        self.join()
        self.stage=self.pending=None
