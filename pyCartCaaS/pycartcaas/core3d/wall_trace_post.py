"""Verify complete marker traces on the volume and exchange only split traces."""
import numpy as np
import torch


def query_markers(local_rows,marker_ids,normal_count):
    """Encode an owner-certified singleton in the sign bit of its normal query."""
    values=[marker_ids[r] for r in local_rows]
    counts=torch.bincount(local_rows[1],minlength=normal_count)
    single=counts[local_rows[1]]==1
    values[1]=torch.where(single,~values[1],values[1])
    return values,single


def _selected_counts(selected,counts):
    ends=selected.new_tensor(np.r_[0,np.cumsum(counts)],dtype=torch.int64)
    prefix=torch.cat((ends.new_zeros(1),selected.cumsum(0,dtype=torch.int64)))
    return prefix[ends].diff()


class LocalPostCheck:
    def __init__(self,w,p,cache,route,material,remote):
        from .brick_wall import _PeerExchange
        from .wall_trace_exchange import PacketOrder,_counts
        import cupyx.scipy.sparse as cs

        cp=w.cp
        self.volume_single=cache.volume_single
        self.volume_multi=~self.volume_single
        sent_counts=_selected_counts(cache.owner_single,cache.send[1])
        received_counts=_selected_counts(cache.volume_single,cache.receive[1])
        singles,received=torch.stack((sent_counts,received_counts)).tolist()
        singles,received=np.asarray(singles),np.asarray(received)
        if material is None:
            native_tx,native_rx=(3*np.asarray(n) for n in _counts(route.return_peers,w.rank,w.world))
        else:
            native_tx,native_rx=material.tx.counts,material.rx.counts
        self.tx=PacketOrder(np.vstack((native_tx,singles)),w.device)
        self.rx=PacketOrder(np.vstack((native_rx,received)),w.device)
        self.return_peers=_PeerExchange(self.tx.counts,self.rx.counts,w.rank,w.group)
        self.post_peers=_PeerExchange((cache.receive[1]-received).tolist(),
                                      (cache.send[1]-singles).tolist(),w.rank,w.group)
        self.post_bytes=int(8*(cache.receive[1]-received)[remote].sum())
        self.piggyback_bytes=int(8*singles[remote].sum())
        self.single_local=int(received.sum())
        self.local_post_no_peer=not self.post_peers.packets
        if p is None:
            self.send_target=torch.empty(0,device=w.device,dtype=torch.float64)
            self.multi_rows=None
            return
        prescribed=cp.sum(p.velocity*p.helper.gpu_normals,axis=1)
        rows=cache.rows[1]
        self.send_target=torch.from_dlpack(prescribed)[rows[cache.owner_single]]
        shared=cp.from_dlpack(rows[~cache.owner_single])
        self.multi_rows=cp.unique(shared)
        self.shared_target=prescribed[self.multi_rows]
        marker_count=len(prescribed)
        # Keep exactly the original ascending volume/row order of the retained
        # columns. Only singleton columns are removed from this CSR.
        self.merge=cs.csr_matrix((cp.ones(len(shared)),(shared,cp.arange(len(shared)))),
                                 shape=(marker_count,len(shared))) if len(shared) else None

    def return_values(self,payload):
        delivered=self.return_peers(self.tx.pack((payload.reshape(-1),self.send_target)))
        return self.rx.unpack(delivered)

    def post(self,local,target):
        shared=self.post_peers(local.reshape(-1)[self.volume_multi])
        actual=local.reshape(-1)[self.volume_single]
        maximum=(actual-target).abs().max() if len(actual) else local.new_zeros(())
        return shared,maximum

    def slip(self,shared,maximum):
        import cupy as cp
        result=cp.from_dlpack(maximum)
        if self.multi_rows is not None and self.multi_rows.size:
            partial=cp.from_dlpack(shared).reshape(-1,1)
            merged=(self.merge@partial)[:,0]
            result=cp.maximum(result,cp.abs(merged[self.multi_rows]-self.shared_target).max())
        return float(result)
