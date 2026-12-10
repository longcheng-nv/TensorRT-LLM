"""Decide when a private tile should pay for its exact freestream proofs."""
from threading import get_ident

import torch


class ReferenceTilePolicy:
    """Sample already-produced block tags. A stale choice changes work only."""
    def __init__(self, period=48):
        self.period=period
        self.count=0
        self.next_sample=0
        self.enabled=True
        self.proof_calls=0
        self.finished=0
        self.last_counts=None
        self.owner=None
        self.pending=None
        self.pending_whole=False
        self.whole=False
        self.host=None
        self.event=None
        self.sampling=False

    def observe_fraction(self, good, count):
        self.finished+=1
        self.last_counts=(good,count)
        self.whole=good==count
        if self.enabled:
            self.enabled=good*5>=count
        else:
            self.enabled=good*10>=count*3

    def admit(self, q):
        if not q.is_cuda or torch.cuda.is_current_stream_capturing():
            return True
        owner=(get_ident(),q.device,torch.cuda.current_stream(q.device).cuda_stream)
        if self.owner is not None and self.owner!=owner:
            return True
        self.owner=owner
        if self.pending is not None and self.event.query():
            count,_=self.pending
            if self.pending_whole:
                self.whole=bool(int(self.host))
                self.enabled=True
                self.finished+=1
                self.last_counts=(int(self.whole),1)
                if not self.whole:
                    self.next_sample=self.count+1
            else:
                self.observe_fraction(int(self.host),count)
            self.pending=None
        self.count+=1
        self.sampling=self.pending is None and self.count>=self.next_sample
        allowed=self.enabled or self.sampling
        self.proof_calls+=int(allowed)
        return allowed

    def admit_graph(self, q, *, include_low=False):
        """Take this call's sample decision on the host before recording or replaying a graph."""
        prior=self.count
        allowed=self.admit(q)
        # Capture and foreign streams never own this policy's event. They must
        # neither reuse a cached schedule nor install a graph for this tile.
        stable=(allowed and self.whole) or (include_low and not allowed)
        can_replay=(self.count!=prior and stable and not self.sampling
                    and self.owner==(get_ident(),q.device,torch.cuda.current_stream(q.device).cuda_stream))
        return allowed, can_replay

    def record(self, q, common, *, whole=False):
        if not self.sampling or not q.is_cuda or torch.cuda.is_current_stream_capturing():
            return
        stream=torch.cuda.current_stream(q.device)
        if (get_ident(),q.device,stream.cuda_stream)!=self.owner:
            return
        block=getattr(common[0],'_pcc_reference_blocks',())
        whole=whole and bool(getattr(common[0],'_pcc_reference_tile',False))
        if not block and not whole:
            return
        scratch=common[-1].view(-1)
        if whole:
            # The native final reducer writes exactly +0 or +1 to this FP64 word.
            # Transfer its bits without launching a dtype conversion.
            count=1
            total=scratch.view(torch.int64)[(q[0].numel()+31)//32+2]
        else:
            count=1
            for n,b in zip(reversed(q.shape[1:]),block):
                count*=(n+b-1)//b
            total=torch.count_nonzero(scratch[-count:])
        if self.host is None:
            self.host=torch.empty((),dtype=torch.int64,pin_memory=True)
            self.event=torch.cuda.Event()
        self.host.copy_(total,non_blocking=True)
        self.event.record(stream)
        self.pending=(count,total)
        self.pending_whole=whole
        self.next_sample=self.count+self.period
        self.sampling=False
