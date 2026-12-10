"""Reuse the previous and current private Cartesian send arrays by exchanging their roles."""
import torch
from .rhs_halo import _CudaFaceCopies


class RotatingSend:
    def __init__(self, packet, volume, parts):
        c=packet.codec
        history=c.predictor.tx_history
        previous=torch.from_dlpack(history).view(torch.float64).reshape_as(packet.send)
        current=packet.send
        if (previous.data_ptr()==current.data_ptr() or previous.shape!=current.shape
                or previous.device!=current.device or not previous.is_contiguous()):
            raise ValueError("RHS transmit history must be a separate equal-sized allocation")
        left=[]
        for source,original in parts:
            start=(original.data_ptr()-current.data_ptr())//8
            alternate=previous[start:start+source.numel()].view_as(source)
            left.append((source,source,alternate,alternate))
        self.history_gather=_CudaFaceCopies(volume,previous,previous,left)
        self.packet=packet
        self.buffers=(previous,current)
        self.arrays=(history,c.source)
        self.raw=tuple(buf.view(torch.uint8).reshape(-1) for buf in self.buffers)
        self.committed=0
        self.writing=1
        self.commits=0
        c.rotating_send=True

    def begin(self):
        c=self.packet.codec
        self.writing=1-self.committed
        self.packet.send=self.buffers[self.writing]
        c.source=self.arrays[self.writing]
        c.send_raw=self.raw[self.writing]
        c.predictor.tx_history=self.arrays[self.committed]
        return self.writing

    def gather(self):
        if self.writing==0:
            self.history_gather(False)
        elif hasattr(self.packet,'early'):
            self.packet.early.copy(False)
        else:
            self.packet.copy(False)

    def commit(self):
        # A literal may remain in flight. Its fixed slot is retained by the
        # route and cannot be selected for writing again until the next two
        # same-stream exchanges. A zero frame also advances to identical bits.
        self.committed=self.writing
        self.packet.codec.predictor.tx_history=self.arrays[self.committed]
        self.commits+=1


class ConditionalTransmitRotation:
    """A zero-length last-state frame needs neither a new history nor a new graph parity."""
    def __init__(self,indexed):
        self.indexed=tuple(indexed)
        self.pending=self.indexed
        self.mask=0
        self.key=None
        self.changed=0

    def prepare(self):
        if self.pending:
            for i,b in self.pending:
                flag=1<<i
                if b.begin():self.mask|=flag
                else:self.mask&=~flag
            self.pending=()
            self.key=("early-remote-conditional",self.mask)
        return self.key

    def accepted(self,sizes):
        if not any(sizes):return
        self.pending=tuple((i,b) for i,b in self.indexed if sizes[i])
        for _,b in self.pending:b.commit()
        self.changed+=len(self.pending)
