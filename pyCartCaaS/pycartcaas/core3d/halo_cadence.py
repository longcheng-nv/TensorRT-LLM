"""Reserve the next body using a previous accepted frame three exchanges back."""

def lagged_capacity(previous,maximum):
    n=abs(previous)
    if n==0 or n==maximum:
        return 0
    return min(maximum,(n+(n+63)//64+1024+15)&~15)


class AcceptedLengths:
    def __init__(self):
        self.entries=[]
    def commit(self,tx,rx):
        if len(self.entries)==3:
            self.entries.pop(0)
        self.entries.append((tx,rx))
    def limits(self,tx_max,rx_max):
        if len(self.entries)<3:
            return None
        tx,rx=self.entries[0]
        return lagged_capacity(tx,tx_max),lagged_capacity(rx,rx_max)


def read_index(commits):
    # Before three accepted sends, use the newest accepted count as usual.
    # At count zero all three slots contain the cold-start zero length.
    return (commits if commits>=3 else max(0,commits-1))%3


def set_routed_policy(codecs):
    for c in codecs:
        if c.cadence is not None:raise ValueError('Exact prefix reservation already configured')
        c.cadence=AcceptedLengths()
