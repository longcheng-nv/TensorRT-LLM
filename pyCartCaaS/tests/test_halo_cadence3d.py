"""Lag-three reservations use only lengths that both endpoints have already accepted."""
from pycartcaas.core3d.halo_cadence import AcceptedLengths,lagged_capacity,read_index
from pycartcaas.core3d.halo_exact_prefix import ExactFrameMixin,capacity


class Frame(ExactFrameMixin):
    def __init__(self,tx_bytes,rx_bytes):
        self.send_raw=range(tx_bytes);self.recv_raw=range(rx_bytes)
        self.previous_tx=self.previous_rx=None
        self.cadence=AcceptedLengths()


def test_bilateral_lag_and_serial_gpu_history_on_retries_and_zero_lengths():
    raw_a,raw_b=16392,24576
    a,b=Frame(raw_a,raw_b),Frame(raw_b,raw_a)
    gpu=[[0]*3 for _ in range(2)];accepted=0
    steps=[(0,0),(256,-raw_b),(-raw_a,32),(0,48),(7016,32),(17,1160),
           (8352,0),(65,4608),(-raw_a,-raw_b),(0,0),(raw_a-8,raw_b-8)]
    for tx,rx in steps:
        old=a.frame_limits()
        assert old==b.frame_limits()[::-1]
        rule=capacity if accepted<3 else lagged_capacity
        actual=tuple(rule(buf[read_index(accepted)],n) for buf,n in zip(gpu,(raw_a,raw_b)))
        assert actual==old
        # A rejected header or missing tail may retry the same phase repeatedly.
        for _ in range(3):assert a.frame_limits()==old and b.frame_limits()[::-1]==old
        a._publish_sizes(tx,rx);b._publish_sizes(rx,tx)
        gpu[0][accepted%3]=tx;gpu[1][accepted%3]=rx;accepted+=1
    assert all(lagged_capacity(x,raw_a)==0 for x in (0,-raw_a,raw_a))
    assert lagged_capacity(raw_a-8,raw_a)==raw_a
