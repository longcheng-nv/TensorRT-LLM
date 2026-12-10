"""Coverage tuning controls attempts at an exact proof and never holds up a pending copy."""
from types import SimpleNamespace
from unittest.mock import patch

from pycartcaas.core3d.reference_tile_policy import ReferenceTilePolicy


def test_sampling_and_hysteresis_without_waiting():
    p=ReferenceTilePolicy(period=4)
    q=SimpleNamespace(is_cuda=True,device='cuda:0')
    class Event:
        done=False
        def query(self):return self.done
    e=Event()
    with patch('torch.cuda.is_current_stream_capturing',return_value=False), \
         patch('torch.cuda.current_stream',return_value=SimpleNamespace(cuda_stream=17)):
        assert p.admit(q)
        p.pending=(100,object());p.event=e;p.host=3;p.next_sample=5
        assert p.admit(q) and p.pending
        e.done=True
        assert not p.admit(q) and not p.enabled
        assert not p.admit(q)
        assert p.admit(q) and p.sampling
        p.observe_fraction(29,100);assert not p.enabled
        p.observe_fraction(30,100);assert p.enabled
        p.observe_fraction(20,100);assert p.enabled
        p.observe_fraction(19,100);assert not p.enabled
        k=p.count
        with patch('torch.cuda.current_stream',return_value=SimpleNamespace(cuda_stream=18)):
            assert p.admit(q) and p.count==k
        with patch('torch.cuda.is_current_stream_capturing',return_value=True):
            assert p.admit(q) and p.count==k


def test_tiered_whole_certificate_rechecks_false_using_next_block_map():
    p=ReferenceTilePolicy(period=48)
    q=SimpleNamespace(is_cuda=True,device='cuda:0')
    with patch('torch.cuda.is_current_stream_capturing',return_value=False), \
         patch('torch.cuda.current_stream',return_value=SimpleNamespace(cuda_stream=31)):
        assert p.admit(q)
        p.observe_fraction(320,320);assert p.whole
        p.pending=(1,object());p.pending_whole=True
        p.event=SimpleNamespace(query=lambda:True)
        p.host=0;p.next_sample=48
        assert p.admit(q) and p.sampling and not p.whole
        p.pending=(320,object());p.pending_whole=False;p.host=70
        assert p.admit(q) and p.enabled and not p.whole
        p.pending=(320,object());p.host=320
        assert p.admit(q) and p.enabled and p.whole
        p.pending=(1,object());p.pending_whole=True;p.host=0x3ff0000000000000
        assert p.admit(q) and p.whole


def test_graph_scheduling_samples_once_and_falls_back_on_nonowners_and_due_samples():
    q=SimpleNamespace(is_cuda=True,device='cuda:0')
    p=ReferenceTilePolicy(period=4)
    stream=SimpleNamespace(cuda_stream=31)
    with patch('torch.cuda.is_current_stream_capturing',return_value=False), \
         patch('torch.cuda.current_stream',return_value=stream):
        assert p.admit_graph(q)==(True,False)
        p.pending=(400,object());p.host=400;p.event=SimpleNamespace(query=lambda:True);p.next_sample=4
        assert p.admit_graph(q)==(True,True)
        assert p.count==2 and p.finished==1
        stream.cuda_stream=32
        assert p.admit_graph(q)==(True,False) and p.count==2
        stream.cuda_stream=31
        with patch('torch.cuda.is_current_stream_capturing',return_value=True):
            assert p.admit_graph(q)==(True,False) and p.count==2
        assert p.admit_graph(q)==(True,True)
        assert p.admit_graph(q)==(True,False) and p.sampling
        p.pending=(1,object());p.pending_whole=True;p.host=0;p.next_sample=8
        assert p.admit_graph(q)==(True,False) and p.sampling and not p.whole


def test_stable_graph_uses_separate_low_tier_and_eager_probes():
    q=SimpleNamespace(is_cuda=True,device='cuda:0')
    p=ReferenceTilePolicy(period=8)
    with patch('torch.cuda.is_current_stream_capturing',return_value=False), \
         patch('torch.cuda.current_stream',return_value=SimpleNamespace(cuda_stream=19)):
        assert p.admit_graph(q,include_low=True)==(True,False)
        p.pending=(100,object());p.event=SimpleNamespace(query=lambda:True)
        p.host=0;p.next_sample=5
        assert p.admit_graph(q,include_low=True)==(False,True)
        assert p.admit_graph(q,include_low=False)==(False,False)
        assert p.admit_graph(q,include_low=True)==(False,True)
        assert p.admit_graph(q,include_low=True)==(True,False)
        p.pending=(100,object());p.host=30;p.next_sample=20
        assert p.admit_graph(q,include_low=True)==(True,False)
        p.pending=(100,object());p.host=100
        assert p.admit_graph(q,include_low=True)==(True,True)
