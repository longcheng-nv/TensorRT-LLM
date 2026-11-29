"""The NVML launch gate resets its idle window and rechecks before launch."""
import importlib.util
import json
import os
from pathlib import Path
import sys


path=Path(__file__).resolve().parents[1]/'examples/three_dimensional/wait_gpu_run.py'
spec=importlib.util.spec_from_file_location('wait_gpu_run',path)
gate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class Clock:
    def __init__(self):self.now=0.
    def monotonic(self):return self.now
    def sleep(self,seconds):self.now+=seconds


def test_busy_sample_resets_the_complete_ten_second_idle_window():
    clock=Clock();events=[]
    class Reader:
        def snapshot(self):return [{'idle':clock.now!=4.,'compute_processes':[] if clock.now!=4. else [{'pid':999}]}]
    gate.wait_until_idle(Reader(),10.,1.,60.,lambda phase,snapshot,duration:events.append((phase,clock.now,duration)),
                        monotonic=clock.monotonic,sleep=clock.sleep)
    assert events[-1]==('ready',15.,10.)


def test_second_immediate_check_prevents_launch_after_a_new_busy_observation():
    clock=Clock();events=[];calls={}
    class Reader:
        def snapshot(self):
            calls[clock.now]=calls.get(clock.now,0)+1
            return [{'idle':not(clock.now==10. and calls[clock.now]==2)}]
    gate.wait_until_idle(Reader(),10.,1.,60.,lambda phase,snapshot,duration:events.append((phase,clock.now,duration)),
                        monotonic=clock.monotonic,sleep=clock.sleep)
    assert events[-1]==('ready',21.,10.)
    assert ('waiting',10.,0.) in events


def test_gate_launches_literal_argv_with_uuid_binding_and_records_child_exit(tmp_path,monkeypatch):
    clock=Clock()
    class Reader:
        def __init__(self,selectors):assert selectors==['3','4']
        def snapshot(self):return [{'idle':True,'uuid':'GPU-test-a'},{'idle':True,'uuid':'GPU-test-b'}]
        def close(self):pass
    original_wait=gate.wait_until_idle
    def accelerated(reader,idle,poll,timeout,emit):
        return original_wait(reader,idle,poll,timeout,emit,monotonic=clock.monotonic,sleep=clock.sleep)
    monkeypatch.setattr(gate,'NvmlReader',Reader)
    monkeypatch.setattr(gate,'wait_until_idle',accelerated)
    old_environment=os.environ.get('CUDA_VISIBLE_DEVICES')
    log,state=tmp_path/'child.log',tmp_path/'state.json'
    code=gate.main(['--devices','3,4','--log',str(log),'--state-json',str(state),'--',sys.executable,
        '-c','import os; print(os.environ["CUDA_VISIBLE_DEVICES"]); raise SystemExit(7)'])
    result=json.loads(state.read_text())
    assert code==7 and result['exit_code']==7 and result['phase']=='finished'
    assert result['consecutive_idle_seconds']>=10
    assert result['child_cuda_visible_devices']=='GPU-test-a,GPU-test-b'
    assert 'GPU-test-a,GPU-test-b' in log.read_text()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==old_environment
    assert result['unrelated_processes_modified'] is False
