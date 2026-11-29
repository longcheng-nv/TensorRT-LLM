"""Real CPU descendants that escape launcher sessions, plus an unrelated control."""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


SOURCE=Path(__file__).resolve().parents[1]/'examples/three_dimensional/process_tree_cleanup.py'
SPEC=importlib.util.spec_from_file_location('owned_process_cleanup',SOURCE)
cleanup=importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name]=cleanup
SPEC.loader.exec_module(cleanup)


def wait_until(predicate,timeout=5.):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if predicate():return
        time.sleep(.01)
    raise AssertionError('Timed out waiting for real test child process state')


@pytest.fixture
def owned_tree(tmp_path):
    if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
        pytest.skip('Requires Linux pidfd APIs')
    # Subreaping is local to this pytest process, so test-created orphans can
    # be reaped instead of leaving zombies in the container's PID1 namespace.
    libc=ctypes.CDLL(None,use_errno=True)
    old=ctypes.c_int()
    assert libc.prctl(37,ctypes.byref(old),0,0,0)==0  # PR_GET_CHILD_SUBREAPER
    assert libc.prctl(36,1,0,0,0)==0  # PR_SET_CHILD_SUBREAPER
    script=tmp_path/'nested_session.py'
    script.write_text('''import json,os,signal,subprocess,sys,time
from pathlib import Path
mode=sys.argv[1];directory=Path(sys.argv[2])
if mode!='root':
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
if mode=='root':
    subprocess.Popen([sys.executable,__file__,'worker',str(directory)],start_new_session=True)
elif mode=='worker':
    subprocess.Popen([sys.executable,__file__,'grandchild',str(directory)],start_new_session=True)
(directory/(mode+'.json')).write_text(json.dumps({'pid':os.getpid(),'session':os.getsid(0)}))
while True:time.sleep(.05)
''')
    root=subprocess.Popen([sys.executable,str(script),'root',str(tmp_path)],start_new_session=True,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    external=subprocess.Popen([sys.executable,str(script),'external',str(tmp_path)],start_new_session=True,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    identities=[]
    try:
        wait_until(lambda:all((tmp_path/(name+'.json')).exists()
            for name in ('root','worker','grandchild','external')))
        data={name:json.loads((tmp_path/(name+'.json')).read_text())
            for name in ('root','worker','grandchild','external')}
        identities=[cleanup.read_identity(item['pid']) for item in data.values()]
        yield root,external,data
    finally:
        # Test-only cleanup also uses bound identities, never command patterns.
        for identity in reversed(identities):
            try:
                fd=os.pidfd_open(identity.pid)
                try:
                    if cleanup.same_process(identity,cleanup.read_identity(identity.pid)):
                        signal.pidfd_send_signal(fd,signal.SIGKILL)
                finally:os.close(fd)
            except (ProcessLookupError,FileNotFoundError):pass
        for child in (root,external):
            if child.poll() is None:child.kill()
            child.wait(timeout=3)
        for identity in identities:
            deadline=time.monotonic()+2.
            while time.monotonic()<deadline:
                try:
                    pid,_=os.waitpid(identity.pid,os.WNOHANG)
                    if pid:break
                except ChildProcessError:break
                time.sleep(.01)
        assert libc.prctl(36,old.value,0,0,0)==0


def test_cleanup_reaps_verified_orphans_after_launcher_group_interrupt(owned_tree,tmp_path):
    root,external,data=owned_tree
    with cleanup.ProcessTreeTracker(root.pid) as tracker:
        snapshot=tracker.snapshot()
        owned={item['identity']['pid'] for item in snapshot}
        assert owned=={data[name]['pid'] for name in ('root','worker','grandchild')}
        assert len({data[name]['session'] for name in ('root','worker','grandchild')})==3
        assert external.pid not in owned
        # Reproduce the actual failure: only the launcher's process group gets
        # SIGINT. Independent worker/grandchild sessions remain alive.
        os.killpg(root.pid,signal.SIGINT)
        root.wait(timeout=3)
        assert sum(item['running'] for item in tracker.describe())==2
        result=tracker.cleanup_survivors(terminate_grace=.05,kill_grace=1.,poll_interval=.01)
        assert result['all_observed_exited']
        assert result['signals_use_pidfds'] and not result['unobserved_processes_signaled']
        killed={item['identity']['pid'] for item in result['events']
            if item['event']=='signal' and item['signal']=='SIGKILL'}
        assert killed=={data['worker']['pid'],data['grandchild']['pid']}
        assert all(item['identity']['starttime_ticks']>0 for item in result['events'] if item['event']=='signal')
        assert external.poll() is None
        result['unrelated_control']={'pid':external.pid,'alive_after_cleanup':True}
        (tmp_path/'verified_cleanup_report.json').write_text(json.dumps(result,indent=2))


def test_full_interrupt_protocol_crosses_sessions_but_leaves_same_command_control(owned_tree,tmp_path):
    root,external,data=owned_tree
    with cleanup.ProcessTreeTracker(root.pid) as tracker:
        result=tracker.interrupt_and_cleanup(interrupt_grace=.05,
            terminate_grace=.05,kill_grace=1.,poll_interval=.01)
        assert result['all_observed_exited']
        interrupted={item['identity']['pid'] for item in result['events']
            if item['event']=='signal' and item['signal']=='SIGINT'}
        assert interrupted=={data[name]['pid'] for name in ('root','worker','grandchild')}
        assert external.pid not in interrupted and external.poll() is None
        assert all(item.get('pidfd_verified') is True for item in result['events'] if item['event']=='signal')
        result['unrelated_control']={'pid':external.pid,'alive_after_cleanup':True}
        (tmp_path/'verified_cleanup_report.json').write_text(json.dumps(result,indent=2))


def test_stale_recorded_starttime_refuses_to_bind_or_signal_live_pid(owned_tree):
    root,external,data=owned_tree
    identity=cleanup.read_identity(root.pid)
    with pytest.raises(RuntimeError,match='starttime'):
        cleanup.ProcessTreeTracker(root.pid,expected_starttime_ticks=identity.starttime_ticks+1)
    assert root.poll() is None and external.poll() is None
