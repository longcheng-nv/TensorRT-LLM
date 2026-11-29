"""Launch an argv command after selected physical GPUs are idle for10 seconds.

Example:
  python examples/three_dimensional/wait_gpu_run.py --devices 3,4 \
    --log output/rotor.launch.log --state-json output/rotor.wait.json -- \
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
      -m pycartcaas.core3d.distributed_harness --config CASE --output OUTPUT

Only NVML is used for GPU inspection; importing this script creates no CUDA
context. Child CUDA_VISIBLE_DEVICES is bound to the inspected UUIDs. A Python
wrapper that explicitly replaces that environment must select the same GPUs.
NVML sampling is a preflight check, not an exclusive scheduler reservation.
No unrelated process is ever signaled, terminated or otherwise modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


class NvmlReader:
    def __init__(self, selectors):
        import pynvml
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.devices = []
        try:
            for selector in selectors:
                if selector.isdecimal():
                    handle = pynvml.nvmlDeviceGetHandleByIndex(int(selector))
                elif selector.startswith('GPU-'):
                    handle = pynvml.nvmlDeviceGetHandleByUUID(selector)
                else:
                    raise ValueError('Devices must be physical NVML indices or complete GPU UUIDs')
                uuid = pynvml.nvmlDeviceGetUUID(handle)
                if isinstance(uuid, bytes):
                    uuid = uuid.decode()
                self.devices.append({'selector':selector, 'index':int(pynvml.nvmlDeviceGetIndex(handle)),
                                     'uuid':uuid, 'handle':handle})
            if len({item['uuid'] for item in self.devices})!=len(self.devices):
                raise ValueError('Each requested physical GPU must be unique')
        except Exception:
            pynvml.nvmlShutdown()
            raise

    def snapshot(self):
        result = []
        for device in self.devices:
            item = {key:value for key,value in device.items() if key!='handle'}
            try:
                memory = self.nvml.nvmlDeviceGetMemoryInfo(device['handle'])
                utilization = self.nvml.nvmlDeviceGetUtilizationRates(device['handle'])
                processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(device['handle'])
                unavailable = getattr(self.nvml,'NVML_VALUE_NOT_AVAILABLE',None)
                item.update(memory_used_bytes=int(memory.used), memory_free_bytes=int(memory.free),
                    memory_total_bytes=int(memory.total), utilization_gpu_percent=int(utilization.gpu),
                    compute_processes=[{'pid':int(process.pid),
                        'used_gpu_memory_bytes':None if process.usedGpuMemory==unavailable else int(process.usedGpuMemory)}
                        for process in processes])
                item['idle'] = len(processes)==0 and int(utilization.gpu)<5
            except Exception as exc:
                # Unknown utilization or process visibility cannot establish
                # idleness. Keep waiting or reach the requested timeout.
                item.update(idle=False, error=f'{type(exc).__name__}: {exc}')
            result.append(item)
        return result

    def close(self):
        self.nvml.nvmlShutdown()


def wait_until_idle(reader, idle_seconds, poll_seconds, timeout_seconds, emit, *,
                    monotonic=time.monotonic, sleep=time.sleep):
    """All sampled devices must stay idle together; any busy/error resets time."""
    start = monotonic()
    idle_start = None
    while True:
        snapshot = reader.snapshot()
        now = monotonic()
        idle = bool(snapshot) and all(item['idle'] for item in snapshot)
        if not idle:
            idle_start = None
        elif idle_start is None:
            idle_start = now
        duration = now-idle_start if idle_start is not None else 0.
        emit('waiting',snapshot,duration)
        if idle and duration>=idle_seconds:
            # A second immediate read closes the avoidable check/use window.
            # NVML cannot reserve against a new job starting afterwards.
            final = reader.snapshot()
            if final and all(item['idle'] for item in final):
                emit('ready',final,duration)
                return final
            idle_start = None
            emit('waiting',final,0.)
        if timeout_seconds and now-start>=timeout_seconds:
            raise TimeoutError(f'GPU idle interval not reached within{timeout_seconds}s')
        sleep(poll_seconds)


# Separate testable constants preserve the original public CLI.
INTERRUPT_GRACE_SECONDS = 30.
TERMINATE_GRACE_SECONDS = 5.
KILL_GRACE_SECONDS = 2.


def _load_process_tracker():
    import importlib.util
    helper = Path(__file__).with_name('process_tree_cleanup.py').resolve()
    name = '_pycart_gate_process_tree_' + hashlib.sha256(str(helper).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, helper)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.ProcessTreeTracker, helper


ProcessTreeTracker, PROCESS_TREE_HELPER = _load_process_tracker()


def archive_executed_sources(state_path):
    sources = {'wait_gpu_run.py':Path(__file__).resolve(),
               'process_tree_cleanup.py':PROCESS_TREE_HELPER}
    payloads = {name:path.read_bytes() for name,path in sources.items()}
    hashes = {name:hashlib.sha256(data).hexdigest() for name,data in payloads.items()}
    revision = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    directory = Path(state_path).with_name(Path(state_path).name+'.sources')/revision
    directory.mkdir(parents=True,exist_ok=True)
    for name,data in payloads.items():
        target = directory/name
        if target.exists():
            if target.read_bytes()!=data:
                raise RuntimeError('An immutable gate source archive has different content')
        else:
            temporary = target.with_name(target.name+f'.{os.getpid()}.tmp')
            temporary.write_bytes(data)
            temporary.replace(target)
    return {'directory':str(directory.resolve()),'revision_sha256':revision,'sha256':hashes}


def spawn_tracked(command, log, environment, ownership):
    # Queue a Ctrl-C received in the tiny Popen/tracker-binding interval. The
    # temporary Python handler resets on exec; it never blocks the child's INT.
    pending = []
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT,lambda *_:pending.append(True))
    child = tracker = None
    try:
        if not pending:
            child = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                env=environment,start_new_session=True)
            ownership['child']=child
            tracker = ProcessTreeTracker(child.pid)
            ownership['tracker']=tracker
    finally:
        signal.signal(signal.SIGINT,previous)
    return child,tracker,bool(pending)


def cleanup_owned(child, tracker, state, state_path, *, reason, interrupt):
    if child is None:
        return tracker
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    try:
        state.update(phase='cleaning_up',cleanup_reason=reason,updated_utc=utc_now(),child_pid=child.pid)
        try:write_state(state_path,state)
        except OSError as error:state['cleanup_state_write_error']=str(error)
        if tracker is None:
            # No name/GPU search is permitted if the root has already escaped
            # before an identity could be bound.
            try:tracker=ProcessTreeTracker(child.pid)
            except ProcessLookupError:
                state['process_cleanup']={'all_observed_exited':child.poll() is not None,
                    'root_exited_before_tracking':True,'unobserved_processes_signaled':False}
                return tracker
        if interrupt:
            report=tracker.interrupt_and_cleanup(interrupt_grace=INTERRUPT_GRACE_SECONDS,
                terminate_grace=TERMINATE_GRACE_SECONDS,kill_grace=KILL_GRACE_SECONDS)
        else:
            report=tracker.cleanup_survivors(terminate_grace=TERMINATE_GRACE_SECONDS,
                kill_grace=KILL_GRACE_SECONDS)
        state['process_cleanup']=report
        if child.poll() is not None:child.wait()
        if not report['all_observed_exited']:
            state['owned_processes_still_running']=True
        return tracker
    finally:
        signal.signal(signal.SIGINT,previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--devices',nargs='+',required=True,help='Physical NVML indices/UUIDs; spaces or commas')
    parser.add_argument('--idle-seconds',type=float,default=10.,help='At least10 seconds (default10)')
    parser.add_argument('--poll-seconds',type=float,default=.5,help='Sampling period in(0,1] seconds')
    parser.add_argument('--timeout-seconds',type=float,default=0.,help='Wait timeout;0 waits indefinitely')
    parser.add_argument('--log',type=Path,required=True,help='Child stdout/stderr log (append)')
    parser.add_argument('--state-json',type=Path,required=True,help='Atomic current status and launch evidence')
    parser.add_argument('--events-log',type=Path,help='JSON-lines GPU samples; defaults to LOG.events.jsonl')
    parser.add_argument('--dry-run',action='store_true',help='Perform the full idle gate without starting a child')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    selectors = [part.strip() for value in args.devices for part in value.split(',') if part.strip()]
    if not selectors:
        parser.error('At least one device is required')
    if not math.isfinite(args.idle_seconds) or args.idle_seconds<10:
        parser.error('--idle-seconds must be finite and at least10')
    if not math.isfinite(args.poll_seconds) or not 0<args.poll_seconds<=1:
        parser.error('--poll-seconds must be in(0,1]')
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds<0:
        parser.error('--timeout-seconds must be finite and nonnegative')
    command = args.command[1:] if args.command[:1]==['--'] else args.command
    if not command and not args.dry_run:
        parser.error('Provide the command after --')
    events = args.events_log or args.log.with_name(args.log.name+'.events.jsonl')
    for path in (args.log,events,args.state_json):
        path.parent.mkdir(parents=True,exist_ok=True)
    state = {'schema':'pycartcaas.gpu-idle-launch.v1', 'phase':'initializing', 'gate_pid':os.getpid(),
        'started_utc':utc_now(), 'requested_devices':selectors, 'command_argv':command,
        'idle_seconds_required':args.idle_seconds, 'poll_seconds':args.poll_seconds,
        'criteria':'Every selected GPU: no NVML compute PID and utilization<5 percent, continuously sampled for>=10s',
        'child_log':str(args.log.resolve()), 'events_log':str(events.resolve()),
        'gate_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cuda_context_created_by_gate':False, 'unrelated_processes_modified':False,
        'process_tracking':'Linux pidfd + PID/kernel-starttime/UID verified observed descendants'}
    reader,child,tracker = None,None,None
    ownership = {}
    def emit(phase,snapshot,duration):
        state.update(phase=phase,updated_utc=utc_now(),gpu_snapshot=snapshot,
                     consecutive_idle_seconds=duration)
        with events.open('a') as stream:
            stream.write(json.dumps({'utc':state['updated_utc'],'gate_pid':os.getpid(),
                'phase':phase,'consecutive_idle_seconds':duration,'gpus':snapshot},allow_nan=False)+'\n')
        write_state(args.state_json,state)
    write_state(args.state_json,state)
    try:
        state['source_archive'] = archive_executed_sources(args.state_json)
        state['process_cleanup_policy'] = {'interrupt_grace_seconds':INTERRUPT_GRACE_SECONDS,
            'terminate_grace_seconds':TERMINATE_GRACE_SECONDS,'kill_grace_seconds':KILL_GRACE_SECONDS}
        write_state(args.state_json,state)
        reader = NvmlReader(selectors)
        snapshot = wait_until_idle(reader,args.idle_seconds,args.poll_seconds,args.timeout_seconds,emit)
        if args.dry_run:
            state.update(phase='ready_dry_run',finished_utc=utc_now(),exit_code=0)
            write_state(args.state_json,state)
            return 0
        environment = os.environ.copy()
        environment['CUDA_VISIBLE_DEVICES'] = ','.join(item['uuid'] for item in snapshot)
        environment['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        state.update(phase='launching',launch_utc=utc_now(),
            child_cuda_visible_devices=environment['CUDA_VISIBLE_DEVICES'],
            binding='Inspected physical UUIDs become child logical CUDA devices0..N-1')
        write_state(args.state_json,state)
        with args.log.open('a',buffering=1) as log:
            log.write('\n'+json.dumps({'gate_launch':state['launch_utc'],'argv':command,
                'CUDA_VISIBLE_DEVICES':environment['CUDA_VISIBLE_DEVICES']})+'\n')
            child,tracker,interrupted = spawn_tracked(command,log,environment,ownership)
            if child is not None:
                state.update(phase='running',child_pid=child.pid,process_tree=tracker.describe())
                write_state(args.state_json,state)
            if interrupted:raise KeyboardInterrupt()
            while child.poll() is None:
                state.update(updated_utc=utc_now(),gpu_snapshot=reader.snapshot(),
                             process_tree=tracker.snapshot())
                write_state(args.state_json,state)
                time.sleep(1.)
        code = int(child.returncode)
        survivors = any(item['running'] for item in tracker.snapshot())
        if survivors:
            tracker=cleanup_owned(child,tracker,state,args.state_json,
                reason='launcher_exited_with_owned_survivors',interrupt=False)
            if code==0:
                code=1
                state['error']='Launcher exited0 before its observed descendants finished'
        else:
            state['process_cleanup']=tracker.report()
        if state.get('owned_processes_still_running') and code==0:code=1
        state.update(phase='finished',finished_utc=utc_now(),exit_code=code)
        write_state(args.state_json,state)
        return code if code>=0 else 128-code
    except KeyboardInterrupt:
        child=child or ownership.get('child')
        tracker=tracker or ownership.get('tracker')
        try:
            tracker=cleanup_owned(child,tracker,state,args.state_json,
                reason='keyboard_interrupt',interrupt=True)
        except Exception as error:
            state['cleanup_error']=f'{type(error).__name__}: {error}'
        state.update(phase='interrupted',finished_utc=utc_now(),exit_code=130)
        write_state(args.state_json,state)
        return 130
    except Exception as exc:
        child=child or ownership.get('child')
        tracker=tracker or ownership.get('tracker')
        try:
            tracker=cleanup_owned(child,tracker,state,args.state_json,
                reason='gate_exception',interrupt=child is not None and child.poll() is None)
        except Exception as error:
            state['cleanup_error']=f'{type(error).__name__}: {error}'
        code = 124 if isinstance(exc,TimeoutError) else (127 if isinstance(exc,FileNotFoundError) else 1)
        state.update(phase='failed',finished_utc=utc_now(),error=f'{type(exc).__name__}: {exc}',exit_code=code)
        write_state(args.state_json,state)
        print(state['error'],file=sys.stderr)
        return code
    finally:
        if tracker is not None:tracker.close()
        if reader is not None:
            reader.close()


if __name__=='__main__':
    raise SystemExit(main())
