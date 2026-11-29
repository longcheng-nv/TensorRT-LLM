"""Identity-checked cleanup of an observed Linux child process tree.

Create the tracker immediately after Popen and refresh it while the launcher
runs. Descendants keep their recorded identity after reparenting or setsid().
Only observed descendants of that exact root are owned. A process that escaped
before observation is never inferred from its name, command or GPU use.

Signals use stable Linux pidfds after checking PID, kernel start time and UID;
PID reuse cannot redirect them to a different process. This module imports no
GPU library and never signals a process group or searches for command patterns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import select
import signal
import time


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    starttime_ticks: int
    uid: int
    ppid: int
    process_group: int
    session: int


def read_identity(pid: int) -> ProcessIdentity:
    """Parse /proc stat including commands containing spaces/parentheses."""
    directory=Path('/proc')/str(pid)
    stat=(directory/'stat').read_text()
    fields=stat[stat.rfind(')')+2:].split()
    return ProcessIdentity(int(pid),int(fields[19]),directory.stat().st_uid,
        int(fields[1]),int(fields[2]),int(fields[3]))


def same_process(left, right):
    return (left.pid,left.starttime_ticks,left.uid)==(right.pid,right.starttime_ticks,right.uid)


class ProcessTreeTracker:
    """Track an explicitly owned launcher's descendants without session limits.

    ``expected_starttime_ticks`` binds a saved root record when supplied.
    ``snapshot()`` must also run during the child's lifetime, not just after
    cancellation. ``interrupt_and_cleanup`` signals observed processes, waits,
    then escalates only still-running, identity-verified owned survivors.
    """
    def __init__(self, root_pid, *, expected_starttime_ticks=None):
        if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
            raise RuntimeError('Safe process-tree cleanup requires Linux pidfd APIs; no PID-only fallback')
        if type(root_pid) is not int or root_pid<=0 or root_pid==os.getpid():
            raise ValueError('root_pid must name a separately launched child')
        identity=read_identity(root_pid)
        if identity.uid!=os.geteuid():
            raise PermissionError('The explicitly owned root must have the current effective UID')
        if expected_starttime_ticks is not None and identity.starttime_ticks!=expected_starttime_ticks:
            raise RuntimeError('Root PID starttime differs from the recorded identity')
        self.root=identity
        self.records={}
        self.events=[]
        self.closed=False
        if not self._bind(identity,depth=0):
            raise ProcessLookupError('Root identity changed before its pidfd could be bound')
        try:self.snapshot()
        except Exception:
            self.close()
            raise

    def _event(self, kind, **values):
        self.events.append({'utc':datetime.now(timezone.utc).isoformat(),
            'event':kind,**values})

    def _bind(self, identity, *, depth):
        try:
            descriptor=os.pidfd_open(identity.pid,0)
        except ProcessLookupError:
            return False
        try:
            current=read_identity(identity.pid)
            if not same_process(identity,current):
                os.close(descriptor)
                return False
        except OSError:
            os.close(descriptor)
            return False
        self.records[identity.pid]={'identity':identity,'pidfd':descriptor,'depth':depth}
        self._event('observed',identity=asdict(identity),depth=depth,pidfd_bound=True)
        return True

    def _running(self, record):
        poll=select.poll();poll.register(record['pidfd'],select.POLLIN)
        if poll.poll(0):
            return False  # Includes zombies: they have exited and own no CUDA context.
        try:return same_process(record['identity'],read_identity(record['identity'].pid))
        except (FileNotFoundError,ProcessLookupError):return False

    def snapshot(self):
        if self.closed:raise RuntimeError('Process tree tracker is closed')
        observed={}
        for directory in Path('/proc').iterdir():
            if not directory.name.isdecimal():continue
            try:
                identity=read_identity(int(directory.name))
                if identity.uid==self.root.uid:observed[identity.pid]=identity
            except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        frontier=[record for record in self.records.values() if self._running(record)]
        expanded=set()
        while frontier:
            parent=frontier.pop()
            identity=parent['identity']
            if identity.pid in expanded:continue
            expanded.add(identity.pid)
            for candidate in observed.values():
                if candidate.pid in self.records or candidate.ppid!=identity.pid:
                    continue
                if candidate.starttime_ticks<identity.starttime_ticks:
                    continue
                # Re-read the parent after observing its child. A recycled
                # parent PID cannot establish ownership for an unrelated child.
                if not self._running(parent):continue
                if self._bind(candidate,depth=parent['depth']+1):
                    frontier.append(self.records[candidate.pid])
        return self.describe()

    def describe(self):
        return [{'identity':asdict(record['identity']),'depth':record['depth'],
                 'running':self._running(record)}
                for record in sorted(self.records.values(),key=lambda item:item['identity'].pid)]

    def _signal(self, record, number):
        if not self._running(record):return False
        identity=record['identity']
        try:
            # pidfd remains bound to this process if it exits/reuses its PID
            # between the identity check and this syscall.
            signal.pidfd_send_signal(record['pidfd'],number)
            self._event('signal',identity=asdict(identity),signal=signal.Signals(number).name,
                        pidfd_verified=True)
            return True
        except ProcessLookupError:
            return False
        except PermissionError as error:
            self._event('signal_failed',identity=asdict(identity),
                        signal=signal.Signals(number).name,error=str(error))
            return False

    def send_interrupt(self, *, include_descendants=True):
        self.snapshot()
        selected=sorted(self.records.values(),key=lambda item:item['depth'],reverse=True)
        for record in selected:
            if include_descendants or record['identity'].pid==self.root.pid:
                self._signal(record,signal.SIGINT)

    def _wait(self, duration, poll_interval):
        deadline=time.monotonic()+duration
        while True:
            self.snapshot()
            if not any(self._running(record) for record in self.records.values()):
                return True
            remaining=deadline-time.monotonic()
            if remaining<=0:return False
            time.sleep(min(poll_interval,remaining))

    @staticmethod
    def _validate_waits(*values):
        if any(not math.isfinite(value) or value<0 for value in values):
            raise ValueError('Cleanup grace/poll durations must be finite and nonnegative')

    def cleanup_survivors(self, *, terminate_grace=5.,kill_grace=2.,poll_interval=.05):
        self._validate_waits(terminate_grace,kill_grace,poll_interval)
        if poll_interval==0:raise ValueError('poll_interval must be positive')
        self.snapshot()
        for record in sorted(self.records.values(),key=lambda item:item['depth'],reverse=True):
            self._signal(record,signal.SIGTERM)
        if not self._wait(terminate_grace,poll_interval):
            for record in sorted(self.records.values(),key=lambda item:item['depth'],reverse=True):
                self._signal(record,signal.SIGKILL)
            self._wait(kill_grace,poll_interval)
        return self.report()

    def interrupt_and_cleanup(self, *, interrupt_grace=30.,terminate_grace=5.,
                              kill_grace=2.,poll_interval=.05):
        self._validate_waits(interrupt_grace,terminate_grace,kill_grace,poll_interval)
        if poll_interval==0:raise ValueError('poll_interval must be positive')
        self.send_interrupt()
        if self._wait(interrupt_grace,poll_interval):return self.report()
        return self.cleanup_survivors(terminate_grace=terminate_grace,
            kill_grace=kill_grace,poll_interval=poll_interval)

    def report(self):
        processes=self.describe()
        return {'schema':'pycartcaas.verified-process-tree-cleanup.v1',
            'root':asdict(self.root),'processes':processes,
            'all_observed_exited':not any(item['running'] for item in processes),
            'signals_use_pidfds':True,'unobserved_processes_signaled':False,
            'scope':'Only the explicitly owned root and its observed identity-verified descendants; no process-group or command-pattern signals.',
            'events':list(self.events)}

    def close(self):
        if not self.closed:
            for record in self.records.values():os.close(record['pidfd'])
            self.closed=True

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
