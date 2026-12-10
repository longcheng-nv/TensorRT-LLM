"""Select an existing Cartesian RHS launch schedule using completed local CUDA events."""
from collections import deque
from statistics import median

import torch


class StageSchedule:
    def __init__(self):
        self.pending = deque()
        self.samples = [deque(maxlen=7), deque(maxlen=7)]
        self.seen = [0, 0]
        self.calls = self.fallbacks = 0
        self.choice = False

    def choose(self):
        while self.pending and self.pending[0][2].query():
            whole, start, end = self.pending.popleft()
            self.seen[whole] += 1
            if self.seen[whole] > 1:
                self.samples[whole].append(start.elapsed_time(end))
        self.calls += 1
        # Alternating order cancels the linear part of clock and background
        # load drift. The very first sample of each shape includes cold JIT.
        if min(map(len, self.samples)) < 3:
            return (self.calls - 1) % 4 in (1, 2)
        split, whole = map(median, self.samples)
        if whole < .95*split:
            self.choice = True
        elif split < .95*whole:
            self.choice = False
        # Recheck the other schedule as the wake and network load evolve.
        return not self.choice if self.calls % 16 == 0 else self.choice

    def begin(self):
        whole = self.choose()
        if len(self.pending) >= 8:
            return whole, None
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        return whole, start

    def finish(self, whole, start):
        if start is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.pending.append((int(whole), start, end))

    def metadata(self):
        return dict(calls=self.calls, completed=self.seen.copy(), whole=self.choice,
                    median_ms=[median(q) if q else None for q in self.samples], fallbacks=self.fallbacks)


class AdaptiveRankRHS:
    def __init__(self):
        self.stages = tuple(StageSchedule() for _ in range(3))

    def exchange(self, solver, halo, q):
        stream = solver._comm_stream
        stream.wait_stream(torch.cuda.current_stream(q.device))

        def refresh():
            with torch.cuda.device(q.device), torch.cuda.stream(stream):
                padded = halo(q)
                return padded, stream.record_event()

        try:
            padded, ready = solver._comm_pool.submit(refresh).result()
            torch.cuda.current_stream(q.device).wait_event(ready)
            return padded
        except BaseException:
            torch.cuda.current_stream(q.device).wait_stream(stream)
            raise
