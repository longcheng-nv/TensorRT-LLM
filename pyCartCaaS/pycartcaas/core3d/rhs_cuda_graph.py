"""CUDA-graph replay of fixed-address packet kernels between host/network joins."""

import numpy as np
import torch


class PacketGraphs:
    def __init__(self, device, max_variants=24):
        self.device = device
        self.max_variants = max_variants
        self.stream = torch.cuda.Stream(device=device)
        self.graphs = {}
        self.warmed = set()
        self.streams = {}
        self.replays = 0

    def run(self, key, work):
        current = torch.cuda.current_stream(self.device)
        if torch.cuda.is_current_stream_capturing():
            work()
            return
        graph = self.graphs.get(key)
        if graph is None:
            if key not in self.warmed or len(self.graphs) >= self.max_variants:
                work()
                if len(self.warmed) < 2*self.max_variants:
                    self.warmed.add(key)
                return
            # All CuPy kernels and copy variants have executed once eagerly.
            # Capture only device work on solver-owned allocations. Network
            # submission and data-dependent length/health reads stay outside.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                graph.capture_begin(capture_error_mode='thread_local')
                try:
                    work()
                finally:
                    graph.capture_end()
            self.graphs[key] = graph
        graph.replay()
        self.streams[current.cuda_stream] = current
        self.replays += 1

    def close(self):
        for stream in self.streams.values():
            stream.synchronize()
        self.graphs.clear()
        self.warmed.clear()
        self.streams.clear()


class GraphCodecBatch:
    """Retain each signed packet, independent history and original GPU verdict."""

    def __init__(self, codecs, graphs):
        self.codecs = tuple(codecs)
        self.graphs = graphs

    def pack(self, sizes):
        modes = tuple((s>0)-(s<0) for s in sizes)
        if not any(modes):
            return [c.tx[:0] for c in self.codecs]
        def gather():
            for c, mode in zip(self.codecs, modes):
                # Positive length selects gather; only the Python wire view
                # depends on its magnitude. Its true bound is applied below.
                c.pack(mode)
        self.graphs.run(('pack',modes),gather)
        return [c.tx[:s] if s>=0 else c.send_raw for c,s in zip(self.codecs,sizes)]

    def prepare(self, sizes):
        encoded = tuple(s > 0 for s in sizes)
        # The directory check includes the actual incoming byte count. Its
        # kernel arguments can change every stage, so keep this launch eager.
        for c, size, active in zip(self.codecs,sizes,encoded):
            if active:
                with c.cp.cuda.Device(c.device.index), c._stream():
                    c._plan(size,decode=True)
        def restore():
            for c, active in zip(self.codecs,encoded):
                with c.cp.cuda.Device(c.device.index), c._stream():
                    if not active:
                        c.valid.fill(1)
                        continue
                    blocks = c.blocks
                    c.status.fill(0)
                    blocks.decode(((blocks.words+127)//128,), (128,),
                                  (np.int32(blocks.words),c.pointers,c.sizes,c.predictor.rx_history,
                                   blocks.residual,c.status,c.valid))
                    blocks.verdict((1,), (32,), (np.int32(c.chunks),c.status,c.valid))
        self.graphs.run(('restore',encoded),restore)

    def commit(self, sizes):
        modes=tuple((s>0)-(s<0) for s in sizes)
        if not any(modes):
            for c in self.codecs:c.commit_unpack(0)
            return
        def commit():
            for c,mode in zip(self.codecs,modes):
                c.commit_unpack(mode)
        self.graphs.run(('commit',modes),commit)
