"""Prepare the owned part of exact-prefix faces during intermediate RK validation."""

import torch


class PrimaryLease:
    def __init__(self, halo):
        from .rhs_halo import _FaceSection

        self.stream = torch.cuda.Stream(device=halo.out.device)
        self.parts = {}
        for axis, (faces, _, _) in enumerate(halo.sweeps):
            selected = {}
            for side, face in faces.items():
                codec = face.codec
                if codec is None:
                    continue
                owned_words = face.pieces[0][2].numel()
                has_edges = len(face.pieces) > 1
                head = owned_words // (codec.chunk // 8) if has_edges else codec.chunks
                if head:
                    edges = _FaceSection(face, halo.out, edges=True) if has_edges else None
                    selected[side] = (face, head, edges)
            if selected:
                self.parts[axis] = selected
        self.pending = self.active = None
        self.calls = self.hits = self.drops = self.measured = 0
        self.full_head_chunks = self.forwarded_chunks = 0

    @property
    def statistics(self):
        return dict(calls=self.calls, hits=self.hits, drops=self.drops, measured=self.measured,
                    full_head_chunks=self.full_head_chunks, forwarded_chunks=self.forwarded_chunks)

    def discard(self):
        for lease in (self.pending, self.active):
            if lease is not None:
                torch.cuda.current_stream(self.stream.device).wait_event(lease[2])
        self.drops += int(self.pending is not None)
        self.pending = self.active = None

    def begin(self, q):
        self.discard()
        if not self.parts or torch.is_inference(q):
            return
        self.stream.wait_stream(torch.cuda.current_stream(q.device))
        try:
            with torch.cuda.stream(self.stream):
                q.record_stream(self.stream)
                events = {}
                for axis, faces in self.parts.items():
                    dimension = 3 - axis
                    for side, (face, head, edges) in faces.items():
                        offset = 0 if side < 0 else q.shape[dimension] - 6
                        face.pieces[0][2].copy_(q.narrow(dimension, offset, 6))
                        if edges is None:
                            face.codec.measure()
                        else:
                            face.codec.blocks.compress_chunks(0, head)
                        self.measured += 1
                    events[axis] = self.stream.record_event()
                self.pending = (q, q._version, self.stream.record_event(), events)
                self.calls += 1
        except Exception:
            torch.cuda.current_stream(q.device).wait_stream(self.stream)
            self.pending = None

    def take(self, q):
        if self.pending is None:
            self.discard()
            return False
        field, version, _, _ = self.pending
        if field is not q or field._version != version:
            self.discard()
            return False
        self.active, self.pending = self.pending, None
        self.hits += 1
        return True

    def finish_axis(self, axis):
        import cupy as cp
        import numpy as np

        if self.active is None or axis not in self.parts:
            return ()
        torch.cuda.current_stream(self.stream.device).wait_event(self.active[3][axis])
        faces = self.parts[axis]
        for face, head, edges in faces.values():
            self.full_head_chunks += head
            if edges is None:
                continue
            # The preceding sweeps have now published the forwarded ghosts.
            # Their first chunk can also contain unaligned trailing owned words.
            edges.copy(False)
            codec = face.codec
            with cp.cuda.Device(codec.device.index), codec._stream():
                codec.blocks.compress_chunks(head, codec.chunks)
                codec._plan(len(codec.send_raw), decode=False)
                codec._omit((1,), (32,), (np.int32(codec.chunks), codec.sizes,
                                         np.uint64(codec.count.data_ptr())))
            self.forwarded_chunks += codec.chunks - head
        return faces.keys()
