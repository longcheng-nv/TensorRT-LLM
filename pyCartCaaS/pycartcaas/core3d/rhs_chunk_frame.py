"""Early whole Bitcomp chunks of an RHS owned face, in its original wire format."""

import numpy as np
import torch


class RhsChunkFrame:
    """Split only at an original 64 KiB chunk boundary before the forwarded edges."""

    def __init__(self, codec, owned_words):
        from .halo_nvcomp import _api

        if codec.api is not _api("Bitcomp"):
            raise ValueError("Early RHS chunks require the independent FP64 Bitcomp predictor")
        self.codec = codec
        self.block_encoder = getattr(codec, "compress_chunks", None)
        self.head = owned_words * 8 // codec.chunk
        if not 0 < self.head < codec.chunks:
            raise ValueError("An early frame needs complete owned chunks and a later tail")
        self.head_count = torch.empty_like(codec.count)
        self.peer_head_count = torch.empty_like(codec.peer_count)
        self.limit = len(codec.send_raw) - (codec.chunks - self.head) * codec.stride

    def _compress(self, begin, end):
        if self.block_encoder is not None:
            self.block_encoder(begin, end)
            return
        c = self.codec
        first = begin * c.chunk // 8
        last = min(end * c.chunk // 8, len(c.source))
        length = last - first
        predictor = c.predictor
        with c._stream() as stream:
            predictor.encode_kernel(
                ((length + 127) // 128,), (128,),
                (np.int32(length), c.source[first:last], predictor.tx_history[first:last],
                 predictor.planes[8 * first:8 * last]),
            )
            with c.workspace.use(stream) as temp:
                c.api.compress(
                    c.plain_ptrs[begin:].data.ptr, c.lengths[begin:].data.ptr, c.chunk,
                    end - begin, temp.data.ptr, c.max_temp, c.slot_ptrs[begin:].data.ptr,
                    c.sizes[begin:].data.ptr, c.enc_opts, c.status[begin:].data.ptr, stream.ptr,
                )

    def measure_head(self):
        c = self.codec
        self._compress(0, self.head)
        if self.limit <= c.header:
            self.head_count.zero_()
            return
        with c._stream():
            # This sufficient bound accounts for an incompressible tail. A bad
            # chunk status also declines the early transfer. The complete call
            # later decides the original signed raw/encoded count in all cases.
            c.directory(
                (1,), (32,),
                (np.int32(self.head), np.int32(c.alignment), np.uint64(c.capacity),
                 np.int32(c.header), np.int32(self.limit), np.int32(0),
                 c.wires[0], c.sizes, c.status, c.offsets, c.pointers,
                 np.uint64(self.head_count.data_ptr())),
            )

    def _gather(self, begin, end):
        c = self.codec
        with c._stream():
            c.gather(
                (end - begin,), (256,),
                (c.slots[begin * c.stride:], np.uint64(c.stride), c.sizes[begin:],
                 c.offsets[begin:], c.wires[0][c.header:]),
            )

    def _head_buffer(self, wire, count):
        c = self.codec
        if count <= 0:
            return None
        if not c.header < count < len(wire) or count % c.alignment:
            raise ValueError(f"Invalid early RHS chunk frame length {count}")
        return wire[:count]

    def send_head(self, count):
        packet = self._head_buffer(self.codec.tx, count)
        if packet is not None:
            self._gather(0, self.head)
        return packet

    def receive_head(self, count):
        return self._head_buffer(self.codec.rx, count)

    def measure_tail(self):
        c = self.codec
        self._compress(self.head, c.chunks)
        with c._stream():
            c._plan(len(c.send_raw), decode=False)

    def _tail(self, wire, size, sent_head):
        c = self.codec
        if not c.header < sent_head < size <= len(wire) or sent_head % c.alignment:
            raise ValueError(f"Invalid late RHS frame bounds {sent_head}, {size}")
        # All original chunk lengths for the prefix and its aligned compressed
        # bytes are already present. Repair just the late directory entries.
        return wire[4 * self.head:4 * c.chunks], wire[sent_head:size]

    def send_tail(self, size, sent_head):
        c = self.codec
        if size < 0 or sent_head <= 0:
            return None, c.pack(size)
        patch, payload = self._tail(c.tx, size, sent_head)
        with c._stream():
            c.predictor.tx_history[:] = c.source
        self._gather(self.head, c.chunks)
        return patch, payload

    def receive_tail(self, size, received_head):
        c = self.codec
        if size < 0 or received_head <= 0:
            return None, c.receive(size)
        # Standard validation covers the original total signed count.
        wire = c.receive(size)
        return self._tail(wire, size, received_head)
