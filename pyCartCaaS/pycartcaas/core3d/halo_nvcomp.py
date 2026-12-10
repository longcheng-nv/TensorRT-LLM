"""Chunked GPU lossless halo packets using the nvCOMP 5 batched C API."""

import ctypes as ct
from contextlib import contextmanager
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from .halo_predictor import WordPredictor


class _Options(ct.Structure):
    # nvCOMP 5 LZ4, Zstd and Bitcomp C option records each occupy 64 bytes.
    _fields_ = [("values", ct.c_uint32 * 16)]


class _Alignment(ct.Structure):
    _fields_ = [(k, ct.c_size_t) for k in ("input", "output", "temp")]


class NvcompWorkspace:
    """All faces of one solver share scratch, including across CFL and overlap streams."""

    def __init__(self):
        self.lock = Lock()
        self.buffer = self.done = self.last_stream = None

    def reserve(self, cp, size, alignment):
        with self.lock:
            if self.buffer is None or self.buffer.nbytes < size:
                if self.done is not None:
                    self.done.synchronize()
                self.buffer = cp.empty(size, cp.uint8)
                self.done = cp.cuda.Event(disable_timing=True)
                self.last_stream = None
            if self.buffer.data.ptr % alignment:
                raise ValueError("nvCOMP workspace alignment unsupported")

    @contextmanager
    def use(self, stream):
        with self.lock:
            if self.last_stream is not None and self.last_stream != stream.ptr:
                stream.wait_event(self.done)
            try:
                yield self.buffer
            finally:
                self.done.record(stream)
                self.last_stream = stream.ptr


def _checked(result, function, arguments):
    if result:
        raise RuntimeError(f"{function.__name__} returned nvCOMP status {result}")
    return result


@lru_cache(maxsize=1)
def _library():
    soname = "libnvcomp.so.5"
    try:
        return ct.CDLL(soname)
    except OSError:
        package = "nvidia-libnvcomp-cu" + torch.version.cuda.split(".")[0]
        try:
            root = metadata.distribution(package)
            path = root.locate_file(Path("nvidia/libnvcomp/lib64") / soname)
            return ct.CDLL(str(path))
        except (metadata.PackageNotFoundError, OSError) as exc:
            raise RuntimeError(
                f"Predictive halo compression requires nvCOMP 5 ({package})"
            ) from exc


@lru_cache(maxsize=3)
def _api(algorithm):
    size, ptr, opt = ct.c_size_t, ct.c_void_p, _Options
    sizes = ct.POINTER(size)
    signatures = {
        "compress_alignment": (
            "CompressGetRequiredAlignments",
            [opt, ct.POINTER(_Alignment)],
        ),
        "decompress_alignment": (
            "DecompressGetRequiredAlignments",
            [opt, ct.POINTER(_Alignment)],
        ),
        "compress_temp": ("CompressGetTempSizeAsync", [size, size, opt, sizes, size]),
        "decompress_temp": (
            "DecompressGetTempSizeAsync",
            [size, size, opt, sizes, size],
        ),
        "max_chunk": ("CompressGetMaxOutputChunkSize", [size, opt, sizes]),
        "compress": (
            "CompressAsync",
            [ptr, ptr, size, size, ptr, size, ptr, ptr, opt, ptr, ptr],
        ),
        "decompress": (
            "DecompressAsync",
            [ptr, ptr, ptr, ptr, size, ptr, size, ptr, opt, ptr, ptr],
        ),
    }
    from types import SimpleNamespace

    funcs = SimpleNamespace()
    lib = _library()
    for key, (suffix, args) in signatures.items():
        fn = getattr(lib, "nvcompBatched" + algorithm + suffix)
        fn.argtypes, fn.restype, fn.errcheck = args, ct.c_int, _checked
        setattr(funcs, key, fn)
    return funcs


def _roundup(n, alignment):
    return (n + alignment - 1) // alignment * alignment


@lru_cache(maxsize=16)
def _packet_kernels(device):
    import cupy as cp

    module = cp.RawModule(
        code=r"""
    using U = unsigned long long;
    constexpr unsigned mask = 0xffffffffu;

    // One warp scans the short chunk directory in tiles. The encoder also
    // writes the length words; the decoder builds addresses only for this
    // packet's directory. Its caller checks the verdict before invoking nvCOMP.
    extern "C" __global__ void directory(int n, int alignment, U capacity, int header,
            int limit, int decode, unsigned char* wire, U* sizes, const int* status,
            U* offsets, U* pointers, long long* result) {
        const int lane = threadIdx.x;
        unsigned* lengths = reinterpret_cast<unsigned*>(wire);
        U base = 0;
        bool bad = false;
        for (int start = 0; start < n; start += 32) {
            const int i = start + lane;
            U bytes = 0;
            if (i < n) {
                bytes = decode ? lengths[i] : sizes[i];
                if (decode) sizes[i] = bytes;
                else lengths[i] = static_cast<unsigned>(bytes);
            }
            const bool good = i >= n || (bytes && bytes <= capacity && (decode || status[i] == 0));
            bad |= __any_sync(mask, !good);
            U padded = good ? (bytes + alignment - 1) / alignment * alignment : 0;
            U prefix = padded;
            for (int shift = 1; shift < 32; shift <<= 1) {
                U other = __shfl_up_sync(mask, prefix, shift);
                if (lane >= shift) prefix += other;
            }
            if (i < n) {
                offsets[i+1] = base + prefix;
                if (decode) pointers[i] = reinterpret_cast<U>(wire) + header + base + prefix - padded;
            }
            base += __shfl_sync(mask, prefix, 31);
        }
        if (lane == 0) {
            U total = base + header;
            if (decode) *result = !bad && total == static_cast<U>(limit);
            else *result = !bad && total < static_cast<U>(limit) ?
                static_cast<long long>(total) : -static_cast<long long>(limit);
        }
    }

    extern "C" __global__ void complete(int n, const U* actual, const U* expected,
                                         const int* status, long long* result) {
        bool good = true;
        for (int i=threadIdx.x; i<n; i+=32)
            good &= status[i] == 0 && actual[i] == expected[i];
        int valid = __all_sync(mask, good);
        if (!threadIdx.x) *result = valid;
    }

    extern "C" __global__ void gather(const unsigned char* slots, U stride,
        const U* sizes, const U* offsets, unsigned char* wire) {
        int j = blockIdx.x;
        U n = offsets[j+1] - offsets[j];
        for (U i=threadIdx.x; i<n; i+=blockDim.x)
            wire[offsets[j]+i] = i < sizes[j] ? slots[j*stride+i] : 0;
    }
    """,
        options=("--std=c++11",),
    )
    return tuple(module.get_function(n) for n in ("directory", "complete", "gather"))


class PredictiveFace:
    """Separate per-link histories; all scans and payload bytes stay on the GPU."""

    chunk = 65536

    def __init__(self, send, receive, algorithm, workspace=None, *, private_receive=False, compact_metadata=False):
        import cupy as cp

        if (
            send.dtype != torch.float64
            or send.device.type != "cuda"
            or not send.is_contiguous()
        ):
            raise ValueError("Predictive faces require contiguous FP64 CUDA words")
        if (
            receive.shape != send.shape
            or receive.dtype != send.dtype
            or receive.device != send.device
            or not receive.is_contiguous()
        ):
            raise ValueError("Receive face must match the send face")
        self.cp, self.device = cp, send.device
        self.compact_metadata = compact_metadata
        self.send_raw, self.recv_raw = (
            v.view(torch.uint8).reshape(-1) for v in (send, receive)
        )
        if not 0 < len(self.send_raw) < 2**31:
            raise ValueError("Predictive faces require a nonempty packet under 2 GiB")
        self.tx, self.rx = (
            torch.empty_like(self.send_raw),
            torch.empty_like(self.recv_raw),
        )
        self.count = torch.empty(1, dtype=torch.int64, device=self.device)
        self.peer_count = torch.empty_like(self.count)
        spatial_difference = algorithm != "ZstdTemporal"
        if not spatial_difference:
            algorithm = "Zstd"
        self.api = _api(algorithm)
        self.enc_opts, self.dec_opts = _Options(), _Options()
        if algorithm == "Bitcomp":
            self.enc_opts.values[1] = (
                7  # Bitcomp default algorithm, NVCOMP_TYPE_ULONGLONG
            )
        with cp.cuda.Device(self.device.index), self._stream():
            self.source, self.target = (
                cp.from_dlpack(v).view(cp.uint64).reshape(-1) for v in (send, receive)
            )
            self.predictor = WordPredictor(
                cp,
                send.numel(),
                bitshuffle=algorithm != "Bitcomp",
                spatial_difference=spatial_difference,
                receive_history=self.target if private_receive else None,
            )
            self.wires = tuple(cp.from_dlpack(v) for v in (self.tx, self.rx))
            x = self.predictor.planes
            self.chunks = (x.nbytes + self.chunk - 1) // self.chunk
            maximum, enc_temp, dec_temp = (ct.c_size_t() for _ in range(3))
            enc_align, dec_align = _Alignment(), _Alignment()
            self.api.compress_alignment(self.enc_opts, ct.byref(enc_align))
            self.api.decompress_alignment(self.dec_opts, ct.byref(dec_align))
            self.api.max_chunk(self.chunk, self.enc_opts, ct.byref(maximum))
            self.api.compress_temp(
                self.chunks, self.chunk, self.enc_opts, ct.byref(enc_temp), x.nbytes
            )
            self.api.decompress_temp(
                self.chunks, self.chunk, self.dec_opts, ct.byref(dec_temp), x.nbytes
            )
            # Bitcomp's embedded 64-bit type is known only from the packet.
            # Its generic decoder alignment query cannot express that type.
            self.alignment = max(dec_align.input, enc_align.output, 16)
            self.header = _roundup(4 * self.chunks, self.alignment)
            self.capacity = maximum.value
            self.stride = _roundup(self.capacity, max(enc_align.output, 16))
            if compact_metadata:
                # The routed writer places residuals directly into the final
                # outgoing wire. Only the tag and 256 group ends live here.
                self.stride = _roundup(8+2*(self.chunk//(8*32)),16)
            self.max_temp = max(enc_temp.value, dec_temp.value, 1)
            self.workspace = workspace if workspace is not None else NvcompWorkspace()
            self.workspace.reserve(
                cp, self.max_temp, max(enc_align.temp, dec_align.temp)
            )
            self.slots = cp.empty(self.stride * self.chunks, cp.uint8)
            ids = cp.arange(self.chunks, dtype=cp.uint64)
            self.plain_ptrs = np.uint64(x.data.ptr) + ids * self.chunk
            self.slot_ptrs = np.uint64(self.slots.data.ptr) + ids * self.stride
            self.lengths = cp.minimum(self.chunk, x.nbytes - ids * self.chunk)
            self.sizes = cp.empty(self.chunks, dtype=cp.uint64)
            self.offsets = cp.zeros(self.chunks + 1, dtype=cp.uint64)
            self.status = cp.empty(self.chunks, cp.int32)
            self.actual = cp.empty_like(self.sizes)
            self.wires[0][: self.header] = 0
            self.directory, self.complete, self.gather = _packet_kernels(
                self.device.index
            )
            self.pointers = cp.empty_like(self.sizes)
            self.valid = cp.empty(1, cp.int64)
            # Persistent addresses used by the batched API must meet each backend's alignment.
            buffers = [
                (x, enc_align.input),
                (x, dec_align.output),
                (self.slots, enc_align.output),
                (self.wires[1], dec_align.input),
            ]
            if any(
                a.data.ptr % alignment for a, alignment in buffers
            ) or self.chunk % max(enc_align.input, dec_align.output):
                raise ValueError(
                    "nvCOMP buffer alignment is unsupported by this face workspace"
                )

    def _stream(self):
        return self.cp.cuda.ExternalStream(
            torch.cuda.current_stream(self.device).cuda_stream
        )

    def _plan(self, size, *, decode):
        result = self.valid.data.ptr if decode else self.count.data_ptr()
        self.directory(
            (1,),
            (32,),
            (
                np.int32(self.chunks),
                np.int32(self.alignment),
                np.uint64(self.capacity),
                np.int32(self.header),
                np.int32(size),
                np.int32(decode),
                self.wires[int(decode)],
                self.sizes,
                self.status,
                self.offsets,
                self.pointers,
                np.uint64(result),
            ),
        )

    def measure(self):
        with self._stream() as stream:
            self.predictor.predict(self.source)
            with self.workspace.use(stream) as temp:
                self.api.compress(
                    self.plain_ptrs.data.ptr,
                    self.lengths.data.ptr,
                    self.chunk,
                    self.chunks,
                    temp.data.ptr,
                    self.max_temp,
                    self.slot_ptrs.data.ptr,
                    self.sizes.data.ptr,
                    self.enc_opts,
                    self.status.data.ptr,
                    stream.ptr,
                )
            self._plan(len(self.send_raw), decode=False)

    def pack(self, size):
        with self._stream():
            # Raw and encoded packets both become the next comparison state.
            self.predictor.tx_history[:] = self.source
            if size < 0:
                return self.send_raw
            wire = self.wires[0]
            self.gather(
                (self.chunks,),
                (256,),
                (
                    self.slots,
                    np.uint64(self.stride),
                    self.sizes,
                    self.offsets,
                    wire[self.header :],
                ),
            )
            return self.tx[:size]

    def receive(self, size):
        if size == -len(self.recv_raw):
            return self.recv_raw
        if not self.header < size < len(self.recv_raw):
            raise ValueError(f"Invalid predictive face length {size}")
        return self.rx[:size]

    def unpack(self, size):
        with self._stream() as stream:
            if size < 0:
                self.predictor.rx_history[:] = self.target
                return
            self._plan(size, decode=True)
            if not self.valid.item():
                raise ValueError("Invalid compressed chunk directory")
            with self.workspace.use(stream) as temp:
                self.api.decompress(
                    self.pointers.data.ptr,
                    self.sizes.data.ptr,
                    self.lengths.data.ptr,
                    self.actual.data.ptr,
                    self.chunks,
                    temp.data.ptr,
                    self.max_temp,
                    self.plain_ptrs.data.ptr,
                    self.dec_opts,
                    self.status.data.ptr,
                    stream.ptr,
                )
            self.complete(
                (1,),
                (32,),
                (
                    np.int32(self.chunks),
                    self.actual,
                    self.lengths,
                    self.status,
                    self.valid,
                ),
            )
            if not self.valid.item():
                raise ValueError("nvCOMP could not restore the entire face")
            self.predictor.restore(self.target)
