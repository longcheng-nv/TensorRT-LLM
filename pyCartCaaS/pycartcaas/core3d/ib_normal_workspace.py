"""Reuse scalar normal-PCG CUDA graph and registers across changing stage matrices."""

import numpy as np

from .ib_normal_pcg import _kernels


class PersistentNormalPCG:
    """Each solve copies current operands, resets the zero guess and returns private output."""

    def __init__(self, batch=64):
        if batch < 1 or type(batch) is not int:
            raise ValueError("Expected a positive PCG batch size")
        self.batch = batch
        self.signature = None
        self.rebuilds = 0

    def _allocate(self, cp, matrix, inverse_lower, order, b):
        n = b.shape[0]
        groups, vectors = (n + 31) // 32, (n + 255) // 256
        self.capacity = len(matrix.data) + max(32, len(matrix.data) // 8)
        self.ptr = cp.empty_like(matrix.indptr)
        self.cols = cp.empty(self.capacity, cp.int32)
        self.data = cp.empty(self.capacity, cp.float64)
        self.order = cp.empty_like(order)
        self.lower = cp.empty(inverse_lower.shape, dtype=inverse_lower.dtype)
        self.x, self.r, self.z, self.p, self.ap = [cp.empty_like(b) for _ in range(5)]
        self.state, partial = cp.empty(7, cp.float64), cp.empty(groups, cp.float64)
        self.partial = partial  # the captured kernel arguments borrow its address
        self.counts = np.empty(7, dtype=np.float64)
        pre, mv, advance, direction, reduce = _kernels(cp.cuda.Device().id)
        size = np.int32(n)
        self.pre = pre
        self.pre_args = (
            size,
            self.order,
            self.lower,
            self.r,
            self.z,
            partial,
            self.state,
        )
        mv_args = (
            size,
            self.ptr,
            self.cols,
            self.data,
            self.p,
            self.ap,
            partial,
            self.state,
        )
        advance_args = size, self.x, self.r, self.p, self.ap, partial, self.state
        direction_args = size, self.p, self.z, self.state
        self.reduce = reduce
        self.reduce_args = [
            (
                np.int32(vectors if op == 2 else groups),
                np.int32(op),
                partial,
                self.state,
            )
            for op in range(4)
        ]

        reduce_args, pre_args = self.reduce_args, self.pre_args

        def iteration():
            mv((groups,), (256,), mv_args)
            reduce((1,), (256,), reduce_args[1])
            advance((vectors,), (256,), advance_args)
            reduce((1,), (256,), reduce_args[2])
            pre((groups,), (256,), pre_args)
            reduce((1,), (256,), reduce_args[3])
            direction((vectors,), (256,), direction_args)

        self.iteration = iteration
        self.stream.begin_capture()
        try:
            for _ in range(self.batch):
                iteration()
        finally:
            self.graph = self.stream.end_capture()
        self.rebuilds += 1

    def solve(self, cp, matrix, inverse_lower, order, b, norm, inner_rtol, limit):
        reference_norm = float(norm.item())
        if reference_norm == 0:
            return cp.zeros_like(b), cp.zeros(1, cp.int64)
        device, n = cp.cuda.Device().id, b.shape[0]
        batch = self.batch
        signature = device, n, batch
        if self.signature is None or self.signature[0] != device:
            self.stream = cp.cuda.Stream(non_blocking=True)
        caller = cp.cuda.get_current_stream()
        self.stream.wait_event(caller.record())
        with self.stream:
            try:
                if self.signature != signature or len(matrix.data) > self.capacity:
                    self._allocate(cp, matrix, inverse_lower, order, b)
                    self.signature = signature
                # Poses change graph structure and factors. Refresh every operand,
                # including same-address buffers overwritten in place by a caller.
                self.ptr[:] = matrix.indptr
                self.cols[: len(matrix.indices)] = matrix.indices
                self.data[: len(matrix.data)] = matrix.data
                self.order[:] = order
                self.lower[:] = inverse_lower
                self.r[:] = b
                self.x.fill(0)
                self.state.set(
                    np.asarray(
                        [
                            0.0,
                            0.0,
                            0.0,
                            1.0,
                            (reference_norm * inner_rtol) ** 2,
                            0.0,
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                )
                self.pre(((n + 31) // 32,), (256,), self.pre_args)
                self.reduce((1,), (256,), self.reduce_args[0])
                cp.copyto(self.p, self.z)
                for first in range(0, limit, batch):
                    if first + batch <= limit:
                        self.graph.launch(self.stream)
                    else:
                        for _ in range(limit - first):
                            self.iteration()
                    self.state.get(out=self.counts)
                    if self.counts[6]:
                        raise RuntimeError(
                            "Root exact PCG lost a positive finite search curvature"
                        )
                    if not self.counts[3]:
                        return self.x.copy(), cp.asarray(
                            [int(self.counts[5])], dtype=cp.int64
                        )
                raise RuntimeError(
                    f"Root exact PCG exceeded{limit}iterations; no fallback"
                )
            finally:
                caller.wait_event(self.stream.record())
