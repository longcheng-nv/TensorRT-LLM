"""Bind native DC kernel arguments once for an exclusive, contiguous SSPRK register."""
import numpy as np
from ..core2d.dc_filter import DC_DETECTOR, DC_STENCILS


class DCRegisterArguments:
    def __init__(self):
        self.signature = None
        self.axes = ()
        self.buffers = None

    def bind(self, op, field):
        config = op.config
        signature = (tuple(field.shape[1:]), tuple(config.periodic_axes), config.dc_filter_scale, config.dc_filter_threshold)
        if signature != self.signature:
            nz, ny, nx = field.shape[1:]
            starts = op.layout.bounds
            self.axes = tuple((
                np.int64(op.n), np.int64(op.n//length), np.int32(length), np.int64(stride),
                np.int32(3 * (-1 in op.peers[j])), np.int32(3 * (1 in op.peers[j])),
                np.int32(starts[j][0]), np.int32(op.layout.shape_xyz[j]), np.int32("xyz"[j] in config.periodic_axes),
                op.metrics[j], np.int32(op.weighted), np.float64(config.dc_filter_scale),
                np.float64(config.dc_filter_threshold), *map(np.float64, DC_DETECTOR), *map(np.float64, DC_STENCILS[2])
            ) for j, (length, stride) in enumerate(zip((nx, ny, nz), (1, nx, nx*ny))))
            self.signature = signature
        # The operator owns its workspaces; the active field is held by
        # _filter_register until all dependent streams have rejoined.
        self.buffers = tuple(np.uint64(v.data_ptr()) for v in (field, op.pressure, op.proposed, op.mask))

    def release(self):
        self.buffers = None

    def propose(self, axis, kernel, cells, flow, pressure, extra):
        field, p, proposed, mask = self.buffers
        kernel(((cells+255)//256,), (256,), (field, *flow, p, *pressure, proposed, mask, *self.axes[axis], *extra))
