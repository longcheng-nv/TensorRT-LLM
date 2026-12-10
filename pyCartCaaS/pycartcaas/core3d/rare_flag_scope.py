"""Private rare-division flags for speculative CUDA work on one host context."""
from contextlib import contextmanager
from contextvars import ContextVar

_PRIVATE = ContextVar("pcc_speculative_rare_flag", default=None)


def current(device):
    flag = _PRIVATE.get()
    return flag if flag is not None and flag.device == device else None


@contextmanager
def use(flag):
    token = _PRIVATE.set(flag)
    try:
        yield
    finally:
        _PRIVATE.reset(token)


def publish(global_flag, per_tile, launched, kept):
    """Only a tile consumed by the physical stage may request an exact redo."""
    import torch
    if not kept:
        return
    if per_tile.is_cuda:
        # The producer allocates on the lookahead stream. The main stream
        # still reads this storage after publish returns to the caller.
        per_tile.record_stream(torch.cuda.current_stream(per_tile.device))
    if kept == launched:
        selected = per_tile
    else:
        picked = set(kept)
        rows = [j for j, i in enumerate(launched) if i in picked]
        selected = per_tile[rows]
    value = selected[:, 0].amax()
    torch.maximum(global_flag[0], value, out=global_flag[0])
