"""Keep the validation barrier only when an incoming frame has a directory to inspect."""


def validate_routed_frames(encoded, sizes, health, batch=None, *, allow_literals=False):
    """All receive slices have already passed their signed-length checks.

    A zero count reuses the last absolute packet and a negative count carries
    exactly that many literal FP64 bytes. Neither contains a directory, offsets
    or variable-length groups. Every bit pattern is a valid literal word.
    """
    if allow_literals and not any(size > 0 for size in sizes):
        # Retain the public success verdict even on a successful retry after
        # an earlier corrupt frame. Same-stream consumers observe this write.
        health.fill_(1)
        return True
    if batch is None:
        for p, size in zip(encoded, sizes):
            p.codec.prepare_unpack(size)
    else:
        batch.prepare(sizes)
    if not all(health.tolist()):
        raise ValueError("Invalid directory or residual group in a direct RHS packet")
    return False
