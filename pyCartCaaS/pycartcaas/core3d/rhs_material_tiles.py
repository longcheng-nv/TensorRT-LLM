"""Private Cartesian RHS inputs and intermediates suitable for a local GPU memory pool."""
import torch

from .material_pool import material_pool


def dense_input(view, pack, mode):
    """A borrowed contiguous rank input always keeps its original allocation."""
    with material_pool(view, mode):
        if pack:
            from .prepare_cute import _PackedInput
            prepared = _PackedInput(view)
            if prepared.arguments is not None:
                return prepared.dense, prepared
        return view.contiguous(), None


def empty_partial(field, shape, mode):
    """X/Y accumulate privately and Z alone publishes the validated FP64 RK destination."""
    with material_pool(field, mode):
        return torch.empty(shape, dtype=field.dtype, device=field.device)
